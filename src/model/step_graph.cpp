#include "model/step_graph.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/ple/ple.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace qwengine::model {
namespace k = qwengine::kernels;

namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }
constexpr int32_t kDistsPerSlot = k::kDflashDraftSlots;  // 7 (also >= kMtpDrafts = 3)

struct DevLayout {
    std::size_t in, out, bin, bout, scratch, dists, slot_dists, active_dists, counts, x_ar, total;
};

DevLayout dev_layout(int32_t max_batch) {
    DevLayout l{};
    std::size_t off = 0;
    l.in           = off; off = align_up(off + sizeof(StepInDev));
    l.out          = off; off = align_up(off + sizeof(StepOutDev));
    l.bin          = off; off = align_up(off + sizeof(BatchStepInDev));
    l.bout         = off; off = align_up(off + sizeof(BatchStepOutDev));
    l.scratch      = off; off = align_up(off + sizeof(StepScratch));
    l.dists        = off; off = align_up(off + sizeof(StepDraftDists));
    l.slot_dists   = off;
    off = align_up(off + sizeof(k::DraftDistribution) * std::size_t(max_batch) * kDistsPerSlot);
    l.active_dists = off;
    off = align_up(off + sizeof(k::DraftDistribution) * std::size_t(max_batch) * kDistsPerSlot);
    l.counts       = off;
    off = align_up(off + sizeof(int32_t) * std::size_t(max_batch) * dims::kVocab);
    l.x_ar         = off; off = align_up(off + sizeof(float) * dims::kStreamHidden);
    l.total        = off;
    return l;
}

struct HostLayout {
    std::size_t in, out, bin, bout, total;
};

HostLayout host_layout() {
    HostLayout l{};
    std::size_t off = 0;
    l.in    = off; off = align_up(off + sizeof(StepInDev));
    l.out   = off; off = align_up(off + sizeof(StepOutDev));
    l.bin   = off; off = align_up(off + sizeof(BatchStepInDev));
    l.bout  = off; off = align_up(off + sizeof(BatchStepOutDev));
    l.total = off;
    return l;
}

constexpr int32_t kDraftPositionOffset = 2;

int32_t background_fold_ctas() {
    static const int32_t kCtas = [] {
        if (const char* env = std::getenv("QWENGINE_FOLD_CTAS")) {
            const int v = std::atoi(env);
            if (v >= 0 && v <= 512) return v;
        }
        return 128;
    }();
    return kCtas;
}

}  // namespace

int32_t batch_verify_width(int32_t B) {
    if (B <= 1) return kStepMaxTokens;
    static const int32_t kEnvW = [] {
        if (const char* env = std::getenv("QWENGINE_BATCH_W")) {
            const int v = std::atoi(env);
            if (v >= 2 && v <= kStepMaxTokens) return v;
        }
        return 0;
    }();
    if (kEnvW > 0) return kEnvW;
    // Empirically tuned on RTX PRO 6000 (Qwen4-35B-A3B NVFP4 + causal DFlash2):
    //   B=1:     W=8 (T=8  -> moe_decode, max single-stream spec)
    //   B=2:     W=4 (T=8  -> stays on fast moe_decode, ~500 tok/s/stream)
    //   B=3..4:  W=2 (T=6..8 -> stays on fast moe_decode, +75..110 tok/s over W=4)
    //   B=5..8:  W=3 (T=15..24 -> optimal expert-BW vs acceptance knee)
    //   B=9..32: W=4 (T=36..128 -> A8 dense + MoE grouped8, >3100 tok/s at B=32)
    if (B == 2) return 4;
    if (B <= 4) return 2;
    if (B <= 8) return 3;
    return 4;
}

StepRunner::StepRunner(ModelRuntime& rt, bool use_graphs, bool mtp, bool logit_diagnostics,
                       bool dflash)
    : rt_(rt),
      use_graphs_(use_graphs),
      mtp_(mtp),
      dflash_(dflash),
      logit_diagnostics_(logit_diagnostics),
      max_batch_(rt.max_batch()) {
    if (mtp_ && dflash_) {
        throw std::invalid_argument("StepRunner: MTP and DFlash2 are mutually exclusive");
    }
    if (mtp_ && !rt_.options().mtp) {
        throw std::invalid_argument("StepRunner: MTP requires runtime MTP");
    }
    if (dflash_ && !rt_.has_dflash()) {
        throw std::invalid_argument("StepRunner: DFlash2 requires runtime DFlash2");
    }
    {
        int dev = 0, sms = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            sms > 42) {
            bg_fold_ctas_ = std::max(128, sms - 42);
        }
    }
    const DevLayout l = dev_layout(max_batch_);
    dev_              = DeviceBuffer(l.total);
    dev_.fill(0);
    auto* b       = static_cast<unsigned char*>(dev_.p);
    in_dev_       = reinterpret_cast<StepInDev*>(b + l.in);
    out_dev_      = reinterpret_cast<StepOutDev*>(b + l.out);
    bin_dev_      = reinterpret_cast<BatchStepInDev*>(b + l.bin);
    bout_dev_     = reinterpret_cast<BatchStepOutDev*>(b + l.bout);
    scratch_      = reinterpret_cast<StepScratch*>(b + l.scratch);
    dists_        = reinterpret_cast<StepDraftDists*>(b + l.dists);
    slot_dists_   = reinterpret_cast<k::DraftDistribution*>(b + l.slot_dists);
    active_dists_ = reinterpret_cast<k::DraftDistribution*>(b + l.active_dists);
    token_counts_ = reinterpret_cast<int32_t*>(b + l.counts);
    x_ar_         = reinterpret_cast<float*>(b + l.x_ar);

    const HostLayout hl = host_layout();
    host_               = MappedHostBuffer(hl.total);
    auto* hb            = static_cast<unsigned char*>(host_.data());
    auto* db            = static_cast<unsigned char*>(host_.device_ptr());
    in_host_            = reinterpret_cast<StepInDev*>(hb + hl.in);
    out_host_           = reinterpret_cast<StepOutDev*>(hb + hl.out);
    bin_host_           = reinterpret_cast<BatchStepInDev*>(hb + hl.bin);
    bout_host_          = reinterpret_cast<BatchStepOutDev*>(hb + hl.bout);
    in_mapped_          = reinterpret_cast<const StepInDev*>(db + hl.in);
    out_mapped_         = reinterpret_cast<StepOutDev*>(db + hl.out);
    bin_mapped_         = reinterpret_cast<const BatchStepInDev*>(db + hl.bin);
    bout_mapped_        = reinterpret_cast<BatchStepOutDev*>(db + hl.bout);

    for (int32_t s = 0; s < max_batch_; ++s) {
        set_sampling(k::SamplingConfig{}, s);
    }
}

void StepRunner::set_sampling(const k::SamplingConfig& config, int32_t slot) {
    if (slot < 0 || slot >= max_batch_) throw std::out_of_range("StepRunner::set_sampling slot");
    k::SamplingConfig c  = config;
    int32_t* counts_slot = token_counts_ + std::size_t(slot) * dims::kVocab;
    c.token_counts       = counts_slot;
    slot_configs_[std::size_t(slot)] = c;
    slot_raw_greedy_[std::size_t(slot)] =
        !(config.temperature > 0.0f) && config.presence_penalty == 0.0f &&
        config.frequency_penalty == 0.0f;
    last_mtp_count_[std::size_t(slot)] = 0;
    last_mtp_[std::size_t(slot)].fill(0);
    cudaStream_t s = rt_.stream();
    CUDA_CHECK(cudaMemsetAsync(counts_slot, 0, sizeof(int32_t) * dims::kVocab, s));
}

void StepRunner::warmup_graphs() {
    if (!use_graphs_) return;
    const auto t0  = std::chrono::steady_clock::now();
    cudaStream_t s = rt_.stream();
    int captured   = 0;

    auto capture_single = [&](int32_t T, bool draft, bool raw_greedy) {
        auto& gbank = raw_greedy ? graphs_greedy_ : graphs_sampled_;
        if (gbank[std::size_t(T)]) return;
        DecodeGraphDefinition def;
        def.capture(s, [&] { enqueue_step(T, s, draft, raw_greedy); });
        auto g = std::make_unique<DecodeGraphExecutable>();
        g->instantiate(def);
        g->upload(s);
        gbank[std::size_t(T)] = std::move(g);
        ++captured;
    };

    const bool draft_1 = dflash_ || mtp_;
    capture_single(1, draft_1, /*raw_greedy=*/false);
    capture_single(1, draft_1, /*raw_greedy=*/true);
    if (dflash_) {
        capture_single(kStepMaxTokens, true, /*raw_greedy=*/false);
        capture_single(kStepMaxTokens, true, /*raw_greedy=*/true);
    } else if (mtp_) {
        capture_single(kMtpDrafts + 1, true, /*raw_greedy=*/false);
        capture_single(kMtpDrafts + 1, true, /*raw_greedy=*/true);
    }

    for (int32_t B = 2; B <= max_batch_; ++B) {
        const int32_t w = dflash_ ? batch_verify_width(B) : 1;
        auto& slot      = graphs_batch_[std::size_t(w)][std::size_t(B)];
        if (slot) continue;
        DecodeGraphDefinition def;
        def.capture(s, [&] { enqueue_step_batch(B, w, s, dflash_); });
        auto g = std::make_unique<DecodeGraphExecutable>();
        g->instantiate(def);
        g->upload(s);
        slot = std::move(g);
        ++captured;
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("pre-captured {} CUDA decode graphs (B=1..{}, W(max_batch)={}) in {:.2f} s",
                 captured, max_batch_, dflash_ ? batch_verify_width(max_batch_) : 1, secs);
}

void StepRunner::reset_graphs() {
    for (auto& g : graphs_greedy_) g.reset();
    for (auto& g : graphs_sampled_) g.reset();
    for (auto& row : graphs_batch_) {
        for (auto& g : row) g.reset();
    }
}

void StepRunner::enqueue_mtp(int32_t T, const float* x_src, cudaStream_t s, bool transition_done,
                             bool raw_greedy) {
    Forward& fwd        = rt_.forward();
    Workspace& ws       = rt_.ws();
    const MtpWeights& m = rt_.weights().mtp();
    if (!transition_done) step_mtp_transition(in_dev_, out_dev_, T, scratch_, s);
    StepIo bio;
    bio.T         = T;
    bio.tokens    = scratch_->alignment_ids;
    bio.positions = in_dev_->positions;
    bio.pass      = T == 1 ? Pass::Decode : Pass::Verify;
    if (T == 1) {
        fwd.mtp_layer(x_src, bio, s);
        fwd.final_mixer(m.mixer, ws.X_mtp, 1, ws.mix, s);
        draft_and_advance(&scratch_->bridge_pos, 0, &dists_->next[0], ws.X_mtp, x_ar_, s,
                          raw_greedy);
    } else {
        fwd.mtp_layer_kv_prep(x_src, bio, s);
        step_select_mtp_qsa(ws.q, ws.qkv, ws.q_idx, ws.inj, ws.X_mtp, out_dev_, x_ar_, s);
        StepIo mio1;
        mio1.T         = 1;
        mio1.positions = &scratch_->bridge_pos;
        mio1.pass      = Pass::Decode;
        fwd.mtp_layer_finish_single(x_ar_, mio1, s);
        fwd.final_mixer(m.mixer, x_ar_, 1, ws.mix, s);
        draft_and_advance(&scratch_->bridge_pos, 0, &dists_->next[0], nullptr, nullptr, s,
                          raw_greedy);
    }
    for (int32_t i = 0; i + 1 < kMtpDrafts; ++i) {
        StepIo aio;
        aio.T         = 1;
        aio.tokens    = &scratch_->ar_token[i];
        aio.positions = &scratch_->ar_positions[i];
        aio.pass      = Pass::Decode;
        fwd.mtp_layer(x_ar_, aio, s);
        fwd.final_mixer(m.mixer, ws.X_mtp, 1, ws.mix, s);
        const bool need_hidden = (i + 2 < kMtpDrafts);
        draft_and_advance(&scratch_->ar_positions[i], i + 1, &dists_->next[i + 1],
                          need_hidden ? ws.X_mtp : nullptr, need_hidden ? x_ar_ : nullptr, s,
                          raw_greedy);
    }
}

void StepRunner::draft_tokens(int32_t rows, const int32_t* positions, int32_t overlay_len,
                              k::DraftDistribution* dist, cudaStream_t s) {
    Forward& fwd          = rt_.forward();
    Workspace& ws         = rt_.ws();
    const ModelWeights& w = rt_.weights();
    const bool head       = w.draft_head().codes != nullptr;
    const int32_t n       = head ? w.draft_head().n : dims::kVocab;
    if (head) {
        fwd.draft_head(ws.mix, rows, ws.logits, s);
    } else {
        fwd.lm_head(ws.mix, rows, ws.logits, s);
    }
    k::sample_drafts(ws.logits, rows, n, n, head ? w.draft_vocab() : nullptr, &in_dev_->sampling,
                     positions, kDraftPositionOffset, &in_dev_->seq, out_dev_->mtp_drafts,
                     overlay_len, scratch_->mtp_token, dist, ws.sample_ws, ws.sample_ws_bytes, s);
}

void StepRunner::draft_and_advance(const int32_t* position, int32_t slot,
                                   k::DraftDistribution* dist, const float* src_hidden,
                                   float* dst_hidden, cudaStream_t s, bool raw_greedy) {
    if (!raw_greedy) {
        draft_tokens(1, position, slot, dist, s);
        step_ar_advance(src_hidden, dst_hidden, out_dev_, scratch_, slot, s);
        return;
    }
    Forward& fwd          = rt_.forward();
    Workspace& ws         = rt_.ws();
    const ModelWeights& w = rt_.weights();
    const bool head       = w.draft_head().codes != nullptr;
    const int32_t n       = head ? w.draft_head().n : dims::kVocab;
    if (head) {
        fwd.draft_head(ws.mix, 1, ws.logits, s);
    } else {
        fwd.lm_head(ws.mix, 1, ws.logits, s);
    }
    step_greedy_draft_advance(ws.logits, n, head ? w.draft_vocab() : nullptr, src_hidden,
                              dst_hidden, out_dev_, scratch_, dist, slot, s);
}

void StepRunner::enqueue_step(int32_t T, cudaStream_t s, bool draft, bool raw_greedy) {
    Forward& fwd   = rt_.forward();
    Workspace& ws  = rt_.ws();
    ModelState& st = rt_.state();
    const bool multi_slot = (max_batch_ > 1);
    step_copy(in_dev_, in_mapped_, sizeof(StepInDev), s);
    StepIo io;
    io.T               = T;
    io.tokens          = in_dev_->tokens;
    io.positions       = in_dev_->positions;
    io.pass            = T == 1 ? Pass::Decode : Pass::Verify;
    io.ple_history_dev = in_dev_->ple_history;
    io.batch           = 1;
    io.width           = T;
    io.slots_dev       = multi_slot ? &in_dev_->slot : nullptr;
    io.gdn_ctrl        = &in_dev_->gdn_ctrl;
    io.page_table      = st.qsa_page_table(io.slots_dev, 0);
    fwd.embed(io, s);
    fwd.all_layers(io, s);
    fwd.final_mixer(rt_.weights().mixer(), ws.X, T, ws.mix, s);
    fwd.lm_head(ws.mix, T, ws.logits, s);
    if (logit_diagnostics_) step_logit_gaps(ws.logits, T, out_dev_, s);
    bool transition_done = false;
    if (T == 1) {
        if (raw_greedy) {
            step_greedy_decode_1(ws.logits, dims::kVocab, in_dev_, out_dev_, scratch_,
                                 &in_dev_->sampling, draft && mtp_, s);
            transition_done = draft && mtp_;
        } else {
            k::sample(ws.logits, 1, dims::kVocab, &in_dev_->sampling, in_dev_->positions,
                      k::kSamplePurposeDecode, out_dev_->licensed, ws.sample_ws,
                      ws.sample_ws_bytes, s);
            step_finish_single(in_dev_, out_dev_, s);
        }
        for (int32_t p = 0; p < st.num_loop_passes(); ++p) {
            step_clear_gdn_pending(multi_slot ? &in_dev_->slot : nullptr,
                                   st.gdn_records(p).pending, s);
        }
    } else {
        if (raw_greedy) {
            step_greedy_verify_accept(ws.logits, T, dims::kVocab, in_dev_, out_dev_, scratch_,
                                      &in_dev_->gdn_ctrl, &in_dev_->sampling, draft && mtp_, s);
            transition_done = draft && mtp_;
        } else {
            if (multi_slot) {
                step_gather_dists(slot_dists_, &in_dev_->slot, 1, kDistsPerSlot, dists_->next, s);
            }
            CUDA_CHECK(cudaMemcpyAsync(&out_dev_->length, &in_dev_->length, sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, s));
            k::speculative_accept(out_dev_->target, ws.logits, in_dev_->drafts, &in_dev_->k, T - 1,
                                  dims::kVocab, &in_dev_->sampling, &out_dev_->length,
                                  &out_dev_->anchor, out_dev_->licensed, &out_dev_->licensed_count,
                                  &out_dev_->accepted, ws.accept_ws, ws.accept_ws_bytes, s,
                                  dists_->next, &in_dev_->draft_kind);
            step_set_gdn_commit(out_dev_, &in_dev_->gdn_ctrl, s);
        }
        // Deferred in-register GDN fold: record pending commit so the next step folds in-register
        // with zero extra HBM read of the 60 MiB/slot recurrent state; only PLE conv folds here.
        for (int32_t p = 0; p < st.num_loop_passes(); ++p) {
            step_set_gdn_pending(out_dev_, multi_slot ? &in_dev_->slot : nullptr,
                                 st.gdn_records(p).pending, s);
        }
        const bool overlap_fold = draft || dflash_;
        const cudaStream_t bg   = overlap_fold ? fwd.fork_background(s) : nullptr;
        if (multi_slot) {
            k::ple_fold_batched(st.ple_conv_state(0), &in_dev_->slot, ws.c_record,
                                &out_dev_->licensed_count, 1, T, bg ? bg : s);
        } else {
            k::ple_fold(st.ple_conv_state(0), ws.c_record, &out_dev_->licensed_count, T,
                        bg ? bg : s);
        }
    }
    if (dflash_) {
        fwd.dflash_context_materialize(T, &in_dev_->positions[0], &out_dev_->licensed_count, 0, s,
                                       1, io.slots_dev, 0);
        if (draft) {
            fwd.dflash_draft_block(&out_dev_->anchor, &in_dev_->positions[0],
                                   &out_dev_->licensed_count, &in_dev_->seq, &in_dev_->sampling,
                                   out_dev_->mtp_drafts, dists_->next,
                                   rt_.options().dflash_use_draft_head, s, 1, io.slots_dev, 0);
            if (multi_slot) {
                step_scatter_dists(dists_->next, &in_dev_->slot, 1, kDistsPerSlot, slot_dists_, s);
            }
        }
    } else if (draft && mtp_) {
        enqueue_mtp(T, ws.X, s, transition_done, raw_greedy);
    }
    fwd.join_background(s);
    step_copy(out_mapped_, out_dev_, sizeof(StepOutDev), s);
}

void StepRunner::enqueue_step_batch(int32_t B, int32_t W, cudaStream_t s, bool draft) {
    Forward& fwd   = rt_.forward();
    Workspace& ws  = rt_.ws();
    ModelState& st = rt_.state();
    const int32_t T = B * W;

    step_copy(bin_dev_, bin_mapped_, sizeof(BatchStepInDev), s);
    StepIo io;
    io.T               = T;
    io.tokens          = bin_dev_->tokens;
    io.positions       = bin_dev_->positions;
    io.pass            = (W == 1) ? Pass::Decode : Pass::Verify;
    io.ple_history_dev = bin_dev_->ple_history;
    io.batch           = B;
    io.width           = W;
    io.slots_dev       = bin_dev_->slots;
    io.gdn_ctrl        = bin_dev_->gdn_ctrl;
    io.page_table      = st.qsa_page_table(bin_dev_->slots, W);

    fwd.embed(io, s);
    fwd.all_layers(io, s);
    fwd.final_mixer(rt_.weights().mixer(), ws.X, T, ws.mix, s);
    fwd.lm_head(ws.mix, T, ws.logits, s);

    if (W == 1) {
        for (int32_t b = 0; b < B; ++b) {
            k::sample(ws.logits + std::size_t(b) * dims::kVocab, 1, dims::kVocab,
                      &bin_dev_->sampling[b], &bin_dev_->pos0[b], k::kSamplePurposeDecode,
                      bout_dev_->licensed[b], ws.sample_ws, ws.sample_ws_bytes, s);
        }
        step_batch_finish_single(bin_dev_, bout_dev_, B, s);
        for (int32_t p = 0; p < st.num_loop_passes(); ++p) {
            step_batch_clear_gdn_pending(bin_dev_->slots, st.gdn_records(p).pending, B, s);
        }
    } else {
        step_gather_dists(slot_dists_, bin_dev_->slots, B, kDistsPerSlot, active_dists_, s);
        k::speculative_accept_batched(ws.logits, &bin_dev_->drafts[0][0], kStepMaxTokens,
                                      bin_dev_->k, B, W - 1, dims::kVocab, bin_dev_->sampling,
                                      bin_dev_->length, bout_dev_->length, bout_dev_->anchor,
                                      &bout_dev_->licensed[0][0], kStepMaxTokens,
                                      bout_dev_->licensed_count, bout_dev_->accepted, ws.accept_ws,
                                      ws.accept_ws_bytes, s, active_dists_, kDistsPerSlot,
                                      bin_dev_->draft_kind);
        // Deferred in-register GDN fold: record pending commits per slot so next step folds
        // in-register without re-reading 2+ GiB of recurrent state from HBM.
        for (int32_t p = 0; p < st.num_loop_passes(); ++p) {
            step_batch_set_gdn_pending(bout_dev_, bin_dev_->slots, st.gdn_records(p).pending, B, s);
        }
        const bool overlap_fold = draft && dflash_;
        const cudaStream_t bg   = overlap_fold ? fwd.fork_background(s) : nullptr;
        k::ple_fold_batched(st.ple_conv_state(0), bin_dev_->slots, ws.c_record,
                            bout_dev_->licensed_count, B, W, bg ? bg : s);
    }

    if (dflash_) {
        fwd.dflash_context_materialize(W, bin_dev_->pos0, bout_dev_->licensed_count, 0, s, B,
                                       bin_dev_->slots, 0);
        if (draft) {
            const int32_t draft_blk = (W > 1) ? W : k::kDflashBlockSize;
            fwd.dflash_draft_block(bout_dev_->anchor, bin_dev_->pos0, bout_dev_->licensed_count,
                                   bin_dev_->seq, bin_dev_->sampling, bout_dev_->mtp_drafts,
                                   active_dists_, rt_.options().dflash_use_draft_head, s, B,
                                   bin_dev_->slots, 0, draft_blk);
            step_scatter_dists(active_dists_, bin_dev_->slots, B, kDistsPerSlot, slot_dists_, s);
        }
    }
    fwd.join_background(s);
    step_copy(bout_mapped_, bout_dev_, sizeof(BatchStepOutDev), s);
}

StepResult StepRunner::finish(double seconds, bool draft, int32_t slot) {
    StepResult r;
    r.count    = out_host_->licensed_count;
    r.accepted = out_host_->accepted;
    if (r.count < 1 || r.count > kStepMaxTokens) {
        throw std::runtime_error("step produced an invalid token count");
    }
    std::memcpy(r.licensed, out_host_->licensed, sizeof(int32_t) * std::size_t(r.count));
    const int32_t max_d = dflash_ ? k::kDflashDraftSlots : kMtpDrafts;
    r.mtp_count         = draft ? max_d : 0;
    if (draft) std::memcpy(r.mtp_drafts, out_host_->mtp_drafts, sizeof(int32_t) * std::size_t(max_d));
    if (logit_diagnostics_) {
        std::memcpy(r.target_gap, out_host_->target_gap, sizeof(float) * std::size_t(r.count));
    }
    r.seconds = seconds;
    auto& lm  = last_mtp_[std::size_t(slot)];
    last_mtp_count_[std::size_t(slot)] = r.mtp_count;
    lm.fill(0);
    if (r.mtp_count > 0) {
        std::copy_n(r.mtp_drafts, r.mtp_count, lm.begin());
    }
    return r;
}

StepResult StepRunner::first_token(int32_t length, int32_t slot) {
    const int32_t rows = rt_.last_rows(slot);
    if (rows <= 0) throw std::logic_error("first_token: no prefill rows");
    cudaStream_t s = rt_.stream();
    Forward& fwd   = rt_.forward();
    Workspace& ws  = rt_.ws();
    const auto t0  = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::memset(in_host_, 0, sizeof(StepInDev));
    in_host_->positions[0] = rt_.position(slot) - 1;
    in_host_->length       = length;
    in_host_->seq          = rt_.next_seq();
    in_host_->slot         = slot;
    in_host_->gdn_ctrl     = {slot, slot, 0, 0};
    in_host_->sampling     = slot_configs_[std::size_t(slot)];
    step_copy(in_dev_, in_mapped_, sizeof(StepInDev), s);
    const float* x_last = ws.X + std::size_t(rows - 1) * dims::kStreamHidden;
    fwd.final_mixer(rt_.weights().mixer(), x_last, 1, ws.mix, s);
    fwd.lm_head(ws.mix, 1, ws.logits, s);
    if (logit_diagnostics_) step_logit_gaps(ws.logits, 1, out_dev_, s);
    k::sample(ws.logits, 1, dims::kVocab, &in_dev_->sampling, in_dev_->positions,
              k::kSamplePurposePrefill, out_dev_->licensed, ws.sample_ws, ws.sample_ws_bytes, s);
    step_finish_single(in_dev_, out_dev_, s);
    const int32_t pos       = rt_.position(slot);
    const bool draft_mtp    = mtp_ && rt_.options().max_context - pos >= kMtpDrafts - 1;
    const bool draft_dflash = dflash_ && rt_.options().max_context - pos >= 1;
    const bool draft        = draft_mtp || draft_dflash;
    if (draft_dflash) {
        rt_.sync_dflash_supplement(s);
        fwd.dflash_draft_block(&out_dev_->anchor, &in_dev_->length, nullptr, &in_dev_->seq,
                               &in_dev_->sampling, out_dev_->mtp_drafts, dists_->next,
                               rt_.options().dflash_use_draft_head, s, 1, nullptr, slot);
        if (max_batch_ > 1) {
            step_scatter_dists(dists_->next, &in_dev_->slot, 1, kDistsPerSlot, slot_dists_, s);
        }
    } else if (draft_mtp) {
        CUDA_CHECK(cudaMemcpyAsync(x_ar_, x_last, sizeof(float) * dims::kStreamHidden,
                                   cudaMemcpyDeviceToDevice, s));
        enqueue_mtp(1, x_ar_, s, /*transition_done=*/false, slot_raw_greedy_[std::size_t(slot)]);
    }
    step_copy(out_mapped_, out_dev_, sizeof(StepOutDev), s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return finish(secs, draft, slot);
}

StepResult StepRunner::step(int32_t anchor, std::span<const int32_t> drafts, bool mtp_drafts,
                            int32_t slot) {
    const int32_t k = int32_t(drafts.size());
    const int32_t T = k + 1;
    if (T > dims::kMaxGraphWidth) throw std::invalid_argument("step: too many drafts");
    const int32_t p0 = rt_.position(slot);
    if (T > rt_.options().max_context - p0) {
        throw std::length_error("step exceeds the context capacity");
    }
    const bool draft = (mtp_ && rt_.options().max_context - p0 - T >= kMtpDrafts - 1) ||
                       (dflash_ && rt_.options().max_context - p0 - T >= 1);
    const bool graph      = use_graphs_ && ((!mtp_ && !dflash_) || draft);
    const bool raw_greedy = slot_raw_greedy_[std::size_t(slot)];
    cudaStream_t s        = rt_.stream();
    const uint32_t seq    = rt_.next_seq();

    std::memset(in_host_, 0, sizeof(StepInDev));
    in_host_->tokens[0] = anchor;
    for (int32_t j = 0; j < k; ++j) {
        in_host_->tokens[j + 1] = drafts[std::size_t(j)];
        in_host_->drafts[j]     = drafts[std::size_t(j)];
    }
    for (int32_t j = 0; j < T; ++j) in_host_->positions[j] = p0 + j;
    in_host_->k          = k;
    in_host_->length     = p0;
    in_host_->seq        = seq;
    in_host_->draft_kind = mtp_drafts && k > 0 && k <= last_mtp_count_[std::size_t(slot)] &&
                           std::equal(drafts.begin(), drafts.end(),
                                      last_mtp_[std::size_t(slot)].begin());
    in_host_->ple_history[0] = rt_.ngram_history(slot).prev1;
    in_host_->ple_history[1] = rt_.ngram_history(slot).prev2;
    in_host_->slot           = slot;
    in_host_->gdn_ctrl       = {slot, slot, 0, 0};
    in_host_->sampling       = slot_configs_[std::size_t(slot)];

    auto& gbank = raw_greedy ? graphs_greedy_ : graphs_sampled_;
    if (graph && !gbank[std::size_t(T)]) {
        auto& g = gbank[std::size_t(T)];
        DecodeGraphDefinition def;
        def.capture(s, [&] { enqueue_step(T, s, draft, raw_greedy); });
        g = std::make_unique<DecodeGraphExecutable>();
        g->instantiate(def);
        g->upload(s);
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (rt_.ple_in_vram()) {
        rt_.ple_store().note_lookups(static_cast<std::uint64_t>(T) * io::kNgramHeads);
    } else {
        rt_.ple_store().gather_tokens(in_host_->tokens, T, rt_.ngram_history(slot),
                                      rt_.ple_staging_host());
    }
    if (dflash_) {
        rt_.note_dflash_tokens(std::span<const int32_t>(&anchor, 1));
        rt_.sync_dflash_supplement(s);
    }
    if (graph) {
        gbank[std::size_t(T)]->launch(s);
    } else {
        enqueue_step(T, s, draft, raw_greedy);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    StepResult r = finish(secs, draft, slot);
    int32_t processed[kStepMaxTokens];
    processed[0] = anchor;
    for (int32_t j = 0; j < r.accepted; ++j) processed[j + 1] = r.licensed[j];
    rt_.commit_slot(slot, std::span<const int32_t>(processed, std::size_t(r.accepted + 1)));
    return r;
}

std::vector<StepResult> StepRunner::step_batch(std::span<const BatchStepInput> inputs,
                                               int32_t width, bool draft) {
    const int32_t B = static_cast<int32_t>(inputs.size());
    if (B <= 0 || B > max_batch_) throw std::invalid_argument("step_batch: invalid batch size");
    if (width < 1 || width > kStepMaxTokens) {
        throw std::invalid_argument("step_batch: width must be in [1, " +
                                    std::to_string(kStepMaxTokens) + "]");
    }
    if (B == 1) {
        return {step(inputs[0].anchor, inputs[0].drafts, inputs[0].mtp_drafts, inputs[0].slot)};
    }
    if (draft && !dflash_) draft = false;

    cudaStream_t s = rt_.stream();
    std::memset(bin_host_, 0, sizeof(BatchStepInDev));
    for (int32_t b = 0; b < B; ++b) {
        const auto& inp  = inputs[std::size_t(b)];
        const int32_t sl = inp.slot;
        const int32_t p0 = rt_.position(sl);
        const int32_t k  = std::min<int32_t>(static_cast<int32_t>(inp.drafts.size()), width - 1);
        if (width > rt_.options().max_context - p0) {
            throw std::length_error("step_batch exceeds context capacity");
        }
        bin_host_->slots[b]      = sl;
        bin_host_->pos0[b]       = p0;
        bin_host_->k[b]          = k;
        bin_host_->length[b]     = p0;
        bin_host_->seq[b]        = rt_.next_seq();
        bin_host_->draft_kind[b] = inp.mtp_drafts && k > 0 && k <= last_mtp_count_[std::size_t(sl)] &&
                                   std::equal(inp.drafts.begin(), inp.drafts.begin() + k,
                                              last_mtp_[std::size_t(sl)].begin());
        bin_host_->ple_history[2 * b + 0] = rt_.ngram_history(sl).prev1;
        bin_host_->ple_history[2 * b + 1] = rt_.ngram_history(sl).prev2;
        bin_host_->gdn_ctrl[b]            = {sl, sl, 0, 0};
        bin_host_->sampling[b]            = slot_configs_[std::size_t(sl)];

        int32_t* tok_b = bin_host_->tokens + b * width;
        int32_t* pos_b = bin_host_->positions + b * width;
        tok_b[0]       = inp.anchor;
        pos_b[0]       = p0;
        for (int32_t j = 0; j < width - 1; ++j) {
            const int32_t tok      = (j < k) ? inp.drafts[std::size_t(j)] : inp.anchor;
            tok_b[j + 1]           = tok;
            bin_host_->drafts[b][j] = tok;
            pos_b[j + 1]           = p0 + j + 1;
        }
    }

    const bool can_graph = use_graphs_ && (!dflash_ || draft);
    auto& gbank          = graphs_batch_[std::size_t(width)];
    if (can_graph && !gbank[std::size_t(B)]) {
        auto& g = gbank[std::size_t(B)];
        DecodeGraphDefinition def;
        def.capture(s, [&] { enqueue_step_batch(B, width, s, draft); });
        g = std::make_unique<DecodeGraphExecutable>();
        g->instantiate(def);
        g->upload(s);
        CUDA_CHECK(cudaStreamSynchronize(s));
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (rt_.ple_in_vram()) {
        rt_.ple_store().note_lookups(static_cast<std::uint64_t>(B * width) * io::kNgramHeads);
    } else {
        for (int32_t b = 0; b < B; ++b) {
            const int32_t sl = inputs[std::size_t(b)].slot;
            rt_.ple_store().gather_tokens(
                bin_host_->tokens + b * width, width, rt_.ngram_history(sl),
                rt_.ple_staging_host() + std::size_t(b * width) * dims::kPleHeads * dims::kPleRowBytes);
        }
    }
    if (dflash_) {
        int32_t anchors[kMaxBatch];
        for (int32_t b = 0; b < B; ++b) anchors[b] = inputs[std::size_t(b)].anchor;
        rt_.note_dflash_tokens(std::span<const int32_t>(anchors, std::size_t(B)));
        rt_.sync_dflash_supplement(s);
    }
    if (can_graph) {
        gbank[std::size_t(B)]->launch(s);
    } else {
        enqueue_step_batch(B, width, s, draft);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<StepResult> results(static_cast<std::size_t>(B));
    for (int32_t b = 0; b < B; ++b) {
        const int32_t sl = inputs[std::size_t(b)].slot;
        StepResult& r    = results[std::size_t(b)];
        r.count          = bout_host_->licensed_count[b];
        r.accepted       = bout_host_->accepted[b];
        if (r.count < 1 || r.count > width) {
            throw std::runtime_error("step_batch produced an invalid token count");
        }
        std::memcpy(r.licensed, bout_host_->licensed[b], sizeof(int32_t) * std::size_t(r.count));
        const int32_t draft_blk =
            (dflash_ && width > 1 && rt_.dflash_weights().config().is_causal)
                ? width
                : k::kDflashBlockSize;
        r.mtp_count = (draft && dflash_) ? (draft_blk - 1) : 0;
        if (r.mtp_count > 0) {
            std::memcpy(r.mtp_drafts, bout_host_->mtp_drafts + b * k::kDflashDraftSlots,
                        sizeof(int32_t) * std::size_t(r.mtp_count));
        }
        r.seconds = secs;
        auto& lm  = last_mtp_[std::size_t(sl)];
        last_mtp_count_[std::size_t(sl)] = r.mtp_count;
        lm.fill(0);
        if (r.mtp_count > 0) std::copy_n(r.mtp_drafts, r.mtp_count, lm.begin());

        int32_t processed[kStepMaxTokens];
        processed[0] = inputs[std::size_t(b)].anchor;
        for (int32_t j = 0; j < r.accepted; ++j) processed[j + 1] = r.licensed[j];
        rt_.commit_slot(sl, std::span<const int32_t>(processed, std::size_t(r.accepted + 1)));
    }
    return results;
}

}  // namespace qwengine::model
