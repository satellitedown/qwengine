// Layer-by-layer CUDA event micro-profiler for Qwen4-35B-A3B decode/verify steps.
// Breaks down exact GPU microseconds per stage (GR, GDN, QSA, MoE, lm_head, MTP) on RTX 5090.

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"
#include "model/runtime.h"
#include "model/step_graph.h"

#include <cuda_runtime.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::model;
namespace k = qwengine::kernels;

struct Timer {
    cudaEvent_t a = nullptr, b = nullptr;
    Timer() {
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
    }
    ~Timer() {
        if (a) cudaEventDestroy(a);
        if (b) cudaEventDestroy(b);
    }
    template <class Fn>
    double measure_us(cudaStream_t s, Fn&& fn) {
        CUDA_CHECK(cudaEventRecord(a, s));
        fn();
        CUDA_CHECK(cudaEventRecord(b, s));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        return double(ms) * 1000.0;
    }
};

void profile_step_breakdown(ModelRuntime& rt, int32_t T, int iters) {
    cudaStream_t s  = rt.stream();
    Workspace& ws   = rt.ws();
    ModelState& st  = rt.state();
    Forward& fwd    = rt.forward();
    const auto& wts = rt.weights();

    // Prepare T dummy tokens at current position
    std::vector<int32_t> h_toks(T, 100);
    std::vector<int32_t> h_pos(T);
    for (int32_t i = 0; i < T; ++i) h_pos[i] = rt.position() + i;
    CUDA_CHECK(cudaMemcpy(ws.tokens, h_toks.data(), sizeof(int32_t) * T, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws.positions, h_pos.data(), sizeof(int32_t) * T, cudaMemcpyHostToDevice));
    if (!rt.ple_in_vram()) {
        rt.ple_store().gather_tokens(h_toks.data(), T, rt.ngram_history(), rt.ple_staging_host());
    }

    StepIo io;
    io.T         = T;
    io.tokens    = ws.tokens;
    io.positions = ws.positions;
    io.pass      = T == 1 ? Pass::Decode : Pass::Verify;
    io.ple_prev1 = rt.ngram_history().prev1;
    io.ple_prev2 = rt.ngram_history().prev2;

    Timer timer;
    std::map<std::string, double> us;

    // Warmup 2 full passes
    for (int w = 0; w < 2; ++w) {
        fwd.embed(io, s);
        fwd.all_layers(io, s);
        fwd.final_mixer(wts.mixer(), ws.X, T, ws.mix, s);
        fwd.lm_head(ws.mix, T, ws.logits, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
    }

    auto fp8 = [](const Fp8Weight& w) -> k::Fp8RowWeight { return {w.codes, w.scales, w.n, w.k}; };
    auto bf16 = [](const Bf16Weight& w) -> k::Bf16Weight { return {w.data, w.n, w.k}; };
    auto dense_fp8 = [&](const __nv_bfloat16* x, const Fp8Weight& w, const k::LinearEpilogueParams& ep) {
        k::linear_fp8(x, T, fp8(w), ep, ws.linear_ws, ws.linear_ws_bytes, s, rt.options().fp8_path);
    };
    auto dense_bf16 = [&](const __nv_bfloat16* x, const Bf16Weight& w, const k::LinearEpilogueParams& ep) {
        k::linear_bf16(x, T, bf16(w), ep, fwd.context().cublas, ws.linear_ws, ws.linear_ws_bytes, s);
    };

    for (int it = 0; it < iters; ++it) {
        us["01_embed"] += timer.measure_us(s, [&] { fwd.embed(io, s); });

        for (int32_t l = 0; l < dims::kLayers; ++l) {
            const LayerWeights& L = wts.layer(l);
            if (l == dims::kPleLayer) {
                us["02_ple_L1"] += timer.measure_us(s, [&] {
                    const PleWeights& pw = wts.ple();
                    if (fwd.context().ple_device_table.data != nullptr) {
                        k::ple_gather_dequant(fwd.context().ple_device_table, io.tokens, T, nullptr,
                                              io.ple_prev1, io.ple_prev2, ws.E, s);
                    } else {
                        k::ple_dequant(rt.ple_staging_device(), T, rt.ple_store().weight_scale(), ws.E, s);
                    }
                    dense_fp8(ws.E, pw.key, k::linear_store_bf16(ws.K));
                    dense_fp8(ws.E, pw.value, k::linear_store_bf16(ws.V));
                    const k::PleMixWeights mw{pw.norm_key.data, pw.norm_query.data, pw.norm_conv.data, pw.conv.data};
                    k::ple_mix(ws.X, ws.K, ws.V, mw, st.ple_conv_state(), ws.c_record, T,
                               io.pass != Pass::Verify, ws.ple_ws, ws.ple_ws_bytes, s);
                });
            }

            // Attention GR read (split into gr_norm_down vs gr_up)
            us["03a_attn_gr_down_x40"] += timer.measure_us(s, [&] {
                k::gr_norm_down(ws.X, T, L.attn_gr.hc_norm.data, L.attn_gr.inject.data,
                                L.attn_gr.down.codes, L.attn_gr.down.scales, ws.Xn, ws.inj, ws.r, s);
            });
            us["03b_attn_gr_up_x40"] += timer.measure_us(s, [&] {
                dense_fp8(ws.r, L.attn_gr.up, k::linear_gr_mix(ws.mix, ws.Xn));
            });

            if (L.qsa) {
                const QsaWeights& qw = L.attn;
                const QsaLayerState& qst = st.qsa(dims::qsa_index(l));
                us["06_qsa_qkv_idx_x10"] += timer.measure_us(s, [&] {
                    dense_fp8(ws.mix, qw.qkv, k::linear_store_bf16(ws.qkv));
                    dense_bf16(ws.mix, qw.idx_qk, k::linear_store_bf16(ws.idx));
                });
                us["07_qsa_rope_kv_idxprep_x10"] += timer.measure_us(s, [&] {
                    k::qsa_qk_norm_rope_kv_append(qst.kv, ws.qkv, qw.q_norm.data, qw.k_norm.data,
                                                  io.positions, T, ws.q, ws.k, s);
                    k::indexer_prepare(ws.idx, io.positions, T, qw.idx_q_norm.data, qw.idx_k_norm.data,
                                       qst.ring, qst.block_keys, ws.q_idx, s);
                });
                us["08_qsa_score_attn_x10"] += timer.measure_us(s, [&] {
                    k::indexer_score_topk(ws.q_idx, qst.block_keys, io.positions, T, st.max_blocks(),
                                          ws.score_ws, ws.score_ws_bytes, ws.selected, ws.counts, s);
                    k::qsa_attention(qst.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, T,
                                     ws.attn_ws, ws.attn_ws_bytes, ws.attn, s);
                });
                us["09_qsa_oproj_x10"] += timer.measure_us(s, [&] {
                    dense_fp8(ws.attn, qw.o, k::linear_gr_write(ws.X, ws.inj));
                });
            } else {
                const GdnWeights& gw = L.gdn;
                const int32_t gi = dims::gdn_index(l);
                us["04a_gdn_qkvz_x30"] += timer.measure_us(s, [&] {
                    dense_fp8(ws.mix, gw.qkvz, k::linear_store_bf16(ws.qkvz));
                });
                us["04b_gdn_ab_x30"] += timer.measure_us(s, [&] {
                    dense_bf16(ws.mix, gw.ab, k::linear_store_f32(ws.ab));
                });
                us["05_gdn_conv_rec_norm_x30"] += timer.measure_us(s, [&] {
                    if (T == 1) {
                        k::gdn_conv_decode(ws.qkvz, gw.conv.data, st.gdn_pool(), gi, st.gdn_control(), ws.conv_out, s);
                        k::gdn_gating(ws.ab, gw.A_log.data, gw.dt_bias.data, ws.g, ws.beta, T, s);
                        k::gdn_recurrent_decode(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, st.gdn_control(), ws.core, s);
                    } else {
                        k::gdn_conv_record(ws.qkvz, gw.conv.data, st.gdn_pool(), gi, st.gdn_control(), st.gdn_records(), T, ws.conv_out, s);
                        k::gdn_gating(ws.ab, gw.A_log.data, gw.dt_bias.data, ws.g, ws.beta, T, s);
                        k::gdn_recurrent_record(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, st.gdn_control(), st.gdn_records(), T, ws.core, s);
                    }
                    k::gdn_out_norm(ws.core, ws.qkvz + dims::kGdnConvChannels, dims::kGdnQkvzRows, gw.norm.data, ws.normed, T, s);
                });
                us["05b_gdn_outproj_x30"] += timer.measure_us(s, [&] {
                    dense_fp8(ws.normed, gw.out, k::linear_gr_write(ws.X, ws.inj));
                });
            }

            // MLP GR read (split into gr_norm_down vs gr_up)
            us["10a_mlp_gr_down_x40"] += timer.measure_us(s, [&] {
                k::gr_norm_down(ws.X, T, L.mlp_gr.hc_norm.data, L.mlp_gr.inject.data,
                                L.mlp_gr.down.codes, L.mlp_gr.down.scales, ws.Xn, ws.inj, ws.r, s);
            });
            us["10b_mlp_gr_up_x40"] += timer.measure_us(s, [&] {
                dense_fp8(ws.r, L.mlp_gr.up, k::linear_gr_mix(ws.mix, ws.Xn));
            });

            // MoE breakdown
            us["11a_router_gemv_x40"] += timer.measure_us(s, [&] {
                dense_bf16(ws.mix, L.moe.router, k::linear_store_f32(ws.router));
            });
            us["11b_moe_route_x40"] += timer.measure_us(s, [&] {
                k::moe_route_decode(ws.router, dims::kRouterRows, T, ws.moe_decode.idx, ws.moe_decode.wts, s);
            });
            us["12_moe_shared_x40"] += timer.measure_us(s, [&] {
                dense_fp8(ws.mix, L.moe.shared_gate_up, k::linear_swiglu(ws.shared_h));
                dense_fp8(ws.shared_h, L.moe.shared_down,
                          k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts, dims::kRouterRows));
            });
            us["13_moe_up_x40"] += timer.measure_us(s, [&] {
                k::moe_up_decode(ws.mix, T, ws.moe_decode.idx, L.experts, ws.moe_decode.act, false, s);
            });
            us["14_moe_down_x40"] += timer.measure_us(s, [&] {
                k::moe_down_combine_decode(ws.moe_decode.act, T, ws.moe_decode.idx, ws.moe_decode.wts,
                                           L.experts, ws.y_shared, ws.inj, ws.X, false, s);
            });
        }

        us["15_final_mixer"] += timer.measure_us(s, [&] {
            fwd.final_mixer(wts.mixer(), ws.X, T, ws.mix, s);
        });
        us["16_lm_head"] += timer.measure_us(s, [&] {
            fwd.lm_head(ws.mix, T, ws.logits, s);
        });
        if (wts.draft_head().codes) {
            us["17_draft_head_x3"] += timer.measure_us(s, [&] {
                fwd.draft_head(ws.mix, 1, ws.logits, s);
                fwd.draft_head(ws.mix, 1, ws.logits, s);
                fwd.draft_head(ws.mix, 1, ws.logits, s);
            });
        } else if (rt.options().mtp) {
            us["17_mtp_lm_head_x3"] += timer.measure_us(s, [&] {
                fwd.lm_head(ws.mix, T, ws.logits, s);
                fwd.lm_head(ws.mix, 1, ws.logits, s);
                fwd.lm_head(ws.mix, 1, ws.logits, s);
            });
        }
        if (rt.has_dflash()) {
            const auto& df  = rt.dflash_weights();
            const auto& cfg = df.config();
            constexpr int32_t B = k::kDflashBlockSize;
            constexpr int32_t S = k::kDflashDraftSlots;
            us["19_df_ctx_mat"] += timer.measure_us(s, [&] {
                fwd.dflash_context_materialize(T, nullptr, nullptr, rt.position(), s);
            });
            // Measure individual DFlash2 block stages
            int32_t h_anc = 100, h_fr = rt.position() + T;
            CUDA_CHECK(cudaMemcpy(ws.tokens, &h_anc, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ws.positions, &h_fr, 4, cudaMemcpyHostToDevice));
            us["20_df_embed"] += timer.measure_us(s, [&] {
                k::dflash_embed_block(wts.embedding().device, ws.tokens, cfg.mask_token_id,
                                      df.layer(0).input_layernorm, B, cfg.rms_norm_eps, ws.dflash_x,
                                      ws.dflash_n, ws.positions, nullptr, ws.dflash_frontier, s);
            });
            for (int32_t l = 0; l < k::kDflashLayers; ++l) {
                const auto& L = df.layer(l);
                us["21_df_conv_prep_x10"] += timer.measure_us(s, [&] {
                    k::linear_fp8(ws.dflash_n, B, fp8(L.attention_conv.kernel_projection),
                                  k::linear_store_bf16(ws.dflash_conv_proj), ws.linear_ws,
                                  ws.linear_ws_bytes, s, rt.options().fp8_path);
                    k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj,
                                           L.attention_conv.base_kernel, B, ws.dflash_conv_in, s);
                });
                us["22_df_qkv_rope_x5"] += timer.measure_us(s, [&] {
                    if (L.qkv_nvfp4.codes != nullptr && !rt.options().dense_bf16) {
                        k::dflash_linear_k2048_nvfp4(ws.dflash_conv_in, B, L.qkv_nvfp4.codes,
                                                     L.qkv_nvfp4.scales, L.qkv_nvfp4.row_scales,
                                                     L.qkv_nvfp4.n, ws.dflash_qkv, s);
                    } else {
                        k::linear_fp8(ws.dflash_conv_in, B, fp8(L.qkv_proj),
                                      k::linear_store_bf16(ws.dflash_qkv), ws.linear_ws,
                                      ws.linear_ws_bytes, s, rt.options().fp8_path);
                    }
                    k::dflash_qk_norm_rope(ws.dflash_qkv, L.q_norm, L.k_norm, ws.dflash_frontier, B,
                                           cfg.rms_norm_eps, ws.dflash_q, ws.dflash_k, ws.dflash_v,
                                           s);
                });
                us["23_df_swa_attn_x5"] += timer.measure_us(s, [&] {
                    k::dflash_swa_attention(ws.dflash_q, ws.dflash_k, ws.dflash_v,
                                            st.dflash_k_ring(l), st.dflash_v_ring(l),
                                            ws.dflash_frontier, B, cfg.sliding_window,
                                            k::kDflashRingCapacity, cfg.is_causal,
                                            ws.dflash_attn_out, ws.dflash_attn_ws, s);
                });
                us["24_df_oproj_fin_x5"] += timer.measure_us(s, [&] {
                    if (L.o_nvfp4.codes != nullptr && !rt.options().dense_bf16) {
                        k::dflash_linear_k2048_nvfp4(ws.dflash_attn_out, B, L.o_nvfp4.codes,
                                                     L.o_nvfp4.scales, L.o_nvfp4.row_scales,
                                                     L.o_nvfp4.n, ws.dflash_sub_out, s);
                    } else {
                        k::linear_fp8(ws.dflash_attn_out, B, fp8(L.o_proj),
                                      k::linear_store_bf16(ws.dflash_sub_out), ws.linear_ws,
                                      ws.linear_ws_bytes, s, rt.options().fp8_path);
                    }
                    k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                                      L.attention_conv.base_kernel, ws.dflash_x,
                                                      L.post_attention_layernorm, B, 0,
                                                      cfg.rms_norm_eps, ws.dflash_n, s);
                });
                us["21_df_conv_prep_x10"] += timer.measure_us(s, [&] {
                    k::linear_fp8(ws.dflash_n, B, fp8(L.mlp_conv.kernel_projection),
                                  k::linear_store_bf16(ws.dflash_conv_proj), ws.linear_ws,
                                  ws.linear_ws_bytes, s, rt.options().fp8_path);
                    k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.mlp_conv.base_kernel,
                                           B, ws.dflash_conv_in, s);
                });
                us["25_df_mlp_x5"] += timer.measure_us(s, [&] {
                    if (L.gate_up_nvfp4.codes != nullptr && !rt.options().dense_bf16) {
                        k::dflash_mlp_gate_up_nvfp4_swiglu(
                            ws.dflash_conv_in, B, L.gate_up_nvfp4.codes, L.gate_up_nvfp4.scales,
                            L.gate_up_nvfp4.row_scales, ws.dflash_mlp_h, s);
                        k::dflash_mlp_down_nvfp4(ws.dflash_mlp_h, B, L.down_nvfp4.codes,
                                                 L.down_nvfp4.scales, L.down_nvfp4.row_scales,
                                                 ws.dflash_sub_out, s);
                    } else {
                        k::linear_fp8(ws.dflash_conv_in, B, fp8(L.gate_up_proj),
                                      k::linear_swiglu(ws.dflash_mlp_h), ws.linear_ws,
                                      ws.linear_ws_bytes, s, rt.options().fp8_path);
                        k::linear_fp8(ws.dflash_mlp_h, B, fp8(L.down_proj),
                                      k::linear_store_bf16(ws.dflash_sub_out), ws.linear_ws,
                                      ws.linear_ws_bytes, s, rt.options().fp8_path);
                    }
                    const bool last = (l + 1 == k::kDflashLayers);
                    k::dflash_conv_finish_add_rmsnorm(
                        ws.dflash_sub_out, ws.dflash_conv_proj, L.mlp_conv.base_kernel, ws.dflash_x,
                        last ? df.norm() : df.layer(l + 1).input_layernorm, B, last ? 1 : 0,
                        cfg.rms_norm_eps, ws.dflash_n, s);
                });
            }
            const bool use_short = rt.options().dflash_use_draft_head && wts.has_draft_head();
            const int32_t vocab  = use_short ? wts.draft_head_rows() : dims::kVocab;
            us["26_df_head_x7"] += timer.measure_us(s, [&] {
                if (use_short) fwd.draft_head(ws.dflash_n, S, ws.logits, s);
                else fwd.lm_head(ws.dflash_n, S, ws.logits, s);
            });
            us["27_df_topk16_sel"] += timer.measure_us(s, [&] {
                k::dflash_topk16(ws.logits, S, vocab, use_short ? wts.draft_vocab() : nullptr,
                                 ws.dflash_topk_ws, ws.dflash_topk_vals, ws.dflash_topk_ids, s);
                k::linear_bf16(ws.dflash_n, S, bf16(df.selector().hidden_projection),
                               k::linear_store_f32(ws.dflash_g), fwd.context().cublas, ws.linear_ws,
                               ws.linear_ws_bytes, s);
            });
        }
        if (rt.options().mtp) {
            us["18_mtp_layer_x3"] += timer.measure_us(s, [&] {
                StepIo mio = io;
                fwd.mtp_layer(ws.X, mio, s);
                StepIo aio = io;
                aio.T = 1;
                aio.pass = Pass::Decode;
                fwd.mtp_layer(ws.X, aio, s);
                fwd.mtp_layer(ws.X, aio, s);
            });
        }
    }

    double total = 0.0;
    for (auto& [name, val] : us) {
        val /= double(iters);
        total += val;
    }
    std::cout << "\n=== Serialized Stage Breakdown (T=" << T << ", pos=" << rt.position()
              << ", avg over " << iters << " iters) ===\n";
    for (const auto& [name, val] : us) {
        std::cout << "  " << std::left << std::setw(28) << name
                  << std::right << std::fixed << std::setprecision(1) << std::setw(8) << val << " us"
                  << " (" << std::setw(5) << (100.0 * val / total) << "%)\n";
    }
    std::cout << "  " << std::left << std::setw(28) << "SUM (serialized)"
              << std::right << std::setw(8) << total << " us ("
              << std::setprecision(1) << (1e6 / total) << " steps/s)\n";
}

void profile_batch_breakdown(ModelRuntime& rt, StepRunner& runner, int32_t B, int32_t W, int iters) {
    cudaStream_t s = rt.stream();
    Workspace& ws  = rt.ws();
    ModelState& st = rt.state();
    Forward& fwd   = rt.forward();
    const auto& wts = rt.weights();
    const int32_t T = B * W;

    // 1. Measure full CUDA-graphed step_batch time with DIVERSE tokens across slots & positions!
    std::vector<std::vector<int32_t>> draft_bufs(static_cast<std::size_t>(B));
    std::vector<BatchStepInput> inputs(static_cast<std::size_t>(B));
    for (int32_t b = 0; b < B; ++b) {
        draft_bufs[std::size_t(b)].resize(std::size_t(std::max(0, W - 1)));
        for (int32_t j = 0; j < W - 1; ++j) {
            draft_bufs[std::size_t(b)][std::size_t(j)] = 500 + ((b * 3571 + j * 997) % 40000);
        }
        inputs[std::size_t(b)] = BatchStepInput{
            .slot       = b,
            .anchor     = 300 + ((b * 4219) % 40000),
            .drafts     = draft_bufs[std::size_t(b)],
            .mtp_drafts = false,
        };
    }
    for (int i = 0; i < 6; ++i) (void)runner.step_batch(inputs, W, rt.has_dflash());
    double sum_s = 0.0;
    for (int i = 0; i < 20; ++i) {
        auto res = runner.step_batch(inputs, W, rt.has_dflash());
        sum_s += res[0].seconds;
    }
    std::cout << "\n=== CUDA-graph step_batch B=" << B << " W=" << W << " (T=" << T << "): "
              << std::fixed << std::setprecision(1) << (sum_s / 20.0 * 1e6) << " us/step ("
              << (20.0 / sum_s) << " steps/s) ===\n";

    // 2. Detailed sub-kernel GPU breakdown across all 40 layers + head + accept + fold + DFlash2
    std::vector<int32_t> h_toks(static_cast<std::size_t>(T));
    for (int32_t b = 0; b < B; ++b) {
        for (int32_t j = 0; j < W; ++j) {
            h_toks[std::size_t(b * W + j)] = 500 + ((b * 3571 + j * 997) % 40000);
        }
    }
    std::vector<int32_t> h_pos(static_cast<std::size_t>(T));
    std::vector<int32_t> h_slots(static_cast<std::size_t>(B));
    std::vector<int32_t> h_hist(static_cast<std::size_t>(2 * B), 100);
    std::vector<int32_t> h_pos0(static_cast<std::size_t>(B));
    std::vector<int32_t> h_valid(static_cast<std::size_t>(B), W);
    std::vector<int32_t> h_anchor(static_cast<std::size_t>(B), 100);
    std::vector<uint32_t> h_seq(static_cast<std::size_t>(B), 1);
    std::vector<k::GdnStepControl> h_ctrl(static_cast<std::size_t>(B));
    std::vector<k::SamplingConfig> h_cfg(static_cast<std::size_t>(B));
    for (int32_t b = 0; b < B; ++b) {
        h_slots[std::size_t(b)] = b;
        h_pos0[std::size_t(b)]  = rt.position(b);
        h_ctrl[std::size_t(b)]  = {b, b, 1, 0};
        h_cfg[std::size_t(b)].temperature = 1.0f;
        for (int32_t j = 0; j < W; ++j) h_pos[std::size_t(b * W + j)] = rt.position(b) + j;
    }
    DeviceBuffer d_slots(sizeof(int32_t) * std::size_t(B));
    DeviceBuffer d_hist(sizeof(int32_t) * std::size_t(2 * B));
    DeviceBuffer d_pos0(sizeof(int32_t) * std::size_t(B));
    DeviceBuffer d_valid(sizeof(int32_t) * std::size_t(B));
    DeviceBuffer d_anchor(sizeof(int32_t) * std::size_t(B));
    DeviceBuffer d_seq(sizeof(uint32_t) * std::size_t(B));
    DeviceBuffer d_ctrl(sizeof(k::GdnStepControl) * std::size_t(B));
    DeviceBuffer d_cfg(sizeof(k::SamplingConfig) * std::size_t(B));
    DeviceBuffer d_drafts(sizeof(int32_t) * std::size_t(B) * 7);
    DeviceBuffer d_dists(sizeof(k::DraftDistribution) * std::size_t(B) * 7);
    DeviceBuffer d_targ(sizeof(int32_t) * std::size_t(T));
    DeviceBuffer d_k(sizeof(int32_t) * std::size_t(B));
    DeviceBuffer d_len(sizeof(int32_t) * std::size_t(B));
    DeviceBuffer d_lic(sizeof(int32_t) * std::size_t(T));
    DeviceBuffer d_acc(sizeof(int32_t) * std::size_t(B));
    DeviceBuffer d_dk(sizeof(int32_t) * std::size_t(B));
    std::vector<int32_t> h_k(static_cast<std::size_t>(B), W - 1);
    std::vector<int32_t> h_dk(static_cast<std::size_t>(B), 0);
    CUDA_CHECK(cudaMemcpy(ws.tokens, h_toks.data(), sizeof(int32_t) * std::size_t(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws.positions, h_pos.data(), sizeof(int32_t) * std::size_t(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots.p, h_slots.data(), d_slots.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hist.p, h_hist.data(), d_hist.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos0.p, h_pos0.data(), d_pos0.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_valid.p, h_valid.data(), d_valid.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_anchor.p, h_anchor.data(), d_anchor.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq.p, h_seq.data(), d_seq.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ctrl.p, h_ctrl.data(), d_ctrl.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cfg.p, h_cfg.data(), d_cfg.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k.p, h_k.data(), d_k.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dk.p, h_dk.data(), d_dk.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_len.p, h_pos0.data(), d_len.bytes, cudaMemcpyHostToDevice));

    StepIo io;
    io.T           = T;
    io.tokens      = ws.tokens;
    io.positions   = ws.positions;
    io.pass        = W == 1 ? Pass::Decode : Pass::Verify;
    io.ple_history_dev = static_cast<const int32_t*>(d_hist.p);
    io.batch       = B;
    io.width       = W;
    io.slots_dev   = static_cast<const int32_t*>(d_slots.p);
    io.gdn_ctrl    = static_cast<const k::GdnStepControl*>(d_ctrl.p);
    io.page_table  = st.qsa_page_table(io.slots_dev, W);

    auto fp8 = [](const Fp8Weight& w) -> k::Fp8RowWeight { return {w.codes, w.scales, w.n, w.k}; };
    auto dfp8 = [&](const __nv_bfloat16* x, int32_t rows, const Fp8Weight& w, const k::LinearEpilogueParams& ep) {
        k::linear_fp8(x, rows, fp8(w), ep, ws.linear_ws, ws.linear_ws_bytes, s, rt.options().fp8_path);
    };

    Timer timer;
    std::map<std::string, double> us;
    for (int it = 0; it < iters; ++it) {
        us["01_embed"] += timer.measure_us(s, [&] { fwd.embed(io, s); });
        for (int32_t l = 0; l < dims::kLayers; ++l) {
            const auto& L = wts.layer(l);
            if (l == dims::kPleLayer) {
                us["02_ple_L1"] += timer.measure_us(s, [&] {
                    const auto& pw = wts.ple();
                    if (B > 1) k::ple_gather_dequant_batched(fwd.context().ple_device_table, io.tokens, B, W, io.ple_history_dev, ws.E, s);
                    else k::ple_gather_dequant(fwd.context().ple_device_table, io.tokens, T, io.ple_history_dev, 100, 100, ws.E, s);
                    dfp8(ws.E, T, pw.key, k::linear_store_bf16(ws.K));
                    dfp8(ws.E, T, pw.value, k::linear_store_bf16(ws.V));
                    const k::PleMixWeights mw{pw.norm_key.data, pw.norm_query.data, pw.norm_conv.data, pw.conv.data};
                    k::ple_mix_batched(ws.X, ws.K, ws.V, mw, st.ple_conv_state(0), io.slots_dev, ws.c_record, B, W, false, ws.ple_ws, ws.ple_ws_bytes, s);
                });
            }
            us["03_gr_norm_down_80x"] += timer.measure_us(s, [&] {
                if (T <= 16) {
                    k::gr_norm_down(ws.X, T, L.attn_gr.hc_norm.data, L.attn_gr.inject.data,
                                    L.attn_gr.down.codes, L.attn_gr.down.scales, ws.Xn, ws.inj, ws.r, s);
                } else {
                    k::gr_norm(ws.X, T, L.attn_gr.hc_norm.data, L.attn_gr.inject.data, ws.Xn, ws.inj, s);
                    k::gr_down_ksplit_mma(ws.Xn, T, L.attn_gr.down.codes, L.attn_gr.down.scales,
                                          static_cast<float*>(ws.linear_ws), ws.r, s);
                }
            });
            us["04_gr_up_80x"] += timer.measure_us(s, [&] {
                dfp8(ws.r, T, L.attn_gr.up, k::linear_gr_mix(ws.mix, ws.Xn));
            });
            if (!L.qsa) {
                const int32_t gi = dims::gdn_index(l);
                us["05_gdn_qkvz_30x"] += timer.measure_us(s, [&] {
                    dfp8(ws.mix, T, L.gdn.qkvz, k::linear_store_bf16(ws.qkvz));
                });
                us["06_gdn_ab_gate_30x"] += timer.measure_us(s, [&] {
                    k::linear_bf16(ws.mix, T, {L.gdn.ab.data, L.gdn.ab.n, L.gdn.ab.k}, k::linear_store_f32(ws.ab),
                                   fwd.context().cublas, ws.linear_ws, ws.linear_ws_bytes, s);
                    k::gdn_gating(ws.ab, L.gdn.A_log.data, L.gdn.dt_bias.data, ws.g, ws.beta, T, s);
                });
                us["07_gdn_conv_30x"] += timer.measure_us(s, [&] {
                    k::gdn_conv_record(ws.qkvz, L.gdn.conv.data, st.gdn_pool(), gi, io.gdn_ctrl, st.gdn_records(), W, ws.conv_out, s, B);
                });
                us["08_gdn_rec_30x"] += timer.measure_us(s, [&] {
                    k::gdn_recurrent_record(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, io.gdn_ctrl, st.gdn_records(), W, ws.core, s, B);
                });
                us["09_gdn_norm_out_30x"] += timer.measure_us(s, [&] {
                    k::gdn_out_norm(ws.core, ws.qkvz + dims::kGdnConvChannels, dims::kGdnQkvzRows, L.gdn.norm.data, ws.normed, T, s);
                    dfp8(ws.normed, T, L.gdn.out, k::linear_gr_write(ws.X, ws.inj));
                });
            } else {
                const int32_t qi = dims::qsa_index(l);
                const auto& qst  = st.qsa(qi);
                us["10_qsa_qkv_idx_10x"] += timer.measure_us(s, [&] {
                    dfp8(ws.mix, T, L.attn.qkv, k::linear_store_bf16(ws.qkv));
                    k::linear_bf16(ws.mix, T, {L.attn.idx_qk.data, L.attn.idx_qk.n, L.attn.idx_qk.k},
                                   k::linear_store_bf16(ws.idx), fwd.context().cublas, ws.linear_ws, ws.linear_ws_bytes, s);
                });
                us["11_qsa_append_idx_10x"] += timer.measure_us(s, [&] {
                    k::qsa_qk_norm_rope_kv_append(qst.kv, ws.qkv, L.attn.q_norm.data, L.attn.k_norm.data,
                                                  io.positions, T, ws.q, ws.k, s, io.page_table);
                    k::indexer_prepare_batched(ws.idx, io.positions, B, W, L.attn.idx_q_norm.data,
                                               L.attn.idx_k_norm.data, qst.ring, qst.block_keys, ws.q_idx,
                                               io.page_table, s);
                    k::indexer_score_topk(ws.q_idx, qst.block_keys, io.positions, T, st.max_blocks(),
                                          ws.score_ws, ws.score_ws_bytes, ws.selected, ws.counts, s, io.page_table);
                });
                us["12_qsa_attn_o_10x"] += timer.measure_us(s, [&] {
                    k::qsa_attention(qst.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, T,
                                     ws.attn_ws, ws.attn_ws_bytes, ws.attn, s, io.page_table);
                    dfp8(ws.attn, T, L.attn.o, k::linear_gr_write(ws.X, ws.inj));
                });
            }
            us["03_gr_norm_down_80x"] += timer.measure_us(s, [&] {
                if (T <= 16) {
                    k::gr_norm_down(ws.X, T, L.mlp_gr.hc_norm.data, L.mlp_gr.inject.data,
                                    L.mlp_gr.down.codes, L.mlp_gr.down.scales, ws.Xn, ws.inj, ws.r, s);
                } else {
                    k::gr_norm(ws.X, T, L.mlp_gr.hc_norm.data, L.mlp_gr.inject.data, ws.Xn, ws.inj, s);
                    k::gr_down_ksplit_mma(ws.Xn, T, L.mlp_gr.down.codes, L.mlp_gr.down.scales,
                                          static_cast<float*>(ws.linear_ws), ws.r, s);
                }
            });
            us["04_gr_up_80x"] += timer.measure_us(s, [&] {
                dfp8(ws.r, T, L.mlp_gr.up, k::linear_gr_mix(ws.mix, ws.Xn));
            });
            us["13_moe_router_sh_40x"] += timer.measure_us(s, [&] {
                k::linear_bf16(ws.mix, T, {L.moe.router.data, L.moe.router.n, L.moe.router.k},
                               k::linear_store_f32(ws.router), fwd.context().cublas, ws.linear_ws, ws.linear_ws_bytes, s);
                dfp8(ws.mix, T, L.moe.shared_gate_up, k::linear_swiglu(ws.shared_h));
                dfp8(ws.shared_h, T, L.moe.shared_down,
                     k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts, dims::kRouterRows));
            });
            us["14_moe_experts_40x"] += timer.measure_us(s, [&] {
                if (T > dims::kMaxStepTokens) {
                    k::moe_prefill(ws.mix, ws.router, dims::kRouterRows, T, L.experts, ws.y_shared, ws.inj, ws.X, ws.moe_prefill, s);
                } else {
                    k::moe_route_decode(ws.router, dims::kRouterRows, T, ws.moe_decode.idx, ws.moe_decode.wts, s);
                    k::moe_up_decode(ws.mix, T, ws.moe_decode.idx, L.experts, ws.moe_decode.act, true, s);
                    k::moe_down_combine_decode(ws.moe_decode.act, T, ws.moe_decode.idx, ws.moe_decode.wts, L.experts, ws.y_shared, ws.inj, ws.X, true, s);
                }
            });
        }
        us["15_final_lm_head"] += timer.measure_us(s, [&] {
            fwd.final_mixer(wts.mixer(), ws.X, T, ws.mix, s);
            fwd.lm_head(ws.mix, T, ws.logits, s);
        });
        us["16_accept_loop"] += timer.measure_us(s, [&] {
            if (B > 1) {
                k::speculative_accept_batched(
                    ws.logits, static_cast<const int32_t*>(d_drafts.p), 7,
                    static_cast<const int32_t*>(d_k.p), B, W - 1, dims::kVocab,
                    static_cast<const k::SamplingConfig*>(d_cfg.p),
                    static_cast<const int32_t*>(d_len.p), static_cast<int32_t*>(d_len.p),
                    static_cast<int32_t*>(d_anchor.p), static_cast<int32_t*>(d_lic.p), W,
                    static_cast<int32_t*>(d_valid.p), static_cast<int32_t*>(d_acc.p),
                    ws.accept_ws, ws.accept_ws_bytes, s,
                    static_cast<const k::DraftDistribution*>(d_dists.p), 7,
                    static_cast<const int32_t*>(d_dk.p));
            } else {
                const float* lb = ws.logits;
                k::argmax(lb, W, dims::kVocab, static_cast<int32_t*>(d_targ.p), s);
                k::speculative_accept(static_cast<const int32_t*>(d_targ.p), lb,
                                      static_cast<const int32_t*>(d_drafts.p),
                                      static_cast<const int32_t*>(d_k.p), W - 1, dims::kVocab,
                                      static_cast<const k::SamplingConfig*>(d_cfg.p),
                                      static_cast<int32_t*>(d_len.p),
                                      static_cast<int32_t*>(d_anchor.p),
                                      static_cast<int32_t*>(d_lic.p),
                                      static_cast<int32_t*>(d_valid.p),
                                      static_cast<int32_t*>(d_acc.p),
                                      ws.accept_ws, ws.accept_ws_bytes, s,
                                      static_cast<const k::DraftDistribution*>(d_dists.p),
                                      static_cast<const int32_t*>(d_dk.p));
            }
        });
        us["17_gdn_ple_fold"] += timer.measure_us(s, [&] {
            k::gdn_fold(st.gdn_pool(), st.gdn_records(), io.gdn_ctrl, W, s, 0, 0,
                        k::gdn_dims::kLayers, B);
            k::ple_fold_batched(st.ple_conv_state(0), io.slots_dev, ws.c_record,
                                static_cast<const int32_t*>(d_valid.p), B, W, s);
        });
        if (rt.has_dflash()) {
            us["18_dflash_ctx"] += timer.measure_us(s, [&] {
                fwd.dflash_context_materialize(W, static_cast<const int32_t*>(d_pos0.p),
                                               static_cast<const int32_t*>(d_valid.p), 0, s, B,
                                               io.slots_dev, 0);
            });
            us["19_dflash_draft"] += timer.measure_us(s, [&] {
                fwd.dflash_draft_block(static_cast<const int32_t*>(d_anchor.p),
                                       static_cast<const int32_t*>(d_pos0.p),
                                       static_cast<const int32_t*>(d_valid.p),
                                       static_cast<const uint32_t*>(d_seq.p),
                                       static_cast<const k::SamplingConfig*>(d_cfg.p),
                                       static_cast<int32_t*>(d_drafts.p),
                                       static_cast<k::DraftDistribution*>(d_dists.p),
                                       rt.options().dflash_use_draft_head, s, B, io.slots_dev, 0,
                                       W > 1 ? W : k::kDflashBlockSize);
            });
        }
    }
    double tot = 0.0;
    for (auto& [kname, v] : us) {
        std::cout << "  " << std::left << std::setw(24) << kname << std::right << std::setw(8)
                  << (v / iters) << " us\n";
        tot += v / iters;
    }
    std::cout << "  " << std::left << std::setw(24) << "SUM_SERIAL_KERNELS" << std::right << std::setw(8)
              << tot << " us\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        auto sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        spdlog::set_default_logger(std::make_shared<spdlog::logger>("profile", std::move(sink)));

        RuntimeOptions opt;
        opt.model_dir = "/mnt/data/qwen4/nvfp4";
        opt.max_context = 16384;
        opt.prefill_chunk = 2048;
        int32_t ctx_pos = 256;
        int iters = 10;
        bool batch_profile = false;
        for (int i = 1; i < argc; ++i) {
            std::string_view a = argv[i];
            if (a == "--model-dir" && i + 1 < argc) opt.model_dir = argv[++i];
            else if (a == "--dflash-dir" && i + 1 < argc) opt.dflash_dir = argv[++i];
            else if (a == "--dflash-draft-head") opt.dflash_use_draft_head = true;
            else if (a == "--dflash-full-head") opt.dflash_use_draft_head = false;
            else if ((a == "--loop" || a == "--loop-dir") && i + 1 < argc) opt.loop_dir = argv[++i];
            else if (a == "--loop-depth" && i + 1 < argc) opt.loop_depth = std::stoi(argv[++i]);
            else if ((a == "--loop-cd-omega" || a == "--loopcd-omega") && i + 1 < argc)
                opt.loop_cd_omega = std::stof(argv[++i]);
            else if (a == "--pos" && i + 1 < argc) ctx_pos = std::stoi(argv[++i]);
            else if (a == "--ctx" && i + 1 < argc) opt.max_context = std::stoi(argv[++i]);
            else if (a == "--max-batch" && i + 1 < argc) opt.max_batch = std::stoi(argv[++i]);
            else if (a == "--batch-profile") batch_profile = true;
            else if (a == "--fp8-a8") opt.fp8_path = k::Fp8LinearPath::A8;
            else if (a == "--kv" && i + 1 < argc) {
                std::string_view kv = argv[++i];
                if (kv == "k8v8") opt.kv = k::QsaKvFormat::K8V8;
                else if (kv == "k8v4") opt.kv = k::QsaKvFormat::K8V4;
                else if (kv == "k4v4" || kv == "nvfp4") opt.kv = k::QsaKvFormat::K4V4;
                else if (kv == "bf16") opt.kv = k::QsaKvFormat::BF16;
                else throw std::invalid_argument("unknown --kv: " + std::string(kv));
            }
            else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
            else if (a == "--no-mtp") opt.mtp = false;
            else throw std::invalid_argument("unknown arg: " + std::string(a));
        }

        ModelRuntime rt(opt);
        StepRunner runner(rt, /*use_graphs=*/true, rt.options().mtp, false, rt.has_dflash());

        if (batch_profile) {
            std::vector<int32_t> prompt(static_cast<std::size_t>(ctx_pos), 100);
            for (int32_t b = 0; b < opt.max_batch; ++b) {
                std::vector<int32_t> pages(static_cast<std::size_t>(rt.state().max_pages_per_seq()));
                for (std::size_t p = 0; p < pages.size(); ++p) {
                    pages[p] = b * rt.state().max_pages_per_seq() + static_cast<int32_t>(p);
                }
                rt.state().upload_page_table(b, pages.data(), static_cast<int32_t>(pages.size()),
                                             rt.stream());
                rt.reset_slot(b);
                rt.prefill_slot_chunk(b, prompt, std::nullopt, nullptr);
            }
            for (int32_t B : {1, 2, 4, 8, 12, 16, 24, 32}) {
                if (B <= opt.max_batch) {
                    const int32_t W = rt.has_dflash() ? batch_verify_width(B) : 1;
                    profile_batch_breakdown(rt, runner, B, W, iters);
                }
            }
            return 0;
        }

        // Prefill `ctx_pos` tokens
        std::vector<int32_t> prompt(std::size_t(ctx_pos), 100);
        rt.reset_sequence();
        rt.prefill(prompt);

        // 1. Measure actual CUDA-graphed T=1 and T=4 wall-clock step time
        auto r0 = runner.first_token(ctx_pos);
        int32_t anchor = r0.licensed[0];
        // Warmup graphs so GPU settles at steady-state P0 clocks
        for (int i = 0; i < 30; ++i) {
            auto r = runner.step(anchor, {}, false);
            anchor = r.licensed[r.count - 1];
        }
        double sum_t1 = 0.0;
        for (int i = 0; i < 40; ++i) {
            auto r = runner.step(anchor, {}, false);
            sum_t1 += r.seconds;
            anchor = r.licensed[r.count - 1];
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "CUDA-graph T=1 decode: " << (sum_t1 / 40.0 * 1e6) << " us/step ("
                  << (40.0 / sum_t1) << " tok/s)\n";

        if (rt.options().mtp || rt.has_dflash()) {
            const char* tag = rt.has_dflash() ? "DFlash2" : "MTP";
            auto measure_width = [&](int drafts) {
                std::vector<int32_t> d(std::size_t(drafts), 100);
                for (int i = 0; i < 8; ++i) {
                    auto r = runner.step(anchor, d, false);
                    anchor = r.licensed[r.count - 1];
                }
                double sum = 0.0;
                for (int i = 0; i < 40; ++i) {
                    auto r = runner.step(anchor, d, false);
                    sum += r.seconds;
                    anchor = r.licensed[r.count - 1];
                }
                std::cout << "CUDA-graph T=" << (drafts + 1) << " verify+" << tag << ": "
                          << (sum / 40.0 * 1e6) << " us/step (" << (40.0 / sum) << " steps/s)\n";
            };
            measure_width(1);
            measure_width(2);
            measure_width(3);
            measure_width(4);
            if (rt.has_dflash()) {
                measure_width(5);
                measure_width(6);
                measure_width(7);
            }
        }

        // 2. Stage-by-stage breakdown
        rt.reset_sequence();
        rt.prefill(prompt);
        profile_step_breakdown(rt, rt.has_dflash() ? 8 : 1, iters);
        if (!rt.has_dflash()) {
            rt.reset_sequence();
            rt.prefill(prompt);
            profile_step_breakdown(rt, 4, iters);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
