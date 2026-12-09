#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "engine/kv_pool.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/head/head.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qwengine;
using namespace qwengine::kernels;
using namespace qwengine::engine;

namespace {

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

void test_kv_block_pool() {
    // 12 physical pages (= 768 tokens), up to 4 checkpoints of 1024 bytes each.
    KvBlockPool pool(12, 4, 1024);
    require(pool.available_pages() == 12, "initial available_pages != 12");

    // Seq A: 150 tokens (2 full pages + 22 tail tokens).
    std::vector<int32_t> seq_a(150);
    for (int i = 0; i < 150; ++i) seq_a[std::size_t(i)] = 1000 + i;
    auto pages_a = pool.alloc_pages(3);
    require(pages_a.size() == 3, "alloc_pages(3) failed");
    require(pool.available_pages() == 9, "available_pages after alloc(3) != 9");

    io::NgramHistory hist_a = io::NgramHistory::start(248044).advanced(seq_a.data(), 150, 248044);
    bool ok = pool.record_checkpoint(seq_a, {}, pages_a, 150, 0, hist_a, [](void* dst) {
        std::memset(dst, 0xAB, 1024);
    });
    require(ok, "record_checkpoint A failed");
    pool.release_pages(pages_a);  // pages remain cached in radix tree + tail_page retained by ckpt

    // Seq B shares first 150 tokens + 20 new tokens -> must match all 150 tokens with CoW tail!
    std::vector<int32_t> seq_b = seq_a;
    for (int i = 0; i < 20; ++i) seq_b.push_back(5000 + i);
    PrefixMatch mb = pool.match_prefix(seq_b, {});
    require(mb.reused_tokens == 150, "expected 150 reused tokens, got " + std::to_string(mb.reused_tokens));
    require(mb.full_pages.size() == 2, "expected 2 full pages");
    require(mb.tail_src_page == pages_a[2], "expected tail_src_page == pages_a[2]");
    require(mb.checkpoint_data != nullptr &&
                static_cast<const unsigned char*>(mb.checkpoint_data)[0] == 0xAB,
            "checkpoint payload mismatch");

    // Vision isolation: same tokens with a vision span inside prefix must NOT match text checkpoint!
    std::vector<PoolVisionSpan> vis_b{PoolVisionSpan{10, 4, 0xDEADBEEFull}};
    PrefixMatch mb_vis = pool.match_prefix(seq_b, vis_b);
    require(mb_vis.reused_tokens == 0, "vision digest mismatch should prevent prefix reuse");

    // Deduplication: allocate 2 fresh pages for seq_c with identical first 128 tokens, record at 128.
    auto pages_c = pool.alloc_pages(2);
    require(pages_c.size() == 2, "alloc_pages(2) failed");
    std::vector<int32_t> pages_c_orig = pages_c;
    ok = pool.record_checkpoint(seq_a, {}, pages_c, 128, 0, hist_a, [](void* dst) {
        std::memset(dst, 0xCD, 1024);
    });
    require(ok, "record_checkpoint C failed");
    require(pages_c[0] == pages_a[0] && pages_c[1] == pages_a[1],
            "deduplication did not adopt canonical cached pages");
    pool.release_pages(pages_c);
    pool.release_pages(mb.full_pages);

    // LRU eviction under full pressure: allocate all 12 pages!
    auto all_pages = pool.alloc_pages(12);
    require(all_pages.size() == 12, "eviction failed to reclaim all 12 unreferenced pages");
    require(pool.available_pages() == 0, "available_pages should be 0 when all 12 active");
    // While all 12 are active (ref > 0), requesting 1 more must fail cleanly (never evict active!).
    require(pool.alloc_pages(1).empty(), "must not evict active pages");
    pool.release_pages(all_pages);
    require(pool.available_pages() == 12, "all 12 pages should be available after release");
    std::cout << "  kv_block_pool: OK\n";
}

void test_batched_ple_exactness() {
    constexpr int B = 4;
    constexpr int W = 8;
    constexpr int T = B * W;
    constexpr int H = dims::kHidden;
    constexpr int SH = dims::kStreamHidden;
    const int32_t slots[B]   = {3, 1, 2, 0};
    const int32_t commits[B] = {2, 5, 1, 8};

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    auto rand_bf16 = [&](std::size_t n) {
        std::vector<__nv_bfloat16> v(n);
        for (auto& x : v) x = __float2bfloat16(dist(rng));
        return v;
    };
    auto rand_f32 = [&](std::size_t n, float lo = -0.5f, float hi = 0.5f) {
        std::uniform_real_distribution<float> d(lo, hi);
        std::vector<float> v(n);
        for (auto& x : v) x = d(rng);
        return v;
    };

    auto h_X       = rand_f32(std::size_t(T) * SH);
    auto h_K       = rand_bf16(std::size_t(T) * SH);
    auto h_V       = rand_bf16(std::size_t(T) * H);
    auto h_nk      = rand_f32(SH, 0.5f, 1.5f);
    auto h_nq      = rand_f32(SH, 0.5f, 1.5f);
    auto h_nc      = rand_f32(SH, 0.5f, 1.5f);
    auto h_cw      = rand_f32(std::size_t(SH) * 4, -0.3f, 0.3f);
    auto h_state0  = rand_bf16(std::size_t(B) * dims::kPleConvState * SH);

    DeviceBuffer d_K(h_K.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_V(h_V.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_nk(h_nk.size() * sizeof(float));
    DeviceBuffer d_nq(h_nq.size() * sizeof(float));
    DeviceBuffer d_nc(h_nc.size() * sizeof(float));
    DeviceBuffer d_cw(h_cw.size() * sizeof(float));
    DeviceBuffer d_X_bat(h_X.size() * sizeof(float));
    DeviceBuffer d_X_ref(h_X.size() * sizeof(float));
    DeviceBuffer d_st_bat(h_state0.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_st_ref(h_state0.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_crec(std::size_t(T) * SH * sizeof(__nv_bfloat16));
    DeviceBuffer d_ws(ple_mix_workspace_bytes(T));
    DeviceBuffer d_slots(sizeof(slots));
    DeviceBuffer d_commits(sizeof(commits));

    CUDA_CHECK(cudaMemcpy(d_K.p, h_K.data(), d_K.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V.p, h_V.data(), d_V.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nk.p, h_nk.data(), d_nk.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nq.p, h_nq.data(), d_nq.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nc.p, h_nc.data(), d_nc.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw.p, h_cw.data(), d_cw.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_X_bat.p, h_X.data(), d_X_bat.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_X_ref.p, h_X.data(), d_X_ref.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_st_bat.p, h_state0.data(), d_st_bat.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_st_ref.p, h_state0.data(), d_st_ref.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots.p, slots, sizeof(slots), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_commits.p, commits, sizeof(commits), cudaMemcpyHostToDevice));

    PleMixWeights mw{static_cast<const float*>(d_nk.p), static_cast<const float*>(d_nq.p),
                     static_cast<const float*>(d_nc.p), static_cast<const float*>(d_cw.p)};

    // Batched B=4, W=8.
    ple_mix_batched(static_cast<float*>(d_X_bat.p), static_cast<const __nv_bfloat16*>(d_K.p),
                    static_cast<const __nv_bfloat16*>(d_V.p), mw,
                    static_cast<__nv_bfloat16*>(d_st_bat.p), static_cast<const int32_t*>(d_slots.p),
                    static_cast<__nv_bfloat16*>(d_crec.p), B, W, false, d_ws.p, d_ws.bytes, nullptr);
    ple_fold_batched(static_cast<__nv_bfloat16*>(d_st_bat.p), static_cast<const int32_t*>(d_slots.p),
                     static_cast<const __nv_bfloat16*>(d_crec.p),
                     static_cast<const int32_t*>(d_commits.p), B, W, nullptr);

    // Reference: 4 independent B=1 runs.
    for (int b = 0; b < B; ++b) {
        const int sl = slots[b];
        ple_mix(static_cast<float*>(d_X_ref.p) + std::size_t(b * W) * SH,
                static_cast<const __nv_bfloat16*>(d_K.p) + std::size_t(b * W) * SH,
                static_cast<const __nv_bfloat16*>(d_V.p) + std::size_t(b * W) * H, mw,
                static_cast<__nv_bfloat16*>(d_st_ref.p) +
                    std::size_t(sl) * dims::kPleConvState * SH,
                static_cast<__nv_bfloat16*>(d_crec.p), W, false, d_ws.p, d_ws.bytes, nullptr);
        ple_fold(static_cast<__nv_bfloat16*>(d_st_ref.p) +
                     std::size_t(sl) * dims::kPleConvState * SH,
                 static_cast<const __nv_bfloat16*>(d_crec.p),
                 static_cast<const int32_t*>(d_commits.p) + b, W, nullptr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> x_bat(h_X.size()), x_ref(h_X.size());
    std::vector<uint16_t> s_bat(h_state0.size()), s_ref(h_state0.size());
    CUDA_CHECK(cudaMemcpy(x_bat.data(), d_X_bat.p, d_X_bat.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(x_ref.data(), d_X_ref.p, d_X_ref.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s_bat.data(), d_st_bat.p, d_st_bat.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s_ref.data(), d_st_ref.p, d_st_ref.bytes, cudaMemcpyDeviceToHost));

    for (std::size_t i = 0; i < x_bat.size(); ++i) {
        require(x_bat[i] == x_ref[i], "PLE batched X mismatch at " + std::to_string(i));
    }
    for (std::size_t i = 0; i < s_bat.size(); ++i) {
        require(s_bat[i] == s_ref[i], "PLE batched conv_state mismatch at " + std::to_string(i));
    }
    std::cout << "  ple_batched (B=4, W=8, scrambled slots): BIT-EXACT\n";
}

void test_batched_gdn_exactness() {
    constexpr int B = 4;
    constexpr int W = 8;
    constexpr int T = B * W;
    const int32_t slots[B]   = {2, 0, 3, 1};
    const int32_t commits[B] = {3, 1, 8, 5};

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<__nv_bfloat16> h_qkvz(std::size_t(T) * dims::kGdnQkvzRows);
    for (auto& x : h_qkvz) x = __float2bfloat16(dist(rng));
    std::vector<float> h_cw(std::size_t(dims::kGdnConvChannels) * 4);
    for (auto& x : h_cw) x = dist(rng);
    std::vector<float> h_g(std::size_t(T) * dims::kGdnValueHeads);
    std::vector<float> h_beta(std::size_t(T) * dims::kGdnValueHeads);
    for (auto& x : h_g) x = -0.1f - std::fabs(dist(rng));
    for (auto& x : h_beta) x = 0.2f + std::fabs(dist(rng));

    const std::size_t pool_bytes = gdn_state_pool_bytes(B);
    const std::size_t rec_bytes  = gdn_records_bytes(B);
    DeviceBuffer d_pool_bat(pool_bytes), d_pool_ref(pool_bytes);
    DeviceBuffer d_rec_bat(rec_bytes), d_rec_ref(rec_bytes);
    // Seed initial state identically for both pools.
    std::vector<uint8_t> init_pool(pool_bytes);
    for (std::size_t i = 0; i < pool_bytes; ++i) init_pool[i] = static_cast<uint8_t>((i * 37) & 0x3F);
    // Keep FP32 values small/finite by writing clean floats over recurrent region.
    CUDA_CHECK(cudaMemset(d_pool_bat.p, 0, pool_bytes));
    CUDA_CHECK(cudaMemset(d_pool_ref.p, 0, pool_bytes));
    GdnStatePool pool_bat = gdn_state_pool_bind(d_pool_bat.p, pool_bytes, B);
    GdnStatePool pool_ref = gdn_state_pool_bind(d_pool_ref.p, pool_bytes, B);
    GdnRecords rec_bat    = gdn_records_bind(d_rec_bat.p, rec_bytes, B);
    GdnRecords rec_ref    = gdn_records_bind(d_rec_ref.p, rec_bytes, B);

    // Seed non-zero initial conv & recurrent states for layer 0 across all 4 slots.
    std::vector<__nv_bfloat16> h_init_conv(std::size_t(dims::kGdnConvChannels) * 3);
    for (auto& x : h_init_conv) x = __float2bfloat16(dist(rng));
    std::vector<float> h_init_rec(std::size_t(dims::kGdnValueHeads) * 128 * 128);
    for (auto& x : h_init_rec) x = dist(rng) * 0.1f;
    for (int s = 0; s < B; ++s) {
        CUDA_CHECK(cudaMemcpy(gdn_conv_state(pool_bat, s, 0), h_init_conv.data(),
                              h_init_conv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gdn_conv_state(pool_ref, s, 0), h_init_conv.data(),
                              h_init_conv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gdn_recurrent_state(pool_bat, s, 0), h_init_rec.data(),
                              h_init_rec.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gdn_recurrent_state(pool_ref, s, 0), h_init_rec.data(),
                              h_init_rec.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    DeviceBuffer d_qkvz(h_qkvz.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_cw(h_cw.size() * sizeof(float));
    DeviceBuffer d_g(h_g.size() * sizeof(float));
    DeviceBuffer d_beta(h_beta.size() * sizeof(float));
    DeviceBuffer d_conv_bat(std::size_t(T) * dims::kGdnConvChannels * sizeof(__nv_bfloat16));
    DeviceBuffer d_conv_ref(std::size_t(T) * dims::kGdnConvChannels * sizeof(__nv_bfloat16));
    DeviceBuffer d_core_bat(std::size_t(T) * gdn_dims::kValueDim * sizeof(__nv_bfloat16));
    DeviceBuffer d_core_ref(std::size_t(T) * gdn_dims::kValueDim * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_qkvz.p, h_qkvz.data(), d_qkvz.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw.p, h_cw.data(), d_cw.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g.p, h_g.data(), d_g.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta.p, h_beta.data(), d_beta.bytes, cudaMemcpyHostToDevice));

    GdnStepControl ctrl_host[B];
    for (int b = 0; b < B; ++b) ctrl_host[b] = {slots[b], slots[b], commits[b], 0};
    DeviceBuffer d_ctrl(sizeof(ctrl_host));
    CUDA_CHECK(cudaMemcpy(d_ctrl.p, ctrl_host, sizeof(ctrl_host), cudaMemcpyHostToDevice));

    // Run batched GDN layer 0 record + fold.
    gdn_conv_record(static_cast<const __nv_bfloat16*>(d_qkvz.p), static_cast<const float*>(d_cw.p),
                    pool_bat, 0, static_cast<const GdnStepControl*>(d_ctrl.p), rec_bat, W,
                    static_cast<__nv_bfloat16*>(d_conv_bat.p), nullptr, B);
    gdn_recurrent_record(static_cast<const __nv_bfloat16*>(d_conv_bat.p),
                         static_cast<const float*>(d_g.p), static_cast<const float*>(d_beta.p),
                         pool_bat, 0, static_cast<const GdnStepControl*>(d_ctrl.p), rec_bat, W,
                         static_cast<__nv_bfloat16*>(d_core_bat.p), nullptr, B);
    gdn_fold(pool_bat, rec_bat, static_cast<const GdnStepControl*>(d_ctrl.p), W, nullptr, 128, 0,
             gdn_dims::kLayers, B);

    // Reference: 4 independent B=1 runs.
    for (int b = 0; b < B; ++b) {
        const auto* cb = static_cast<const GdnStepControl*>(d_ctrl.p) + b;
        gdn_conv_record(static_cast<const __nv_bfloat16*>(d_qkvz.p) +
                            std::size_t(b * W) * dims::kGdnQkvzRows,
                        static_cast<const float*>(d_cw.p), pool_ref, 0, cb, rec_ref, W,
                        static_cast<__nv_bfloat16*>(d_conv_ref.p) +
                            std::size_t(b * W) * dims::kGdnConvChannels,
                        nullptr, 1);
        gdn_recurrent_record(static_cast<const __nv_bfloat16*>(d_conv_ref.p) +
                                 std::size_t(b * W) * dims::kGdnConvChannels,
                             static_cast<const float*>(d_g.p) +
                                 std::size_t(b * W) * dims::kGdnValueHeads,
                             static_cast<const float*>(d_beta.p) +
                                 std::size_t(b * W) * dims::kGdnValueHeads,
                             pool_ref, 0, cb, rec_ref, W,
                             static_cast<__nv_bfloat16*>(d_core_ref.p) +
                                 std::size_t(b * W) * gdn_dims::kValueDim,
                             nullptr, 1);
        gdn_fold(pool_ref, rec_ref, cb, W, nullptr, 0, 0, gdn_dims::kLayers, 1);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> core_bat(std::size_t(T) * gdn_dims::kValueDim),
        core_ref(std::size_t(T) * gdn_dims::kValueDim);
    CUDA_CHECK(cudaMemcpy(core_bat.data(), d_core_bat.p, d_core_bat.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(core_ref.data(), d_core_ref.p, d_core_ref.bytes, cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < core_bat.size(); ++i) {
        require(core_bat[i] == core_ref[i], "GDN batched core mismatch at " + std::to_string(i));
    }

    std::vector<float> rec_b(h_init_rec.size()), rec_r(h_init_rec.size());
    std::vector<uint16_t> c_b(h_init_conv.size()), c_r(h_init_conv.size());
    for (int s = 0; s < B; ++s) {
        CUDA_CHECK(cudaMemcpy(rec_b.data(), gdn_recurrent_state(pool_bat, s, 0),
                              rec_b.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(rec_r.data(), gdn_recurrent_state(pool_ref, s, 0),
                              rec_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < rec_b.size(); ++i) {
            require(rec_b[i] == rec_r[i], "GDN batched recurrent state mismatch");
        }
        CUDA_CHECK(cudaMemcpy(c_b.data(), gdn_conv_state(pool_bat, s, 0),
                              c_b.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c_r.data(), gdn_conv_state(pool_ref, s, 0),
                              c_r.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < c_b.size(); ++i) {
            require(c_b[i] == c_r[i], "GDN batched conv state mismatch");
        }
    }
    std::cout << "  gdn_batched (B=4, W=8, scrambled slots + varied commits): BIT-EXACT\n";
}

void test_batched_paged_qsa_k4v4_exactness() {
    constexpr int B = 4;
    constexpr int W = 8;
    constexpr int T = B * W;
    constexpr int kMaxSeqPages = 8;
    constexpr int kPoolPages   = 32;  // 2048 pooled tokens
    constexpr int kPoolTokens  = kPoolPages * kQsaKvPageTokens;
    const int32_t prefill_lens[B] = {37, 133, 261, 419};
    const int32_t slots[B]        = {3, 0, 2, 1};

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    // Build scrambled non-identity page tables for the 4 slots (disjoint physical pages).
    std::vector<int32_t> perm(kPoolPages);
    for (int i = 0; i < kPoolPages; ++i) perm[std::size_t(i)] = i;
    std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<int32_t> h_pt(std::size_t(B) * kMaxSeqPages, 0);
    int cursor = 0;
    for (int s = 0; s < B; ++s) {
        for (int p = 0; p < kMaxSeqPages; ++p) {
            h_pt[std::size_t(s) * kMaxSeqPages + p] = perm[std::size_t(cursor++)];
        }
    }

    DeviceBuffer d_pt(h_pt.size() * sizeof(int32_t));
    DeviceBuffer d_slots(sizeof(slots));
    DeviceBuffer d_slot_ids(B * sizeof(int32_t));
    int32_t ident_slots[B] = {0, 1, 2, 3};
    CUDA_CHECK(cudaMemcpy(d_pt.p, h_pt.data(), d_pt.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots.p, slots, sizeof(slots), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slot_ids.p, ident_slots, sizeof(ident_slots), cudaMemcpyHostToDevice));

    // Shared paged K4V4 pool + 4 rings + shared block_keys.
    const std::size_t kv_bytes  = qsa_kv_layer_bytes(QsaKvFormat::K4V4, kPoolTokens);
    const std::size_t blk_bytes = std::size_t(kPoolTokens / 4) * 128 * sizeof(__nv_bfloat16);
    DeviceBuffer d_pool_kv(kv_bytes), d_pool_bk(blk_bytes);
    DeviceBuffer d_pool_rings(std::size_t(B) * 16 * 128 * sizeof(__nv_bfloat16));
    d_pool_kv.fill(0);
    d_pool_bk.fill(0);
    d_pool_rings.fill(0);
    QsaKvCache pool_kv = qsa_kv_cache_view(QsaKvFormat::K4V4, d_pool_kv.p, kPoolTokens);

    // 4 independent identity-mapped reference caches.
    const int32_t ref_cap = kMaxSeqPages * kQsaKvPageTokens;
    std::vector<DeviceBuffer> d_ref_kv, d_ref_bk, d_ref_ring;
    std::vector<QsaKvCache> ref_kv(B);
    for (int b = 0; b < B; ++b) {
        d_ref_kv.emplace_back(qsa_kv_layer_bytes(QsaKvFormat::K4V4, ref_cap));
        d_ref_bk.emplace_back(std::size_t(ref_cap / 4) * 128 * sizeof(__nv_bfloat16));
        d_ref_ring.emplace_back(16 * 128 * sizeof(__nv_bfloat16));
        d_ref_kv.back().fill(0);
        d_ref_bk.back().fill(0);
        d_ref_ring.back().fill(0);
        ref_kv[std::size_t(b)] = qsa_kv_cache_view(QsaKvFormat::K4V4, d_ref_kv.back().p, ref_cap);
    }

    std::vector<float> h_qn(256, 1.0f), h_kn(256, 1.0f), h_iqn(128, 1.0f), h_ikn(128, 1.0f);
    for (auto& x : h_qn) x = 0.8f + std::fabs(dist(rng));
    for (auto& x : h_kn) x = 0.8f + std::fabs(dist(rng));
    for (auto& x : h_iqn) x = 0.8f + std::fabs(dist(rng));
    for (auto& x : h_ikn) x = 0.8f + std::fabs(dist(rng));
    DeviceBuffer d_qn(256 * sizeof(float)), d_kn(256 * sizeof(float)),
        d_iqn(128 * sizeof(float)), d_ikn(128 * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_qn.p, h_qn.data(), d_qn.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kn.p, h_kn.data(), d_kn.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_iqn.p, h_iqn.data(), d_iqn.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ikn.p, h_ikn.data(), d_ikn.bytes, cudaMemcpyHostToDevice));

    constexpr int kQkvLd = dims::kQsaQkvRows;
    constexpr int kIdxLd = (dims::kIndexerHeads + 1) * dims::kIndexerHeadDim;  // 640
    constexpr int kOutLd = dims::kQsaAttnOut;

    DeviceBuffer d_q(std::size_t(512) * 24 * 256 * sizeof(__nv_bfloat16));
    DeviceBuffer d_k(std::size_t(512) * 2 * 256 * sizeof(__nv_bfloat16));
    DeviceBuffer d_qidx(std::size_t(512) * 4 * 128 * sizeof(__nv_bfloat16));
    DeviceBuffer d_sel_bat(std::size_t(T) * 512 * sizeof(int32_t));
    DeviceBuffer d_cnt_bat(std::size_t(T) * sizeof(int32_t));
    DeviceBuffer d_sel_ref(std::size_t(T) * 512 * sizeof(int32_t));
    DeviceBuffer d_cnt_ref(std::size_t(T) * sizeof(int32_t));
    DeviceBuffer d_score_ws(indexer_score_workspace_bytes(512, ref_cap / 4));
    DeviceBuffer d_attn_ws(qsa_attention_workspace_bytes(512));

    // 1. Prefill each of the 4 sequences into BOTH the scrambled paged pool and its identity ref.
    for (int b = 0; b < B; ++b) {
        const int L  = prefill_lens[b];
        const int sl = slots[b];
        std::vector<__nv_bfloat16> h_qkv(static_cast<std::size_t>(L) * kQkvLd);
        std::vector<__nv_bfloat16> h_idx(static_cast<std::size_t>(L) * kIdxLd);
        std::vector<int32_t> h_pos(static_cast<std::size_t>(L));
        for (auto& x : h_qkv) x = __float2bfloat16(dist(rng));
        for (auto& x : h_idx) x = __float2bfloat16(dist(rng));
        for (int i = 0; i < L; ++i) h_pos[std::size_t(i)] = i;

        DeviceBuffer d_qkv(h_qkv.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_idx(h_idx.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_pos(h_pos.size() * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpy(d_qkv.p, h_qkv.data(), d_qkv.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx.p, h_idx.data(), d_idx.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), d_pos.bytes, cudaMemcpyHostToDevice));

        const QsaPageTable pt_single{static_cast<const int32_t*>(d_pt.p), kMaxSeqPages,
                                     static_cast<const int32_t*>(d_slot_ids.p) + sl, 0};
        qsa_qk_norm_rope_kv_append(pool_kv, static_cast<const __nv_bfloat16*>(d_qkv.p),
                                   static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                                   static_cast<const int32_t*>(d_pos.p), L,
                                   static_cast<__nv_bfloat16*>(d_q.p),
                                   static_cast<__nv_bfloat16*>(d_k.p), nullptr, pt_single);
        indexer_prepare(static_cast<const __nv_bfloat16*>(d_idx.p),
                        static_cast<const int32_t*>(d_pos.p), L, static_cast<const float*>(d_iqn.p),
                        static_cast<const float*>(d_ikn.p),
                        static_cast<__nv_bfloat16*>(d_pool_rings.p) + std::size_t(sl) * 16 * 128,
                        static_cast<__nv_bfloat16*>(d_pool_bk.p),
                        static_cast<__nv_bfloat16*>(d_qidx.p), nullptr, pt_single);

        // Identity ref.
        qsa_qk_norm_rope_kv_append(ref_kv[std::size_t(b)], static_cast<const __nv_bfloat16*>(d_qkv.p),
                                   static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                                   static_cast<const int32_t*>(d_pos.p), L,
                                   static_cast<__nv_bfloat16*>(d_q.p),
                                   static_cast<__nv_bfloat16*>(d_k.p), nullptr);
        indexer_prepare(static_cast<const __nv_bfloat16*>(d_idx.p),
                        static_cast<const int32_t*>(d_pos.p), L, static_cast<const float*>(d_iqn.p),
                        static_cast<const float*>(d_ikn.p),
                        static_cast<__nv_bfloat16*>(d_ref_ring[std::size_t(b)].p),
                        static_cast<__nv_bfloat16*>(d_ref_bk[std::size_t(b)].p),
                        static_cast<__nv_bfloat16*>(d_qidx.p), nullptr);
    }

    // 2. Batched verify step (B=4, W=8) over the 4 scrambled paged slots vs 4 B=1 identity refs!
    std::vector<__nv_bfloat16> h_qkv_step(static_cast<std::size_t>(T) * kQkvLd);
    std::vector<__nv_bfloat16> h_idx_step(static_cast<std::size_t>(T) * kIdxLd);
    std::vector<int32_t> h_pos_step(static_cast<std::size_t>(T));
    for (auto& x : h_qkv_step) x = __float2bfloat16(dist(rng));
    for (auto& x : h_idx_step) x = __float2bfloat16(dist(rng));
    for (int b = 0; b < B; ++b) {
        for (int j = 0; j < W; ++j) h_pos_step[std::size_t(b * W + j)] = prefill_lens[b] + j;
    }

    DeviceBuffer d_qkv_step(h_qkv_step.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_idx_step(h_idx_step.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_pos_step(h_pos_step.size() * sizeof(int32_t));
    DeviceBuffer d_out_bat(std::size_t(T) * kOutLd * sizeof(__nv_bfloat16));
    DeviceBuffer d_out_ref(std::size_t(T) * kOutLd * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_qkv_step.p, h_qkv_step.data(), d_qkv_step.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idx_step.p, h_idx_step.data(), d_idx_step.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos_step.p, h_pos_step.data(), d_pos_step.bytes, cudaMemcpyHostToDevice));

    const QsaPageTable pt_bat{static_cast<const int32_t*>(d_pt.p), kMaxSeqPages,
                              static_cast<const int32_t*>(d_slots.p), W};
    qsa_qk_norm_rope_kv_append(pool_kv, static_cast<const __nv_bfloat16*>(d_qkv_step.p),
                               static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                               static_cast<const int32_t*>(d_pos_step.p), T,
                               static_cast<__nv_bfloat16*>(d_q.p),
                               static_cast<__nv_bfloat16*>(d_k.p), nullptr, pt_bat);
    indexer_prepare_batched(static_cast<const __nv_bfloat16*>(d_idx_step.p),
                            static_cast<const int32_t*>(d_pos_step.p), B, W,
                            static_cast<const float*>(d_iqn.p), static_cast<const float*>(d_ikn.p),
                            static_cast<__nv_bfloat16*>(d_pool_rings.p),
                            static_cast<__nv_bfloat16*>(d_pool_bk.p),
                            static_cast<__nv_bfloat16*>(d_qidx.p), pt_bat, nullptr);
    indexer_score_topk(static_cast<const __nv_bfloat16*>(d_qidx.p),
                       static_cast<const __nv_bfloat16*>(d_pool_bk.p),
                       static_cast<const int32_t*>(d_pos_step.p), T, ref_cap / 4, d_score_ws.p,
                       d_score_ws.bytes, static_cast<int32_t*>(d_sel_bat.p),
                       static_cast<int32_t*>(d_cnt_bat.p), nullptr, pt_bat);
    qsa_attention(pool_kv, static_cast<const __nv_bfloat16*>(d_q.p),
                  static_cast<const __nv_bfloat16*>(d_qkv_step.p),
                  static_cast<const int32_t*>(d_pos_step.p),
                  static_cast<const int32_t*>(d_sel_bat.p), static_cast<const int32_t*>(d_cnt_bat.p),
                  T, d_attn_ws.p, d_attn_ws.bytes, static_cast<__nv_bfloat16*>(d_out_bat.p),
                  nullptr, pt_bat);

    // Reference: 4 independent B=1 runs with identity KV caches.
    for (int b = 0; b < B; ++b) {
        const auto* qkv_b = static_cast<const __nv_bfloat16*>(d_qkv_step.p) + std::size_t(b * W) * kQkvLd;
        const auto* idx_b = static_cast<const __nv_bfloat16*>(d_idx_step.p) + std::size_t(b * W) * kIdxLd;
        const auto* pos_b = static_cast<const int32_t*>(d_pos_step.p) + b * W;
        qsa_qk_norm_rope_kv_append(ref_kv[std::size_t(b)], qkv_b, static_cast<const float*>(d_qn.p),
                                   static_cast<const float*>(d_kn.p), pos_b, W,
                                   static_cast<__nv_bfloat16*>(d_q.p),
                                   static_cast<__nv_bfloat16*>(d_k.p), nullptr);
        indexer_prepare(idx_b, pos_b, W, static_cast<const float*>(d_iqn.p),
                        static_cast<const float*>(d_ikn.p),
                        static_cast<__nv_bfloat16*>(d_ref_ring[std::size_t(b)].p),
                        static_cast<__nv_bfloat16*>(d_ref_bk[std::size_t(b)].p),
                        static_cast<__nv_bfloat16*>(d_qidx.p), nullptr);
        indexer_score_topk(static_cast<const __nv_bfloat16*>(d_qidx.p),
                           static_cast<const __nv_bfloat16*>(d_ref_bk[std::size_t(b)].p), pos_b, W,
                           ref_cap / 4, d_score_ws.p, d_score_ws.bytes,
                           static_cast<int32_t*>(d_sel_ref.p) + std::size_t(b * W) * 512,
                           static_cast<int32_t*>(d_cnt_ref.p) + b * W, nullptr);
        qsa_attention(ref_kv[std::size_t(b)], static_cast<const __nv_bfloat16*>(d_q.p), qkv_b, pos_b,
                      static_cast<const int32_t*>(d_sel_ref.p) + std::size_t(b * W) * 512,
                      static_cast<const int32_t*>(d_cnt_ref.p) + b * W, W, d_attn_ws.p,
                      d_attn_ws.bytes,
                      static_cast<__nv_bfloat16*>(d_out_ref.p) + std::size_t(b * W) * kOutLd,
                      nullptr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> cnt_b(T), cnt_r(T), sel_b(std::size_t(T) * 512), sel_r(std::size_t(T) * 512);
    std::vector<__nv_bfloat16> out_b(std::size_t(T) * kOutLd), out_r(std::size_t(T) * kOutLd);
    CUDA_CHECK(cudaMemcpy(cnt_b.data(), d_cnt_bat.p, d_cnt_bat.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(cnt_r.data(), d_cnt_ref.p, d_cnt_ref.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(sel_b.data(), d_sel_bat.p, d_sel_bat.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(sel_r.data(), d_sel_ref.p, d_sel_ref.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_b.data(), d_out_bat.p, d_out_bat.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_r.data(), d_out_ref.p, d_out_ref.bytes, cudaMemcpyDeviceToHost));

    for (int t = 0; t < T; ++t) {
        require(cnt_b[std::size_t(t)] == cnt_r[std::size_t(t)], "indexer counts mismatch");
        for (int j = 0; j < cnt_b[std::size_t(t)]; ++j) {
            require(sel_b[std::size_t(t) * 512 + j] == sel_r[std::size_t(t) * 512 + j],
                    "indexer selected block mismatch");
        }
    }
    double max_abs = 0.0;
    for (std::size_t i = 0; i < out_b.size(); ++i) {
        const double d = std::fabs(__bfloat162float(out_b[i]) - __bfloat162float(out_r[i]));
        if (d > max_abs) max_abs = d;
    }
    std::cout << "  qsa_paged_batched (K4V4, B=4, W=8, scrambled pages): max_abs_diff=" << max_abs
              << "\n";
    // Note: T=32 vs T=8 may use different split-K splits, so <= 1 BF16 ULP (~1e-2) is exact.
    require(max_abs < 2e-2, "QSA paged batched output mismatch: " + std::to_string(max_abs));
}

void test_gr_down_ksplit_mma_exactness() {
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.3f);
    constexpr int kN = dims::kGrLowRank;       // 256
    constexpr int kK = dims::kStreamHidden;    // 8192

    std::vector<uint8_t> h_codes(std::size_t(kN) * kK);
    std::vector<__nv_bfloat16> h_scales(kN);
    for (int n = 0; n < kN; ++n) {
        h_scales[std::size_t(n)] = __float2bfloat16(0.15f + 0.01f * float(n % 17));
        for (int k = 0; k < kK; ++k) {
            __nv_fp8_e4m3 q(dist(rng));
            h_codes[std::size_t(n) * kK + k] = q.__x;
        }
    }
    DeviceBuffer d_codes(h_codes.size()), d_scales(h_scales.size() * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_codes.p, h_codes.data(), d_codes.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scales.p, h_scales.data(), d_scales.bytes, cudaMemcpyHostToDevice));

    for (int T : {32, 64, 96, 128}) {
        std::vector<__nv_bfloat16> h_xn(std::size_t(T) * kK);
        for (auto& v : h_xn) v = __float2bfloat16(dist(rng));
        DeviceBuffer d_xn(h_xn.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_part(std::size_t(16) * std::size_t(T) * dims::kGrLowRankPadded * sizeof(float));
        DeviceBuffer d_r(std::size_t(T) * dims::kGrLowRankPadded * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpy(d_xn.p, h_xn.data(), d_xn.bytes, cudaMemcpyHostToDevice));
        d_r.fill(0);

        gr_down_ksplit_mma(static_cast<const __nv_bfloat16*>(d_xn.p), T,
                           static_cast<const uint8_t*>(d_codes.p),
                           static_cast<const __nv_bfloat16*>(d_scales.p),
                           static_cast<float*>(d_part.p), static_cast<__nv_bfloat16*>(d_r.p),
                           nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_r(std::size_t(T) * dims::kGrLowRankPadded);
        CUDA_CHECK(cudaMemcpy(h_r.data(), d_r.p, d_r.bytes, cudaMemcpyDeviceToHost));

        double err_sq = 0.0, ref_sq = 0.0;
        for (int t : {0, T / 2, T - 1}) {
            for (int n = 0; n < kN; ++n) {
                double acc = 0.0;
                for (int k = 0; k < kK; ++k) {
                    __nv_fp8_e4m3 fq;
                    fq.__x = h_codes[std::size_t(n) * kK + k];
                    acc += double(float(fq)) * double(__bfloat162float(h_xn[std::size_t(t) * kK + k]));
                }
                const double v   = acc * double(__bfloat162float(h_scales[std::size_t(n)]));
                const double q   = v * 0.25;
                const double ref = q / (1.0 + std::exp(-q));
                const double got = double(__bfloat162float(h_r[std::size_t(t) * dims::kGrLowRankPadded + n]));
                err_sq += (got - ref) * (got - ref);
                ref_sq += ref * ref;
            }
        }
        const double rel_rmse = std::sqrt(err_sq / std::max(ref_sq, 1e-12));
        require(rel_rmse < 5e-3, "gr_down_ksplit_mma rel_rmse=" + std::to_string(rel_rmse));
        std::cout << "  gr_down_ksplit_mma (T=" << T << "): rel_rmse=" << rel_rmse << "\n";
    }
}

void test_speculative_accept_batched_exactness() {
    constexpr int B       = 12;
    constexpr int k       = 7;
    constexpr int W       = k + 1;
    constexpr int V       = dims::kVocab;
    std::mt19937 rng(9001);
    std::normal_distribution<float> dist(0.0f, 3.0f);

    std::vector<float> h_logits(std::size_t(B) * W * V);
    for (auto& x : h_logits) x = dist(rng);
    // Inject sharp peaks so some drafts accept and some reject.
    std::vector<int32_t> h_drafts(std::size_t(B) * W, 0);
    std::vector<int32_t> h_extent(B), h_len(B), h_dk(B);
    std::vector<DraftDistribution> h_dists(std::size_t(B) * k);
    for (int b = 0; b < B; ++b) {
        h_extent[b] = (b % 3 == 0) ? 7 : ((b % 3 == 1) ? 4 : 0);
        h_len[b]    = 50 + b * 17;
        h_dk[b]     = (b % 2);
        for (int c = 0; c < W; ++c) {
            const int32_t tok = 1000 + b * 100 + c * 7;
            h_logits[(std::size_t(b) * W + c) * V + tok] = 18.0f;
            h_logits[(std::size_t(b) * W + c) * V + tok + 1] = 17.5f;
            if (c < k) {
                h_drafts[std::size_t(b) * W + c] = (c < 3) ? tok : (tok + 2);
                auto& dd = h_dists[std::size_t(b) * k + c];
                dd.n        = 2;
                dd.ids[0]   = tok;
                dd.probs[0] = 0.6f;
                dd.ids[1]   = tok + 1;
                dd.probs[1] = 0.4f;
            }
        }
    }

    DeviceBuffer d_counts_bat(std::size_t(B) * V * sizeof(int32_t));
    DeviceBuffer d_counts_ref(std::size_t(B) * V * sizeof(int32_t));
    d_counts_bat.fill(0);
    d_counts_ref.fill(0);

    std::vector<SamplingConfig> h_cfg_bat(B), h_cfg_ref(B);
    for (int b = 0; b < B; ++b) {
        SamplingConfig c{};
        c.seed = 42ull + static_cast<unsigned long long>(b) * 1337ull;
        if (b % 4 == 0) {
            c.temperature = 0.0f;  // raw greedy
        } else if (b % 4 == 1) {
            c.temperature      = 0.0f;  // greedy + penalties
            c.presence_penalty = 1.5f;
        } else if (b % 4 == 2) {
            c.temperature = 0.8f;  // sampled
            c.top_k       = 20;
            c.top_p       = 0.95f;
        } else {
            c.temperature       = 1.0f;  // sampled + penalties
            c.top_k             = 16;
            c.min_p             = 0.05f;
            c.frequency_penalty = 0.5f;
        }
        h_cfg_bat[b]              = c;
        h_cfg_bat[b].token_counts = static_cast<int32_t*>(d_counts_bat.p) + std::size_t(b) * V;
        h_cfg_ref[b]              = c;
        h_cfg_ref[b].token_counts = static_cast<int32_t*>(d_counts_ref.p) + std::size_t(b) * V;
    }

    DeviceBuffer d_logits(h_logits.size() * sizeof(float));
    DeviceBuffer d_drafts(h_drafts.size() * sizeof(int32_t));
    DeviceBuffer d_extent(B * sizeof(int32_t));
    DeviceBuffer d_in_len(B * sizeof(int32_t));
    DeviceBuffer d_dk(B * sizeof(int32_t));
    DeviceBuffer d_dists(h_dists.size() * sizeof(DraftDistribution));
    DeviceBuffer d_cfg_bat(B * sizeof(SamplingConfig)), d_cfg_ref(B * sizeof(SamplingConfig));
    CUDA_CHECK(cudaMemcpy(d_logits.p, h_logits.data(), d_logits.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_drafts.p, h_drafts.data(), d_drafts.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_extent.p, h_extent.data(), d_extent.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_in_len.p, h_len.data(), d_in_len.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dk.p, h_dk.data(), d_dk.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dists.p, h_dists.data(), d_dists.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cfg_bat.p, h_cfg_bat.data(), d_cfg_bat.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cfg_ref.p, h_cfg_ref.data(), d_cfg_ref.bytes, cudaMemcpyHostToDevice));

    DeviceBuffer d_len_bat(B * sizeof(int32_t)), d_anc_bat(B * sizeof(int32_t)),
        d_lic_bat(std::size_t(B) * W * sizeof(int32_t)), d_cnt_bat(B * sizeof(int32_t)),
        d_acc_bat(B * sizeof(int32_t));
    DeviceBuffer d_len_ref(B * sizeof(int32_t)), d_anc_ref(B * sizeof(int32_t)),
        d_lic_ref(std::size_t(B) * W * sizeof(int32_t)), d_cnt_ref(B * sizeof(int32_t)),
        d_acc_ref(B * sizeof(int32_t)), d_targ_ref(std::size_t(B) * W * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpy(d_len_ref.p, h_len.data(), d_len_ref.bytes, cudaMemcpyHostToDevice));

    DeviceBuffer d_ws(speculative_accept_batched_workspace_bytes(V, k, B));
    speculative_accept_batched(
        static_cast<const float*>(d_logits.p), static_cast<const int32_t*>(d_drafts.p), W,
        static_cast<const int32_t*>(d_extent.p), B, k, V,
        static_cast<const SamplingConfig*>(d_cfg_bat.p), static_cast<const int32_t*>(d_in_len.p),
        static_cast<int32_t*>(d_len_bat.p), static_cast<int32_t*>(d_anc_bat.p),
        static_cast<int32_t*>(d_lic_bat.p), W, static_cast<int32_t*>(d_cnt_bat.p),
        static_cast<int32_t*>(d_acc_bat.p), d_ws.p, d_ws.bytes, nullptr,
        static_cast<const DraftDistribution*>(d_dists.p), k, static_cast<const int32_t*>(d_dk.p));

    for (int b = 0; b < B; ++b) {
        const float* lb = static_cast<const float*>(d_logits.p) + std::size_t(b) * W * V;
        argmax(lb, W, V, static_cast<int32_t*>(d_targ_ref.p) + b * W, nullptr);
        speculative_accept(static_cast<const int32_t*>(d_targ_ref.p) + b * W, lb,
                           static_cast<const int32_t*>(d_drafts.p) + b * W,
                           static_cast<const int32_t*>(d_extent.p) + b, k, V,
                           static_cast<const SamplingConfig*>(d_cfg_ref.p) + b,
                           static_cast<int32_t*>(d_len_ref.p) + b,
                           static_cast<int32_t*>(d_anc_ref.p) + b,
                           static_cast<int32_t*>(d_lic_ref.p) + b * W,
                           static_cast<int32_t*>(d_cnt_ref.p) + b,
                           static_cast<int32_t*>(d_acc_ref.p) + b, d_ws.p, d_ws.bytes, nullptr,
                           static_cast<const DraftDistribution*>(d_dists.p) + b * k,
                           static_cast<const int32_t*>(d_dk.p) + b);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> len_b(B), len_r(B), anc_b(B), anc_r(B), cnt_b(B), cnt_r(B), acc_b(B), acc_r(B);
    std::vector<int32_t> lic_b(std::size_t(B) * W), lic_r(std::size_t(B) * W);
    CUDA_CHECK(cudaMemcpy(len_b.data(), d_len_bat.p, d_len_bat.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(len_r.data(), d_len_ref.p, d_len_ref.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(anc_b.data(), d_anc_bat.p, d_anc_bat.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(anc_r.data(), d_anc_ref.p, d_anc_ref.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(cnt_b.data(), d_cnt_bat.p, d_cnt_bat.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(cnt_r.data(), d_cnt_ref.p, d_cnt_ref.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(acc_b.data(), d_acc_bat.p, d_acc_bat.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(acc_r.data(), d_acc_ref.p, d_acc_ref.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(lic_b.data(), d_lic_bat.p, d_lic_bat.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(lic_r.data(), d_lic_ref.p, d_lic_ref.bytes, cudaMemcpyDeviceToHost));

    for (int b = 0; b < B; ++b) {
        require(len_b[b] == len_r[b], "speculative_accept_batched length mismatch");
        require(anc_b[b] == anc_r[b], "speculative_accept_batched anchor mismatch");
        require(cnt_b[b] == cnt_r[b], "speculative_accept_batched count mismatch");
        require(acc_b[b] == acc_r[b], "speculative_accept_batched accepted mismatch");
        for (int j = 0; j < W; ++j) {
            require(lic_b[std::size_t(b) * W + j] == lic_r[std::size_t(b) * W + j],
                    "speculative_accept_batched licensed mismatch");
        }
    }
    std::cout << "  speculative_accept_batched (B=12, mixed greedy/sampled/penalties/coupled): BIT-EXACT\n";
}

void test_dflash_nvfp4_batched_exactness() {
    std::mt19937 rng(31415);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    constexpr int N = 256;
    constexpr int K = kDflashHidden;

    std::vector<__nv_bfloat16> h_w(std::size_t(N) * K);
    for (auto& v : h_w) v = __float2bfloat16(dist(rng));
    DeviceBuffer d_w(h_w.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_codes(std::size_t(N) * (K / 2));
    DeviceBuffer d_scales(std::size_t(N) * (K / 16));
    DeviceBuffer d_rscales(std::size_t(N) * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_w.p, h_w.data(), d_w.bytes, cudaMemcpyHostToDevice));
    dflash_quantize_bf16_to_nvfp4(static_cast<const __nv_bfloat16*>(d_w.p), N, K, false,
                                  static_cast<uint8_t*>(d_codes.p),
                                  static_cast<uint8_t*>(d_scales.p),
                                  static_cast<float*>(d_rscales.p), nullptr);

    for (int rows : {14, 32, 56, 112}) {
        std::vector<__nv_bfloat16> h_x(std::size_t(rows) * K);
        for (auto& v : h_x) v = __float2bfloat16(dist(rng));
        DeviceBuffer d_x(h_x.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_bat(std::size_t(rows) * N * sizeof(float));
        DeviceBuffer d_ref(std::size_t(rows) * N * sizeof(float));
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));

        dflash_draft_head_nvfp4(static_cast<const __nv_bfloat16*>(d_x.p), rows,
                                static_cast<const uint8_t*>(d_codes.p),
                                static_cast<const uint8_t*>(d_scales.p),
                                static_cast<const float*>(d_rscales.p), N,
                                static_cast<float*>(d_bat.p), nullptr);
        for (int r = 0; r < rows; ++r) {
            dflash_draft_head_nvfp4(static_cast<const __nv_bfloat16*>(d_x.p) + std::size_t(r) * K,
                                    1, static_cast<const uint8_t*>(d_codes.p),
                                    static_cast<const uint8_t*>(d_scales.p),
                                    static_cast<const float*>(d_rscales.p), N,
                                    static_cast<float*>(d_ref.p) + std::size_t(r) * N, nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> ob(std::size_t(rows) * N), oref(std::size_t(rows) * N);
        CUDA_CHECK(cudaMemcpy(ob.data(), d_bat.p, d_bat.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(oref.data(), d_ref.p, d_ref.bytes, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < ob.size(); ++i) {
            require(ob[i] == oref[i], "dflash_draft_head_nvfp4 batched mismatch at " + std::to_string(i));
        }
    }
    std::cout << "  dflash_nvfp4_batched (rows=14,32,56,112 multi-chunk): BIT-EXACT\n";
}

void test_adaptive_b32_w4_exactness() {
    // Verify B=32, W=4 (k=3) for both speculative_accept_batched and dflash_select_candidates
    // with out_stride=7 (stride-7 alignment for seamless batch-size transitions).
    constexpr int B          = 32;
    constexpr int S          = 3;
    constexpr int kOutStride = kDflashDraftSlots;  // 7
    constexpr int V          = dims::kVocab;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. dflash_select_candidates(slots=3, batch=32, out_stride=7) vs 32 independent B=1 calls.
    std::vector<float> h_vals(std::size_t(B) * S * kDflashSelectorTopK);
    std::vector<int32_t> h_ids(std::size_t(B) * S * kDflashSelectorTopK);
    std::vector<float> h_g(std::size_t(B) * S * kDflashSelectorRank);
    std::vector<__nv_bfloat16> h_pred(std::size_t(256) * kDflashSelectorRank);
    std::vector<__nv_bfloat16> h_succ(std::size_t(256) * kDflashSelectorRank);
    std::vector<int32_t> h_anchor(B), h_frontier(B);
    std::vector<uint32_t> h_seq(B);
    std::vector<SamplingConfig> h_cfg(B);

    for (auto& v : h_vals) v = 5.0f + nd(rng);
    for (int i = 0; i < B * S; ++i) {
        for (int c = 0; c < kDflashSelectorTopK; ++c) {
            h_ids[std::size_t(i) * kDflashSelectorTopK + c] = (i * 7 + c * 3) % 256;
        }
    }
    for (auto& v : h_g) v = 0.25f * nd(rng);
    for (auto& v : h_pred) v = __float2bfloat16(0.25f * nd(rng));
    for (auto& v : h_succ) v = __float2bfloat16(0.25f * nd(rng));
    for (int b = 0; b < B; ++b) {
        h_anchor[b]   = (b * 5) % 256;
        h_frontier[b] = 100 + b * 11;
        h_seq[b]      = static_cast<uint32_t>(b + 1);
        SamplingConfig c{};
        c.seed        = 1000ull + static_cast<unsigned long long>(b) * 97ull;
        c.temperature = (b % 2 == 0) ? 0.0f : 0.9f;
        h_cfg[b]      = c;
    }

    DeviceBuffer d_vals(h_vals.size() * sizeof(float)), d_ids(h_ids.size() * sizeof(int32_t)),
        d_g(h_g.size() * sizeof(float)), d_pred(h_pred.size() * sizeof(__nv_bfloat16)),
        d_succ(h_succ.size() * sizeof(__nv_bfloat16)), d_anc(B * sizeof(int32_t)),
        d_front(B * sizeof(int32_t)), d_seq(B * sizeof(uint32_t)),
        d_cfg(B * sizeof(SamplingConfig));
    CUDA_CHECK(cudaMemcpy(d_vals.p, h_vals.data(), d_vals.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids.p, h_ids.data(), d_ids.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g.p, h_g.data(), d_g.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pred.p, h_pred.data(), d_pred.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_succ.p, h_succ.data(), d_succ.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_anc.p, h_anchor.data(), d_anc.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_front.p, h_frontier.data(), d_front.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq.p, h_seq.data(), d_seq.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cfg.p, h_cfg.data(), d_cfg.bytes, cudaMemcpyHostToDevice));

    DeviceBuffer d_out_bat(std::size_t(B) * kOutStride * sizeof(int32_t));
    DeviceBuffer d_out_ref(std::size_t(B) * kOutStride * sizeof(int32_t));
    DeviceBuffer d_dist_bat(std::size_t(B) * kOutStride * sizeof(DraftDistribution));
    DeviceBuffer d_dist_ref(std::size_t(B) * kOutStride * sizeof(DraftDistribution));
    d_out_bat.fill(0x7F);
    d_out_ref.fill(0x7F);
    d_dist_bat.fill(0);
    d_dist_ref.fill(0);

    dflash_select_candidates(static_cast<const float*>(d_vals.p),
                             static_cast<const int32_t*>(d_ids.p),
                             static_cast<const float*>(d_g.p),
                             static_cast<const __nv_bfloat16*>(d_pred.p),
                             static_cast<const __nv_bfloat16*>(d_succ.p),
                             static_cast<const int32_t*>(d_anc.p),
                             static_cast<const int32_t*>(d_front.p),
                             static_cast<const uint32_t*>(d_seq.p),
                             static_cast<const SamplingConfig*>(d_cfg.p), S,
                             static_cast<int32_t*>(d_out_bat.p),
                             static_cast<DraftDistribution*>(d_dist_bat.p), nullptr, B, kOutStride);

    for (int b = 0; b < B; ++b) {
        dflash_select_candidates(
            static_cast<const float*>(d_vals.p) + std::size_t(b) * S * kDflashSelectorTopK,
            static_cast<const int32_t*>(d_ids.p) + std::size_t(b) * S * kDflashSelectorTopK,
            static_cast<const float*>(d_g.p) + std::size_t(b) * S * kDflashSelectorRank,
            static_cast<const __nv_bfloat16*>(d_pred.p),
            static_cast<const __nv_bfloat16*>(d_succ.p),
            static_cast<const int32_t*>(d_anc.p) + b,
            static_cast<const int32_t*>(d_front.p) + b,
            static_cast<const uint32_t*>(d_seq.p) + b,
            static_cast<const SamplingConfig*>(d_cfg.p) + b, S,
            static_cast<int32_t*>(d_out_ref.p) + std::size_t(b) * kOutStride,
            static_cast<DraftDistribution*>(d_dist_ref.p) + std::size_t(b) * kOutStride, nullptr, 1,
            kOutStride);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> ob(std::size_t(B) * kOutStride), oref(std::size_t(B) * kOutStride);
    std::vector<DraftDistribution> db(std::size_t(B) * kOutStride), dref(std::size_t(B) * kOutStride);
    CUDA_CHECK(cudaMemcpy(ob.data(), d_out_bat.p, d_out_bat.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(oref.data(), d_out_ref.p, d_out_ref.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(db.data(), d_dist_bat.p, d_dist_bat.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(dref.data(), d_dist_ref.p, d_dist_ref.bytes, cudaMemcpyDeviceToHost));
    for (int b = 0; b < B; ++b) {
        for (int i = 0; i < kOutStride; ++i) {
            const std::size_t idx = std::size_t(b) * kOutStride + i;
            require(ob[idx] == oref[idx], "dflash_select_candidates B=32 out_stride=7 draft mismatch");
            require(db[idx].n == dref[idx].n, "dflash_select_candidates B=32 dist.n mismatch");
            for (int c = 0; c < db[idx].n; ++c) {
                require(db[idx].ids[c] == dref[idx].ids[c] &&
                            db[idx].probs[c] == dref[idx].probs[c],
                        "dflash_select_candidates B=32 dist content mismatch");
            }
        }
    }

    // 2. speculative_accept_batched at B=32, k=3 (W=4) with stride-7 dists and stride-8 drafts/licensed.
    constexpr int W = S + 1;
    std::vector<float> h_logits(std::size_t(B) * W * V, -2.0f);
    std::vector<int32_t> h_drafts(std::size_t(B) * 8, 0);
    std::vector<int32_t> h_ext(B, S), h_len(B), h_dk(B, 1);
    std::vector<DraftDistribution> h_dd(std::size_t(B) * kOutStride);
    for (int b = 0; b < B; ++b) {
        h_len[b] = 20 + b * 3;
        for (int c = 0; c < W; ++c) {
            const int32_t tok = 500 + b * 13 + c;
            h_logits[(std::size_t(b) * W + c) * V + tok] = 12.0f;
            if (c < S) {
                h_drafts[std::size_t(b) * 8 + c] = (c < (b % 4)) ? tok : (tok + 1);
                auto& dd = h_dd[std::size_t(b) * kOutStride + c];
                dd.n = 2; dd.ids[0] = tok; dd.probs[0] = 0.7f; dd.ids[1] = tok + 1; dd.probs[1] = 0.3f;
            }
        }
    }
    DeviceBuffer d_l(h_logits.size() * sizeof(float)), d_dr(h_drafts.size() * sizeof(int32_t)),
        d_ext(B * sizeof(int32_t)), d_inlen(B * sizeof(int32_t)), d_dk(B * sizeof(int32_t)),
        d_dd(h_dd.size() * sizeof(DraftDistribution));
    CUDA_CHECK(cudaMemcpy(d_l.p, h_logits.data(), d_l.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dr.p, h_drafts.data(), d_dr.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ext.p, h_ext.data(), d_ext.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inlen.p, h_len.data(), d_inlen.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dk.p, h_dk.data(), d_dk.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dd.p, h_dd.data(), d_dd.bytes, cudaMemcpyHostToDevice));

    DeviceBuffer d_lb(B * sizeof(int32_t)), d_ab(B * sizeof(int32_t)), d_licb(std::size_t(B) * 8 * sizeof(int32_t)),
        d_cb(B * sizeof(int32_t)), d_accb(B * sizeof(int32_t));
    DeviceBuffer d_lr(B * sizeof(int32_t)), d_ar(B * sizeof(int32_t)), d_licr(std::size_t(B) * 8 * sizeof(int32_t)),
        d_cr(B * sizeof(int32_t)), d_accr(B * sizeof(int32_t)), d_tr(std::size_t(B) * W * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpy(d_lr.p, h_len.data(), d_lr.bytes, cudaMemcpyHostToDevice));
    DeviceBuffer d_ws(speculative_accept_batched_workspace_bytes(V, S, B));

    speculative_accept_batched(
        static_cast<const float*>(d_l.p), static_cast<const int32_t*>(d_dr.p), 8,
        static_cast<const int32_t*>(d_ext.p), B, S, V,
        static_cast<const SamplingConfig*>(d_cfg.p), static_cast<const int32_t*>(d_inlen.p),
        static_cast<int32_t*>(d_lb.p), static_cast<int32_t*>(d_ab.p),
        static_cast<int32_t*>(d_licb.p), 8, static_cast<int32_t*>(d_cb.p),
        static_cast<int32_t*>(d_accb.p), d_ws.p, d_ws.bytes, nullptr,
        static_cast<const DraftDistribution*>(d_dd.p), kOutStride,
        static_cast<const int32_t*>(d_dk.p));

    for (int b = 0; b < B; ++b) {
        const float* lb = static_cast<const float*>(d_l.p) + std::size_t(b) * W * V;
        argmax(lb, W, V, static_cast<int32_t*>(d_tr.p) + b * W, nullptr);
        speculative_accept(static_cast<const int32_t*>(d_tr.p) + b * W, lb,
                           static_cast<const int32_t*>(d_dr.p) + b * 8,
                           static_cast<const int32_t*>(d_ext.p) + b, S, V,
                           static_cast<const SamplingConfig*>(d_cfg.p) + b,
                           static_cast<int32_t*>(d_lr.p) + b, static_cast<int32_t*>(d_ar.p) + b,
                           static_cast<int32_t*>(d_licr.p) + b * 8,
                           static_cast<int32_t*>(d_cr.p) + b, static_cast<int32_t*>(d_accr.p) + b,
                           d_ws.p, d_ws.bytes, nullptr,
                           static_cast<const DraftDistribution*>(d_dd.p) + b * kOutStride,
                           static_cast<const int32_t*>(d_dk.p) + b);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int32_t> accb(B), accr(B), ab(B), ar(B);
    CUDA_CHECK(cudaMemcpy(accb.data(), d_accb.p, d_accb.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(accr.data(), d_accr.p, d_accr.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ab.data(), d_ab.p, d_ab.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ar.data(), d_ar.p, d_ar.bytes, cudaMemcpyDeviceToHost));
    for (int b = 0; b < B; ++b) {
        require(accb[b] == accr[b] && ab[b] == ar[b], "B=32 W=4 speculative_accept mismatch");
    }
    std::cout << "  adaptive_b32_w4 (dflash_select out_stride=7 + accept B=32,W=4): BIT-EXACT\n";
}

void test_gdn_deferred_fold_exactness() {
    // 3 consecutive verify steps (W=4, 6, 3 with varied commits & scrambled slots -> bank 0->1->0)
    // followed by a W=1 decode step and a flush: deferred in-register fold MUST be BIT-EXACT
    // against eager gdn_fold after every step!
    constexpr int B = 4;
    std::mt19937 rng(7331);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);

    const std::size_t pool_bytes = gdn_state_pool_bytes(B);
    const std::size_t rec_bytes  = gdn_records_bytes(B);
    DeviceBuffer d_pool_def(pool_bytes), d_pool_ref(pool_bytes);
    DeviceBuffer d_rec_def(rec_bytes), d_rec_ref(rec_bytes);
    d_pool_def.fill(0);
    d_pool_ref.fill(0);
    d_rec_def.fill(0);
    d_rec_ref.fill(0);
    GdnStatePool pool_def = gdn_state_pool_bind(d_pool_def.p, pool_bytes, B);
    GdnStatePool pool_ref = gdn_state_pool_bind(d_pool_ref.p, pool_bytes, B);
    GdnRecords rec_def    = gdn_records_bind(d_rec_def.p, rec_bytes, B);
    GdnRecords rec_ref    = gdn_records_bind(d_rec_ref.p, rec_bytes, B);

    std::vector<float> h_cw(std::size_t(dims::kGdnConvChannels) * 4);
    for (auto& x : h_cw) x = dist(rng);
    DeviceBuffer d_cw(h_cw.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_cw.p, h_cw.data(), d_cw.bytes, cudaMemcpyHostToDevice));

    // Seed non-zero initial conv & recurrent states for layer 0 across all 4 slots.
    std::vector<__nv_bfloat16> h_ic(std::size_t(dims::kGdnConvChannels) * 3);
    for (auto& x : h_ic) x = __float2bfloat16(dist(rng));
    std::vector<float> h_ir(std::size_t(dims::kGdnValueHeads) * 128 * 128);
    for (auto& x : h_ir) x = dist(rng) * 0.1f;
    for (int s = 0; s < B; ++s) {
        CUDA_CHECK(cudaMemcpy(gdn_conv_state(pool_def, s, 0), h_ic.data(),
                              h_ic.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gdn_conv_state(pool_ref, s, 0), h_ic.data(),
                              h_ic.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gdn_recurrent_state(pool_def, s, 0), h_ir.data(),
                              h_ir.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gdn_recurrent_state(pool_ref, s, 0), h_ir.data(),
                              h_ir.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    struct StepSpec {
        int W;
        int slots[B];
        int commits[B];
    };
    const StepSpec steps[3] = {
        {4, {2, 0, 3, 1}, {3, 1, 4, 2}},
        {6, {1, 3, 0, 2}, {2, 5, 1, 6}},
        {3, {3, 2, 1, 0}, {1, 3, 2, 1}},
    };

    std::vector<GdnPendingFold> host_pend(B, {0, 0});
    for (int st = 0; st < 3; ++st) {
        const int W = steps[st].W;
        const int T = B * W;
        std::vector<__nv_bfloat16> h_qkvz(std::size_t(T) * dims::kGdnQkvzRows);
        for (auto& x : h_qkvz) x = __float2bfloat16(dist(rng));
        std::vector<float> h_g(std::size_t(T) * dims::kGdnValueHeads);
        std::vector<float> h_beta(std::size_t(T) * dims::kGdnValueHeads);
        for (auto& x : h_g) x = -0.1f - std::fabs(dist(rng));
        for (auto& x : h_beta) x = 0.2f + std::fabs(dist(rng));

        DeviceBuffer d_qkvz(h_qkvz.size() * sizeof(__nv_bfloat16)), d_g(h_g.size() * sizeof(float)),
            d_beta(h_beta.size() * sizeof(float));
        CUDA_CHECK(cudaMemcpy(d_qkvz.p, h_qkvz.data(), d_qkvz.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_g.p, h_g.data(), d_g.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_beta.p, h_beta.data(), d_beta.bytes, cudaMemcpyHostToDevice));

        DeviceBuffer d_cdef(std::size_t(T) * dims::kGdnConvChannels * sizeof(__nv_bfloat16)),
            d_cref(std::size_t(T) * dims::kGdnConvChannels * sizeof(__nv_bfloat16)),
            d_ode(std::size_t(T) * gdn_dims::kValueDim * sizeof(__nv_bfloat16)),
            d_ore(std::size_t(T) * gdn_dims::kValueDim * sizeof(__nv_bfloat16));

        GdnStepControl ctrl_h[B];
        for (int b = 0; b < B; ++b) {
            ctrl_h[b] = {steps[st].slots[b], steps[st].slots[b], steps[st].commits[b], 0};
        }
        DeviceBuffer d_ctrl(sizeof(ctrl_h));
        CUDA_CHECK(cudaMemcpy(d_ctrl.p, ctrl_h, sizeof(ctrl_h), cudaMemcpyHostToDevice));

        // Deferred path: NO gdn_fold! Just update pending[slot].
        gdn_conv_record(static_cast<const __nv_bfloat16*>(d_qkvz.p),
                        static_cast<const float*>(d_cw.p), pool_def, 0,
                        static_cast<const GdnStepControl*>(d_ctrl.p), rec_def, W,
                        static_cast<__nv_bfloat16*>(d_cdef.p), nullptr, B);
        gdn_recurrent_record(static_cast<const __nv_bfloat16*>(d_cdef.p),
                             static_cast<const float*>(d_g.p), static_cast<const float*>(d_beta.p),
                             pool_def, 0, static_cast<const GdnStepControl*>(d_ctrl.p), rec_def, W,
                             static_cast<__nv_bfloat16*>(d_ode.p), nullptr, B);
        for (int b = 0; b < B; ++b) {
            const int sl = steps[st].slots[b];
            const int wb = (host_pend[sl].commit > 0) ? (host_pend[sl].bank ^ 1) : 0;
            host_pend[sl] = {steps[st].commits[b], wb};
        }
        CUDA_CHECK(cudaMemcpy(rec_def.pending, host_pend.data(),
                              sizeof(GdnPendingFold) * B, cudaMemcpyHostToDevice));

        // Eager reference path: always runs gdn_fold immediately.
        gdn_conv_record(static_cast<const __nv_bfloat16*>(d_qkvz.p),
                        static_cast<const float*>(d_cw.p), pool_ref, 0,
                        static_cast<const GdnStepControl*>(d_ctrl.p), rec_ref, W,
                        static_cast<__nv_bfloat16*>(d_cref.p), nullptr, B);
        gdn_recurrent_record(static_cast<const __nv_bfloat16*>(d_cref.p),
                             static_cast<const float*>(d_g.p), static_cast<const float*>(d_beta.p),
                             pool_ref, 0, static_cast<const GdnStepControl*>(d_ctrl.p), rec_ref, W,
                             static_cast<__nv_bfloat16*>(d_ore.p), nullptr, B);
        gdn_fold(pool_ref, rec_ref, static_cast<const GdnStepControl*>(d_ctrl.p), W, nullptr, 0, 0,
                 gdn_dims::kLayers, B);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint16_t> ode(std::size_t(T) * gdn_dims::kValueDim),
            ore(std::size_t(T) * gdn_dims::kValueDim);
        CUDA_CHECK(cudaMemcpy(ode.data(), d_ode.p, d_ode.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ore.data(), d_ore.p, d_ore.bytes, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < ode.size(); ++i) {
            require(ode[i] == ore[i],
                    "deferred GDN core mismatch at step " + std::to_string(st));
        }
    }

    // Flush slots 0, 1 via gdn_flush_pending, and transition slots 2, 3 via W=1 decode!
    gdn_flush_pending(pool_def, rec_def, 0, nullptr);
    gdn_flush_pending(pool_def, rec_def, 1, nullptr);
    {
        std::vector<__nv_bfloat16> h_qkvz(std::size_t(2) * dims::kGdnQkvzRows);
        for (auto& x : h_qkvz) x = __float2bfloat16(dist(rng));
        std::vector<float> h_g(2 * dims::kGdnValueHeads, -0.15f), h_b(2 * dims::kGdnValueHeads, 0.3f);
        DeviceBuffer dq(h_qkvz.size() * sizeof(__nv_bfloat16)), dg(h_g.size() * sizeof(float)),
            db(h_b.size() * sizeof(float)), dc1(2 * dims::kGdnConvChannels * sizeof(__nv_bfloat16)),
            dc2(2 * dims::kGdnConvChannels * sizeof(__nv_bfloat16)),
            do1(2 * gdn_dims::kValueDim * sizeof(__nv_bfloat16)),
            do2(2 * gdn_dims::kValueDim * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpy(dq.p, h_qkvz.data(), dq.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dg.p, h_g.data(), dg.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db.p, h_b.data(), db.bytes, cudaMemcpyHostToDevice));
        GdnStepControl c2[2] = {{2, 2, 0, 0}, {3, 3, 0, 0}};
        DeviceBuffer d_c2(sizeof(c2));
        CUDA_CHECK(cudaMemcpy(d_c2.p, c2, sizeof(c2), cudaMemcpyHostToDevice));
        gdn_conv_decode(static_cast<const __nv_bfloat16*>(dq.p), static_cast<const float*>(d_cw.p),
                        pool_def, 0, static_cast<const GdnStepControl*>(d_c2.p),
                        static_cast<__nv_bfloat16*>(dc1.p), nullptr, 2, &rec_def);
        gdn_recurrent_decode(static_cast<const __nv_bfloat16*>(dc1.p),
                             static_cast<const float*>(dg.p), static_cast<const float*>(db.p),
                             pool_def, 0, static_cast<const GdnStepControl*>(d_c2.p),
                             static_cast<__nv_bfloat16*>(do1.p), nullptr, 2, &rec_def);
        gdn_conv_decode(static_cast<const __nv_bfloat16*>(dq.p), static_cast<const float*>(d_cw.p),
                        pool_ref, 0, static_cast<const GdnStepControl*>(d_c2.p),
                        static_cast<__nv_bfloat16*>(dc2.p), nullptr, 2);
        gdn_recurrent_decode(static_cast<const __nv_bfloat16*>(dc2.p),
                             static_cast<const float*>(dg.p), static_cast<const float*>(db.p),
                             pool_ref, 0, static_cast<const GdnStepControl*>(d_c2.p),
                             static_cast<__nv_bfloat16*>(do2.p), nullptr, 2);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> o1(2 * gdn_dims::kValueDim), o2(2 * gdn_dims::kValueDim);
        CUDA_CHECK(cudaMemcpy(o1.data(), do1.p, do1.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o2.data(), do2.p, do2.bytes, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < o1.size(); ++i) {
            require(o1[i] == o2[i], "deferred GDN W=1 decode transition mismatch");
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> r1(h_ir.size()), r2(h_ir.size());
    std::vector<uint16_t> c1(h_ic.size()), c2(h_ic.size());
    for (int s = 0; s < B; ++s) {
        CUDA_CHECK(cudaMemcpy(r1.data(), gdn_recurrent_state(pool_def, s, 0),
                              r1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r2.data(), gdn_recurrent_state(pool_ref, s, 0),
                              r2.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < r1.size(); ++i) {
            require(r1[i] == r2[i], "deferred GDN final recurrent state mismatch");
        }
        CUDA_CHECK(cudaMemcpy(c1.data(), gdn_conv_state(pool_def, s, 0),
                              c1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c2.data(), gdn_conv_state(pool_ref, s, 0),
                              c2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < c1.size(); ++i) {
            require(c1[i] == c2[i], "deferred GDN final conv state mismatch");
        }
    }
    std::cout << "  gdn_deferred_fold (3 steps bank 0/1 + W=1 transition + flush): BIT-EXACT\n";
}

void test_dflash_swa_tc_batched_exactness() {
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    constexpr int kRingCap = kDflashRingCapacity;  // 2048
    constexpr int kWindow  = kDflashSlidingWindow; // 2048
    constexpr int kMaxB    = 16;

    // Test both B=8 (single-stream) and B=4 (batched) across NumSplits=32, 16, 8.
    for (auto [batch, B_blk] : std::vector<std::pair<int, int>>{{1, 8}, {4, 4}, {16, 4}}) {
        std::vector<int32_t> h_slots(batch), h_frontiers(batch);
        for (int b = 0; b < batch; ++b) {
            h_slots[b]     = (batch - 1 - b);  // reversed slots
            h_frontiers[b] = (b % 3 == 0) ? 7 : ((b % 3 == 1) ? 311 : (kRingCap + 137));
        }

        const std::size_t q_elems  = std::size_t(batch) * B_blk * kDflashHidden;
        const std::size_t kv_elems = std::size_t(batch) * B_blk * kDflashKvDim;
        const std::size_t r_elems  = std::size_t(kMaxB) * kRingCap * kDflashKvDim;

        std::vector<__nv_bfloat16> h_q(q_elems), h_kb(kv_elems), h_vb(kv_elems);
        std::vector<__nv_bfloat16> h_kr(r_elems), h_vr(r_elems);
        for (auto& x : h_q) x = __float2bfloat16(dist(rng));
        for (auto& x : h_kb) x = __float2bfloat16(dist(rng));
        for (auto& x : h_vb) x = __float2bfloat16(dist(rng));
        for (auto& x : h_kr) x = __float2bfloat16(dist(rng));
        for (auto& x : h_vr) x = __float2bfloat16(dist(rng));

        DeviceBuffer d_q(q_elems * 2), d_kb(kv_elems * 2), d_vb(kv_elems * 2);
        DeviceBuffer d_kr(r_elems * 2), d_vr(r_elems * 2), d_out(q_elems * 2);
        DeviceBuffer d_ws(std::size_t(batch) * dflash_attn_workspace_bytes());
        DeviceBuffer d_fr(std::size_t(batch) * sizeof(int32_t));
        DeviceBuffer d_sl(std::size_t(batch) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpy(d_q.p, h_q.data(), d_q.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kb.p, h_kb.data(), d_kb.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vb.p, h_vb.data(), d_vb.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kr.p, h_kr.data(), d_kr.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vr.p, h_vr.data(), d_vr.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fr.p, h_frontiers.data(), d_fr.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sl.p, h_slots.data(), d_sl.bytes, cudaMemcpyHostToDevice));

        dflash_swa_attention(static_cast<const __nv_bfloat16*>(d_q.p),
                             static_cast<const __nv_bfloat16*>(d_kb.p),
                             static_cast<const __nv_bfloat16*>(d_vb.p),
                             static_cast<const __nv_bfloat16*>(d_kr.p),
                             static_cast<const __nv_bfloat16*>(d_vr.p),
                             static_cast<const int32_t*>(d_fr.p), B_blk, kWindow, kRingCap,
                             /*is_causal=*/true, static_cast<__nv_bfloat16*>(d_out.p),
                             static_cast<float*>(d_ws.p), nullptr, batch,
                             static_cast<const int32_t*>(d_sl.p));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_out(q_elems);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.p, d_out.bytes, cudaMemcpyDeviceToHost));

        // Verify subset of (b, q_idx, qh) against CPU FP32 reference.
        double max_abs = 0.0;
        const float scale = 1.0f / std::sqrt(float(kDflashHeadDim));
        for (int b : {0, batch - 1}) {
            const int fr = h_frontiers[b];
            const int sl = h_slots[b];
            for (int qi = 0; qi < B_blk; ++qi) {
                const int pq = fr + qi;
                const int lo = std::max(0, pq - (kWindow - 1));
                const int hi = pq;
                for (int qh : {0, 7, 8, 15}) {
                    const int kvh = qh / 8;
                    const __nv_bfloat16* qp =
                        h_q.data() +
                        (std::size_t(b) * B_blk + qi) * kDflashHidden + qh * kDflashHeadDim;
                    std::vector<float> scores(std::size_t(hi - lo + 1));
                    float mmax = -1e30f;
                    for (int p = lo; p <= hi; ++p) {
                        const __nv_bfloat16* kp =
                            (p < fr)
                                ? (h_kr.data() +
                                   (std::size_t(sl) * kRingCap + (p & (kRingCap - 1))) *
                                       kDflashKvDim +
                                   kvh * kDflashHeadDim)
                                : (h_kb.data() +
                                   (std::size_t(b) * B_blk + (p - fr)) * kDflashKvDim +
                                   kvh * kDflashHeadDim);
                        float dot = 0.0f;
                        for (int d = 0; d < kDflashHeadDim; ++d) {
                            dot += __bfloat162float(qp[d]) * __bfloat162float(kp[d]);
                        }
                        scores[std::size_t(p - lo)] = dot * scale;
                        mmax = std::max(mmax, scores[std::size_t(p - lo)]);
                    }
                    double sumw = 0.0;
                    for (float& s : scores) {
                        s = std::exp(s - mmax);
                        sumw += s;
                    }
                    std::vector<float> ref(kDflashHeadDim, 0.0f);
                    for (int p = lo; p <= hi; ++p) {
                        const float w = float(scores[std::size_t(p - lo)] / sumw);
                        const __nv_bfloat16* vp =
                            (p < fr)
                                ? (h_vr.data() +
                                   (std::size_t(sl) * kRingCap + (p & (kRingCap - 1))) *
                                       kDflashKvDim +
                                   kvh * kDflashHeadDim)
                                : (h_vb.data() +
                                   (std::size_t(b) * B_blk + (p - fr)) * kDflashKvDim +
                                   kvh * kDflashHeadDim);
                        for (int d = 0; d < kDflashHeadDim; ++d) {
                            ref[std::size_t(d)] += w * __bfloat162float(vp[d]);
                        }
                    }
                    const __nv_bfloat16* got =
                        h_out.data() +
                        (std::size_t(b) * B_blk + qi) * kDflashHidden + qh * kDflashHeadDim;
                    for (int d = 0; d < kDflashHeadDim; ++d) {
                        max_abs = std::max<double>(
                            max_abs, std::fabs(__bfloat162float(got[d]) - ref[std::size_t(d)]));
                    }
                }
            }
        }
        std::cout << "  dflash_swa_tc (batch=" << batch << ", B=" << B_blk
                  << ", wraparound): max_abs_diff=" << max_abs << "\n";
        require(max_abs < 8e-3, "dflash_swa_tc mismatch: " + std::to_string(max_abs));
    }
}

}  // namespace

int main() {
    std::cout << "[test_batching]\n";
    test_kv_block_pool();
    test_batched_ple_exactness();
    test_batched_gdn_exactness();
    test_batched_paged_qsa_k4v4_exactness();
    test_gr_down_ksplit_mma_exactness();
    test_speculative_accept_batched_exactness();
    test_dflash_nvfp4_batched_exactness();
    test_adaptive_b32_w4_exactness();
    test_gdn_deferred_fold_exactness();
    test_dflash_swa_tc_batched_exactness();
    std::cout << "PASS\n";
    return 0;
}
