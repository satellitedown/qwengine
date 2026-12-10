#pragma once

// CUDA kernels for the DMTP drafter (Piggy12/Qwen4-35B-A3B-dmtp, arXiv 2611.37561): native MTP
// proposes T1, then a 5-layer hyper-connection DFlash2 block (D = 256, partial RoPE 64, output
// gate, non-causal; layers 0-3 sliding window 2048, layer 4 full context) drafts slots 2..7.
//   - Context K/V write: zero-centered K head norm + partial NeoX RoPE, ring or linear cache
//   - Block embedding [A, T1, 248281..248286] with the T1 residual, broadcast to 4 FP32 streams
//   - Block Q/K head norm + partial RoPE, V split, from the fused q|gate|k|v projection
//   - Split-K GQA attention (16 Q / 2 KV heads) with the sigmoid output gate in the merge
//   - Side-1 conv fused with the clamp and the hyper-connection combine
//   - T1 selection: temperature softmax over the MTP head's top 16 (no request truncation)
// All launchers are CUDA-graph capturable.

#include "kernels/head/head.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

inline constexpr std::int32_t kDmtpHidden      = 2048;
inline constexpr std::int32_t kDmtpLayers      = 5;
inline constexpr std::int32_t kDmtpTaps        = 5;
inline constexpr std::int32_t kDmtpQHeads      = 16;
inline constexpr std::int32_t kDmtpKvHeads     = 2;
inline constexpr std::int32_t kDmtpHeadDim     = 256;
inline constexpr std::int32_t kDmtpRotaryDim   = 64;
inline constexpr std::int32_t kDmtpQDim        = kDmtpQHeads * kDmtpHeadDim;   // 4096
inline constexpr std::int32_t kDmtpKvDim       = kDmtpKvHeads * kDmtpHeadDim;  // 512
inline constexpr std::int32_t kDmtpQkvgRows    = 2 * kDmtpQDim + 2 * kDmtpKvDim;  // 9216
inline constexpr std::int32_t kDmtpInter       = 512;
inline constexpr std::int32_t kDmtpBlock       = 8;
inline constexpr std::int32_t kDmtpScored      = 6;       // block rows 1..6 propose slots 2..7
inline constexpr std::int32_t kDmtpMaskBase    = 248280;  // slot s >= 2 holds 248280 + s - 1
inline constexpr std::int32_t kDmtpRing        = 2048;    // sliding layers: lookback 2048
inline constexpr std::int32_t kDmtpSwaSplits   = 64;
inline constexpr std::int32_t kDmtpFullSplits  = 170;  // RTX 5090 SMs: 2 CTAs/SM x 2 KV heads
inline constexpr std::int32_t kDmtpSplitStride = kDmtpHeadDim + 4;  // o[256], m, l, pad
inline constexpr float kDmtpMlpClip            = 1000.0f;

// FP32 split-K partials for the largest split count.
[[nodiscard]] constexpr std::size_t dmtp_attn_workspace_bytes() noexcept {
    return std::size_t(kDmtpBlock) * kDmtpQHeads * kDmtpFullSplits * kDmtpSplitStride * sizeof(float);
}

// Context K/V from `kv_raw` BF16 [T][1024] (K[2][256] | V[2][256]) into the cache BF16
// [slots][2][256] (K and V separately) at slot = pos & cache_mask:
//   K = rope(bf16(k * rsqrt(mean k^2 + eps) * k_norm)), k_norm FP32 (1 + w) [256].
// Rows t in [min_row, T) are written; `kv_raw` row 0 is row `min_row`.
// Prefill (`pos0_dev == nullptr`): position `pos0_host + t`.
// Verify: position `*pos0_dev + t`, only rows t < *valid_count_dev.
// `fp8_scales` non-null (qwengine-fast): the cache is E4M3 bytes [slots][2][256] (k_cache / v_cache
// reinterpreted) with FP32 scales [slots][4] = k0 k1 v0 v1, scale = amax / 448 per (token, head).
void dmtp_ctx_kv_write(const __nv_bfloat16* kv_raw, const float* k_norm,
                       const std::int32_t* pos0_dev, const std::int32_t* valid_count_dev,
                       std::int32_t T, std::int32_t min_row, std::int32_t pos0_host,
                       std::int32_t cache_mask, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                       cudaStream_t stream, float* fp8_scales = nullptr);

// T1 for the next block from the MTP head's top 16 (`vals` / `ids` descending): greedy = ids[0]
// (dist->n = 0); sampled = draw from softmax(vals / temperature) (dist: n = 16, ids, probs).
// Also writes *frontier_out = *pos0_dev + (add_count_dev ? *add_count_dev : 0); the draw is keyed
// by (seed, frontier, kSamplePurposeDraft, *seq_dev).
void dmtp_t1_select(const float* vals, const std::int32_t* ids, const SamplingConfig* config,
                    const std::int32_t* pos0_dev, const std::int32_t* add_count_dev,
                    const std::uint32_t* seq_dev, std::int32_t* frontier_out,
                    std::int32_t* t1_out, DraftDistribution* dist_out, cudaStream_t stream);

// S FP32 [8][4][2048]: every stream of row s = embed[id_s], id = [*anchor, *t1, 248281..248286];
// row 1 is bf16(embed[*t1] + delta) (delta BF16 [2048], the T1 residual).
void dmtp_embed_block(const __nv_bfloat16* embed_table, const std::int32_t* anchor_dev,
                      const std::int32_t* t1_dev, const __nv_bfloat16* delta, float* S,
                      cudaStream_t stream);

// From `qkvg` BF16 [B][9216] = q [16][256] | gate [4096] | k [2][256] | v [2][256]:
// q/k zero-centered head norm (FP32 (1 + w) [256]) + partial RoPE at *frontier + t, v copied.
void dmtp_qk_norm_rope(const __nv_bfloat16* qkvg, const float* q_norm, const float* k_norm,
                       const std::int32_t* frontier_dev, std::int32_t B, __nv_bfloat16* q_out,
                       __nv_bfloat16* k_out, __nv_bfloat16* v_out, cudaStream_t stream);

// Non-causal GQA attention of the B block queries (position *frontier + j) over the context cache
// and the B block keys. Context keys p < frontier are visible when lookback < 0 (full) or
// p >= frontier + j - lookback. attn_out[j][h] = bf16(attention) * sigmoid(gate[j][h]), gate =
// qkvg + 4096 (row stride 9216). `splits` <= kDmtpFullSplits. `cache_scales` non-null: the context
// cache is the FP8 layout of dmtp_ctx_kv_write.
void dmtp_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_block,
                    const __nv_bfloat16* v_block, const __nv_bfloat16* k_cache,
                    const __nv_bfloat16* v_cache, const std::int32_t* frontier_dev, std::int32_t B,
                    std::int32_t lookback, std::int32_t cache_mask, std::int32_t splits,
                    const __nv_bfloat16* qkvg, __nv_bfloat16* attn_out, float* split_ws,
                    cudaStream_t stream, const float* cache_scales = nullptr);

// Same contract on CUDA cores (FP32 per-key online softmax): the validation reference for the
// tensor-core path above.
void dmtp_attention_reference(const __nv_bfloat16* q, const __nv_bfloat16* k_block,
                              const __nv_bfloat16* v_block, const __nv_bfloat16* k_cache,
                              const __nv_bfloat16* v_cache, const std::int32_t* frontier_dev,
                              std::int32_t B, std::int32_t lookback, std::int32_t cache_mask,
                              std::int32_t splits, const __nv_bfloat16* qkvg,
                              __nv_bfloat16* attn_out, float* split_ws, cudaStream_t stream);

// Side-1 grouped conv of `sub_out` BF16 [B][2048] (coefficients from proj_out [B][512] and
// base_kernel [2][2][2048]), rounded to BF16 and clamped to +-clip (clip <= 0: none), then the
// hyper-connection combine S[t][s][d] += a[t][d] * inj[t][s].
void dmtp_conv_finish_combine(const __nv_bfloat16* sub_out, const __nv_bfloat16* proj_out,
                              const __nv_bfloat16* base_kernel, const float* inj, float clip,
                              std::int32_t B, float* S, cudaStream_t stream);

}  // namespace qwengine::kernels
