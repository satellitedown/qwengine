// Modified for qwengine from cinference:src/ops/kernel/speculative_round.cuh @ 383e5db. See NOTICE.
// (Also merges cinference:src/ops/launcher/speculative_round.cu.)
//
// Single-request chain verification over FP32 logits [k+1][248320]. Trees, sparse proposals,
// KV compaction and batch > 1 are not part of qwengine.

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/head/head.h"
#include "kernels/head/sampling_device.cuh"

#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

__global__ void speculative_prepare_verify_inputs_kernel(const std::int32_t* anchor,
                                                         const std::int32_t* drafts,
                                                         const std::int32_t* base_position,
                                                         const std::int32_t* current_extent,
                                                         std::int32_t* verify_ids,
                                                         std::int32_t* positions, std::int32_t k) {
    const int T = k + 1;
    int extent  = *current_extent;
    extent      = extent < 0 ? 0 : (extent > k ? k : extent);
    for (int j = static_cast<int>(threadIdx.x); j < T; j += blockDim.x) {
        verify_ids[j] = j == 0 ? *anchor : (j <= extent ? drafts[j - 1] : *anchor);
        if (positions != nullptr) { positions[j] = *base_position + (j <= extent ? j : extent); }
    }
}

__device__ __forceinline__ void
speculative_store_accept_result_from(const std::int32_t* drafts, std::int32_t k,
                                     std::int32_t accepted_count, std::int32_t terminal_token,
                                     std::int32_t in_length, std::int32_t* out_length,
                                     std::int32_t* anchor, std::int32_t* licensed_tokens,
                                     std::int32_t* licensed_count, std::int32_t* accepted,
                                     const SamplingConfig& config) {
    for (int i = 0; i <= k; ++i) { licensed_tokens[i] = 0; }
    for (int i = 0; i < accepted_count; ++i) { licensed_tokens[i] = drafts[i]; }
    licensed_tokens[accepted_count] = terminal_token;

    const int produced = accepted_count + 1;
    *licensed_count    = produced;
    *accepted          = accepted_count;
    *anchor            = terminal_token;
    *out_length        = in_length + produced;
    if (config.token_counts != nullptr) {
        for (int i = 0; i < produced; ++i) { atomicAdd(&config.token_counts[licensed_tokens[i]], 1); }
    }
}

__device__ __forceinline__ void
speculative_store_accept_result(const std::int32_t* drafts, std::int32_t k,
                                std::int32_t accepted_count, std::int32_t terminal_token,
                                std::int32_t* length, std::int32_t* anchor,
                                std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                                std::int32_t* accepted, const SamplingConfig& config) {
    speculative_store_accept_result_from(drafts, k, accepted_count, terminal_token, *length, length,
                                         anchor, licensed_tokens, licensed_count, accepted, config);
}

// Fast exact descending 32-lane bitonic warp sort and top-20 merge (zero CUB overhead).
__device__ __forceinline__ unsigned long long spec_warp_sort32_desc(unsigned long long v,
                                                                    int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool asc = ((lane & size) != 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffffu, v, stride);
            const bool lo_lane         = ((lane & stride) == 0);
            const bool take_max        = (lo_lane != asc);
            v                          = take_max ? (v > o ? v : o) : (v < o ? v : o);
        }
    }
    return v;
}

__device__ __forceinline__ unsigned long long
spec_warp_merge_top20_from32(unsigned long long top20, unsigned long long in_key, int cap,
                             int lane) {
    const unsigned long long thresh = __shfl_sync(0xffffffffu, top20, cap - 1);
    const unsigned int mask         = __ballot_sync(0xffffffffu, in_key > thresh);
    if (mask == 0u) return top20;
    if (mask & 0x00000FFFu) {
        const unsigned long long s =
            __shfl_sync(0xffffffffu, in_key, (lane >= 20) ? (lane - 20) : 0);
        top20 = spec_warp_sort32_desc((lane < 20) ? top20 : s, lane);
    }
    if (mask & 0x00FFF000u) {
        const unsigned long long s =
            __shfl_sync(0xffffffffu, in_key, (lane >= 20) ? (lane - 8) : 0);
        top20 = spec_warp_sort32_desc((lane < 20) ? top20 : s, lane);
    }
    if (mask & 0xFF000000u) {
        const unsigned long long s =
            __shfl_sync(0xffffffffu, in_key, (lane >= 20 && lane < 28) ? (lane + 4) : 0);
        top20 = spec_warp_sort32_desc((lane < 20) ? top20 : ((lane < 28) ? s : 0ull), lane);
    }
    return top20;
}

__device__ __forceinline__ unsigned long long spec_warp_merge_top20(unsigned long long top20,
                                                                    unsigned long long cand20,
                                                                    int lane) {
    const unsigned long long lo12 =
        __shfl_sync(0xffffffffu, cand20, (lane >= 20) ? (lane - 20) : 0);
    top20 = spec_warp_sort32_desc((lane < 20) ? top20 : lo12, lane);
    const unsigned long long hi8 =
        __shfl_sync(0xffffffffu, cand20, (lane >= 20 && lane < 28) ? (lane - 8) : 0);
    top20 = spec_warp_sort32_desc((lane < 20) ? top20 : ((lane < 28) ? hi8 : 0ull), lane);
    return top20;
}
// Per (tile, column): threshold-filtered exact warp-bitonic top-`cap` (cap <= 20) over
// penalty-adjusted column logits. Uses <= 64 tiles per column (~8x fewer blocks & zero CUB sort).
__launch_bounds__(kSamplerBlock) __global__ void speculative_sampling_partial_topk_kernel(
    const float* logits, const std::int32_t* drafts, const std::int32_t* current_extent,
    const SamplingConfig* config, std::int32_t token_domain, std::int32_t physical_rows,
    std::int32_t k, std::int32_t num_tiles, SamplingWorkspace workspace) {
    const int col  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    int extent     = *current_extent;
    extent         = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }
    const SamplingConfig cfg = *config;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    if (greedy && !penalties) { return; }
    if (tile == 0 && threadIdx.x == 0) {
        workspace.group_done[col] = 0;
        if (col == 0) { *workspace.speculative_finalize_count = 0; }
    }

    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int cap           = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base = static_cast<std::int64_t>(col) * physical_rows;
    const int tile_len      = (((token_domain + num_tiles - 1) / num_tiles) + 3) & ~3;
    const int t_begin       = tile * tile_len;
    const int t_end         = min(token_domain, t_begin + tile_len);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        for (int v = t_begin + static_cast<int>(threadIdx.x); v < t_end; v += kSamplerBlock) {
            const float raw      = logits[base + v];
            const float adjusted = sampling_adjusted_logit(raw, v, cfg, drafts, col);
            const unsigned long long key = sampling_sort_key(adjusted, v);
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (threadIdx.x == 0) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, 0)] = best;
        }
        return;
    }

    unsigned long long top20 = 0ull;
    if (!penalties && (t_begin & 3) == 0) {
        const float4* row4  = reinterpret_cast<const float4*>(logits + base);
        const int vec_begin = t_begin >> 2;
        const int vec_end   = t_end >> 2;
        for (int chunk = vec_begin + warp * 32; chunk < vec_end; chunk += kSamplerBlock) {
            const int vi       = chunk + lane;
            const bool in_rng  = vi < vec_end;
            const float4 v4    = in_rng ? row4[vi] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            const float vmax   = fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w));
            const unsigned long long thresh = __shfl_sync(0xffffffffu, top20, cap - 1);
            const float thresh_f            = (thresh == 0ull) ? -INFINITY : sampling_key_float(thresh);
            if (__any_sync(0xffffffffu, in_rng && vmax >= thresh_f)) {
                const int v0 = vi << 2;
                top20 = spec_warp_merge_top20_from32(
                    top20, in_rng ? sampling_sort_key(v4.x, v0) : 0ull, cap, lane);
                top20 = spec_warp_merge_top20_from32(
                    top20, in_rng ? sampling_sort_key(v4.y, v0 + 1) : 0ull, cap, lane);
                top20 = spec_warp_merge_top20_from32(
                    top20, in_rng ? sampling_sort_key(v4.z, v0 + 2) : 0ull, cap, lane);
                top20 = spec_warp_merge_top20_from32(
                    top20, in_rng ? sampling_sort_key(v4.w, v0 + 3) : 0ull, cap, lane);
            }
        }
        const int tail = (vec_end << 2) + static_cast<int>(threadIdx.x);
        if (warp == 0) {
            const unsigned long long tk =
                (tail < t_end) ? sampling_sort_key(logits[base + tail], tail) : 0ull;
            top20 = spec_warp_merge_top20_from32(top20, tk, cap, lane);
        }
    } else {
        for (int chunk = t_begin + warp * 32; chunk < t_end; chunk += kSamplerBlock) {
            const int v            = chunk + lane;
            unsigned long long key = 0ull;
            if (v < t_end) {
                const float raw = logits[base + v];
                const float adjusted =
                    penalties ? sampling_adjusted_logit(raw, v, cfg, drafts, col) : raw;
                key = sampling_sort_key(adjusted, v);
            }
            top20 = spec_warp_merge_top20_from32(top20, key, cap, lane);
        }
    }

    __shared__ unsigned long long smem[kSamplerBlock / 32][kSamplerCandidateCap];
    if (lane < kSamplerCandidateCap) smem[warp][lane] = top20;
    __syncthreads();

    if (warp == 0) {
        unsigned long long merged = (lane < kSamplerCandidateCap) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < kSamplerBlock / 32; ++w) {
            const unsigned long long cand = (lane < kSamplerCandidateCap) ? smem[w][lane] : 0ull;
            merged                        = sampling_warp_merge_top20(merged, cand, lane);
        }
        if (lane < cap) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, lane)] = merged;
        }
    }
}

// One CTA per column merges all `num_tiles` (<= 64) tile top-20 lists via warp bitonic sort,
// normalizes the truncated target distribution, and the last column to finish runs sequential
// accept/commit.
__launch_bounds__(kSamplerGroupBlock) __global__ void speculative_sampling_group_finalize_kernel(
    const std::int32_t* target_tokens, const std::int32_t* drafts,
    const std::int32_t* current_extent, std::int32_t* length, std::int32_t* anchor,
    std::int32_t* licensed_tokens, std::int32_t* licensed_count, std::int32_t* accepted,
    const SamplingConfig* config, std::int32_t token_domain, std::int32_t k,
    std::int32_t num_tiles, SamplingWorkspace workspace,
    const DraftDistribution* draft_dist, const std::int32_t* draft_kind) {
    const int col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    int extent    = *current_extent;
    extent        = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }
    const SamplingConfig cfg = *config;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;

    if (greedy && !penalties) {
        if (tid == 0 && col == 0) {
            int a = 0;
            while (a < extent && target_tokens[a] == drafts[a]) { ++a; }
            speculative_store_accept_result(drafts, k, a, target_tokens[a], length, anchor,
                                            licensed_tokens, licensed_count, accepted, cfg);
        }
        return;
    }

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cap  = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerGroupBlock / 32];
        unsigned long long best = 0ull;
        for (int t = tid; t < num_tiles; t += kSamplerGroupBlock) {
            const unsigned long long key =
                workspace.partial_keys[sampling_partial_offset(workspace, col, t, 0)];
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (tid == 0) {
            cand_val[0] = sampling_key_float(best);
            cand_idx[0] = sampling_key_index(best);
        }
        __syncthreads();
    } else {
        unsigned long long top20 = 0ull;
        for (int t = warp; t < num_tiles; t += (kSamplerGroupBlock / 32)) {
            const unsigned long long cand =
                (lane < cap)
                    ? workspace.partial_keys[sampling_partial_offset(workspace, col, t, lane)]
                    : 0ull;
            top20 = sampling_warp_merge_top20(top20, cand, lane);
        }
        __shared__ unsigned long long smem[kSamplerGroupBlock / 32][kSamplerCandidateCap];
        if (lane < kSamplerCandidateCap) smem[warp][lane] = top20;
        __syncthreads();
        if (warp == 0) {
            unsigned long long merged = (lane < kSamplerCandidateCap) ? smem[0][lane] : 0ull;
#pragma unroll
            for (int w = 1; w < kSamplerGroupBlock / 32; ++w) {
                const unsigned long long cand =
                    (lane < kSamplerCandidateCap) ? smem[w][lane] : 0ull;
                merged = sampling_warp_merge_top20(merged, cand, lane);
            }
            if (lane < cap) {
                cand_val[lane] = sampling_key_float(merged);
                cand_idx[lane] = sampling_key_index(merged);
            }
        }
        __syncthreads();
    }

    if (greedy) {
        if (tid == 0) {
            workspace.dist_idx[sampling_dist_offset(col, 0)] = cand_idx[0];
            workspace.group_done[col]                        = 0;
            __threadfence();
            const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
            if (done_cols == extent + 1) {
                __threadfence();
                int a     = 0;
                int tstar = 0;
                for (int i = 0; i <= extent; ++i) {
                    const int selected = workspace.dist_idx[sampling_dist_offset(i, 0)];
                    if (i < extent && selected == drafts[i]) {
                        a = i + 1;
                        continue;
                    }
                    tstar = selected;
                    break;
                }
                speculative_store_accept_result(drafts, k, a, tstar, length, anchor,
                                                licensed_tokens, licensed_count, accepted, cfg);
                *workspace.speculative_finalize_count = 0;
            }
        }
        return;
    }

    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);

    if (tid == 0) {
        workspace.dist_support[col] = n_support;
        for (int j = 0; j < n_support; ++j) {
            const int off            = sampling_dist_offset(col, j);
            workspace.dist_idx[off]  = cand_idx[j];
            workspace.dist_prob[off] = prob[j];
        }
        workspace.group_done[col] = 0;
        __threadfence();
        const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
        if (done_cols == extent + 1) {
            __threadfence();
            const int L        = *length;
            const bool coupled = draft_dist != nullptr && draft_kind != nullptr && *draft_kind != 0;
            int a              = 0;
            int tstar          = 0;
            for (int i = 0; i <= extent; ++i) {
                const int n            = workspace.dist_support[i];
                const int* dist_idx    = workspace.dist_idx + sampling_dist_offset(i, 0);
                const float* dist_prob = workspace.dist_prob + sampling_dist_offset(i, 0);
                if (i < extent) {
                    const int d = drafts[i];
                    float pd    = 0.0f;
                    for (int j = 0; j < n; ++j) {
                        if (dist_idx[j] == d) {
                            pd = dist_prob[j];
                            break;
                        }
                    }
                    // q(d) of the distribution the draft was drawn from; one-hot (q(d) = 1) for a
                    // fixed draft, or when the stored distribution does not hold the draft.
                    const DraftDistribution* q = nullptr;
                    float qd                   = 1.0f;
                    if (coupled) {
                        const DraftDistribution& dd = draft_dist[i];
                        const int q_n = dd.n < kDraftSupport ? dd.n : kDraftSupport;
                        for (int j = 0; j < q_n; ++j) {
                            if (dd.ids[j] == d && dd.probs[j] > 0.0f) {
                                q  = &dd;
                                qd = dd.probs[j];
                                break;
                            }
                        }
                    }
                    const float u =
                        sampling_uniform(cfg.seed, L + i + 1, kSamplePurposeSpeculativeAccept, 0u);
                    if (u * qd < pd) {
                        a = i + 1;
                        continue;
                    }
                    const float ur = sampling_uniform(cfg.seed, L + i + 1,
                                                      kSamplePurposeSpeculativeCorrection, 0u);
                    tstar = q != nullptr
                                ? sampling_pick_residual(dist_idx, dist_prob, n, q->ids, q->probs,
                                                         q->n < kDraftSupport ? q->n : kDraftSupport,
                                                         ur)
                                : sampling_pick_from_support(dist_idx, dist_prob, n, d, ur);
                    break;
                }
                const float u =
                    sampling_uniform(cfg.seed, L + extent + 1, kSamplePurposeSpeculativeBonus, 0u);
                tstar = sampling_pick_from_support(dist_idx, dist_prob, n, -1, u);
            }
            speculative_store_accept_result(drafts, k, a, tstar, length, anchor, licensed_tokens,
                                            licensed_count, accepted, cfg);
            *workspace.speculative_finalize_count = 0;
        }
    }
}

// Batched partial top-k over grid(num_tiles, k + 1, batch). Handles BOTH greedy (with or without
// penalties, eliminating the separate argmax kernel) and sampled sequences in the same batch.
__launch_bounds__(kSamplerBlock) __global__ void speculative_sampling_partial_topk_batched_kernel(
    const float* logits_all, const std::int32_t* drafts_all, std::int32_t drafts_stride,
    const std::int32_t* current_extent_all, const SamplingConfig* configs,
    std::int32_t token_domain, std::int32_t physical_rows, std::int32_t k, std::int32_t num_tiles,
    unsigned char* ws_base, std::size_t ws_stride, SamplingWorkspaceLayout layout) {
    const int b    = static_cast<int>(blockIdx.z);
    const int col  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    int extent     = current_extent_all[b];
    extent         = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }

    SamplingWorkspace workspace = layout.bind(ws_base + static_cast<std::size_t>(b) * ws_stride);
    if (tile == 0 && threadIdx.x == 0) {
        workspace.group_done[col] = 0;
        if (col == 0) { *workspace.speculative_finalize_count = 0; }
    }

    const SamplingConfig cfg = configs[b];
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    const std::int32_t* drafts = drafts_all + static_cast<std::int64_t>(b) * drafts_stride;
    const float* logits =
        logits_all + static_cast<std::int64_t>(b) * (k + 1) * physical_rows;

    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int cap           = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base = static_cast<std::int64_t>(col) * physical_rows;
    const int tile_len      = (((token_domain + num_tiles - 1) / num_tiles) + 3) & ~3;
    const int t_begin       = tile * tile_len;
    const int t_end         = min(token_domain, t_begin + tile_len);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        if (!penalties) {
            const int vec_begin = t_begin >> 2;
            const int vec_end   = t_end >> 2;
            const float4* row4  = reinterpret_cast<const float4*>(logits + base);
            for (int vi = vec_begin + static_cast<int>(threadIdx.x); vi < vec_end;
                 vi += kSamplerBlock) {
                const float4 v4              = row4[vi];
                const int v0                 = vi << 2;
                const unsigned long long k0  = sampling_sort_key(v4.x, v0);
                const unsigned long long k1  = sampling_sort_key(v4.y, v0 + 1);
                const unsigned long long k2  = sampling_sort_key(v4.z, v0 + 2);
                const unsigned long long k3  = sampling_sort_key(v4.w, v0 + 3);
                if (k0 > best) best = k0;
                if (k1 > best) best = k1;
                if (k2 > best) best = k2;
                if (k3 > best) best = k3;
            }
            const int tail = (vec_end << 2) + static_cast<int>(threadIdx.x);
            if (tail < t_end) {
                const unsigned long long kt = sampling_sort_key(logits[base + tail], tail);
                if (kt > best) best = kt;
            }
        } else {
            for (int v = t_begin + static_cast<int>(threadIdx.x); v < t_end; v += kSamplerBlock) {
                const float raw      = logits[base + v];
                const float adjusted = sampling_adjusted_logit(raw, v, cfg, drafts, col);
                const unsigned long long key = sampling_sort_key(adjusted, v);
                if (key > best) best = key;
            }
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (threadIdx.x == 0) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, 0)] = best;
        }
        return;
    }

    unsigned long long top20 = 0ull;
    if (!penalties && (t_begin & 3) == 0) {
        const float4* row4  = reinterpret_cast<const float4*>(logits + base);
        const int vec_begin = t_begin >> 2;
        const int vec_end   = t_end >> 2;
        for (int chunk = vec_begin + warp * 32; chunk < vec_end; chunk += kSamplerBlock) {
            const int vi       = chunk + lane;
            const bool in_rng  = vi < vec_end;
            const float4 v4    = in_rng ? row4[vi] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            const float vmax   = fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w));
            const unsigned long long thresh = __shfl_sync(0xffffffffu, top20, cap - 1);
            const float thresh_f            = (thresh == 0ull) ? -INFINITY : sampling_key_float(thresh);
            if (__any_sync(0xffffffffu, in_rng && vmax >= thresh_f)) {
                const int v0 = vi << 2;
                top20 = spec_warp_merge_top20_from32(
                    top20, in_rng ? sampling_sort_key(v4.x, v0) : 0ull, cap, lane);
                top20 = spec_warp_merge_top20_from32(
                    top20, in_rng ? sampling_sort_key(v4.y, v0 + 1) : 0ull, cap, lane);
                top20 = spec_warp_merge_top20_from32(
                    top20, in_rng ? sampling_sort_key(v4.z, v0 + 2) : 0ull, cap, lane);
                top20 = spec_warp_merge_top20_from32(
                    top20, in_rng ? sampling_sort_key(v4.w, v0 + 3) : 0ull, cap, lane);
            }
        }
        const int tail = (vec_end << 2) + static_cast<int>(threadIdx.x);
        if (warp == 0) {
            const unsigned long long tk =
                (tail < t_end) ? sampling_sort_key(logits[base + tail], tail) : 0ull;
            top20 = spec_warp_merge_top20_from32(top20, tk, cap, lane);
        }
    } else {
        for (int chunk = t_begin + warp * 32; chunk < t_end; chunk += kSamplerBlock) {
            const int v            = chunk + lane;
            unsigned long long key = 0ull;
            if (v < t_end) {
                const float raw = logits[base + v];
                const float adjusted =
                    penalties ? sampling_adjusted_logit(raw, v, cfg, drafts, col) : raw;
                key = sampling_sort_key(adjusted, v);
            }
            top20 = spec_warp_merge_top20_from32(top20, key, cap, lane);
        }
    }

    __shared__ unsigned long long smem[kSamplerBlock / 32][kSamplerCandidateCap];
    if (lane < kSamplerCandidateCap) smem[warp][lane] = top20;
    __syncthreads();

    if (warp == 0) {
        unsigned long long merged = (lane < kSamplerCandidateCap) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < kSamplerBlock / 32; ++w) {
            const unsigned long long cand = (lane < kSamplerCandidateCap) ? smem[w][lane] : 0ull;
            merged                        = spec_warp_merge_top20(merged, cand, lane);
        }
        if (lane < cap) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, lane)] = merged;
        }
    }
}

__launch_bounds__(kSamplerGroupBlock) __global__ void speculative_sampling_group_finalize_batched_kernel(
    const std::int32_t* drafts_all, std::int32_t drafts_stride,
    const std::int32_t* current_extent_all, const std::int32_t* in_length_all,
    std::int32_t* out_length_all, std::int32_t* anchor_all, std::int32_t* licensed_tokens_all,
    std::int32_t licensed_stride, std::int32_t* licensed_count_all, std::int32_t* accepted_all,
    const SamplingConfig* configs, std::int32_t token_domain, std::int32_t k,
    std::int32_t num_tiles, unsigned char* ws_base, std::size_t ws_stride,
    SamplingWorkspaceLayout layout, const DraftDistribution* draft_dist_all,
    std::int32_t draft_dist_stride, const std::int32_t* draft_kind_all) {
    const int b   = static_cast<int>(blockIdx.z);
    const int col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    int extent    = current_extent_all[b];
    extent        = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }

    SamplingWorkspace workspace = layout.bind(ws_base + static_cast<std::size_t>(b) * ws_stride);
    const SamplingConfig cfg    = configs[b];
    const bool greedy           = !(cfg.temperature > 0.0f);
    const std::int32_t* drafts  = drafts_all + static_cast<std::int64_t>(b) * drafts_stride;
    std::int32_t* licensed_b    = licensed_tokens_all + static_cast<std::int64_t>(b) * licensed_stride;
    const DraftDistribution* draft_dist =
        draft_dist_all != nullptr
            ? (draft_dist_all + static_cast<std::int64_t>(b) * draft_dist_stride)
            : nullptr;
    const std::int32_t* draft_kind = draft_kind_all != nullptr ? &draft_kind_all[b] : nullptr;

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cap  = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerGroupBlock / 32];
        unsigned long long best = 0ull;
        for (int t = tid; t < num_tiles; t += kSamplerGroupBlock) {
            const unsigned long long key =
                workspace.partial_keys[sampling_partial_offset(workspace, col, t, 0)];
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (tid == 0) {
            cand_val[0] = sampling_key_float(best);
            cand_idx[0] = sampling_key_index(best);
        }
        __syncthreads();
    } else {
        unsigned long long top20 = 0ull;
        for (int t = warp; t < num_tiles; t += (kSamplerGroupBlock / 32)) {
            const unsigned long long cand =
                (lane < cap)
                    ? workspace.partial_keys[sampling_partial_offset(workspace, col, t, lane)]
                    : 0ull;
            top20 = spec_warp_merge_top20(top20, cand, lane);
        }
        __shared__ unsigned long long smem[kSamplerGroupBlock / 32][kSamplerCandidateCap];
        if (lane < kSamplerCandidateCap) smem[warp][lane] = top20;
        __syncthreads();
        if (warp == 0) {
            unsigned long long merged = (lane < kSamplerCandidateCap) ? smem[0][lane] : 0ull;
#pragma unroll
            for (int w = 1; w < kSamplerGroupBlock / 32; ++w) {
                const unsigned long long cand =
                    (lane < kSamplerCandidateCap) ? smem[w][lane] : 0ull;
                merged = spec_warp_merge_top20(merged, cand, lane);
            }
            if (lane < cap) {
                cand_val[lane] = sampling_key_float(merged);
                cand_idx[lane] = sampling_key_index(merged);
            }
        }
        __syncthreads();
    }

    if (greedy) {
        if (tid == 0) {
            workspace.dist_idx[sampling_dist_offset(col, 0)] = cand_idx[0];
            workspace.group_done[col]                        = 0;
            __threadfence();
            const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
            if (done_cols == extent + 1) {
                __threadfence();
                int a     = 0;
                int tstar = 0;
                for (int i = 0; i <= extent; ++i) {
                    const int selected = workspace.dist_idx[sampling_dist_offset(i, 0)];
                    if (i < extent && selected == drafts[i]) {
                        a = i + 1;
                        continue;
                    }
                    tstar = selected;
                    break;
                }
                speculative_store_accept_result_from(drafts, k, a, tstar, in_length_all[b],
                                                     &out_length_all[b], &anchor_all[b], licensed_b,
                                                     &licensed_count_all[b], &accepted_all[b], cfg);
                *workspace.speculative_finalize_count = 0;
            }
        }
        return;
    }

    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);

    if (tid == 0) {
        workspace.dist_support[col] = n_support;
        for (int j = 0; j < n_support; ++j) {
            const int off            = sampling_dist_offset(col, j);
            workspace.dist_idx[off]  = cand_idx[j];
            workspace.dist_prob[off] = prob[j];
        }
        workspace.group_done[col] = 0;
        __threadfence();
        const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
        if (done_cols == extent + 1) {
            __threadfence();
            const int L        = in_length_all[b];
            const bool coupled = draft_dist != nullptr && draft_kind != nullptr && *draft_kind != 0;
            int a              = 0;
            int tstar          = 0;
            for (int i = 0; i <= extent; ++i) {
                const int n            = workspace.dist_support[i];
                const int* dist_idx    = workspace.dist_idx + sampling_dist_offset(i, 0);
                const float* dist_prob = workspace.dist_prob + sampling_dist_offset(i, 0);
                if (i < extent) {
                    const int d = drafts[i];
                    float pd    = 0.0f;
                    for (int j = 0; j < n; ++j) {
                        if (dist_idx[j] == d) {
                            pd = dist_prob[j];
                            break;
                        }
                    }
                    const DraftDistribution* q = nullptr;
                    float qd                   = 1.0f;
                    if (coupled) {
                        const DraftDistribution& dd = draft_dist[i];
                        const int q_n = dd.n < kDraftSupport ? dd.n : kDraftSupport;
                        for (int j = 0; j < q_n; ++j) {
                            if (dd.ids[j] == d && dd.probs[j] > 0.0f) {
                                q  = &dd;
                                qd = dd.probs[j];
                                break;
                            }
                        }
                    }
                    const float u =
                        sampling_uniform(cfg.seed, L + i + 1, kSamplePurposeSpeculativeAccept, 0u);
                    if (u * qd < pd) {
                        a = i + 1;
                        continue;
                    }
                    const float ur = sampling_uniform(cfg.seed, L + i + 1,
                                                      kSamplePurposeSpeculativeCorrection, 0u);
                    tstar = q != nullptr
                                ? sampling_pick_residual(dist_idx, dist_prob, n, q->ids, q->probs,
                                                         q->n < kDraftSupport ? q->n : kDraftSupport,
                                                         ur)
                                : sampling_pick_from_support(dist_idx, dist_prob, n, d, ur);
                    break;
                }
                const float u =
                    sampling_uniform(cfg.seed, L + extent + 1, kSamplePurposeSpeculativeBonus, 0u);
                tstar = sampling_pick_from_support(dist_idx, dist_prob, n, -1, u);
            }
            speculative_store_accept_result_from(drafts, k, a, tstar, L, &out_length_all[b],
                                                 &anchor_all[b], licensed_b, &licensed_count_all[b],
                                                 &accepted_all[b], cfg);
            *workspace.speculative_finalize_count = 0;
        }
    }
}

void check_drafts(std::int32_t token_domain, std::int32_t k, const char* what) {
    if (k < 1 || token_domain > dims::kVocab || !sampler_route_ok(token_domain, k + 1)) {
        throw std::invalid_argument(std::string(what) +
                                    ": token_domain must be in (256, 248320] and k in [1, 15]");
    }
}

} // namespace

void speculative_prepare_verify_inputs(const std::int32_t* anchor, const std::int32_t* drafts,
                                       const std::int32_t* base_position,
                                       const std::int32_t* current_extent, std::int32_t k,
                                       std::int32_t* verify_ids, std::int32_t* positions,
                                       cudaStream_t stream) {
    if (k < 1 || k + 1 > 32) {
        throw std::invalid_argument("speculative_prepare_verify_inputs: k must be in [1, 31]");
    }
    speculative_prepare_verify_inputs_kernel<<<1, 32, 0, stream>>>(
        anchor, drafts, base_position, current_extent, verify_ids, positions, k);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t speculative_accept_workspace_bytes(std::int32_t token_domain,
                                               std::int32_t max_drafts) {
    check_drafts(token_domain, max_drafts, "speculative_accept_workspace_bytes");
    return make_sampling_workspace_layout(token_domain, max_drafts + 1).bytes;
}

void speculative_accept(const std::int32_t* target_tokens, const float* logits,
                        const std::int32_t* drafts, const std::int32_t* current_extent,
                        std::int32_t k, std::int32_t token_domain, const SamplingConfig* config,
                        std::int32_t* length, std::int32_t* anchor,
                        std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                        std::int32_t* accepted, void* workspace, std::size_t workspace_bytes,
                        cudaStream_t stream, const DraftDistribution* draft_dist,
                        const std::int32_t* draft_kind) {
    check_drafts(token_domain, k, "speculative_accept");
    const std::int32_t cols              = k + 1;
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, cols);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument("speculative_accept: workspace too small");
    }
    const std::int32_t partial_blocks = sampler_partial_blocks(token_domain);
    const std::int32_t num_tiles      = partial_blocks < 64 ? partial_blocks : 64;
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(num_tiles),
                            static_cast<unsigned int>(cols));
    speculative_sampling_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        logits, drafts, current_extent, config, token_domain, dims::kVocab, k, num_tiles, scratch);
    CUDA_CHECK(cudaGetLastError());
    const dim3 final_grid(1u, static_cast<unsigned int>(cols));
    speculative_sampling_group_finalize_kernel<<<final_grid, kSamplerGroupBlock, 0, stream>>>(
        target_tokens, drafts, current_extent, length, anchor, licensed_tokens, licensed_count,
        accepted, config, token_domain, k, num_tiles, scratch, draft_dist, draft_kind);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t speculative_accept_batched_workspace_bytes(std::int32_t token_domain,
                                                       std::int32_t max_drafts,
                                                       std::int32_t max_batch) {
    check_drafts(token_domain, max_drafts, "speculative_accept_batched_workspace_bytes");
    if (max_batch <= 0) return 0;
    const std::size_t one = make_sampling_workspace_layout(token_domain, max_drafts + 1).bytes;
    const std::size_t aligned = (one + 255u) / 256u * 256u;
    return aligned * static_cast<std::size_t>(max_batch);
}

void speculative_accept_batched(const float* logits, const std::int32_t* drafts,
                                std::int32_t drafts_stride, const std::int32_t* current_extent,
                                std::int32_t batch, std::int32_t k, std::int32_t token_domain,
                                const SamplingConfig* configs, const std::int32_t* in_length,
                                std::int32_t* out_length, std::int32_t* anchor,
                                std::int32_t* licensed_tokens, std::int32_t licensed_stride,
                                std::int32_t* licensed_count, std::int32_t* accepted,
                                void* workspace, std::size_t workspace_bytes, cudaStream_t stream,
                                const DraftDistribution* draft_dist,
                                std::int32_t draft_dist_stride,
                                const std::int32_t* draft_kind) {
    if (batch <= 0) return;
    check_drafts(token_domain, k, "speculative_accept_batched");
    const std::int32_t cols              = k + 1;
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, cols);
    const std::size_t ws_stride          = (layout.bytes + 255u) / 256u * 256u;
    if (workspace_bytes < ws_stride * static_cast<std::size_t>(batch)) {
        throw std::invalid_argument("speculative_accept_batched: workspace too small");
    }
    const std::int32_t partial_blocks = sampler_partial_blocks(token_domain);
    const std::int32_t max_tiles =
        (batch >= 16) ? 8 : ((batch >= 8) ? 16 : ((batch >= 4) ? 32 : 64));
    const std::int32_t num_tiles      = partial_blocks < max_tiles ? partial_blocks : max_tiles;
    auto* ws_base                     = static_cast<unsigned char*>(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(num_tiles), static_cast<unsigned int>(cols),
                            static_cast<unsigned int>(batch));
    speculative_sampling_partial_topk_batched_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        logits, drafts, drafts_stride, current_extent, configs, token_domain, dims::kVocab, k,
        num_tiles, ws_base, ws_stride, layout);
    CUDA_CHECK(cudaGetLastError());
    const dim3 final_grid(1u, static_cast<unsigned int>(cols), static_cast<unsigned int>(batch));
    speculative_sampling_group_finalize_batched_kernel<<<final_grid, kSamplerGroupBlock, 0,
                                                         stream>>>(
        drafts, drafts_stride, current_extent, in_length, out_length, anchor, licensed_tokens,
        licensed_stride, licensed_count, accepted, configs, token_domain, k, num_tiles, ws_base,
        ws_stride, layout, draft_dist, draft_dist_stride, draft_kind);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace qwengine::kernels
