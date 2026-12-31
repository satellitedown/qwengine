// Modified for qwengine from cinference:src/ops/kernel/speculative_round.cuh @ 383e5db. See NOTICE.
// (Also merges cinference:src/ops/launcher/speculative_round.cu.)
//
// Single-request chain verification over FP32 logits [k+1][248320]. Trees, sparse proposals,
// KV compaction and batch > 1 are not part of qwengine.

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/pdl.cuh"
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
speculative_store_accept_result(const std::int32_t* drafts, std::int32_t k,
                                std::int32_t accepted_count, std::int32_t terminal_token,
                                const std::int32_t* in_length, std::int32_t* length,
                                std::int32_t* anchor, std::int32_t* licensed_tokens,
                                std::int32_t* licensed_count, std::int32_t* accepted,
                                std::int32_t* commit_out, const SamplingConfig& config) {
    for (int i = 0; i <= k; ++i) { licensed_tokens[i] = 0; }
    for (int i = 0; i < accepted_count; ++i) { licensed_tokens[i] = drafts[i]; }
    licensed_tokens[accepted_count] = terminal_token;

    const int produced = accepted_count + 1;
    *licensed_count    = produced;
    *accepted          = accepted_count;
    *anchor            = terminal_token;
    *length            = (in_length != nullptr ? *in_length : *length) + produced;
    if (commit_out != nullptr) { *commit_out = produced; }
    if (config.token_counts != nullptr) {
        for (int i = 0; i < produced; ++i) { atomicAdd(&config.token_counts[licensed_tokens[i]], 1); }
    }
}

// Per (tile, column): float4 threshold-filtered exact warp-bitonic top-`cap` (cap <= 20) over
// penalty-adjusted column logits. Uses <= 1 wave across columns & PDL overlap with lm_head.
__launch_bounds__(kSamplerBlock) __global__ void speculative_sampling_partial_topk_kernel(
    const float* logits, const std::int32_t* drafts, const std::int32_t* current_extent,
    const SamplingConfig* config, std::int32_t token_domain, std::int32_t physical_rows,
    std::int32_t k, std::int32_t num_tiles, SamplingWorkspace workspace) {
    const int col  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    int extent     = *current_extent;
    extent         = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) {
        pdl_wait();
        return;
    }
    const SamplingConfig cfg = *config;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    const bool relaxed       = cfg.spec_relaxed_tau > 0.0f;
    if (greedy && !penalties && !relaxed) {
        pdl_wait();
        return;
    }

    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int cap           = (greedy && !relaxed) ? 1 : sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base = static_cast<std::int64_t>(col) * physical_rows;
    const int tile_len      = ((token_domain + num_tiles - 1) / num_tiles + 3) & ~3;
    const int t_begin       = tile * tile_len;
    const int t_end         = min(token_domain, t_begin + tile_len);

    pdl_wait();
    const float* row = pdl_coherent(logits) + base;
    if (tile == 0 && threadIdx.x == 0) {
        workspace.group_done[col] = 0;
        if (col == 0) { *workspace.speculative_finalize_count = 0; }
    }

    if (greedy && !relaxed) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        for (int v = t_begin + static_cast<int>(threadIdx.x); v < t_end; v += kSamplerBlock) {
            const float raw      = row[v];
            const float adjusted = sampling_adjusted_logit(raw, v, cfg, drafts, col);
            const unsigned long long key = sampling_sort_key(adjusted, v);
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        pdl_trigger();
        if (threadIdx.x == 0) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, 0)] = best;
        }
        return;
    }

    auto adjust_fn = [&](float raw, int v) -> float {
        return penalties ? sampling_adjusted_logit(raw, v, cfg, drafts, col) : raw;
    };
    unsigned long long merged = 0ull;
    if (!sampling_tile_top20_fast(row, t_begin, t_end, cap, static_cast<int>(threadIdx.x), warp,
                                  lane, penalties, adjust_fn, merged)) {
        const bool allow_prefilter =
            !penalties || (cfg.presence_penalty >= 0.0f && cfg.frequency_penalty >= 0.0f);
        const unsigned long long top20 = sampling_scan_tile_top20<kSamplerBlock>(
            row, t_begin, t_end, cap, warp, lane, allow_prefilter, adjust_fn);
        __shared__ unsigned long long smem[kSamplerBlock / 32][kSamplerCandidateCap];
        merged = sampling_block_merge_top20<kSamplerBlock / 32>(top20, cap, warp, lane, smem);
    }
    pdl_trigger();
    if (warp == 0 && lane < cap) {
        workspace.partial_keys[sampling_partial_offset(workspace, col, tile, lane)] = merged;
    }
}

// One CTA per column merges all `num_tiles` tile top-20 lists via warp bitonic sort,
// normalizes the truncated target distribution, and the last column to finish runs sequential
// accept/commit.
__launch_bounds__(kSamplerGroupBlock) __global__ void speculative_sampling_group_finalize_kernel(
    const std::int32_t* target_tokens, const std::int32_t* drafts,
    const std::int32_t* current_extent, const std::int32_t* in_length, std::int32_t* length,
    std::int32_t* anchor, std::int32_t* licensed_tokens, std::int32_t* licensed_count,
    std::int32_t* accepted, std::int32_t* commit_out, const SamplingConfig* config,
    std::int32_t token_domain, std::int32_t k, std::int32_t num_tiles,
    SamplingWorkspace workspace, const DraftDistribution* draft_dist,
    const std::int32_t* draft_kind) {
    const int col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    int extent    = *current_extent;
    extent        = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) {
        pdl_wait();
        return;
    }
    const SamplingConfig cfg = *config;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    const bool relaxed       = cfg.spec_relaxed_tau > 0.0f;

    pdl_wait();
    const unsigned long long* partial_keys = pdl_coherent(workspace.partial_keys);

    if (greedy && !penalties && !relaxed) {
        pdl_trigger();
        if (tid == 0 && col == 0) {
            const std::int32_t* targets = pdl_coherent(target_tokens);
            int a = 0;
            while (a < extent && targets[a] == drafts[a]) { ++a; }
            speculative_store_accept_result(drafts, k, a, targets[a], in_length, length, anchor,
                                            licensed_tokens, licensed_count, accepted, commit_out,
                                            cfg);
        }
        return;
    }

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cap  = (greedy && !relaxed) ? 1 : sampling_candidate_cap(cfg, token_domain);

    if (greedy && !relaxed) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerGroupBlock / 32];
        unsigned long long best = 0ull;
        for (int t = tid; t < num_tiles; t += kSamplerGroupBlock) {
            const unsigned long long key =
                partial_keys[sampling_partial_offset(workspace, col, t, 0)];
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
                (lane < cap) ? partial_keys[sampling_partial_offset(workspace, col, t, lane)]
                             : 0ull;
            top20 = sampling_warp_merge_top20(top20, cand, cap, lane);
        }
        __shared__ unsigned long long smem[kSamplerGroupBlock / 32][kSamplerCandidateCap];
        const unsigned long long merged =
            sampling_block_merge_top20<kSamplerGroupBlock / 32>(top20, cap, warp, lane, smem);
        if (warp == 0 && lane < cap) {
            cand_val[lane] = sampling_key_float(merged);
            cand_idx[lane] = sampling_key_index(merged);
        }
        __syncthreads();
    }
    pdl_trigger();

    if (greedy && !relaxed) {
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
                speculative_store_accept_result(drafts, k, a, tstar, in_length, length, anchor,
                                                licensed_tokens, licensed_count, accepted,
                                                commit_out, cfg);
                *workspace.speculative_finalize_count = 0;
            }
        }
        return;
    }

    SamplingConfig norm_cfg = cfg;
    if (greedy) {
        norm_cfg.temperature = 1.0f;
        norm_cfg.top_p       = 1.0f;
        norm_cfg.min_p       = 0.0f;
    }
    sampling_normalize_support(norm_cfg, cand_val, cand_idx, prob, &n_support, cap);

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
            const int L        = in_length != nullptr ? *in_length : *length;
            const bool coupled = draft_dist != nullptr && draft_kind != nullptr && *draft_kind != 0;
            int a              = 0;
            int tstar          = 0;
            if (greedy) {
                // FLy entropy-gated relaxed greedy verification: exact argmax whenever
                // H(p_i) < spec_relaxed_entropy; on high-entropy positions, accept an in-support
                // draft whose target probability is within exp(-tau) of top-1 (logit gap <= tau).
                const float ratio_min = expf(-cfg.spec_relaxed_tau);
                for (int i = 0; i <= extent; ++i) {
                    const int n            = workspace.dist_support[i];
                    const int* dist_idx    = workspace.dist_idx + sampling_dist_offset(i, 0);
                    const float* dist_prob = workspace.dist_prob + sampling_dist_offset(i, 0);
                    if (i < extent) {
                        const int d = drafts[i];
                        if (d == dist_idx[0]) {
                            a = i + 1;
                            continue;
                        }
                        float H = 0.0f;
                        for (int j = 0; j < n; ++j) {
                            const float pj = dist_prob[j];
                            if (pj > 1e-12f) H -= pj * __logf(pj);
                        }
                        if (H >= cfg.spec_relaxed_entropy) {
                            float pd = 0.0f;
                            for (int j = 0; j < n; ++j) {
                                if (dist_idx[j] == d) {
                                    pd = dist_prob[j];
                                    break;
                                }
                            }
                            if (pd > 0.0f && pd >= dist_prob[0] * ratio_min) {
                                a = i + 1;
                                continue;
                            }
                        }
                        tstar = dist_idx[0];
                        break;
                    }
                    tstar = dist_idx[0];
                }
            } else {
                const float relax_boost = relaxed ? expf(cfg.spec_relaxed_tau) : 1.0f;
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
                        // q(d) of the distribution the draft was drawn from; one-hot (q(d) = 1)
                        // for a fixed draft, or when the stored distribution does not hold the
                        // draft.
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
                        float accept_scale = 1.0f;
                        if (relaxed && pd > 0.0f) {
                            float H = 0.0f;
                            for (int j = 0; j < n; ++j) {
                                const float pj = dist_prob[j];
                                if (pj > 1e-12f) H -= pj * __logf(pj);
                            }
                            if (H >= cfg.spec_relaxed_entropy) {
                                accept_scale = relax_boost;
                            }
                        }
                        const float u = sampling_uniform(cfg.seed, L + i + 1,
                                                         kSamplePurposeSpeculativeAccept, 0u);
                        if (u * qd < pd * accept_scale) {
                            a = i + 1;
                            continue;
                        }
                        const float ur = sampling_uniform(cfg.seed, L + i + 1,
                                                          kSamplePurposeSpeculativeCorrection, 0u);
                        tstar = q != nullptr
                                    ? sampling_pick_residual(
                                          dist_idx, dist_prob, n, q->ids, q->probs,
                                          q->n < kDraftSupport ? q->n : kDraftSupport, ur)
                                    : sampling_pick_from_support(dist_idx, dist_prob, n, d, ur);
                        break;
                    }
                    const float u = sampling_uniform(cfg.seed, L + extent + 1,
                                                     kSamplePurposeSpeculativeBonus, 0u);
                    tstar = sampling_pick_from_support(dist_idx, dist_prob, n, -1, u);
                }
            }
            speculative_store_accept_result(drafts, k, a, tstar, in_length, length, anchor,
                                            licensed_tokens, licensed_count, accepted, commit_out,
                                            cfg);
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
                        const std::int32_t* draft_kind, const std::int32_t* in_length,
                        std::int32_t* commit_out) {
    check_drafts(token_domain, k, "speculative_accept");
    const std::int32_t cols              = k + 1;
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, cols);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument("speculative_accept: workspace too small");
    }
    const std::int32_t num_tiles    = sampler_num_tiles(token_domain, cols);
    const SamplingWorkspace scratch = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(num_tiles),
                            static_cast<unsigned int>(cols));
    CUDA_CHECK(pdl_launch(speculative_sampling_partial_topk_kernel, partial_grid,
                          dim3(kSamplerBlock), 0, stream, logits, drafts, current_extent, config,
                          token_domain, dims::kVocab, k, num_tiles, scratch));
    const dim3 final_grid(1u, static_cast<unsigned int>(cols));
    CUDA_CHECK(pdl_launch(speculative_sampling_group_finalize_kernel, final_grid,
                          dim3(kSamplerGroupBlock), 0, stream, target_tokens, drafts,
                          current_extent, in_length, length, anchor, licensed_tokens,
                          licensed_count, accepted, commit_out, config, token_domain, k, num_tiles,
                          scratch, draft_dist, draft_kind));
}

} // namespace qwengine::kernels
