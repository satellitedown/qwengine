#pragma once

// Small device-side glue for decode/verify steps: round transition after acceptance, selection of
// the accepted column's MTP state, and single-token step bookkeeping.
#include "core/model_dims.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwengine::model {

inline constexpr int32_t kStepMaxTokens  = dims::kMaxStepTokens;
inline constexpr int32_t kMtpDrafts      = 3;
inline constexpr int32_t kMaxBatch       = 32;
inline constexpr int32_t kMaxBatchTokens = kMaxBatch * kStepMaxTokens;

// Device-resident step inputs, refreshed from device-mapped host memory at the start of every graph.
struct alignas(16) StepInDev {
  int32_t tokens[kStepMaxTokens];     // [anchor, d1..dk]
  int32_t positions[kStepMaxTokens];  // base + j
  int32_t drafts[kStepMaxTokens];     // d1..dk (tokens[1..k])
  int32_t k;                          // drafts in this step (T = k + 1)
  int32_t length;                     // committed length (RNG position base)
  uint32_t seq;                       // exchange sequence number
  int32_t draft_kind;                 // 1: drafts are the previous step's MTP/DFlash drafts d1..dk
  int32_t ple_history[2];             // [prev1, prev2] for VRAM-resident GPU PLE gather
  int32_t slot;                       // active state slot [0 .. max_batch - 1]
  int32_t pad0;                       // keep alignment multiple of 16 bytes
  kernels::GdnStepControl gdn_ctrl;   // {slot, slot, 0, 0}; commit updated by verify accept
  kernels::SamplingConfig sampling;   // active slot's sampling config + token_counts pointer
};

// Device-resident batched step inputs (B in [2..kMaxBatch], uniform stride W in {1..8}).
struct alignas(16) BatchStepInDev {
  int32_t tokens[kMaxBatchTokens];                // [B][W]
  int32_t positions[kMaxBatchTokens];             // [B][W]
  int32_t pos0[kMaxBatch];                        // [B] positions[b * W]
  int32_t drafts[kMaxBatch][kStepMaxTokens];      // [B][k]
  int32_t k[kMaxBatch];                           // [B] live draft count per sequence
  int32_t length[kMaxBatch];                      // [B] committed length before step
  uint32_t seq[kMaxBatch];                        // [B] RNG draw sequence number
  int32_t draft_kind[kMaxBatch];                  // [B] 1 if drafts match slot_dists_[slot]
  int32_t ple_history[kMaxBatch * 2];             // [B][2]
  int32_t slots[kMaxBatch];                       // [B] state slot id per batch item
  kernels::GdnStepControl gdn_ctrl[kMaxBatch];    // [B] {slot, slot, 0, 0}
  kernels::SamplingConfig sampling[kMaxBatch];    // [B] per-slot sampling config
};

struct alignas(16) BatchStepOutDev {
  int32_t licensed[kMaxBatch][kStepMaxTokens];    // [B][W]
  int32_t licensed_count[kMaxBatch];              // [B] accepted + 1
  int32_t accepted[kMaxBatch];                    // [B]
  int32_t anchor[kMaxBatch];                      // [B] last licensed token
  int32_t length[kMaxBatch];                      // [B] updated length
  int32_t mtp_drafts[kMaxBatch * 7];              // [B][7] next DFlash2 drafts (stride 7)
  int32_t target[kMaxBatch][kStepMaxTokens];      // [B][W] per-column argmax
};

// Device-resident step outputs, stored to device-mapped host memory at the end of every graph.
struct alignas(16) StepOutDev {
  int32_t licensed[kStepMaxTokens];  // accepted drafts then the correction/bonus token
  int32_t licensed_count;            // accepted + 1
  int32_t accepted;
  int32_t anchor;                    // last licensed token (next step's anchor)
  int32_t length;
  int32_t mtp_drafts[kStepMaxTokens];  // next model drafts (3 for MTP, 7 for DFlash2)
  int32_t target[kStepMaxTokens];    // per-column argmax of the verify logits (diagnostics)
  float target_gap[kStepMaxTokens];  // optional diagnostics: top-1 minus top-2 before MTP
};

// Device scratch of the step (MTP bridge/AR bookkeeping).
struct alignas(16) StepScratch {
  int32_t alignment_ids[kStepMaxTokens];  // MTP bridge input tokens
  int32_t mtp_token[kStepMaxTokens];      // per-column MTP draft
  int32_t ar_positions[4];
  int32_t ar_token[4];
  int32_t bridge_pos;                     // in->positions[0] + out->accepted
  int32_t accept_done;                    // fused greedy verify column barrier (reset to 0)
  int32_t argmax_done[kStepMaxTokens];    // fused greedy argmax CTA barrier (reset to 0)
  unsigned long long argmax_key[kStepMaxTokens];  // fused greedy argmax winning key (reset to 0)
};

// Device-resident distributions the MTP drafts were drawn from. next[i] belongs to
// out.mtp_drafts[i] and is read by the following step's acceptance; bridge[c] is the bridge
// column c's (the column of the accepted count becomes next[0]).
struct alignas(16) StepDraftDists {
  kernels::DraftDistribution bridge[kStepMaxTokens];
  kernels::DraftDistribution next[kStepMaxTokens];
};

// dst <- src, `bytes` a multiple of 16: step inputs/outputs between device memory and
// device-mapped host memory. A kernel moves them, not a memcpy: copy engines serve the expert-swap
// transfers, behind which a small upload waits 30-50 µs.
void step_copy(void* dst, const void* src, std::size_t bytes, cudaStream_t s);

// T = 1 bookkeeping after sample(): licensed = {sampled}, count 1, accepted 0, anchor = sampled,
// length += 1.
void step_finish_single(const StepInDev* in, StepOutDev* out, cudaStream_t s);

// Optional verification diagnostics. No launch on the production path.
void step_logit_gaps(const float* logits, int32_t rows, StepOutDev* out, cudaStream_t s);

// After speculative_accept (verify, T = k + 1): GDN fold commit count = accepted + 1.
void step_set_gdn_commit(const StepOutDev* out, kernels::GdnStepControl* control, cudaStream_t s);

// Deferred GDN fold bookkeeping (double-buffered in-register fold on the next step).
void step_set_gdn_pending(const StepOutDev* out, const int32_t* slot,
                          kernels::GdnPendingFold* pending, cudaStream_t s);
void step_clear_gdn_pending(const int32_t* slot, kernels::GdnPendingFold* pending, cudaStream_t s);
void step_batch_set_gdn_pending(const BatchStepOutDev* out, const int32_t* slots,
                                kernels::GdnPendingFold* pending, int32_t B, cudaStream_t s);
void step_batch_clear_gdn_pending(const int32_t* slots, kernels::GdnPendingFold* pending, int32_t B,
                                  cudaStream_t s);

// Batched W = 1 bookkeeping after sample() for B sequences.
void step_batch_finish_single(const BatchStepInDev* in, BatchStepOutDev* out, int32_t B,
                              cudaStream_t s);

// Batched verify GDN commit count: controls[b].commit = out->accepted[b] + 1 for b < B.
void step_batch_set_gdn_commits(const BatchStepOutDev* out, kernels::GdnStepControl* controls,
                                int32_t B, cudaStream_t s);

// Gather/scatter per-slot DraftDistribution arrays (stride `per_slot` per slot/batch item).
void step_gather_dists(const kernels::DraftDistribution* slot_dists, const int32_t* slots,
                       int32_t B, int32_t per_slot, kernels::DraftDistribution* active_dists,
                       cudaStream_t s);
void step_scatter_dists(const kernels::DraftDistribution* active_dists, const int32_t* slots,
                        int32_t B, int32_t per_slot, kernels::DraftDistribution* slot_dists,
                        cudaStream_t s);

// MTP round transition: alignment_ids[j] = j < A ? in.tokens[j+1] : out.anchor (j < T);
// ar_positions[i] = in.positions[0] + A + 1 + i.
void step_mtp_transition(const StepInDev* in, const StepOutDev* out, int32_t T,
                         StepScratch* scratch, cudaStream_t s);

// dst[0] = src[A] for an FP32 [T][8192] stream tensor (A = out->accepted).
void step_select_hidden(const float* src, const StepOutDev* out, float* dst, cudaStream_t s);

// Select accepted row A of MTP QSA state (X_mtp -> x_ar, plus q/qkv/q_idx/inj row A -> row 0)
// so MTP indexer_score_topk, qsa_attention, and w.o run at T = 1 instead of T = 4.
void step_select_mtp_qsa(__nv_bfloat16* q, __nv_bfloat16* qkv, __nv_bfloat16* q_idx, float* inj,
                         const float* x_mtp, const StepOutDev* out, float* x_ar, cudaStream_t s);

// Record MTP draft slot `slot` (0..kMtpDrafts-1): out->mtp_drafts[slot] = scratch->ar_token[slot] =
// scratch->mtp_token[0]. When dst != nullptr and src != nullptr, also copies src row 0 -> dst.
void step_ar_advance(const float* src, float* dst, StepOutDev* out, StepScratch* scratch,
                     int32_t slot, cudaStream_t s);

// Fused raw-greedy (temperature <= 0, no penalties) T=1 argmax + finish_single (+ optional MTP
// transition) in one vectorized float4 launch (replaces 2-launch sample + finish_single + mtp_trans).
void step_greedy_decode_1(const float* logits, int32_t vocab, const StepInDev* in, StepOutDev* out,
                          StepScratch* scratch, const kernels::SamplingConfig* config,
                          bool do_mtp_transition, cudaStream_t s);

// Fused raw-greedy verify argmax + greedy accept + length + GDN commit (+ optional MTP transition)
// in one vectorized float4 launch (replaces memset + argmax + memcpy + 2-launch accept + commit + trans).
void step_greedy_verify_accept(const float* logits, int32_t T, int32_t vocab, const StepInDev* in,
                               StepOutDev* out, StepScratch* scratch,
                               kernels::GdnStepControl* gdn_control,
                               const kernels::SamplingConfig* config, bool do_mtp_transition,
                               cudaStream_t s);

// Fused raw-greedy draft argmax + optional hidden copy (src -> dst) + ar_advance in one launch
// (replaces 2-launch sample_drafts + step_ar_advance).
void step_greedy_draft_advance(const float* logits, int32_t vocab, const int32_t* id_map,
                               const float* src_hidden, float* dst_hidden, StepOutDev* out,
                               StepScratch* scratch, kernels::DraftDistribution* dist,
                               int32_t slot, cudaStream_t s);

// Draft head construction: dst row i = src row vocab[i] (FP8 codes of k bytes + BF16 scale).
void gather_fp8_rows(const uint8_t* src_codes, const __nv_bfloat16* src_scales, const int32_t* vocab,
                     int32_t rows, int32_t k, uint8_t* dst_codes, __nv_bfloat16* dst_scales,
                     cudaStream_t s);

// Runtime directional ablation (rank-1 or rank-2 when dir2/weight2 non-null) on a 4-stream GR delta:
//   X[t][s] += delta[t][s] - (*w1) * dot(d1, delta) * d1 - (*w2) * dot(d2, delta) * d2
void step_ablate_delta_add(float* X, const float* delta, const float* dir, const float* weight,
                           int32_t T, cudaStream_t s, const float* dir2 = nullptr,
                           const float* weight2 = nullptr);

// Exact FP32 log-softmax top-K extraction per row (out_vals FP32 [rows][K], out_ids I32 [rows][K]).
void step_log_softmax_topk(const float* logits, int32_t rows, int32_t vocab, int32_t K,
                           float* out_vals, int32_t* out_ids, cudaStream_t s);

// Exact FP32 log-softmax gathered at ref_ids [rows][K] plus row argmax [rows].
void step_log_softmax_gather(const float* logits, int32_t rows, int32_t vocab,
                             const int32_t* ref_ids, int32_t K, float* out_logprobs,
                             int32_t* out_argmax, cudaStream_t s);

}  // namespace qwengine::model
