#pragma once

// Decode/verify steps. One CUDA graph per width T (1..8) runs: input refresh, embedding, the 40
// layers (decode or verify pass), final mixer + lm_head, sampling or speculative acceptance, the
// GDN/PLE folds, and (when MTP is enabled) the MTP bridge plus two autoregressive draft steps,
// then stores the step outputs in device-mapped host memory. PLE n-gram rows are staged in
// device-mapped host memory before graph launch (zero host launches inside a step).
#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/host_memory.h"
#include "kernels/head/head.h"
#include "model/runtime.h"
#include "model/step_kernels.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace qwengine::model {

struct StepResult {
  int32_t licensed[kStepMaxTokens] = {};
  int32_t count = 0;     // licensed tokens (accepted + 1)
  int32_t accepted = 0;  // accepted drafts
  int32_t mtp_drafts[kStepMaxTokens] = {};
  int32_t mtp_count = 0;  // valid drafts; zero when drafting would exceed the context
  float target_gap[kStepMaxTokens] = {};  // populated only with logit diagnostics enabled
  double seconds = 0;    // launch -> outputs available
  [[nodiscard]] std::span<const int32_t> tokens() const { return {licensed, std::size_t(count)}; }
};

struct BatchStepInput {
  int32_t slot = 0;
  int32_t anchor = 0;
  std::span<const int32_t> drafts;
  bool mtp_drafts = false;
};

// Adaptive DFlash2 verify/draft width W(B) for continuous batching (overridable via
// QWENGINE_BATCH_W=2..8 for tuning; B <= 1 always returns kStepMaxTokens).
int32_t batch_verify_width(int32_t B);

class StepRunner {
 public:
  StepRunner(ModelRuntime& rt, bool use_graphs, bool mtp, bool logit_diagnostics = false,
             bool dflash = false);
  StepRunner(const StepRunner&) = delete;
  StepRunner& operator=(const StepRunner&) = delete;

  [[nodiscard]] bool mtp() const noexcept { return mtp_; }
  [[nodiscard]] bool dflash() const noexcept { return dflash_; }

  // Sampling parameters for the request in `slot`; resets that slot's generated-token counts.
  void set_sampling(const kernels::SamplingConfig& config, int32_t slot = 0);

  // After a prefill in `slot`: logits of the last prefilled row, sample the first generated token,
  // and (MTP/DFlash2) draft. `length` = committed tokens (= prompt length).
  StepResult first_token(int32_t length, int32_t slot = 0);

  // Single-sequence decode (k = 0) or verify step in `slot` (fast B=1 CUDA graph path).
  StepResult step(int32_t anchor, std::span<const int32_t> drafts, bool mtp_drafts = false,
                  int32_t slot = 0);

  // Continuous-batching step for B in [1..max_batch] concurrent sequences with uniform width
  // W in [1..kStepMaxTokens]. For B == 1 delegates to fast `step()`.
  std::vector<StepResult> step_batch(std::span<const BatchStepInput> inputs, int32_t width,
                                     bool draft);

  // Pre-captures and uploads CUDA graphs for B=1..max_batch so first bursts have zero capture stall.
  void warmup_graphs();

  // Drops captured graphs (e.g. after the KV/state buffers were reallocated).
  void reset_graphs();

 private:
  void enqueue_step(int32_t T, cudaStream_t s, bool draft, bool raw_greedy);
  void enqueue_step_batch(int32_t B, int32_t W, cudaStream_t s, bool draft);
  void enqueue_mtp(int32_t T, const float* x_src, cudaStream_t s, bool transition_done,
                   bool raw_greedy);
  void draft_tokens(int32_t rows, const int32_t* positions, int32_t overlay_len,
                    kernels::DraftDistribution* dist, cudaStream_t s);
  void draft_and_advance(const int32_t* position, int32_t slot, kernels::DraftDistribution* dist,
                         const float* src_hidden, float* dst_hidden, cudaStream_t s,
                         bool raw_greedy);
  StepResult finish(double seconds, bool draft, int32_t slot);

  ModelRuntime& rt_;
  bool use_graphs_;
  bool mtp_;
  bool dflash_;
  bool logit_diagnostics_;
  int32_t max_batch_ = 1;
  int32_t bg_fold_ctas_ = 128;
  DeviceBuffer dev_;
  MappedHostBuffer host_;  // StepInDev, StepOutDev, BatchStepInDev, BatchStepOutDev
  StepInDev* in_dev_ = nullptr;
  StepOutDev* out_dev_ = nullptr;
  BatchStepInDev* bin_dev_ = nullptr;
  BatchStepOutDev* bout_dev_ = nullptr;
  StepScratch* scratch_ = nullptr;
  StepDraftDists* dists_ = nullptr;
  kernels::DraftDistribution* slot_dists_ = nullptr;    // [max_batch * 8]
  kernels::DraftDistribution* active_dists_ = nullptr;  // [max_batch * 8]
  int32_t* token_counts_ = nullptr;                     // [max_batch][kVocab]
  float* x_ar_ = nullptr;
  StepInDev* in_host_ = nullptr;
  StepOutDev* out_host_ = nullptr;
  BatchStepInDev* bin_host_ = nullptr;
  BatchStepOutDev* bout_host_ = nullptr;
  const StepInDev* in_mapped_ = nullptr;
  StepOutDev* out_mapped_ = nullptr;
  const BatchStepInDev* bin_mapped_ = nullptr;
  BatchStepOutDev* bout_mapped_ = nullptr;
  std::array<kernels::SamplingConfig, kMaxBatch> slot_configs_{};
  std::array<bool, kMaxBatch> slot_raw_greedy_{};
  std::array<std::array<int32_t, kStepMaxTokens>, kMaxBatch> last_mtp_{};
  std::array<int32_t, kMaxBatch> last_mtp_count_{};
  std::array<std::unique_ptr<DecodeGraphExecutable>, kStepMaxTokens + 1> graphs_greedy_{};
  std::array<std::unique_ptr<DecodeGraphExecutable>, kStepMaxTokens + 1> graphs_sampled_{};
  std::array<std::array<std::unique_ptr<DecodeGraphExecutable>, kMaxBatch + 1>,
             kStepMaxTokens + 1>
      graphs_batch_{};
};

}  // namespace qwengine::model
