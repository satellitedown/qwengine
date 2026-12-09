#pragma once

// Persistent per-sequence device state: GDN recurrent/conv state and verify records, the QSA
// paged KV caches and indexer state (12 main layers + the MTP layer), and the PLE conv state.
#include "core/arena.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/qsa/qsa.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwengine::model {

// QSA cache index: main QSA layers 0..9 (layer / 4), MTP = 10.
inline constexpr int32_t kQsaCaches = 11;
inline constexpr int32_t kMtpCache = 10;

struct StateOptions {
  int32_t max_context = 131072;    // max tokens per sequence (rounded up to 64-token pages)
  int32_t kv_pool_tokens = 0;      // shared paged KV pool capacity (0 => max_context)
  int32_t max_batch = 1;           // concurrent active sequence slots (1..8)
  kernels::QsaKvFormat kv_format = kernels::QsaKvFormat::K8V8;
  bool has_mtp = true;
  bool has_dflash = false;
  int32_t loop_passes = 1;       // recurrent core passes (1 = no looping)
  int32_t loop_core_start = 12;  // inclusive
  int32_t loop_core_end = 28;    // exclusive
};

struct QsaLayerState {
  kernels::QsaKvCache kv;
  __nv_bfloat16* ring = nullptr;        // [max_batch][16][128]
  __nv_bfloat16* block_keys = nullptr;  // [kv_pool_capacity / 4][128]
};

// A position-major plane of the state: tokens < n occupy its first
// ceil(n / 64) * 64 * bytes_per_token bytes.
struct PositionRegion {
  std::size_t offset = 0;  // from the start of the state allocation
  std::size_t bytes = 0;
  std::size_t bytes_per_token = 0;
};

class ModelState {
 public:
  static std::size_t device_bytes(const StateOptions& options);
  // Every KV plane and indexer block-key array (address order).
  static std::vector<PositionRegion> position_regions(const StateOptions& options);

  // `memory`: device_bytes(options) zero-filled, 256-byte aligned device bytes owned by the caller;
  // null allocates them.
  explicit ModelState(const StateOptions& options, void* memory = nullptr);
  ModelState(const ModelState&) = delete;
  ModelState& operator=(const ModelState&) = delete;

  // New sequence (slot 0) or specific active slot: zeroes recurrent/conv/ring state for that slot
  // and initializes gdn_controls[slot] = {slot, slot, 0, 0}.
  void reset(cudaStream_t stream);
  void reset_slot(int32_t slot, cudaStream_t stream);

  [[nodiscard]] int32_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] int32_t kv_pool_capacity() const noexcept { return kv_pool_capacity_; }
  [[nodiscard]] int32_t total_pages() const noexcept {
    return kv_pool_capacity_ / kernels::kQsaKvPageTokens;
  }
  [[nodiscard]] int32_t max_pages_per_seq() const noexcept {
    return capacity_ / kernels::kQsaKvPageTokens;
  }
  [[nodiscard]] int32_t max_batch() const noexcept { return options_.max_batch; }
  [[nodiscard]] int32_t max_blocks() const noexcept { return capacity_ / 4; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] kernels::QsaKvFormat kv_format() const noexcept { return options_.kv_format; }

  // Device logical->physical page table [max_batch][max_pages_per_seq].
  [[nodiscard]] int32_t* page_tables() const noexcept { return page_tables_; }
  [[nodiscard]] int32_t* page_table_for(int32_t slot) const {
    return page_tables_ + static_cast<std::size_t>(slot) * std::size_t(max_pages_per_seq());
  }
  void upload_page_table(int32_t slot, const int32_t* host_pages, int32_t count,
                         cudaStream_t stream);
  void copy_physical_page(int32_t src_page, int32_t dst_page, cudaStream_t stream);
  [[nodiscard]] kernels::QsaPageTable qsa_page_table(const int32_t* slots_dev = nullptr,
                                                     int32_t width = 0) const noexcept {
    if (options_.max_batch <= 1 && kv_pool_capacity_ == capacity_) return {};
    return kernels::QsaPageTable{page_tables_, max_pages_per_seq(), slots_dev, width};
  }

  // GDN: one `max_batch`-slot state pool + verify record buffer per recurrent loop pass.
  [[nodiscard]] int32_t num_loop_passes() const noexcept { return loop_passes_; }
  [[nodiscard]] const kernels::GdnStatePool& gdn_pool(int32_t pass = 0) const {
    return gdn_pools_.at(std::size_t(pass));
  }
  [[nodiscard]] const kernels::GdnRecords& gdn_records(int32_t pass = 0) const {
    return gdn_records_.at(std::size_t(pass));
  }
  [[nodiscard]] kernels::GdnStepControl* gdn_control(int32_t slot = 0) const noexcept {
    return gdn_control_ + slot;
  }
  [[nodiscard]] float* gdn_recurrent(int32_t gdn_layer, int32_t pass = 0, int32_t slot = 0) const;
  [[nodiscard]] __nv_bfloat16* gdn_conv(int32_t gdn_layer, int32_t pass = 0,
                                        int32_t slot = 0) const;

  [[nodiscard]] int32_t qsa_cache_index(int32_t layer, int32_t pass = 0) const;
  [[nodiscard]] const QsaLayerState& qsa(int32_t cache) const { return qsa_.at(std::size_t(cache)); }
  [[nodiscard]] __nv_bfloat16* qsa_ring(int32_t cache, int32_t slot = 0) const {
    return qsa_.at(std::size_t(cache)).ring + static_cast<std::size_t>(slot) * 16 * 128;
  }

  // PLE conv state bf16 [max_batch][9][8192] (oldest first).
  [[nodiscard]] __nv_bfloat16* ple_conv_state(int32_t slot = 0) const noexcept {
    return ple_state_ + static_cast<std::size_t>(slot) * dims::kPleConvState * dims::kStreamHidden;
  }

  // DFlash2 sliding-window KV ring buffers (BF16 [max_batch][ring_cap][256] per layer).
  [[nodiscard]] bool has_dflash() const noexcept { return options_.has_dflash; }
  [[nodiscard]] __nv_bfloat16* dflash_k_ring(int32_t layer, int32_t slot = 0) const {
    return dflash_k_.at(std::size_t(layer)) +
           static_cast<std::size_t>(slot) * kernels::kDflashRingCapacity * kernels::kDflashKvDim;
  }
  [[nodiscard]] __nv_bfloat16* dflash_v_ring(int32_t layer, int32_t slot = 0) const {
    return dflash_v_.at(std::size_t(layer)) +
           static_cast<std::size_t>(slot) * kernels::kDflashRingCapacity * kernels::kDflashKvDim;
  }

  // Raw device regions for session snapshots: (pointer, bytes) of everything that is not
  // position-addressed (GDN state image, PLE state, indexer rings, DFlash2 KV ring) for `slot`.
  struct Region {
    void* data;
    std::size_t bytes;
  };
  [[nodiscard]] std::vector<Region> snapshot_regions(int32_t slot = 0) const;

 private:
  StateOptions options_;
  int32_t capacity_ = 0;
  int32_t kv_pool_capacity_ = 0;
  int32_t loop_passes_ = 1;
  int32_t base_qsa_caches_ = kQsaCaches;
  int32_t core_qsa_first_ = 0;
  int32_t core_qsa_count_ = 0;
  int32_t num_qsa_caches_ = kQsaCaches;
  DeviceBuffer buffer_;  // when the state owns its memory
  unsigned char* base_ = nullptr;
  std::size_t bytes_ = 0;
  std::vector<kernels::GdnStatePool> gdn_pools_;
  std::vector<kernels::GdnRecords> gdn_records_;
  kernels::GdnStepControl* gdn_control_ = nullptr;
  int32_t* page_tables_ = nullptr;
  std::vector<QsaLayerState> qsa_;
  __nv_bfloat16* ple_state_ = nullptr;
  std::array<__nv_bfloat16*, kernels::kDflashLayers> dflash_k_{};
  std::array<__nv_bfloat16*, kernels::kDflashLayers> dflash_v_{};
  unsigned char* dflash_ring_base_ = nullptr;
  std::size_t dflash_ring_bytes_ = 0;
  std::size_t gdn_pool_bytes_ = 0;
};

}  // namespace qwengine::model
