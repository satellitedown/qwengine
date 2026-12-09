#include "model/state.h"

#include "core/device.h"
#include "core/model_dims.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

int32_t round_capacity(int32_t tokens) {
  if (tokens <= 0) throw std::invalid_argument("max_context must be positive");
  const int32_t page = kernels::kQsaKvPageTokens;
  if (tokens > std::numeric_limits<int32_t>::max() - (page - 1))
    throw std::invalid_argument("max_context exceeds the page-aligned position range");
  return (tokens + page - 1) / page * page;
}

struct Layout {
  int32_t loop_passes = 1;
  int32_t base_qsa = kQsaCaches;
  int32_t core_qsa_first = 0;
  int32_t core_qsa_count = 0;
  int32_t num_qsa = kQsaCaches;
  int32_t max_batch = 1;
  int32_t seq_cap = 0;
  int32_t pool_cap = 0;
  std::vector<std::size_t> gdn_pools, gdn_records;
  std::size_t gdn_control = 0, page_tables = 0;
  std::vector<std::size_t> kv, ring, block_keys;
  std::size_t ple = 0, dflash_ring = 0, dflash_ring_bytes = 0, total = 0;
  std::size_t gdn_pool_bytes = 0, gdn_records_bytes = 0, kv_bytes = 0;
  std::size_t ring_bytes = 0, block_keys_bytes = 0, page_tables_bytes = 0;
};

Layout layout(const StateOptions& o) {
  const int32_t seq_cap  = round_capacity(o.max_context);
  const int32_t pool_cap = round_capacity(o.kv_pool_tokens > 0 ? o.kv_pool_tokens : o.max_context);
  const int32_t max_batch = std::max<int32_t>(1, o.max_batch);
  if (pool_cap < seq_cap) {
    throw std::invalid_argument("kv_pool_tokens must be >= max_context");
  }
  if (o.loop_passes < 1 || o.loop_passes > 8) {
    throw std::invalid_argument("loop_passes must be in [1, 8]");
  }
  Layout l;
  l.loop_passes = o.loop_passes;
  l.base_qsa = o.has_mtp ? kQsaCaches : kMtpCache;
  if (l.loop_passes > 1) {
    if (o.loop_core_start <= dims::kPleLayer || o.loop_core_start >= o.loop_core_end ||
        o.loop_core_end > dims::kLayers) {
      throw std::invalid_argument("invalid loop core range in StateOptions");
    }
    int32_t first_q = -1;
    int32_t count_q = 0;
    for (int32_t lid = o.loop_core_start; lid < o.loop_core_end; ++lid) {
      if (dims::is_qsa_layer(lid)) {
        if (first_q < 0) first_q = dims::qsa_index(lid);
        ++count_q;
      }
    }
    l.core_qsa_first = first_q < 0 ? 0 : first_q;
    l.core_qsa_count = count_q;
  }
  l.num_qsa   = l.base_qsa + (l.loop_passes - 1) * l.core_qsa_count;
  l.max_batch = max_batch;
  l.seq_cap   = seq_cap;
  l.pool_cap  = pool_cap;
  l.gdn_pools.resize(std::size_t(l.loop_passes));
  l.gdn_records.resize(std::size_t(l.loop_passes));
  l.kv.resize(std::size_t(l.num_qsa));
  l.ring.resize(std::size_t(l.num_qsa));
  l.block_keys.resize(std::size_t(l.num_qsa));

  std::size_t off = 0;
  l.gdn_pool_bytes    = kernels::gdn_state_pool_bytes(max_batch);
  l.gdn_records_bytes = kernels::gdn_records_bytes(max_batch);
  for (int32_t p = 0; p < l.loop_passes; ++p) {
    l.gdn_pools[std::size_t(p)]   = off; off = align_up(off + l.gdn_pool_bytes);
    l.gdn_records[std::size_t(p)] = off; off = align_up(off + l.gdn_records_bytes);
  }
  l.gdn_control = off; off = align_up(off + std::size_t(max_batch) * sizeof(kernels::GdnStepControl));
  const int32_t max_pages_per_seq = seq_cap / kernels::kQsaKvPageTokens;
  l.page_tables_bytes = std::size_t(max_batch) * std::size_t(max_pages_per_seq) * sizeof(int32_t);
  l.page_tables       = off; off = align_up(off + l.page_tables_bytes);

  l.kv_bytes         = kernels::qsa_kv_layer_bytes(o.kv_format, pool_cap);
  l.ring_bytes       = std::size_t(max_batch) * 16 * 128 * sizeof(__nv_bfloat16);
  l.block_keys_bytes = std::size_t(pool_cap / 4) * 128 * sizeof(__nv_bfloat16);
  for (int i = 0; i < l.num_qsa; ++i) {
    l.kv[std::size_t(i)]         = off; off = align_up(off + l.kv_bytes);
    l.ring[std::size_t(i)]       = off; off = align_up(off + l.ring_bytes);
    l.block_keys[std::size_t(i)] = off; off = align_up(off + l.block_keys_bytes);
  }
  l.ple = off;
  off   = align_up(off + std::size_t(max_batch) * dims::kPleConvState * dims::kStreamHidden * 2);
  if (o.has_dflash) {
    const std::size_t layer_kv_bytes =
        std::size_t(max_batch) * kernels::kDflashRingCapacity * kernels::kDflashKvDim *
        sizeof(__nv_bfloat16);
    l.dflash_ring       = off;
    l.dflash_ring_bytes = std::size_t(kernels::kDflashLayers) * 2 * layer_kv_bytes;
    off                 = align_up(off + l.dflash_ring_bytes);
  }
  l.total = off;
  return l;
}

}  // namespace

std::size_t ModelState::device_bytes(const StateOptions& options) { return layout(options).total; }

std::vector<PositionRegion> ModelState::position_regions(const StateOptions& options) {
  const Layout l = layout(options);
  const auto planes = kernels::qsa_kv_planes(options.kv_format, l.pool_cap);
  std::vector<PositionRegion> regions;
  for (int i = 0; i < l.num_qsa; ++i) {
    for (const auto& p : planes)
      if (p.bytes) regions.push_back({l.kv[std::size_t(i)] + p.offset, p.bytes, p.bytes / std::size_t(l.pool_cap)});
    regions.push_back({l.block_keys[std::size_t(i)], l.block_keys_bytes,
                       l.block_keys_bytes / std::size_t(l.pool_cap)});
  }
  return regions;
}

ModelState::ModelState(const StateOptions& options, void* memory)
    : options_(options),
      capacity_(round_capacity(options.max_context)),
      kv_pool_capacity_(round_capacity(options.kv_pool_tokens > 0 ? options.kv_pool_tokens : options.max_context)) {
  options_.max_batch = std::max<int32_t>(1, options_.max_batch);
  const Layout l = layout(options_);
  bytes_ = l.total;
  if (memory) {
    base_ = static_cast<unsigned char*>(memory);
  } else {
    buffer_ = DeviceBuffer(l.total);
    buffer_.fill(0);
    base_ = static_cast<unsigned char*>(buffer_.p);
  }
  auto* base = base_;
  loop_passes_ = l.loop_passes;
  base_qsa_caches_ = l.base_qsa;
  core_qsa_first_ = l.core_qsa_first;
  core_qsa_count_ = l.core_qsa_count;
  gdn_pool_bytes_ = l.gdn_pool_bytes;
  gdn_pools_.resize(std::size_t(l.loop_passes));
  gdn_records_.resize(std::size_t(l.loop_passes));
  for (int32_t p = 0; p < l.loop_passes; ++p) {
    gdn_pools_[std::size_t(p)] =
        kernels::gdn_state_pool_bind(base + l.gdn_pools[std::size_t(p)], l.gdn_pool_bytes,
                                     l.max_batch);
    gdn_records_[std::size_t(p)] =
        kernels::gdn_records_bind(base + l.gdn_records[std::size_t(p)], l.gdn_records_bytes,
                                  l.max_batch);
  }
  gdn_control_ = reinterpret_cast<kernels::GdnStepControl*>(base + l.gdn_control);
  page_tables_ = reinterpret_cast<int32_t*>(base + l.page_tables);
  num_qsa_caches_ = l.num_qsa;
  qsa_.resize(std::size_t(l.num_qsa));
  for (int i = 0; i < l.num_qsa; ++i) {
    QsaLayerState& q = qsa_[std::size_t(i)];
    q.kv = kernels::qsa_kv_cache_view(options_.kv_format, base + l.kv[std::size_t(i)], kv_pool_capacity_);
    q.ring = reinterpret_cast<__nv_bfloat16*>(base + l.ring[std::size_t(i)]);
    q.block_keys = reinterpret_cast<__nv_bfloat16*>(base + l.block_keys[std::size_t(i)]);
  }
  ple_state_ = reinterpret_cast<__nv_bfloat16*>(base + l.ple);
  if (options_.has_dflash) {
    dflash_ring_base_ = base + l.dflash_ring;
    dflash_ring_bytes_ = l.dflash_ring_bytes;
    const std::size_t elems_per_layer =
        std::size_t(l.max_batch) * kernels::kDflashRingCapacity * kernels::kDflashKvDim;
    auto* p = reinterpret_cast<__nv_bfloat16*>(dflash_ring_base_);
    for (int i = 0; i < kernels::kDflashLayers; ++i) {
      dflash_k_[std::size_t(i)] = p;
      p += elems_per_layer;
      dflash_v_[std::size_t(i)] = p;
      p += elems_per_layer;
    }
  }
  // Initialize slot 0's page table to identity so single-sequence callers work immediately.
  const int32_t pages = max_pages_per_seq();
  std::vector<int32_t> ident(static_cast<std::size_t>(pages));
  for (int32_t i = 0; i < pages; ++i) ident[std::size_t(i)] = i;
  CUDA_CHECK(cudaMemcpy(page_tables_, ident.data(), sizeof(int32_t) * std::size_t(pages),
                        cudaMemcpyHostToDevice));
  // Initialize all GDN controls to their own slot id.
  std::vector<kernels::GdnStepControl> ctrls(std::size_t(l.max_batch));
  for (int32_t s = 0; s < l.max_batch; ++s) ctrls[std::size_t(s)] = {s, s, 0, 0};
  CUDA_CHECK(cudaMemcpy(gdn_control_, ctrls.data(),
                        sizeof(kernels::GdnStepControl) * std::size_t(l.max_batch),
                        cudaMemcpyHostToDevice));
}

void ModelState::reset_slot(int32_t slot, cudaStream_t stream) {
  if (slot < 0 || slot >= options_.max_batch) {
    throw std::out_of_range("ModelState::reset_slot: slot out of range");
  }
  for (const Region& r : snapshot_regions(slot)) {
    CUDA_CHECK(cudaMemsetAsync(r.data, 0, r.bytes, stream));
  }
  const kernels::GdnStepControl control{slot, slot, 0, 0};
  CUDA_CHECK(cudaMemcpyAsync(gdn_control_ + slot, &control, sizeof(control),
                             cudaMemcpyHostToDevice, stream));
  for (int32_t p = 0; p < loop_passes_; ++p) {
    if (gdn_records_[std::size_t(p)].pending != nullptr) {
      CUDA_CHECK(cudaMemsetAsync(gdn_records_[std::size_t(p)].pending + slot, 0,
                                 sizeof(kernels::GdnPendingFold), stream));
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

void ModelState::reset(cudaStream_t stream) {
  reset_slot(0, stream);
}

void ModelState::upload_page_table(int32_t slot, const int32_t* host_pages, int32_t count,
                                   cudaStream_t stream) {
  if (slot < 0 || slot >= options_.max_batch) {
    throw std::out_of_range("ModelState::upload_page_table: slot out of range");
  }
  if (count < 0 || count > max_pages_per_seq()) {
    throw std::out_of_range("ModelState::upload_page_table: count out of range");
  }
  if (count == 0) return;
  CUDA_CHECK(cudaMemcpyAsync(page_table_for(slot), host_pages,
                             sizeof(int32_t) * std::size_t(count), cudaMemcpyHostToDevice, stream));
}

void ModelState::copy_physical_page(int32_t src_page, int32_t dst_page, cudaStream_t stream) {
  if (src_page == dst_page) return;
  if (src_page < 0 || src_page >= total_pages() || dst_page < 0 || dst_page >= total_pages()) {
    throw std::out_of_range("ModelState::copy_physical_page: page out of range");
  }
  for (int i = 0; i < num_qsa_caches_; ++i) {
    kernels::qsa_kv_copy_page(qsa_[std::size_t(i)].kv, qsa_[std::size_t(i)].block_keys, src_page,
                              dst_page, stream);
  }
}

int32_t ModelState::qsa_cache_index(int32_t layer, int32_t pass) const {
  const int32_t qidx = dims::qsa_index(layer);
  if (pass == 0) return qidx;
  if (pass < 0 || pass >= loop_passes_ || layer < options_.loop_core_start ||
      layer >= options_.loop_core_end || !dims::is_qsa_layer(layer)) {
    throw std::out_of_range("qsa_cache_index: invalid layer/pass");
  }
  return base_qsa_caches_ + (pass - 1) * core_qsa_count_ + (qidx - core_qsa_first_);
}

float* ModelState::gdn_recurrent(int32_t gdn_layer, int32_t pass, int32_t slot) const {
  return kernels::gdn_recurrent_state(gdn_pools_.at(std::size_t(pass)), slot, gdn_layer);
}

__nv_bfloat16* ModelState::gdn_conv(int32_t gdn_layer, int32_t pass, int32_t slot) const {
  return kernels::gdn_conv_state(gdn_pools_.at(std::size_t(pass)), slot, gdn_layer);
}

std::vector<ModelState::Region> ModelState::snapshot_regions(int32_t slot) const {
  if (slot < 0 || slot >= options_.max_batch) {
    throw std::out_of_range("ModelState::snapshot_regions: slot out of range");
  }
  const std::size_t gdn_rec_bytes  = kernels::gdn_state_slot_recurrent_bytes();
  const std::size_t gdn_conv_bytes = kernels::gdn_state_slot_conv_bytes();
  const std::size_t ple_slot_bytes = std::size_t(dims::kPleConvState) * dims::kStreamHidden * 2;
  const std::size_t ring_slot_bytes = 16 * 128 * sizeof(__nv_bfloat16);
  const std::size_t df_slot_bytes =
      std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim * sizeof(__nv_bfloat16);

  std::vector<Region> r;
  r.reserve(std::size_t(2 * loop_passes_ + 1 + num_qsa_caches_ +
                        (options_.has_dflash ? 2 * kernels::kDflashLayers : 0)));
  for (int32_t p = 0; p < loop_passes_; ++p) {
    r.push_back({static_cast<unsigned char*>(static_cast<void*>(gdn_pools_[std::size_t(p)].recurrent)) +
                     std::size_t(slot) * gdn_rec_bytes,
                 gdn_rec_bytes});
    r.push_back({static_cast<unsigned char*>(static_cast<void*>(gdn_pools_[std::size_t(p)].conv)) +
                     std::size_t(slot) * gdn_conv_bytes,
                 gdn_conv_bytes});
  }
  r.push_back({ple_conv_state(slot), ple_slot_bytes});
  for (int i = 0; i < num_qsa_caches_; ++i) {
    r.push_back({qsa_ring(i, slot), ring_slot_bytes});
  }
  if (options_.has_dflash) {
    for (int i = 0; i < kernels::kDflashLayers; ++i) {
      r.push_back({dflash_k_ring(i, slot), df_slot_bytes});
      r.push_back({dflash_v_ring(i, slot), df_slot_bytes});
    }
  }
  return r;
}

}  // namespace qwengine::model
