#pragma once

// Dynamic shared memory opt-in for kernels that need more than the 48 KiB default.
// cudaFuncSetAttribute applies to the current device only, so caching one successful call
// process-wide leaves later devices at the default limit; caching a failure would report it
// forever. This cache tracks the devices on which each kernel's attribute was set and retries
// after a failure (surface through CUDA_CHECK), holding a mutex so launches stay thread-safe.

#include "core/device.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace qwengine::kernels {

namespace detail {

inline constexpr int kMaxAttributeDevices = 64;

struct KernelAttributeCache {
    std::mutex mutex;
    std::unordered_map<const void*, std::uint64_t> applied; // device bitmask per kernel
};

inline KernelAttributeCache& kernel_attribute_cache() {
    static KernelAttributeCache cache;
    return cache;
}

} // namespace detail

// Sets `kernel`'s maximum dynamic shared memory size to `bytes` on the current device, when that
// exceeds the 48 KiB default. Repeated calls on the same device skip the runtime call.
template <class Kernel>
void ensure_dynamic_smem(Kernel kernel, int bytes) {
    if (bytes <= 48 * 1024) return;
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    const bool trackable = device >= 0 && device < detail::kMaxAttributeDevices;
    const std::uint64_t bit = trackable ? (std::uint64_t{1} << device) : 0;
    const void* key         = reinterpret_cast<const void*>(kernel);
    detail::KernelAttributeCache& cache = detail::kernel_attribute_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (trackable) {
        const auto it = cache.applied.find(key);
        if (it != cache.applied.end() && (it->second & bit) != 0) return;
    }
    CUDA_CHECK(cudaFuncSetAttribute(key, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    if (trackable) cache.applied[key] |= bit;
}

} // namespace qwengine::kernels
