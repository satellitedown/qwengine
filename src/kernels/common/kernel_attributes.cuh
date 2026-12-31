#pragma once

// Dynamic shared memory opt-in for kernels that need more than the 48 KiB default.
// cudaFuncSetAttribute applies to the current device only, so caching one successful call
// process-wide leaves later devices at the default limit; caching a failure would report it
// forever. This cache tracks the devices on which each kernel's attribute was set and retries
// after a failure (surface through CUDA_CHECK), holding a mutex so launches stay thread-safe.
// The 48 KiB budget covers static plus dynamic shared memory, so the opt-in is also required when
// the dynamic request alone fits but the kernel's static shared memory pushes the total past it.

#include "core/device.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace qwengine::kernels {

namespace detail {

inline constexpr int kMaxAttributeDevices = 64;

struct KernelAttributeState {
    std::uint64_t applied = 0; // device bitmask
    int static_smem       = -1; // cached cudaFuncAttributes::sharedSizeBytes
};

struct KernelAttributeCache {
    std::mutex mutex;
    std::unordered_map<const void*, KernelAttributeState> state;
};

inline KernelAttributeCache& kernel_attribute_cache() {
    static KernelAttributeCache cache;
    return cache;
}

} // namespace detail

// Sets `kernel`'s maximum dynamic shared memory size to `bytes` on the current device, when the
// block's static plus dynamic shared memory exceeds the 48 KiB default. Repeated calls on the
// same device skip the runtime call.
template <class Kernel>
void ensure_dynamic_smem(Kernel kernel, int bytes) {
    if (bytes <= 0) return;
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    const bool trackable = device >= 0 && device < detail::kMaxAttributeDevices;
    const std::uint64_t bit = trackable ? (std::uint64_t{1} << device) : 0;
    const void* key         = reinterpret_cast<const void*>(kernel);
    detail::KernelAttributeCache& cache = detail::kernel_attribute_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    detail::KernelAttributeState& state = cache.state[key];
    if (trackable && (state.applied & bit) != 0) return;
    if (state.static_smem < 0) {
        cudaFuncAttributes attrs{};
        CUDA_CHECK(cudaFuncGetAttributes(&attrs, key));
        state.static_smem = static_cast<int>(attrs.sharedSizeBytes);
    }
    constexpr int kDefaultSharedBytes = 48 * 1024;
    if (state.static_smem + bytes <= kDefaultSharedBytes) return;
    CUDA_CHECK(cudaFuncSetAttribute(key, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    if (trackable) state.applied |= bit;
}

} // namespace qwengine::kernels
