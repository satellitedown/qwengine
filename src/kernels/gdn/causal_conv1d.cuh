// Modified for qwengine from cinference:src/ops/kernel/causal_conv1d.cuh @ 383e5db. See NOTICE.
//
// Depthwise causal width-4 convolution with fused SiLU over the 10240 GDN conv channels.
// qwengine layouts: input x = qkvz columns 0..10239 (row stride 16384), F32 weight [10240][4]
// channel-major (tap 3 multiplies x[t]), BF16 history [3][10240] oldest first, output BF16
// [T][10240]. Every form evaluates conv4_silu, so decode, record and prefill outputs agree bit
// for bit for equal inputs. SiLU is x / (1 + exp(-x)) in FP32.

#pragma once

#include "kernels/common/l2.cuh"
#include "kernels/common/math.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/gdn/gdn.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace qwengine::kernels::gdn {

inline constexpr int kConvChannelTile = 32;
inline constexpr std::int64_t kConvC  = gdn_dims::kConvChannels;
inline constexpr std::int64_t kXLd    = gdn_dims::kQkvzLd;

__device__ __forceinline__ float conv4_silu(float4 w, __nv_bfloat16 x0, __nv_bfloat16 x1,
                                            __nv_bfloat16 x2, __nv_bfloat16 x3) {
    float acc = w.x * __bfloat162float(x0);
    acc       = fmaf(w.y, __bfloat162float(x1), acc);
    acc       = fmaf(w.z, __bfloat162float(x2), acc);
    acc       = fmaf(w.w, __bfloat162float(x3), acc);
    return silu(acc);
}

__device__ __forceinline__ float4 conv_weight(const float* weight, std::int64_t c) {
    return load_vec<float4>(weight + c * 4);
}

__device__ __forceinline__ std::int64_t conv_history_offset(std::int32_t slot, std::int32_t layer) {
    return (static_cast<std::int64_t>(slot) * gdn_dims::kLayers + layer) *
           static_cast<std::int64_t>(gdn_dims::kConvLayerElems);
}

__device__ __forceinline__ __nv_bfloat162 ld_bf162_cg(const __nv_bfloat16* p) {
    unsigned int v;
    asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return *reinterpret_cast<const __nv_bfloat162*>(&v);
}

__device__ __forceinline__ __nv_bfloat162 conv4_silu_pair(float4 w0, float4 w1,
                                                          __nv_bfloat162 x0, __nv_bfloat162 x1,
                                                          __nv_bfloat162 x2, __nv_bfloat162 x3) {
    const float2 f0 = __bfloat1622float2(x0);
    const float2 f1 = __bfloat1622float2(x1);
    const float2 f2 = __bfloat1622float2(x2);
    const float2 f3 = __bfloat1622float2(x3);
    float a0        = w0.x * f0.x;
    a0              = fmaf(w0.y, f1.x, a0);
    a0              = fmaf(w0.z, f2.x, a0);
    a0              = fmaf(w0.w, f3.x, a0);
    float a1        = w1.x * f0.y;
    a1              = fmaf(w1.y, f1.y, a1);
    a1              = fmaf(w1.z, f2.y, a1);
    a1              = fmaf(w1.w, f3.y, a1);
    return __floats2bfloat162_rn(silu(a0), silu(a1));
}

inline constexpr std::int32_t kConvBankStride = gdn_dims::kMaxRecordWidth / 2;  // 8

__device__ __forceinline__ std::int64_t conv_record_col(std::int32_t slot, std::int32_t layer,
                                                        std::int32_t bank, std::int32_t token) {
    return (static_cast<std::int64_t>(slot) * gdn_dims::kLayers + layer) *
               gdn_dims::kMaxRecordWidth +
           bank * kConvBankStride + token;
}

__device__ __forceinline__ void load_conv_history2(
    __nv_bfloat162& s0, __nv_bfloat162& s1, __nv_bfloat162& s2,
    const __nv_bfloat16* __restrict__ history, const __nv_bfloat16* __restrict__ conv_record,
    std::int32_t slot, std::int32_t layer, std::int64_t c2, const GdnPendingFold& pf) {
    if (pf.commit <= 0) {
        s0 = ld_bf162_cg(history + c2);
        s1 = ld_bf162_cg(history + kConvC + c2);
        s2 = ld_bf162_cg(history + 2 * kConvC + c2);
        return;
    }
    const __nv_bfloat16* rec =
        conv_record + conv_record_col(slot, layer, pf.bank, 0) * kConvC + c2;
    const auto tap = [&](std::int32_t t) {
        return ld_bf162_cg(rec + static_cast<std::int64_t>(t) * kConvC);
    };
    if (pf.commit == 1) {
        s0 = ld_bf162_cg(history + kConvC + c2);
        s1 = ld_bf162_cg(history + 2 * kConvC + c2);
        s2 = tap(0);
    } else if (pf.commit == 2) {
        s0 = ld_bf162_cg(history + 2 * kConvC + c2);
        s1 = tap(0);
        s2 = tap(1);
    } else {
        s0 = tap(pf.commit - 3);
        s1 = tap(pf.commit - 2);
        s2 = tap(pf.commit - 1);
    }
}

// T = 1 decode, in place on the selected slot's history. Vectorized 2 channels/thread (128B/warp)
// and folds any pending deferred verify columns in-register before pdl_wait().
__global__ void conv_decode_kernel(const __nv_bfloat16* __restrict__ x,
                                   const float* __restrict__ weight,
                                   __nv_bfloat16* __restrict__ conv_states, std::int32_t layer,
                                   const GdnStepControl* __restrict__ control,
                                   const __nv_bfloat16* __restrict__ conv_record,
                                   const GdnPendingFold* __restrict__ pending,
                                   __nv_bfloat16* __restrict__ out) {
    pdl_trigger();
    const std::int64_t p  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t c2 = 2 * p;
    if (c2 >= kConvC) {
        pdl_wait();
        return;
    }
    const int b            = static_cast<int>(blockIdx.y);
    const std::int32_t sl  = pdl_load_settled(&control[b].source_slot);
    const float4 w0        = conv_weight(weight, c2);
    const float4 w1        = conv_weight(weight, c2 + 1);
    __nv_bfloat16* history = conv_states + conv_history_offset(sl, layer);
    GdnPendingFold pf{0, 0};
    if (pending != nullptr && conv_record != nullptr) {
        pf = {pdl_load_settled(&pending[sl].commit), pdl_load_settled(&pending[sl].bank)};
    }
    __nv_bfloat162 s0, s1, s2;
    load_conv_history2(s0, s1, s2, history, conv_record, sl, layer, c2, pf);
    pdl_wait();
    const __nv_bfloat162 x0 =
        load_vec<__nv_bfloat162>(pdl_coherent(x) + static_cast<std::int64_t>(b) * kXLd + c2);
    store_vec(out + static_cast<std::int64_t>(b) * kConvC + c2,
              conv4_silu_pair(w0, w1, s0, s1, s2, x0));
    store_vec(history + c2, s1);
    store_vec(history + kConvC + c2, s2);
    store_vec(history + 2 * kConvC + c2, x0);
}

// T <= 16 verify columns per sequence from the selected slot's history. Vectorized 2 channels/
// thread (128B/warp); folds any pending deferred columns from the previous verify step in-register
// before pdl_wait() and writes the new columns into the opposite record bank (zero inter-CTA race).
template <int ExactT = 0>
__global__ void conv_record_kernel(const __nv_bfloat16* __restrict__ x,
                                   const float* __restrict__ weight,
                                   __nv_bfloat16* __restrict__ conv_states, std::int32_t layer,
                                   const GdnStepControl* __restrict__ control,
                                   __nv_bfloat16* __restrict__ conv_record,
                                   const GdnPendingFold* __restrict__ pending,
                                   __nv_bfloat16* __restrict__ out, std::int32_t tokens) {
    pdl_trigger();
    const std::int64_t p  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t c2 = 2 * p;
    if (c2 >= kConvC) {
        pdl_wait();
        return;
    }
    const int b            = static_cast<int>(blockIdx.y);
    const std::int32_t sl  = pdl_load_settled(&control[b].source_slot);
    const float4 w0        = conv_weight(weight, c2);
    const float4 w1        = conv_weight(weight, c2 + 1);
    __nv_bfloat16* history = conv_states + conv_history_offset(sl, layer);
    GdnPendingFold pf{0, 0};
    if (pending != nullptr) {
        pf = {pdl_load_settled(&pending[sl].commit), pdl_load_settled(&pending[sl].bank)};
    }
    __nv_bfloat162 s0, s1, s2;
    load_conv_history2(s0, s1, s2, history, conv_record, sl, layer, c2, pf);
    std::int32_t write_bank = 0;
    pdl_wait();
    if (pf.commit > 0) {
        store_vec(history + c2, s0);
        store_vec(history + kConvC + c2, s1);
        store_vec(history + 2 * kConvC + c2, s2);
        write_bank = pf.bank ^ 1;
    }
    const __nv_bfloat16* xs = pdl_coherent(x) + static_cast<std::int64_t>(b * tokens) * kXLd + c2;
    __nv_bfloat16* out_b    = out + static_cast<std::int64_t>(b * tokens) * kConvC + c2;
    __nv_bfloat16* rec_base =
        conv_record + conv_record_col(sl, layer, write_bank, 0) * kConvC + c2;
    if constexpr (ExactT > 0) {
        __nv_bfloat162 xv[ExactT];
#pragma unroll
        for (int t = 0; t < ExactT; ++t) {
            xv[t] = load_vec<__nv_bfloat162>(xs + static_cast<std::int64_t>(t) * kXLd);
        }
#pragma unroll
        for (int t = 0; t < ExactT; ++t) {
            const __nv_bfloat162 x3 = xv[t];
            store_vec(out_b + static_cast<std::int64_t>(t) * kConvC,
                      conv4_silu_pair(w0, w1, s0, s1, s2, x3));
            store_vec(rec_base + static_cast<std::int64_t>(t) * kConvC, x3);
            s0 = s1;
            s1 = s2;
            s2 = x3;
        }
    } else {
        for (std::int32_t t = 0; t < tokens; ++t) {
            const __nv_bfloat162 x3 =
                load_vec<__nv_bfloat162>(xs + static_cast<std::int64_t>(t) * kXLd);
            store_vec(out_b + static_cast<std::int64_t>(t) * kConvC,
                      conv4_silu_pair(w0, w1, s0, s1, s2, x3));
            store_vec(rec_base + static_cast<std::int64_t>(t) * kConvC, x3);
            s0 = s1;
            s1 = s2;
            s2 = x3;
        }
    }
}

// Prefill: one thread per (token, channel pair).
__global__ void conv_prefill_kernel(const __nv_bfloat16* __restrict__ x,
                                    const float* __restrict__ weight,
                                    const __nv_bfloat16* __restrict__ state_in,
                                    __nv_bfloat16* __restrict__ out, std::int32_t T) {
    constexpr std::int64_t kPairs = kConvC / 2;
    const std::int64_t pair_blocks = div_up(kPairs, static_cast<std::int64_t>(blockDim.x));
    const std::int64_t block       = blockIdx.x;
    const std::int32_t t           = static_cast<std::int32_t>(block / pair_blocks);
    const std::int64_t p =
        (block - static_cast<std::int64_t>(t) * pair_blocks) * blockDim.x + threadIdx.x;
    if (t >= T || p >= kPairs) { return; }

    const auto tap = [&](std::int32_t pos) {
        return pos < 0 ? load_vec<__nv_bfloat162>(state_in + (pos + 3) * kConvC + 2 * p)
                       : load_vec<__nv_bfloat162>(x + static_cast<std::int64_t>(pos) * kXLd + 2 * p);
    };
    const __nv_bfloat162 x0 = tap(t - 3);
    const __nv_bfloat162 x1 = tap(t - 2);
    const __nv_bfloat162 x2 = tap(t - 1);
    const __nv_bfloat162 x3 = tap(t);
    const float lo = conv4_silu(conv_weight(weight, 2 * p), __low2bfloat16(x0), __low2bfloat16(x1),
                                __low2bfloat16(x2), __low2bfloat16(x3));
    const float hi =
        conv4_silu(conv_weight(weight, 2 * p + 1), __high2bfloat16(x0), __high2bfloat16(x1),
                   __high2bfloat16(x2), __high2bfloat16(x3));
    store_vec(out + static_cast<std::int64_t>(t) * kConvC + 2 * p, __floats2bfloat162_rn(lo, hi));
}

// Vectorized shift-register prefill: each thread owns 4 contiguous channels (8B aligned) across
// up to TokTile consecutive tokens, loading conv weights once and each input element ~1x.
template <int TokTile>
__global__ void __launch_bounds__(256)
    conv_prefill_vec4_kernel(const __nv_bfloat16* __restrict__ x,
                             const float* __restrict__ weight,
                             const __nv_bfloat16* __restrict__ state_in,
                             __nv_bfloat16* __restrict__ out, std::int32_t T) {
    const std::int64_t c0 = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    const std::int32_t t0 = static_cast<std::int32_t>(blockIdx.y) * TokTile;
    if (c0 >= kConvC || t0 >= T) { return; }
    const std::int32_t t_end = t0 + TokTile < T ? t0 + TokTile : T;
    const float4 w0 = conv_weight(weight, c0 + 0);
    const float4 w1 = conv_weight(weight, c0 + 1);
    const float4 w2 = conv_weight(weight, c0 + 2);
    const float4 w3 = conv_weight(weight, c0 + 3);
    auto load4 = [&](std::int32_t pos) {
        const __nv_bfloat16* src = pos < 0
            ? (state_in + (pos + 3) * kConvC + c0)
            : (x + static_cast<std::int64_t>(pos) * kXLd + c0);
        return load_vec<uint2>(src);
    };
    auto lo_bf = [](std::uint32_t u) { return __ushort_as_bfloat16(static_cast<std::uint16_t>(u)); };
    auto hi_bf = [](std::uint32_t u) { return __ushort_as_bfloat16(static_cast<std::uint16_t>(u >> 16)); };
    const std::uint64_t pol_first = l2::policy<l2::Evict::first>();
    uint2 s0 = load4(t0 - 3);
    uint2 s1 = load4(t0 - 2);
    uint2 s2 = load4(t0 - 1);
    for (std::int32_t t = t0; t < t_end; ++t) {
        const uint2 x3 = l2::ld_stream_u2<l2::Evict::first>(
            x + static_cast<std::int64_t>(t) * kXLd + c0, pol_first);
        const float r0 = conv4_silu(w0, lo_bf(s0.x), lo_bf(s1.x), lo_bf(s2.x), lo_bf(x3.x));
        const float r1 = conv4_silu(w1, hi_bf(s0.x), hi_bf(s1.x), hi_bf(s2.x), hi_bf(x3.x));
        const float r2 = conv4_silu(w2, lo_bf(s0.y), lo_bf(s1.y), lo_bf(s2.y), lo_bf(x3.y));
        const float r3 = conv4_silu(w3, hi_bf(s0.y), hi_bf(s1.y), hi_bf(s2.y), hi_bf(x3.y));
        uint2 packed;
        const __nv_bfloat162 p01 = __floats2bfloat162_rn(r0, r1);
        const __nv_bfloat162 p23 = __floats2bfloat162_rn(r2, r3);
        packed.x = *reinterpret_cast<const std::uint32_t*>(&p01);
        packed.y = *reinterpret_cast<const std::uint32_t*>(&p23);
        store_vec(out + static_cast<std::int64_t>(t) * kConvC + c0, packed);
        s0 = s1; s1 = s2; s2 = x3;
    }
}

// Trailing history after T prefill tokens. Runs after conv_prefill_kernel (stream order), and the
// initial values are loaded before any store, so state_out may alias state_in.
__global__ void conv_prefill_state_kernel(const __nv_bfloat16* x, const __nv_bfloat16* state_in,
                                          __nv_bfloat16* state_out, std::int32_t T) {
    const std::int64_t c = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (c >= kConvC) { return; }
    const __nv_bfloat16 old[3] = {state_in[c], state_in[kConvC + c], state_in[2 * kConvC + c]};
    for (std::int32_t s = 0; s < 3; ++s) {
        const std::int32_t pos = T - 3 + s;
        state_out[s * kConvC + c] =
            pos < 0 ? old[pos + 3] : x[static_cast<std::int64_t>(pos) * kXLd + c];
    }
}

} // namespace qwengine::kernels::gdn
