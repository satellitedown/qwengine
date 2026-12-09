#include "kernels/dflash/dflash.h"

#include "core/device.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.h"
#include "kernels/common/score_id_order.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/head/sampling_device.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

// D=128 full-head 1-D RoPE inverse frequencies for theta=1e7: 1 / 1e7^(2*i/128).
__device__ __constant__ double kDflashRopeInvFreq[64] = {
    1.00000000000000000e+00, 7.77365030238775789e-01, 6.04296390238132863e-01,
    4.69758881670649164e-01, 3.65174127254837722e-01, 2.83873596475875456e-01,
    2.20673406908458991e-01, 1.71543789634287902e-01, 1.33352143216332403e-01,
    1.03663292843769794e-01, 8.05842187761481865e-02, 6.26433536656885587e-02,
    4.86967525165863113e-02, 3.78551524925863012e-02, 2.94272717620928173e-02,
    2.28757320031839559e-02, 1.77827941003892293e-02, 1.38237222735789964e-02,
    1.07460782832131743e-02, 8.35362546957826163e-03, 6.49381631576211298e-03,
    5.04806571666747105e-03, 3.92418975848453627e-03, 3.05052789026702539e-03,
    2.37137370566165538e-03, 1.84342299240911056e-03, 1.43301257023696268e-03,
    1.11397385999480246e-03, 8.65964323360065387e-04, 6.73170382414498242e-04,
    5.23299114681494734e-04, 4.06794432108304740e-04, 3.16227766016837939e-04,
    2.45824406892019762e-04, 1.91095297497044048e-04, 1.48550801717277505e-04,
    1.15478198468945822e-04, 8.97687132447314224e-05, 6.97830584859866353e-05,
    5.42469093701132573e-05, 4.21696503428582224e-05, 3.27812115139345850e-05,
    2.54829674797934641e-05, 1.98095677855033870e-05, 1.53992652605949185e-05,
    1.19708503049572999e-05, 9.30572040929699043e-06, 7.23394162736674728e-06,
    5.62341325190349121e-06, 4.37144481261108992e-06, 3.39820832894255927e-06,
    2.64164832038609264e-06, 2.05352502645714607e-06, 1.59633854428794220e-06,
    1.24093776075171953e-06, 9.64661619911199141e-07, 7.49894209332455848e-07,
    5.82941534713607427e-07, 4.53158363760081793e-07, 3.52269465147310129e-07,
    2.73841963426436139e-07, 2.12875166179637264e-07, 1.65481709994318135e-07,
    1.28639694493697462e-07,
};

__device__ __forceinline__ void rope_sincos(std::int32_t pos, int pair, float& sine,
                                            float& cosine) {
    constexpr double kInvTwoPi = 1.59154943091895336e-01;
    constexpr double kTwoPi    = 6.28318530717958648e+00;
    const double angle         = static_cast<double>(pos) * kDflashRopeInvFreq[pair];
    const double turns         = angle * kInvTwoPi;
    const float reduced        = static_cast<float>(angle - nearbyint(turns) * kTwoPi);
    sincosf(reduced, &sine, &cosine);
}

__device__ __forceinline__ float df_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* warp_smem) {
    v              = df_warp_sum(v);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_smem[warp] = v;
    __syncthreads();
    float tot = (lane < 8) ? warp_smem[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        tot += __shfl_xor_sync(0xffffffffu, tot, off);
    }
    return __shfl_sync(0xffffffffu, tot, 0);
}

// ---------------------------------------------------------------------------
// 1. Target tap capture: mix[row_offset + out_t][0..2047] -> feat[out_t][slot*2048..]

__global__ void dflash_capture_tap_kernel(const __nv_bfloat16* __restrict__ mix,
                                          std::int32_t row_offset, std::int32_t slot,
                                          __nv_bfloat16* __restrict__ feat_out) {
    const int out_t = static_cast<int>(blockIdx.x);
    const int in_t  = row_offset + out_t;
    const int tid   = static_cast<int>(threadIdx.x);  // 0..255, 8 BF16/thread = 2048
    const auto* src = reinterpret_cast<const uint4*>(
        mix + static_cast<std::int64_t>(in_t) * kDflashHidden);
    auto* dst = reinterpret_cast<uint4*>(
        feat_out + static_cast<std::int64_t>(out_t) * (kDflashNumTaps * kDflashHidden) +
        static_cast<std::int64_t>(slot) * kDflashHidden);
    dst[tid] = src[tid];
}

// ---------------------------------------------------------------------------
// 2. Plain BF16 RMSNorm over [T][2048]

__global__ void dflash_rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                           const __nv_bfloat16* __restrict__ w, float eps,
                                           __nv_bfloat16* __restrict__ out) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);  // 0..255 -> 8 BF16 per thread
    __shared__ float smem[8];

    const uint4 xv = reinterpret_cast<const uint4*>(
        x + static_cast<std::int64_t>(t) * kDflashHidden)[tid];
    const uint4 wv = reinterpret_cast<const uint4*>(w)[tid];
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
    const auto* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);

    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = __bfloat162float(xb[i]);
        ss += vals[i] * vals[i];
    }
    const float rstd = rsqrtf(block_sum_256(ss, smem) * (1.0f / float(kDflashHidden)) + eps);

    uint4 ov;
    auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = __float2bfloat16(vals[i] * rstd * __bfloat162float(wb[i]));
    }
    reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(t) * kDflashHidden)[tid] = ov;
}

// ---------------------------------------------------------------------------
// 3. Context KV ring write: K plain head RMSNorm + NeoX 1D RoPE + V copy

__global__ void dflash_context_kv_write_kernel(const __nv_bfloat16* __restrict__ kv_raw,
                                               const __nv_bfloat16* __restrict__ k_norm_w,
                                               const std::int32_t* __restrict__ pos0_dev,
                                               const std::int32_t* __restrict__ valid_count_dev,
                                               std::int32_t pos0_host, std::int32_t ring_mask,
                                               std::int32_t ring_cap, std::int32_t width,
                                               const std::int32_t* __restrict__ slots_dev,
                                               float eps, __nv_bfloat16* __restrict__ k_ring_pool,
                                               __nv_bfloat16* __restrict__ v_ring_pool) {
    const int t    = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.z);
    if (valid_count_dev && t >= valid_count_dev[b]) return;

    const std::int32_t pos      = (pos0_dev ? pos0_dev[b] : pos0_host) + t;
    const std::int32_t ring_pos = pos & ring_mask;
    const std::int32_t slot     = slots_dev ? slots_dev[b] : 0;
    const int head              = static_cast<int>(blockIdx.y);  // 0,1 = K heads; 2,3 = V heads
    const int tid               = static_cast<int>(threadIdx.x); // 0..63 (2 warps = 64 pairs)

    const std::int64_t row_idx = static_cast<std::int64_t>(b) * width + t;
    const __nv_bfloat16* row   = kv_raw + row_idx * (2 * kDflashKvDim);
    const std::int64_t ring_slot_off =
        static_cast<std::int64_t>(slot) * ring_cap * kDflashKvDim;
    __nv_bfloat16* k_ring = k_ring_pool + ring_slot_off;
    __nv_bfloat16* v_ring = v_ring_pool + ring_slot_off;

    if (head >= kDflashKvHeads) {
        const int vh             = head - kDflashKvHeads;
        const __nv_bfloat16* src = row + kDflashKvDim + vh * kDflashHeadDim;
        __nv_bfloat16* dst       = v_ring + static_cast<std::int64_t>(ring_pos) * kDflashKvDim +
                             vh * kDflashHeadDim;
        dst[tid]      = src[tid];
        dst[tid + 64] = src[tid + 64];
        return;
    }

    __shared__ float warp_ss[2];
    const __nv_bfloat16* src = row + head * kDflashHeadDim;
    const float x0           = __bfloat162float(src[tid]);
    const float x1           = __bfloat162float(src[tid + 64]);
    float ss                 = warp_sum(x0 * x0 + x1 * x1);
    const int lane           = tid & 31;
    const int warp           = tid >> 5;
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    const float total_ss = warp_ss[0] + warp_ss[1];
    const float rstd     = rsqrtf(total_ss * (1.0f / float(kDflashHeadDim)) + eps);

    const float n0 = x0 * rstd * __bfloat162float(k_norm_w[tid]);
    const float n1 = x1 * rstd * __bfloat162float(k_norm_w[tid + 64]);
    float s, c;
    rope_sincos(pos, tid, s, c);

    __nv_bfloat16* dst = k_ring + static_cast<std::int64_t>(ring_pos) * kDflashKvDim +
                         head * kDflashHeadDim;
    dst[tid]      = __float2bfloat16(n0 * c - n1 * s);
    dst[tid + 64] = __float2bfloat16(n1 * c + n0 * s);
}

// ---------------------------------------------------------------------------
// 4. Fused block embed + layer-0 input_layernorm + frontier update

__global__ void dflash_embed_block_kernel(const __nv_bfloat16* __restrict__ embed_table,
                                          const std::int32_t* __restrict__ anchor_dev,
                                          std::int32_t mask_token_id,
                                          const __nv_bfloat16* __restrict__ ln0_w,
                                          std::int32_t B_blk, float eps,
                                          __nv_bfloat16* __restrict__ x_out,
                                          __nv_bfloat16* __restrict__ norm0_out,
                                          const std::int32_t* __restrict__ pos0_dev,
                                          const std::int32_t* __restrict__ add_count_dev,
                                          std::int32_t* __restrict__ frontier_out) {
    const int t   = static_cast<int>(blockIdx.x);
    const int b   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (t == 0 && tid == 0 && frontier_out != nullptr) {
        const std::int32_t p0  = pos0_dev ? pos0_dev[b] : 0;
        const std::int32_t add = add_count_dev ? add_count_dev[b] : 0;
        frontier_out[b]        = p0 + add;
    }

    __shared__ float smem[8];
    const std::int32_t tok = (t == 0) ? anchor_dev[b] : mask_token_id;
    const std::int64_t out_row = static_cast<std::int64_t>(b) * B_blk + t;
    const uint4 xv         = reinterpret_cast<const uint4*>(
        embed_table + static_cast<std::int64_t>(tok) * kDflashHidden)[tid];
    reinterpret_cast<uint4*>(x_out + out_row * kDflashHidden)[tid] = xv;

    const uint4 wv = reinterpret_cast<const uint4*>(ln0_w)[tid];
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
    const auto* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = __bfloat162float(xb[i]);
        ss += vals[i] * vals[i];
    }
    const float rstd = rsqrtf(block_sum_256(ss, smem) * (1.0f / float(kDflashHidden)) + eps);
    uint4 ov;
    auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = __float2bfloat16(vals[i] * rstd * __bfloat162float(wb[i]));
    }
    reinterpret_cast<uint4*>(norm0_out + out_row * kDflashHidden)[tid] = ov;
}

// ---------------------------------------------------------------------------
// 5. Dynamic grouped 2-tap convolution: prepare & fused finish+add+RMSNorm

__global__ void dflash_conv_prepare_kernel(const __nv_bfloat16* __restrict__ x,
                                           const __nv_bfloat16* __restrict__ proj_out,
                                           const __nv_bfloat16* __restrict__ base_kernel,
                                           std::int32_t B_blk,
                                           __nv_bfloat16* __restrict__ y_out) {
    const int t   = static_cast<int>(blockIdx.x);
    const int b   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);  // 0..255, 8 contiguous channels in group g
    const int g   = tid >> 1;                       // group_size = 16 -> 2 threads per group
    const std::int64_t row = static_cast<std::int64_t>(b) * B_blk + t;

    const __nv_bfloat16* proj_row = proj_out + row * 512;
    const float d0                = __bfloat162float(proj_row[0 * kDflashConvGroups + g]);
    const float d1                = __bfloat162float(proj_row[1 * kDflashConvGroups + g]);

    const uint4 b0v = reinterpret_cast<const uint4*>(base_kernel + 0 * kDflashHidden)[tid];
    const uint4 b1v = reinterpret_cast<const uint4*>(base_kernel + 1 * kDflashHidden)[tid];
    const uint4 x0v = reinterpret_cast<const uint4*>(x + row * kDflashHidden)[tid];
    const auto* b0  = reinterpret_cast<const __nv_bfloat16*>(&b0v);
    const auto* b1  = reinterpret_cast<const __nv_bfloat16*>(&b1v);
    const auto* x0  = reinterpret_cast<const __nv_bfloat16*>(&x0v);

    uint4 x1v{};
    const auto* x1 = reinterpret_cast<const __nv_bfloat16*>(&x1v);
    if (t >= 1) {
        x1v = reinterpret_cast<const uint4*>(x + (row - 1) * kDflashHidden)[tid];
    }

    uint4 ov;
    auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = (__bfloat162float(b0[i]) + d0) * __bfloat162float(x0[i]);
        if (t >= 1) acc += (__bfloat162float(b1[i]) + d1) * __bfloat162float(x1[i]);
        ob[i] = __float2bfloat16(acc);
    }
    reinterpret_cast<uint4*>(y_out + row * kDflashHidden)[tid] = ov;
}

__global__ void dflash_conv_finish_add_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ sub_out, const __nv_bfloat16* __restrict__ proj_out,
    const __nv_bfloat16* __restrict__ base_kernel, __nv_bfloat16* __restrict__ residual_inout,
    const __nv_bfloat16* __restrict__ norm_w, std::int32_t B_blk, std::int32_t norm_start_row,
    float eps, __nv_bfloat16* __restrict__ norm_out) {
    const int t   = static_cast<int>(blockIdx.x);
    const int b   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int g   = tid >> 1;
    const std::int64_t row = static_cast<std::int64_t>(b) * B_blk + t;
    __shared__ float smem[8];

    const __nv_bfloat16* proj_row = proj_out + row * 512;
    const float d0                = __bfloat162float(proj_row[2 * kDflashConvGroups + g]);
    const float d1                = __bfloat162float(proj_row[3 * kDflashConvGroups + g]);

    const uint4 b0v = reinterpret_cast<const uint4*>(base_kernel + 2 * kDflashHidden)[tid];
    const uint4 b1v = reinterpret_cast<const uint4*>(base_kernel + 3 * kDflashHidden)[tid];
    const uint4 x0v = reinterpret_cast<const uint4*>(sub_out + row * kDflashHidden)[tid];
    const uint4 rv  = reinterpret_cast<const uint4*>(residual_inout + row * kDflashHidden)[tid];
    const auto* b0  = reinterpret_cast<const __nv_bfloat16*>(&b0v);
    const auto* b1  = reinterpret_cast<const __nv_bfloat16*>(&b1v);
    const auto* x0  = reinterpret_cast<const __nv_bfloat16*>(&x0v);
    const auto* rb  = reinterpret_cast<const __nv_bfloat16*>(&rv);

    uint4 x1v{};
    const auto* x1 = reinterpret_cast<const __nv_bfloat16*>(&x1v);
    if (t >= 1) {
        x1v = reinterpret_cast<const uint4*>(sub_out + (row - 1) * kDflashHidden)[tid];
    }

    float svals[8];
    float ss = 0.0f;
    uint4 rnewv;
    auto* rnewb = reinterpret_cast<__nv_bfloat16*>(&rnewv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = (__bfloat162float(b0[i]) + d0) * __bfloat162float(x0[i]);
        if (t >= 1) acc += (__bfloat162float(b1[i]) + d1) * __bfloat162float(x1[i]);
        const float conv_bf16  = __bfloat162float(__float2bfloat16(acc));
        const float sum        = conv_bf16 + __bfloat162float(rb[i]);
        const __nv_bfloat16 sb = __float2bfloat16(sum);
        rnewb[i]               = sb;
        svals[i]               = __bfloat162float(sb);
        ss += svals[i] * svals[i];
    }
    reinterpret_cast<uint4*>(residual_inout + row * kDflashHidden)[tid] = rnewv;

    if (t < norm_start_row) return;
    const float rstd = rsqrtf(block_sum_256(ss, smem) * (1.0f / float(kDflashHidden)) + eps);
    const uint4 wv   = reinterpret_cast<const uint4*>(norm_w)[tid];
    const auto* wb   = reinterpret_cast<const __nv_bfloat16*>(&wv);
    uint4 nov;
    auto* nob = reinterpret_cast<__nv_bfloat16*>(&nov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        nob[i] = __float2bfloat16(svals[i] * rstd * __bfloat162float(wb[i]));
    }
    const std::int64_t out_row =
        static_cast<std::int64_t>(b) * (B_blk - norm_start_row) + (t - norm_start_row);
    reinterpret_cast<uint4*>(norm_out + out_row * kDflashHidden)[tid] = nov;
}

// ---------------------------------------------------------------------------
// 6. Block Q/K head RMSNorm + NeoX 1D RoPE + V split

__global__ void dflash_qk_norm_rope_kernel(const __nv_bfloat16* __restrict__ qkv,
                                           const __nv_bfloat16* __restrict__ q_norm_w,
                                           const __nv_bfloat16* __restrict__ k_norm_w,
                                           const std::int32_t* __restrict__ frontier_dev,
                                           std::int32_t B_blk, float eps,
                                           __nv_bfloat16* __restrict__ q_out,
                                           __nv_bfloat16* __restrict__ k_out,
                                           __nv_bfloat16* __restrict__ v_out) {
    const int t    = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);  // 0..15: Q, 16..17: K, 18..19: V
    const int b    = static_cast<int>(blockIdx.z);
    const int tid  = static_cast<int>(threadIdx.x); // 0..63
    const std::int64_t row_idx = static_cast<std::int64_t>(b) * B_blk + t;
    const __nv_bfloat16* row =
        qkv + row_idx * (kDflashHidden + 2 * kDflashKvDim);

    if (head >= kDflashQHeads + kDflashKvHeads) {
        const int vh             = head - (kDflashQHeads + kDflashKvHeads);
        const __nv_bfloat16* src = row + kDflashHidden + kDflashKvDim + vh * kDflashHeadDim;
        __nv_bfloat16* dst       = v_out + row_idx * kDflashKvDim + vh * kDflashHeadDim;
        dst[tid]      = src[tid];
        dst[tid + 64] = src[tid + 64];
        return;
    }

    __shared__ float warp_ss[2];
    const bool is_q          = head < kDflashQHeads;
    const __nv_bfloat16* src = is_q ? (row + head * kDflashHeadDim)
                                    : (row + kDflashHidden + (head - kDflashQHeads) * kDflashHeadDim);
    const __nv_bfloat16* nw  = is_q ? q_norm_w : k_norm_w;

    const float x0 = __bfloat162float(src[tid]);
    const float x1 = __bfloat162float(src[tid + 64]);
    float ss       = warp_sum(x0 * x0 + x1 * x1);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    const float rstd = rsqrtf((warp_ss[0] + warp_ss[1]) * (1.0f / float(kDflashHeadDim)) + eps);

    const float n0 = x0 * rstd * __bfloat162float(nw[tid]);
    const float n1 = x1 * rstd * __bfloat162float(nw[tid + 64]);
    float s, c;
    rope_sincos(frontier_dev[b] + t, tid, s, c);

    __nv_bfloat16* dst =
        is_q ? (q_out + row_idx * kDflashHidden + head * kDflashHeadDim)
             : (k_out + row_idx * kDflashKvDim + (head - kDflashQHeads) * kDflashHeadDim);
    dst[tid]      = __float2bfloat16(n0 * c - n1 * s);
    dst[tid + 64] = __float2bfloat16(n1 * c + n0 * s);
}

// ---------------------------------------------------------------------------
// 7. Tensor Core m16n8k16 Split-K Causal Sliding-Window GQA Attention (16 Q / 2 KV, GQA=8, D=128)
// Each warp processes 16 queries (2 block positions x 8 GQA heads) against 16-key SMEM tiles via
// BF16 Tensor Core MMA (mma.m16n8k16) + ldmatrix.x4(.trans) + hardware exp2f.
// 1 CTA (64 threads = 2 warps) handles 4 block positions x all 8 GQA heads for 1 KV head,
// cutting global K/V ring traffic by 4x vs per-Q-pair CTAs.

constexpr int kAttnTileKeys   = 16;
constexpr int kAttnSmemStride = kDflashHeadDim + 8;  // 136 BF16 = 272 B (16B aligned, low bank conflict)

__device__ __forceinline__ unsigned df_smem_u32(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void df_ldmatrix_x4(std::uint32_t& r0, std::uint32_t& r1,
                                               std::uint32_t& r2, std::uint32_t& r3,
                                               unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void df_ldmatrix_x4_trans(std::uint32_t& r0, std::uint32_t& r1,
                                                     std::uint32_t& r2, std::uint32_t& r3,
                                                     unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void df_swa_mma_bf16(float (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                                std::uint32_t a2, std::uint32_t a3,
                                                std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int NumSplits>
__launch_bounds__(64) __global__
    void dflash_swa_split_tc_kernel(const __nv_bfloat16* __restrict__ q_all,
                                    const __nv_bfloat16* __restrict__ k_block_all,
                                    const __nv_bfloat16* __restrict__ v_block_all,
                                    const __nv_bfloat16* __restrict__ k_ring_pool,
                                    const __nv_bfloat16* __restrict__ v_ring_pool,
                                    const std::int32_t* __restrict__ frontier_dev,
                                    const std::int32_t* __restrict__ slots_dev, std::int32_t B,
                                    std::int32_t sliding_window, std::int32_t ring_mask,
                                    std::int32_t ring_cap, bool is_causal,
                                    float* __restrict__ split_ws_all,
                                    __nv_bfloat16* __restrict__ attn_out_all) {
    const int split_id = static_cast<int>(blockIdx.x);        // 0..NumSplits-1
    const int b        = static_cast<int>(blockIdx.y) / kDflashKvHeads;
    const int kv_h     = static_cast<int>(blockIdx.y) % kDflashKvHeads;
    const int q_group  = static_cast<int>(blockIdx.z);        // 0 or 1 (4 block pos per CTA)
    const int tid      = static_cast<int>(threadIdx.x);       // 0..63
    const int warp     = tid >> 5;                            // 0..1
    const int lane     = tid & 31;
    const int g        = lane >> 2;                           // 0..7 (GQA head offset)
    const int c        = lane & 3;                            // 0..3 (pair index)
    const int q0       = q_group * 4 + warp * 2;
    const int q1       = q0 + 1;
    const int qh       = kv_h * 8 + g;
    const int slot     = slots_dev ? slots_dev[b] : 0;

    const __nv_bfloat16* q       = q_all + static_cast<std::int64_t>(b) * B * kDflashHidden;
    const __nv_bfloat16* k_block = k_block_all + static_cast<std::int64_t>(b) * B * kDflashKvDim;
    const __nv_bfloat16* v_block = v_block_all + static_cast<std::int64_t>(b) * B * kDflashKvDim;
    const std::int64_t ring_off  = static_cast<std::int64_t>(slot) * ring_cap * kDflashKvDim;
    const __nv_bfloat16* k_ring  = k_ring_pool + ring_off;
    const __nv_bfloat16* v_ring  = v_ring_pool + ring_off;
    float* split_ws =
        split_ws_all + static_cast<std::int64_t>(b) * (dflash_attn_workspace_bytes() / sizeof(float));

    const std::int32_t frontier = frontier_dev[b];
    const std::int32_t lo_all   = max(0, frontier - (sliding_window - 1));
    const std::int32_t hi_all   = frontier + B - 1;
    const std::int32_t total_k  = hi_all - lo_all + 1;
    const std::int32_t per      = (total_k + NumSplits - 1) / NumSplits;
    const std::int32_t k_begin  = lo_all + split_id * per;
    const std::int32_t k_end    = min(hi_all + 1, k_begin + per);

    const bool act0 = (q0 < B);
    const bool act1 = (q1 < B);

    float* out0 = nullptr;
    float* out1 = nullptr;
    if constexpr (NumSplits > 1) {
        if (act0) {
            out0 = split_ws +
                   ((static_cast<std::int64_t>(q0) * kDflashQHeads + qh) * kDflashAttnSplits +
                    split_id) *
                       kDflashAttnSplitStride;
        }
        if (act1) {
            out1 = split_ws +
                   ((static_cast<std::int64_t>(q1) * kDflashQHeads + qh) * kDflashAttnSplits +
                    split_id) *
                       kDflashAttnSplitStride;
        }
        if (k_begin >= k_end) {
            if (c == 0) {
                if (act0) {
                    out0[kDflashHeadDim]     = -INFINITY;
                    out0[kDflashHeadDim + 1] = 0.0f;
                }
                if (act1) {
                    out1[kDflashHeadDim]     = -INFINITY;
                    out1[kDflashHeadDim + 1] = 0.0f;
                }
            }
            return;
        }
    }

    // Load Q[16, 128] permanently into warp registers for mma.m16n8k16 (8 k-steps x 4 regs).
    std::uint32_t qf[8][4];
    const __nv_bfloat16* q0_base =
        act0 ? (q + (static_cast<std::int64_t>(q0) * kDflashQHeads + qh) * kDflashHeadDim)
             : nullptr;
    const __nv_bfloat16* q1_base =
        act1 ? (q + (static_cast<std::int64_t>(q1) * kDflashQHeads + qh) * kDflashHeadDim)
             : nullptr;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int col0 = ks * 16 + 2 * c;
        const int col1 = col0 + 8;
        qf[ks][0] = act0 ? *reinterpret_cast<const std::uint32_t*>(q0_base + col0) : 0u;
        qf[ks][1] = act1 ? *reinterpret_cast<const std::uint32_t*>(q1_base + col0) : 0u;
        qf[ks][2] = act0 ? *reinterpret_cast<const std::uint32_t*>(q0_base + col1) : 0u;
        qf[ks][3] = act1 ? *reinterpret_cast<const std::uint32_t*>(q1_base + col1) : 0u;
    }

    const std::int32_t p_q0 = frontier + q0;
    const std::int32_t p_q1 = frontier + q1;
    const std::int32_t lo0  = max(0, p_q0 - (sliding_window - 1));
    const std::int32_t hi0  = is_causal ? p_q0 : (frontier + B - 1);
    const std::int32_t lo1  = max(0, p_q1 - (sliding_window - 1));
    const std::int32_t hi1  = is_causal ? p_q1 : (frontier + B - 1);

    constexpr float kScaleLog2e = 0.08838834764831844f * 1.4426950408889634f;

    float o[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    __shared__ __align__(16) __nv_bfloat16 s_k[kAttnTileKeys][kAttnSmemStride];
    __shared__ __align__(16) __nv_bfloat16 s_v[kAttnTileKeys][kAttnSmemStride];

    const int km_row = (lane & 7) + ((lane & 16) ? 8 : 0);
    const int vm_row = (lane & 7) + ((lane & 8) ? 8 : 0);

    for (std::int32_t p0 = k_begin; p0 < k_end; p0 += kAttnTileKeys) {
        const int count = min(kAttnTileKeys, k_end - p0);
        // 64 threads x 4 passes = 256 uint4 loads for K and V (16 keys x 128 dims).
#pragma unroll
        for (int lp = 0; lp < 4; ++lp) {
            const int ltid     = tid + lp * 64;
            const int load_tk  = ltid >> 4;
            const int load_dim = (ltid & 15) * 8;
            if (load_tk < count) {
                const std::int32_t p = p0 + load_tk;
                const __nv_bfloat16* kp;
                const __nv_bfloat16* vp;
                if (p < frontier) {
                    const std::int32_t rslot = p & ring_mask;
                    kp = k_ring + static_cast<std::int64_t>(rslot) * kDflashKvDim +
                         kv_h * kDflashHeadDim + load_dim;
                    vp = v_ring + static_cast<std::int64_t>(rslot) * kDflashKvDim +
                         kv_h * kDflashHeadDim + load_dim;
                } else {
                    const std::int32_t bi = p - frontier;
                    kp = k_block + static_cast<std::int64_t>(bi) * kDflashKvDim +
                         kv_h * kDflashHeadDim + load_dim;
                    vp = v_block + static_cast<std::int64_t>(bi) * kDflashKvDim +
                         kv_h * kDflashHeadDim + load_dim;
                }
                *reinterpret_cast<uint4*>(&s_k[load_tk][load_dim]) =
                    *reinterpret_cast<const uint4*>(kp);
                *reinterpret_cast<uint4*>(&s_v[load_tk][load_dim]) =
                    *reinterpret_cast<const uint4*>(vp);
            } else {
                *reinterpret_cast<uint4*>(&s_k[load_tk][load_dim]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_v[load_tk][load_dim]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (act0) {
            // Check if this tile has ANY unmasked key for either q0 or q1.
            const std::int32_t tile_hi = p0 + count - 1;
            const std::int32_t max_hi  = act1 ? hi1 : hi0;
            const std::int32_t min_lo  = lo0;
            if (p0 <= max_hi && tile_hi >= min_lo) {
                // 1. QK^T: [16, 128] x [16, 128]^T -> s0 (keys 0..7), s1 (keys 8..15)
                float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int km_col = ks * 16 + ((lane & 8) ? 8 : 0);
                    std::uint32_t kb0, kb1, kb2, kb3;
                    df_ldmatrix_x4(kb0, kb1, kb2, kb3, df_smem_u32(&s_k[km_row][km_col]));
                    df_swa_mma_bf16(s0, qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], kb0, kb1);
                    df_swa_mma_bf16(s1, qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], kb2, kb3);
                }

                // 2. Causal / window mask + base-2 online softmax (only 2 shuffles per row!)
                const std::int32_t pk0 = p0 + 2 * c;
                const std::int32_t pk1 = pk0 + 1;
                const std::int32_t pk2 = pk0 + 8;
                const std::int32_t pk3 = pk1 + 8;

                const std::int32_t eff_hi0 = min(tile_hi, hi0);
                s0[0] = (pk0 >= lo0 && pk0 <= eff_hi0) ? (s0[0] * kScaleLog2e) : -INFINITY;
                s0[1] = (pk1 >= lo0 && pk1 <= eff_hi0) ? (s0[1] * kScaleLog2e) : -INFINITY;
                s1[0] = (pk2 >= lo0 && pk2 <= eff_hi0) ? (s1[0] * kScaleLog2e) : -INFINITY;
                s1[1] = (pk3 >= lo0 && pk3 <= eff_hi0) ? (s1[1] * kScaleLog2e) : -INFINITY;

                const std::int32_t eff_hi1 = min(tile_hi, hi1);
                s0[2] = (act1 && pk0 >= lo1 && pk0 <= eff_hi1) ? (s0[2] * kScaleLog2e) : -INFINITY;
                s0[3] = (act1 && pk1 >= lo1 && pk1 <= eff_hi1) ? (s0[3] * kScaleLog2e) : -INFINITY;
                s1[2] = (act1 && pk2 >= lo1 && pk2 <= eff_hi1) ? (s1[2] * kScaleLog2e) : -INFINITY;
                s1[3] = (act1 && pk3 >= lo1 && pk3 <= eff_hi1) ? (s1[3] * kScaleLog2e) : -INFINITY;

                float rm0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
                rm0       = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
                rm0       = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));

                float rm1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
                rm1       = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
                rm1       = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

                const float m0_new = fmaxf(m0, rm0);
                const float a0     = (m0 == -INFINITY || m0_new == -INFINITY) ? 0.0f : exp2f(m0 - m0_new);
                const float p00    = (s0[0] == -INFINITY) ? 0.0f : exp2f(s0[0] - m0_new);
                const float p01    = (s0[1] == -INFINITY) ? 0.0f : exp2f(s0[1] - m0_new);
                const float p02    = (s1[0] == -INFINITY) ? 0.0f : exp2f(s1[0] - m0_new);
                const float p03    = (s1[1] == -INFINITY) ? 0.0f : exp2f(s1[1] - m0_new);
                float rl0          = (p00 + p01) + (p02 + p03);
                rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
                rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
                l0 = fmaf(l0, a0, rl0);
                m0 = m0_new;

                const float m1_new = fmaxf(m1, rm1);
                const float a1     = (m1 == -INFINITY || m1_new == -INFINITY) ? 0.0f : exp2f(m1 - m1_new);
                const float p10    = (s0[2] == -INFINITY) ? 0.0f : exp2f(s0[2] - m1_new);
                const float p11    = (s0[3] == -INFINITY) ? 0.0f : exp2f(s0[3] - m1_new);
                const float p12    = (s1[2] == -INFINITY) ? 0.0f : exp2f(s1[2] - m1_new);
                const float p13    = (s1[3] == -INFINITY) ? 0.0f : exp2f(s1[3] - m1_new);
                float rl1          = (p10 + p11) + (p12 + p13);
                rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
                rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
                l1 = fmaf(l1, a1, rl1);
                m1 = m1_new;

#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o[dt][0] *= a0;
                    o[dt][1] *= a0;
                    o[dt][2] *= a1;
                    o[dt][3] *= a1;
                }

                // Pack P[16, 16] directly into A-operand registers for mma.m16n8k16.
                const __nv_bfloat162 pa0_b = __floats2bfloat162_rn(p00, p01);
                const __nv_bfloat162 pa1_b = __floats2bfloat162_rn(p10, p11);
                const __nv_bfloat162 pa2_b = __floats2bfloat162_rn(p02, p03);
                const __nv_bfloat162 pa3_b = __floats2bfloat162_rn(p12, p13);
                const std::uint32_t pa0    = *reinterpret_cast<const std::uint32_t*>(&pa0_b);
                const std::uint32_t pa1    = *reinterpret_cast<const std::uint32_t*>(&pa1_b);
                const std::uint32_t pa2    = *reinterpret_cast<const std::uint32_t*>(&pa2_b);
                const std::uint32_t pa3    = *reinterpret_cast<const std::uint32_t*>(&pa3_b);

                // 3. PV: [16, 16] x [16, 128] -> o[16][4] via ldmatrix.x4.trans + mma.m16n8k16
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int vm_col = j * 16 + ((lane & 16) ? 8 : 0);
                    std::uint32_t vb0, vb1, vb2, vb3;
                    df_ldmatrix_x4_trans(vb0, vb1, vb2, vb3, df_smem_u32(&s_v[vm_row][vm_col]));
                    df_swa_mma_bf16(o[2 * j], pa0, pa1, pa2, pa3, vb0, vb1);
                    df_swa_mma_bf16(o[2 * j + 1], pa0, pa1, pa2, pa3, vb2, vb3);
                }
            }
        }
        __syncthreads();
    }

    if constexpr (NumSplits == 1) {
        __nv_bfloat16* attn_out =
            attn_out_all + static_cast<std::int64_t>(b) * B * kDflashHidden;
        if (act0) {
            const float inv_l0 = 1.0f / l0;
            __nv_bfloat16* dst0 =
                attn_out + (static_cast<std::int64_t>(q0) * kDflashQHeads + qh) * kDflashHeadDim;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const __nv_bfloat162 pv =
                    __floats2bfloat162_rn(o[dt][0] * inv_l0, o[dt][1] * inv_l0);
                *reinterpret_cast<std::uint32_t*>(dst0 + dt * 8 + 2 * c) =
                    *reinterpret_cast<const std::uint32_t*>(&pv);
            }
        }
        if (act1) {
            const float inv_l1 = 1.0f / l1;
            __nv_bfloat16* dst1 =
                attn_out + (static_cast<std::int64_t>(q1) * kDflashQHeads + qh) * kDflashHeadDim;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const __nv_bfloat162 pv =
                    __floats2bfloat162_rn(o[dt][2] * inv_l1, o[dt][3] * inv_l1);
                *reinterpret_cast<std::uint32_t*>(dst1 + dt * 8 + 2 * c) =
                    *reinterpret_cast<const std::uint32_t*>(&pv);
            }
        }
    } else {
        if (act0) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                *reinterpret_cast<float2*>(out0 + dt * 8 + 2 * c) =
                    make_float2(o[dt][0], o[dt][1]);
            }
            if (c == 0) {
                out0[kDflashHeadDim]     = m0;
                out0[kDflashHeadDim + 1] = l0;
            }
        }
        if (act1) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                *reinterpret_cast<float2*>(out1 + dt * 8 + 2 * c) =
                    make_float2(o[dt][2], o[dt][3]);
            }
            if (c == 0) {
                out1[kDflashHeadDim]     = m1;
                out1[kDflashHeadDim + 1] = l1;
            }
        }
    }
}

template <int NumSplits>
__launch_bounds__(128) __global__
    void dflash_swa_merge_kernel(const float* __restrict__ split_ws_all, std::int32_t B_blk,
                                 __nv_bfloat16* __restrict__ attn_out_all) {
    static_assert(NumSplits >= 2 && NumSplits <= kDflashAttnSplits);
    // 4 warps = 128 threads: each warp handles 32 head-dims (1 float/lane) or 1 warp per 32 dims
    // Wait: 1 warp per (qh, q_idx) = 4 warps handle 4 Q heads per CTA (grid.x = 4) for higher ILP.
    const int warp  = static_cast<int>(threadIdx.x) >> 5;  // 0..3
    const int lane  = static_cast<int>(threadIdx.x) & 31;  // 0..31
    const int qh    = static_cast<int>(blockIdx.x) * 4 + warp;  // 0..15
    const int q_idx = static_cast<int>(blockIdx.y);             // 0..B-1
    const int b     = static_cast<int>(blockIdx.z);             // 0..batch-1

    const float* split_ws =
        split_ws_all + static_cast<std::int64_t>(b) * (dflash_attn_workspace_bytes() / sizeof(float));
    __nv_bfloat16* attn_out =
        attn_out_all + static_cast<std::int64_t>(b) * B_blk * kDflashHidden;

    const float* base =
        split_ws + (static_cast<std::int64_t>(q_idx) * kDflashQHeads + qh) * kDflashAttnSplits *
                       kDflashAttnSplitStride;

    const bool valid_s = (lane < NumSplits);
    const float* my_p  = base + (valid_s ? lane : 0) * kDflashAttnSplitStride;
    const float my_m   = valid_s ? my_p[kDflashHeadDim] : -INFINITY;
    const float my_l   = valid_s ? my_p[kDflashHeadDim + 1] : 0.0f;
    const float m_max  = warp_max(my_l > 0.0f ? my_m : -INFINITY);
    const float my_w   = (my_l > 0.0f) ? exp2f(my_m - m_max) : 0.0f;
    const float l_tot  = df_warp_sum(my_l * my_w);
    const unsigned active_mask = __ballot_sync(0xffffffffu, my_l > 0.0f);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    unsigned m = active_mask;
    while (m) {
        const int s  = __ffs(m) - 1;
        m &= m - 1;
        const float w  = __shfl_sync(0xffffffffu, my_w, s);
        const float4 v = *reinterpret_cast<const float4*>(base + s * kDflashAttnSplitStride + lane * 4);
        acc0 = fmaf(v.x, w, acc0);
        acc1 = fmaf(v.y, w, acc1);
        acc2 = fmaf(v.z, w, acc2);
        acc3 = fmaf(v.w, w, acc3);
    }

    const float inv_l = 1.0f / l_tot;
    uint2 ov;
    auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
    ob[0]    = __float2bfloat16(acc0 * inv_l);
    ob[1]    = __float2bfloat16(acc1 * inv_l);
    ob[2]    = __float2bfloat16(acc2 * inv_l);
    ob[3]    = __float2bfloat16(acc3 * inv_l);
    *reinterpret_cast<uint2*>(
        attn_out + (static_cast<std::int64_t>(q_idx) * kDflashQHeads + qh) * kDflashHeadDim +
        lane * 4) = ov;
}

// ---------------------------------------------------------------------------
// 8. Exact 2-stage top-16 extraction via 32-lane descending bitonic merge

__device__ __forceinline__ unsigned long long warp_sort32_desc(unsigned long long v, int lane) {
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

// Merge 16 incoming keys (held in lanes 0..15) into sorted top16 (held in lanes 0..15).
__device__ __forceinline__ unsigned long long warp_merge_top16(unsigned long long top16,
                                                               unsigned long long in16, int lane) {
    const unsigned long long from_lo = __shfl_xor_sync(0xffffffffu, in16, 16);
    const unsigned long long v       = (lane < 16) ? top16 : from_lo;
    return warp_sort32_desc(v, lane);
}

__launch_bounds__(256) __global__
    void dflash_topk16_stage1_kernel(const float* __restrict__ logits, std::int32_t vocab,
                                     unsigned long long* __restrict__ tile_ws) {
    const int tile = static_cast<int>(blockIdx.x);  // 0..kDflashTopkTiles-1
    const int row  = static_cast<int>(blockIdx.y);  // 0..rows-1
    const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const float* row_ptr = logits + static_cast<std::int64_t>(row) * vocab;
    const int tile_len   = (vocab + kDflashTopkTiles - 1) / kDflashTopkTiles;
    const int t_begin    = tile * tile_len;
    const int t_end      = min(vocab, t_begin + tile_len);

    // Each warp scans strided 32-element chunks of [t_begin, t_end).
    unsigned long long top16 = 0ull;  // lanes 0..15 hold sorted top-16
    for (int base = t_begin + warp * 32; base < t_end; base += 256) {
        const int v                  = base + lane;
        const unsigned long long key = (v < t_end) ? score_id_order_key(row_ptr[v], v) : 0ull;
        const unsigned long long thresh = __shfl_sync(0xffffffffu, top16, 15);
        if (__any_sync(0xffffffffu, key > thresh)) {
            // Merge lower 16 incoming keys (lanes 0..15)
            const bool any_lo = (__ballot_sync(0xffffffffu, key > thresh) & 0xFFFFu) != 0u;
            if (any_lo) top16 = warp_merge_top16(top16, key, lane);
            // Merge upper 16 incoming keys (lanes 16..31)
            const unsigned long long hi_key = __shfl_xor_sync(0xffffffffu, key, 16);
            const unsigned long long thresh2 = __shfl_sync(0xffffffffu, top16, 15);
            const bool any_hi = (__ballot_sync(0xffffffffu, hi_key > thresh2) & 0xFFFFu) != 0u;
            if (any_hi) top16 = warp_merge_top16(top16, hi_key, lane);
        }
    }

    // Reduce 8 warps' top-16 into 1 tile top-16 in shared memory.
    __shared__ unsigned long long smem[8][16];
    if (lane < 16) smem[warp][lane] = top16;
    __syncthreads();

    if (warp == 0) {
        unsigned long long merged = (lane < 16) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const unsigned long long cand = (lane < 16) ? smem[w][lane] : 0ull;
            merged                        = warp_merge_top16(merged, cand, lane);
        }
        if (lane < 16) {
            tile_ws[(static_cast<std::int64_t>(row) * kDflashTopkTiles + tile) *
                        kDflashSelectorTopK +
                    lane] = merged;
        }
    }
}

__launch_bounds__(256) __global__
    void dflash_topk16_stage2_kernel(const unsigned long long* __restrict__ tile_ws,
                                     const std::int32_t* __restrict__ id_map,
                                     const float* __restrict__ supp_logits,
                                     const std::int32_t* __restrict__ supp_ids,
                                     const std::int32_t* __restrict__ supp_count_dev,
                                     float* __restrict__ out_vals,
                                     std::int32_t* __restrict__ out_ids) {
    const int row  = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..7, each warp reduces 8 tiles
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const unsigned long long* row_tiles =
        tile_ws + static_cast<std::int64_t>(row) * kDflashTopkTiles * kDflashSelectorTopK;

    unsigned long long top16 = 0ull;
    for (int t = warp; t < kDflashTopkTiles; t += 8) {
        const unsigned long long cand =
            (lane < 16) ? row_tiles[t * kDflashSelectorTopK + lane] : 0ull;
        top16 = warp_merge_top16(top16, cand, lane);
    }

    __shared__ unsigned long long smem[8][16];
    if (lane < 16) smem[warp][lane] = top16;
    __syncthreads();

    unsigned long long merged = 0ull;
    if (warp == 0) {
        merged = (lane < 16) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const unsigned long long cand = (lane < 16) ? smem[w][lane] : 0ull;
            merged                        = warp_merge_top16(merged, cand, lane);
        }
        if (id_map && lane < 16 && merged != 0ull) {
            const int local_id = id_from_order_key(merged);
            const float score  = score_from_order_key(merged);
            merged             = score_id_order_key(score, id_map[local_id]);
        }
        if (id_map) {
            // Re-sort in global token-id tie-break order in case id_map is non-monotonic.
            merged = warp_merge_top16(merged, 0ull, lane);
        }
    }

    if (supp_logits != nullptr && supp_ids != nullptr && supp_count_dev != nullptr) {
        const int n_supp = min(*supp_count_dev, kDflashMaxSupplement);
        if (n_supp > 0) {
            const float* srow          = supp_logits + static_cast<std::int64_t>(row) * kDflashMaxSupplement;
            unsigned long long stop16  = 0ull;
            for (int base = warp * 32; base < n_supp; base += 256) {
                const int j = base + lane;
                const unsigned long long key =
                    (j < n_supp) ? score_id_order_key(srow[j], supp_ids[j]) : 0ull;
                const unsigned long long thresh = __shfl_sync(0xffffffffu, stop16, 15);
                if (__any_sync(0xffffffffu, key > thresh)) {
                    const bool any_lo = (__ballot_sync(0xffffffffu, key > thresh) & 0xFFFFu) != 0u;
                    if (any_lo) stop16 = warp_merge_top16(stop16, key, lane);
                    const unsigned long long hi_key = __shfl_xor_sync(0xffffffffu, key, 16);
                    const unsigned long long thresh2 = __shfl_sync(0xffffffffu, stop16, 15);
                    const bool any_hi =
                        (__ballot_sync(0xffffffffu, hi_key > thresh2) & 0xFFFFu) != 0u;
                    if (any_hi) stop16 = warp_merge_top16(stop16, hi_key, lane);
                }
            }
            __syncthreads();
            if (lane < 16) smem[warp][lane] = stop16;
            __syncthreads();
            if (warp == 0) {
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const unsigned long long cand = (lane < 16) ? smem[w][lane] : 0ull;
                    merged                        = warp_merge_top16(merged, cand, lane);
                }
            }
        }
    }

    if (warp == 0 && lane < 16) {
        out_vals[row * kDflashSelectorTopK + lane] = score_from_order_key(merged);
        out_ids[row * kDflashSelectorTopK + lane]  = id_from_order_key(merged);
    }
}

// ---------------------------------------------------------------------------
// 8b. Supplement row scorer (<= 512 out-of-draft-vocab rows of full lm_head)

template <int MaxRows>
__launch_bounds__(128) __global__
    void dflash_score_supplement_fp8_kernel(const __nv_bfloat16* __restrict__ x_all,
                                            std::int32_t total_rows,
                                            const std::uint8_t* __restrict__ lm_codes,
                                            const __nv_bfloat16* __restrict__ lm_scales,
                                            const std::int32_t* __restrict__ supp_ids,
                                            const std::int32_t* __restrict__ supp_count_dev,
                                            float* __restrict__ supp_logits_all) {
    const int n_supp = min(*supp_count_dev, kDflashMaxSupplement);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;  // 0..3
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int r      = static_cast<int>(blockIdx.y) * 4 + warp;
    if (r >= n_supp) return;

    const int r0_tok = static_cast<int>(blockIdx.x) * MaxRows;
    const int rows   = min(MaxRows, total_rows - r0_tok);
    if (rows <= 0) return;
    const __nv_bfloat16* x = x_all + static_cast<std::int64_t>(r0_tok) * kDflashHidden;
    float* supp_logits     = supp_logits_all + static_cast<std::int64_t>(r0_tok) * kDflashMaxSupplement;

    const std::int32_t tok   = supp_ids[r];
    const std::uint8_t* wrow = lm_codes + static_cast<std::int64_t>(tok) * kDflashHidden;
    const float scale        = __bfloat162float(lm_scales[tok]);

    float acc[MaxRows];
#pragma unroll
    for (int s = 0; s < MaxRows; ++s) acc[s] = 0.0f;

    // K = 2048 = 4 chunks * 32 lanes * 16 elements/lane.
    for (int c = 0; c < 4; ++c) {
        const int col = (c * 32 + lane) * 16;
        const uint4 wq = *reinterpret_cast<const uint4*>(wrow + col);
        const std::uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
        float wf[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_fp8x2_e4m3 lo, hi;
            lo.__x        = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
            hi.__x        = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
            const float2 a = static_cast<float2>(lo);
            const float2 b = static_cast<float2>(hi);
            wf[4 * i + 0] = a.x;
            wf[4 * i + 1] = a.y;
            wf[4 * i + 2] = b.x;
            wf[4 * i + 3] = b.y;
        }
#pragma unroll
        for (int s = 0; s < MaxRows; ++s) {
            if (s < rows) {
                const __nv_bfloat16* xp = x + static_cast<std::int64_t>(s) * kDflashHidden + col;
                const uint4 xv0         = *reinterpret_cast<const uint4*>(xp);
                const uint4 xv1         = *reinterpret_cast<const uint4*>(xp + 8);
                const auto* xb0         = reinterpret_cast<const __nv_bfloat16*>(&xv0);
                const auto* xb1         = reinterpret_cast<const __nv_bfloat16*>(&xv1);
                float a                 = acc[s];
#pragma unroll
                for (int j = 0; j < 8; ++j) a = fmaf(wf[j], __bfloat162float(xb0[j]), a);
#pragma unroll
                for (int j = 0; j < 8; ++j) a = fmaf(wf[8 + j], __bfloat162float(xb1[j]), a);
                acc[s] = a;
            }
        }
    }

    if constexpr (MaxRows == 7) {
        const float s0 = warp_sum4(acc[0], acc[1], acc[2], acc[3], lane);
        const float s1 = warp_sum4(acc[4], acc[5], acc[6], 0.0f, lane);
        if ((lane & 7) == 0) {
            const int g = lane >> 3;
            if (g < rows) supp_logits[static_cast<std::int64_t>(g) * kDflashMaxSupplement + r] = s0 * scale;
            if (g < 3 && (4 + g) < rows) {
                supp_logits[static_cast<std::int64_t>(4 + g) * kDflashMaxSupplement + r] = s1 * scale;
            }
        }
    } else {
        for (int s = 0; s < rows; ++s) {
            const float tot = df_warp_sum(acc[s]);
            if (lane == 0) {
                supp_logits[static_cast<std::int64_t>(s) * kDflashMaxSupplement + r] = tot * scale;
            }
        }
    }
}

__launch_bounds__(128) __global__
    void dflash_score_supplement_bf16_kernel(const __nv_bfloat16* __restrict__ x_all,
                                             std::int32_t total_rows,
                                             const __nv_bfloat16* __restrict__ lm_weight,
                                             const std::int32_t* __restrict__ supp_ids,
                                             const std::int32_t* __restrict__ supp_count_dev,
                                             float* __restrict__ supp_logits_all) {
    const int n_supp = min(*supp_count_dev, kDflashMaxSupplement);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int r      = static_cast<int>(blockIdx.y) * 4 + warp;
    if (r >= n_supp) return;

    const int r0_tok = static_cast<int>(blockIdx.x) * 7;
    const int rows   = min(7, total_rows - r0_tok);
    if (rows <= 0) return;
    const __nv_bfloat16* x = x_all + static_cast<std::int64_t>(r0_tok) * kDflashHidden;
    float* supp_logits     = supp_logits_all + static_cast<std::int64_t>(r0_tok) * kDflashMaxSupplement;

    const std::int32_t tok     = supp_ids[r];
    const __nv_bfloat16* wrow  = lm_weight + static_cast<std::int64_t>(tok) * kDflashHidden;
    for (int s = 0; s < rows; ++s) {
        const __nv_bfloat16* xrow = x + static_cast<std::int64_t>(s) * kDflashHidden;
        float acc                 = 0.0f;
        for (int col = lane * 8; col < kDflashHidden; col += 256) {
            const uint4 wv = *reinterpret_cast<const uint4*>(wrow + col);
            const uint4 xv = *reinterpret_cast<const uint4*>(xrow + col);
            const auto* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
            const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf(__bfloat162float(wb[j]), __bfloat162float(xb[j]), acc);
        }
        const float tot = df_warp_sum(acc);
        if (lane == 0) {
            supp_logits[static_cast<std::int64_t>(s) * kDflashMaxSupplement + r] = tot;
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Lazy Sequential DFlash2 Candidate Selector Walk (1 CTA, 512 threads = 16 warps, 1 warp/cand)

__launch_bounds__(512) __global__ void dflash_select_candidates_kernel(
    const float* __restrict__ topk_vals, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ g_proj, const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb, const std::int32_t* __restrict__ anchor_dev,
    const std::int32_t* __restrict__ frontier_dev, const std::uint32_t* __restrict__ seq_dev,
    const SamplingConfig* __restrict__ cfg_ptr, std::int32_t slots, std::int32_t out_stride,
    std::int32_t* __restrict__ drafts_out, DraftDistribution* __restrict__ dists_out,
    float draft_temp_scale, bool match_truncation) {
    const int b    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);  // 0..511
    const int warp = tid >> 5;                       // 0..15 (1 warp per candidate)
    const int lane = tid & 31;                       // 0..31 (8 dims per lane = 256)

    __shared__ float s_pg[kDflashSelectorRank];
    __shared__ float scores[kDflashSelectorTopK];
    __shared__ std::int32_t s_pred;
    __shared__ std::int32_t s_cids[kDflashSelectorTopK];

    const std::int64_t in_off  = static_cast<std::int64_t>(b) * slots;
    const std::int64_t out_off = static_cast<std::int64_t>(b) * (out_stride > 0 ? out_stride : slots);
    topk_vals  += in_off * kDflashSelectorTopK;
    topk_ids   += in_off * kDflashSelectorTopK;
    g_proj     += in_off * kDflashSelectorRank;
    drafts_out += out_off;
    if (dists_out) dists_out += out_off;

    const SamplingConfig cfg    = cfg_ptr[b];
    const bool greedy           = !(cfg.temperature > 0.0f);
    const std::int32_t frontier = frontier_dev[b];
    const std::uint32_t seq     = seq_dev ? seq_dev[b] : 0u;

    if (tid == 0) s_pred = anchor_dev[b];
    __syncthreads();

    for (int i = 0; i < slots; ++i) {
        const std::int32_t pred = s_pred;
        if (tid < kDflashSelectorRank) {
            s_pg[tid] = __bfloat162float(
                            pred_cb[static_cast<std::int64_t>(pred) * kDflashSelectorRank + tid]) *
                        g_proj[i * kDflashSelectorRank + tid];
        }
        if (tid < kDflashSelectorTopK) {
            s_cids[tid] = topk_ids[i * kDflashSelectorTopK + tid];
        }
        __syncthreads();

        // All 16 candidates scored in parallel: warp `warp` owns candidate `warp`.
        const std::int32_t cid = s_cids[warp];
        const int col          = lane * 8;
        const uint4 sv = *reinterpret_cast<const uint4*>(
            succ_cb + static_cast<std::int64_t>(cid) * kDflashSelectorRank + col);
        const auto* sb = reinterpret_cast<const __nv_bfloat16*>(&sv);
        float acc      = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc = fmaf(s_pg[col + j], __bfloat162float(sb[j]), acc);
        }
        const float dot = df_warp_sum(acc);
        if (lane == 0) {
            scores[warp] = topk_vals[i * kDflashSelectorTopK + warp] + dot;
        }
        __syncthreads();

        if (tid == 0) {
            int best = 0;
            if (greedy) {
                float best_s = scores[0];
                for (int c = 1; c < kDflashSelectorTopK; ++c) {
                    if (scores[c] > best_s) {
                        best_s = scores[c];
                        best   = c;
                    }
                }
                if (dists_out) dists_out[i].n = 0;
            } else {
                // Sort 16 candidates descending so top_p/min_p truncation mirrors target sampler.
                int order[kDflashSelectorTopK];
                for (int c = 0; c < kDflashSelectorTopK; ++c) order[c] = c;
                if (match_truncation) {
                    for (int a = 1; a < kDflashSelectorTopK; ++a) {
                        const int key_idx  = order[a];
                        const float key_sc = scores[key_idx];
                        int b              = a - 1;
                        while (b >= 0 && scores[order[b]] < key_sc) {
                            order[b + 1] = order[b];
                            --b;
                        }
                        order[b + 1] = key_idx;
                    }
                }
                float max_s = scores[order[0]];
                if (!match_truncation) {
                    for (int c = 1; c < kDflashSelectorTopK; ++c) {
                        if (scores[c] > max_s) max_s = scores[c];
                    }
                }
                const float inv_t = 1.0f / (cfg.temperature * draft_temp_scale);
                float probs[kDflashSelectorTopK];
                float z = 0.0f;
                for (int c = 0; c < kDflashSelectorTopK; ++c) {
                    probs[c] = expf((scores[order[c]] - max_s) * inv_t);
                    z += probs[c];
                }
                int support = kDflashSelectorTopK;
                if (match_truncation) {
                    const int k_cap = (cfg.top_k > 0 && cfg.top_k < kDflashSelectorTopK)
                                          ? cfg.top_k
                                          : kDflashSelectorTopK;
                    const float min_p_thresh = (cfg.min_p > 0.0f) ? cfg.min_p * probs[0] : -1.0f;
                    const bool top_p_active  = (cfg.top_p > 0.0f && cfg.top_p < 1.0f);
                    const float top_p_target = cfg.top_p * z;
                    float cum                = 0.0f;
                    support                  = 0;
                    for (int c = 0; c < k_cap; ++c) {
                        if (min_p_thresh >= 0.0f && probs[c] < min_p_thresh) break;
                        cum += probs[c];
                        support = c + 1;
                        if (top_p_active && cum >= top_p_target) break;
                    }
                    if (support < 1) support = 1;
                    z = 0.0f;
                    for (int c = 0; c < support; ++c) z += probs[c];
                }
                const float inv_z = 1.0f / z;
                for (int c = 0; c < support; ++c) probs[c] *= inv_z;

                if (dists_out) {
                    dists_out[i].n = support;
                    for (int c = 0; c < support; ++c) {
                        dists_out[i].ids[c]   = s_cids[order[c]];
                        dists_out[i].probs[c] = probs[c];
                    }
                }
                const float u =
                    sampling_uniform(cfg.seed, frontier + 1 + i, kSamplePurposeDraft, seq);
                float cdf = 0.0f;
                int pick  = support - 1;
                for (int c = 0; c < support; ++c) {
                    cdf += probs[c];
                    if (u < cdf) {
                        pick = c;
                        break;
                    }
                }
                best = order[pick];
            }
            const std::int32_t chosen = s_cids[best];
            drafts_out[i]             = chosen;
            s_pred                    = chosen;
        }
        __syncthreads();
    }
}

}  // namespace

void dflash_capture_tap(const __nv_bfloat16* mix, std::int32_t T, std::int32_t row_offset,
                        std::int32_t slot, __nv_bfloat16* feat_out, cudaStream_t stream) {
    const std::int32_t count = T - row_offset;
    if (count <= 0) return;
    dflash_capture_tap_kernel<<<dim3(unsigned(count)), 256, 0, stream>>>(mix, row_offset, slot,
                                                                         feat_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, std::int32_t T, float eps,
                         __nv_bfloat16* out, cudaStream_t stream) {
    if (T <= 0) return;
    dflash_rmsnorm_bf16_kernel<<<dim3(unsigned(T)), 256, 0, stream>>>(x, w, eps, out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_context_kv_write(const __nv_bfloat16* kv_raw, const __nv_bfloat16* k_norm_w,
                             const std::int32_t* pos0_dev, const std::int32_t* valid_count_dev,
                             std::int32_t T, std::int32_t pos0_host, std::int32_t ring_cap,
                             float eps, __nv_bfloat16* k_ring, __nv_bfloat16* v_ring,
                             cudaStream_t stream, std::int32_t batch,
                             const std::int32_t* slots_dev) {
    if (T <= 0 || batch <= 0) return;
    if ((ring_cap & (ring_cap - 1)) != 0) {
        throw std::invalid_argument("dflash_context_kv_write: ring_cap must be power of 2");
    }
    dflash_context_kv_write_kernel<<<dim3(unsigned(T), 2 * kDflashKvHeads, unsigned(batch)), 64, 0,
                                     stream>>>(kv_raw, k_norm_w, pos0_dev, valid_count_dev,
                                               pos0_host, ring_cap - 1, ring_cap, T, slots_dev, eps,
                                               k_ring, v_ring);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_embed_block(const __nv_bfloat16* embed_table, const std::int32_t* anchor_dev,
                        std::int32_t mask_token_id, const __nv_bfloat16* ln0_w, std::int32_t B,
                        float eps, __nv_bfloat16* x_out, __nv_bfloat16* norm0_out,
                        const std::int32_t* pos0_dev, const std::int32_t* add_count_dev,
                        std::int32_t* frontier_out, cudaStream_t stream, std::int32_t batch) {
    dflash_embed_block_kernel<<<dim3(unsigned(B), unsigned(batch)), 256, 0, stream>>>(
        embed_table, anchor_dev, mask_token_id, ln0_w, B, eps, x_out, norm0_out, pos0_dev,
        add_count_dev, frontier_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_conv_prepare(const __nv_bfloat16* x, const __nv_bfloat16* proj_out,
                         const __nv_bfloat16* base_kernel, std::int32_t B, __nv_bfloat16* y_out,
                         cudaStream_t stream, std::int32_t batch) {
    dflash_conv_prepare_kernel<<<dim3(unsigned(B), unsigned(batch)), 256, 0, stream>>>(
        x, proj_out, base_kernel, B, y_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_conv_finish_add_rmsnorm(const __nv_bfloat16* sub_out, const __nv_bfloat16* proj_out,
                                    const __nv_bfloat16* base_kernel,
                                    __nv_bfloat16* residual_inout, const __nv_bfloat16* norm_w,
                                    std::int32_t B, std::int32_t norm_start_row, float eps,
                                    __nv_bfloat16* norm_out, cudaStream_t stream,
                                    std::int32_t batch) {
    dflash_conv_finish_add_rmsnorm_kernel<<<dim3(unsigned(B), unsigned(batch)), 256, 0, stream>>>(
        sub_out, proj_out, base_kernel, residual_inout, norm_w, B, norm_start_row, eps, norm_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_qk_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                         const __nv_bfloat16* k_norm_w, const std::int32_t* frontier_dev,
                         std::int32_t B, float eps, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                         __nv_bfloat16* v_out, cudaStream_t stream, std::int32_t batch) {
    dflash_qk_norm_rope_kernel<<<
        dim3(unsigned(B), kDflashQHeads + 2 * kDflashKvHeads, unsigned(batch)), 64, 0, stream>>>(
        qkv, q_norm_w, k_norm_w, frontier_dev, B, eps, q_out, k_out, v_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_swa_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_block,
                          const __nv_bfloat16* v_block, const __nv_bfloat16* k_ring,
                          const __nv_bfloat16* v_ring, const std::int32_t* frontier_dev,
                          std::int32_t B, std::int32_t sliding_window, std::int32_t ring_cap,
                          bool is_causal, __nv_bfloat16* attn_out, float* split_ws,
                          cudaStream_t stream, std::int32_t batch,
                          const std::int32_t* slots_dev) {
    if ((ring_cap & (ring_cap - 1)) != 0) {
        throw std::invalid_argument("dflash_swa_attention: ring_cap must be power of 2");
    }
    const unsigned q_groups = (B > 4) ? 2u : 1u;
    auto run = [&](auto splits_tag) {
        constexpr int NS = decltype(splits_tag)::value;
        dflash_swa_split_tc_kernel<NS><<<dim3(NS, kDflashKvHeads * unsigned(batch), q_groups), 64,
                                         0, stream>>>(q, k_block, v_block, k_ring, v_ring,
                                                      frontier_dev, slots_dev, B, sliding_window,
                                                      ring_cap - 1, ring_cap, is_causal, split_ws,
                                                      attn_out);
        CUDA_CHECK(cudaGetLastError());
        if constexpr (NS > 1) {
            dflash_swa_merge_kernel<NS><<<dim3(kDflashQHeads / 4, unsigned(B), unsigned(batch)),
                                          128, 0, stream>>>(split_ws, B, attn_out);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    if (batch <= 2) run(std::integral_constant<int, 32>{});
    else if (batch <= 8) run(std::integral_constant<int, 16>{});
    else run(std::integral_constant<int, 8>{});
}

void dflash_score_supplement_fp8(const __nv_bfloat16* x, std::int32_t rows,
                                 const std::uint8_t* lm_codes, const __nv_bfloat16* lm_scales,
                                 const std::int32_t* supp_ids, const std::int32_t* supp_count_dev,
                                 float* supp_logits, cudaStream_t stream) {
    if (rows <= 0) return;
    constexpr unsigned kBlocks = unsigned(kDflashMaxSupplement / 4);  // 128 CTAs x 4 warps = 512
    const unsigned chunks      = static_cast<unsigned>((rows + 6) / 7);
    dflash_score_supplement_fp8_kernel<7><<<dim3(chunks, kBlocks), 128, 0, stream>>>(
        x, rows, lm_codes, lm_scales, supp_ids, supp_count_dev, supp_logits);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_score_supplement_bf16(const __nv_bfloat16* x, std::int32_t rows,
                                  const __nv_bfloat16* lm_weight, const std::int32_t* supp_ids,
                                  const std::int32_t* supp_count_dev, float* supp_logits,
                                  cudaStream_t stream) {
    if (rows <= 0) return;
    constexpr unsigned kBlocks = unsigned(kDflashMaxSupplement / 4);
    const unsigned chunks      = static_cast<unsigned>((rows + 6) / 7);
    dflash_score_supplement_bf16_kernel<<<dim3(chunks, kBlocks), 128, 0, stream>>>(
        x, rows, lm_weight, supp_ids, supp_count_dev, supp_logits);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_topk16(const float* logits, std::int32_t rows, std::int32_t vocab,
                   const std::int32_t* id_map, unsigned long long* tile_ws, float* out_vals,
                   std::int32_t* out_ids, cudaStream_t stream, const float* supp_logits,
                   const std::int32_t* supp_ids, const std::int32_t* supp_count_dev) {
    dflash_topk16_stage1_kernel<<<dim3(kDflashTopkTiles, unsigned(rows)), 256, 0, stream>>>(
        logits, vocab, tile_ws);
    CUDA_CHECK(cudaGetLastError());
    dflash_topk16_stage2_kernel<<<dim3(unsigned(rows)), 256, 0, stream>>>(
        tile_ws, id_map, supp_logits, supp_ids, supp_count_dev, out_vals, out_ids);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_select_candidates(const float* topk_vals, const std::int32_t* topk_ids,
                              const float* g_proj, const __nv_bfloat16* pred_cb,
                              const __nv_bfloat16* succ_cb, const std::int32_t* anchor_dev,
                              const std::int32_t* frontier_dev, const std::uint32_t* seq_dev,
                              const SamplingConfig* config, std::int32_t slots,
                              std::int32_t* drafts_out, DraftDistribution* dists_out,
                              cudaStream_t stream, std::int32_t batch, std::int32_t out_stride) {
    static const float kDraftTempScale = [] {
        if (const char* env = std::getenv("QWENGINE_DFLASH_DRAFT_TEMP_SCALE")) {
            const float v = std::strtof(env, nullptr);
            if (v > 0.05f && v < 10.0f) return v;
        }
        return 1.0f;
    }();
    static const bool kMatchTrunc = [] {
        if (const char* env = std::getenv("QWENGINE_DFLASH_MATCH_TRUNC")) {
            return (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0);
        }
        return false;
    }();
    dflash_select_candidates_kernel<<<dim3(unsigned(batch)), 512, 0, stream>>>(
        topk_vals, topk_ids, g_proj, pred_cb, succ_cb, anchor_dev, frontier_dev, seq_dev, config,
        slots, out_stride, drafts_out, dists_out, kDraftTempScale, kMatchTrunc);
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 10. L2-resident NVFP4 draft head quantization + SM120 Blackwell MMA kernel

namespace {

__device__ __forceinline__ std::uint8_t quantize_e2m1_scalar(float v) {
    const std::uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a           = fabsf(v);
    std::uint8_t mag        = 0u;
    if (a < 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.50f) mag = 4u;
    else if (a < 3.50f) mag = 5u;
    else if (a < 5.00f) mag = 6u;
    else mag = 7u;
    return sign | mag;
}

// One CTA (128 threads = 128 groups of 16 elements = 2048 dims) per output row.
__launch_bounds__(128) __global__ void dflash_quantize_draft_head_nvfp4_kernel(
    const std::uint8_t* __restrict__ lm_codes, const __nv_bfloat16* __restrict__ lm_scales,
    const std::int32_t* __restrict__ vocab, std::int32_t rows,
    std::uint8_t* __restrict__ dst_codes, std::uint8_t* __restrict__ dst_scales,
    float* __restrict__ dst_row_scales) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int g            = static_cast<int>(threadIdx.x);  // 0..127 (group of 16)
    const std::int32_t tok = vocab[r];
    if (g == 0) {
        dst_row_scales[r] = __bfloat162float(lm_scales[tok]);
    }
    const std::uint8_t* src = lm_codes + static_cast<std::int64_t>(tok) * kDflashHidden + g * 16;
    const uint4 wq          = *reinterpret_cast<const uint4*>(src);
    const std::uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
    float vals[16];
    float gmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8x2_e4m3 lo, hi;
        lo.__x         = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
        hi.__x         = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
        const float2 a = static_cast<float2>(lo);
        const float2 b = static_cast<float2>(hi);
        vals[4 * i + 0] = a.x;
        vals[4 * i + 1] = a.y;
        vals[4 * i + 2] = b.x;
        vals[4 * i + 3] = b.y;
        gmax = fmaxf(gmax, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
    }
    const __nv_fp8_e4m3 gs_fp8 = __nv_fp8_e4m3(gmax * (1.0f / 6.0f));
    const float gs             = static_cast<float>(gs_fp8);
    const float inv_gs         = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
    dst_scales[static_cast<std::int64_t>(r) * (kDflashHidden / 16) + g] = gs_fp8.__x;

    std::uint8_t packed[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint8_t lo = quantize_e2m1_scalar(vals[2 * i] * inv_gs);
        const std::uint8_t hi = quantize_e2m1_scalar(vals[2 * i + 1] * inv_gs);
        packed[i]             = static_cast<std::uint8_t>((hi << 4) | lo);
    }
    *reinterpret_cast<uint2*>(dst_codes + static_cast<std::int64_t>(r) * (kDflashHidden / 2) +
                              g * 8) = *reinterpret_cast<const uint2*>(packed);
}

__device__ __forceinline__ uint4 df_ld_evict_last_u4(const void* p, std::uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ std::uint16_t df_ld_evict_last_u16(const void* p, std::uint64_t pol) {
    std::uint16_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ void df_decode_nvfp4(uint4 q, std::uint16_t s, std::uint32_t (&o)[16]) {
    std::uint32_t s2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(s2) : "h"(s));
    const float2 sf       = __half22float2(*reinterpret_cast<const __half2*>(&s2));
    const __nv_bfloat162 slo = __float2bfloat162_rn(sf.x);
    const __nv_bfloat162 shi = __float2bfloat162_rn(sf.y);
    const std::uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        std::uint32_t h[4];
        asm("{\n"
            ".reg .b8 b0, b1, b2, b3;\n"
            "mov.b32 {b0, b1, b2, b3}, %4;\n"
            "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
            "cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
            "cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
            "cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
            "}"
            : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
            : "r"(words[w]));
        const __nv_bfloat162 sc = w < 2 ? slo : shi;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const __nv_bfloat162 cs = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h[b]), sc);
            o[4 * w + b]            = *reinterpret_cast<const std::uint32_t*>(&cs);
        }
    }
}

__device__ __forceinline__ void df_mma_bf16(float (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                            std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                            std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 4 warps x 4 K-chunks (32 cols/lane -> 128 cols/warp-step -> 512 cols/step x 4 iters = 2048).
// Each CTA decodes 16 weight rows ONCE and computes kChunks x 8 tokens (8, 16, or 32 rows/CTA)
// so batched DFlash2 reuses decoded NVFP4 weights in registers across up to 32 tokens!
template <int kChunks>
__global__ void __launch_bounds__(128, kChunks <= 4 ? 6 : 4)
    dflash_draft_head_nvfp4_kernel(const __nv_bfloat16* __restrict__ x_all, int total_rows,
                                   const std::uint8_t* __restrict__ codes,
                                   const std::uint8_t* __restrict__ scales,
                                   const float* __restrict__ row_scales, int N,
                                   float* __restrict__ logits_all) {
    constexpr int K        = kDflashHidden;  // 2048
    constexpr int CB       = K / 2;          // 1024
    constexpr int SB       = K / 16;         // 128
    constexpr int kWarps   = 4;
    constexpr int kIters   = (K / 128) / kWarps;  // 4
    __shared__ float red[kWarps][32][4];

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int g      = lane >> 2;  // 0..7
    const int t      = lane & 3;   // 0..3
    const int r0_tok = static_cast<int>(blockIdx.x) * (8 * kChunks);
    const int tile   = static_cast<int>(blockIdx.y);
    const int r0     = tile * 16 + g;
    const int r1     = r0 + 8;

    const std::uint64_t wpol     = l2::policy<l2::Evict::last>();
    const std::uint8_t* wrow0    = codes + static_cast<std::int64_t>(r0) * CB;
    const std::uint8_t* wsrow0   = scales + static_cast<std::int64_t>(r0) * SB;
    const std::uint8_t* wrow1    = codes + static_cast<std::int64_t>(r1) * CB;
    const std::uint8_t* wsrow1   = scales + static_cast<std::int64_t>(r1) * SB;

    auto load_w_step = [&](int c, uint4& q0, std::uint16_t& s0, uint4& q1, std::uint16_t& s1) {
        q0 = df_ld_evict_last_u4(wrow0 + 16 * c, wpol);
        s0 = df_ld_evict_last_u16(wsrow0 + 2 * c, wpol);
        q1 = df_ld_evict_last_u4(wrow1 + 16 * c, wpol);
        s1 = df_ld_evict_last_u16(wsrow1 + 2 * c, wpol);
    };
    auto load_x_step = [&](int ch, int c, std::uint32_t (&xv)[16]) {
        const int tok = r0_tok + ch * 8 + g;
        if (tok < total_rows) {
            const std::uint8_t* xp =
                reinterpret_cast<const std::uint8_t*>(x_all + static_cast<std::int64_t>(tok) * K + 32 * c);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const uint4 xq = *reinterpret_cast<const uint4*>(xp + 16 * v);
                xv[4 * v + 0]  = xq.x;
                xv[4 * v + 1]  = xq.y;
                xv[4 * v + 2]  = xq.z;
                xv[4 * v + 3]  = xq.w;
            }
        } else {
#pragma unroll
            for (int v = 0; v < 16; ++v) xv[v] = 0u;
        }
    };

    uint4 nq0, nq1;
    std::uint16_t ns0, ns1;
    load_w_step(4 * warp + t, nq0, ns0, nq1, ns1);

    float d[kChunks][4];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        d[ch][0] = d[ch][1] = d[ch][2] = d[ch][3] = 0.0f;
    }
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int c             = 4 * (warp + it * kWarps) + t;
        const uint4 cq0         = nq0;
        const std::uint16_t cs0 = ns0;
        const uint4 cq1         = nq1;
        const std::uint16_t cs1 = ns1;
        if (it + 1 < kIters) {
            load_w_step(4 * (warp + (it + 1) * kWarps) + t, nq0, ns0, nq1, ns1);
        }
        std::uint32_t a[16], b[16];
        df_decode_nvfp4(cq0, cs0, a);
        df_decode_nvfp4(cq1, cs1, b);
#pragma unroll
        for (int ch = 0; ch < kChunks; ++ch) {
            if (r0_tok + ch * 8 < total_rows) {
                std::uint32_t cx[16];
                load_x_step(ch, c, cx);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    df_mma_bf16(d[ch], a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], cx[2 * i],
                                cx[2 * i + 1]);
                }
            }
        }
    }

    const float f0 = row_scales[r0];
    const float f1 = row_scales[r1];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        if (ch > 0) __syncthreads();
#pragma unroll
        for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[ch][v];
        __syncthreads();
        if (warp == 0) {
            const int base_tok = r0_tok + ch * 8;
            const int M        = min(8, total_rows - base_tok);
            if (M > 0) {
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int ww = 0; ww < kWarps; ++ww)
#pragma unroll
                    for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
                float* logits = logits_all + static_cast<std::int64_t>(base_tok) * N;
                const int n0  = 2 * t;
                const int n1  = 2 * t + 1;
                if (n0 < M) {
                    logits[static_cast<std::int64_t>(n0) * N + r0] = s[0] * f0;
                    logits[static_cast<std::int64_t>(n0) * N + r1] = s[2] * f1;
                }
                if (n1 < M) {
                    logits[static_cast<std::int64_t>(n1) * N + r0] = s[1] * f0;
                    logits[static_cast<std::int64_t>(n1) * N + r1] = s[3] * f1;
                }
            }
        }
    }
}

}  // namespace

void dflash_quantize_draft_head_nvfp4(const std::uint8_t* lm_codes, const __nv_bfloat16* lm_scales,
                                      const std::int32_t* vocab, std::int32_t rows,
                                      std::uint8_t* dst_codes, std::uint8_t* dst_scales,
                                      float* dst_row_scales, cudaStream_t stream) {
    if (rows <= 0) return;
    dflash_quantize_draft_head_nvfp4_kernel<<<dim3(unsigned(rows)), 128, 0, stream>>>(
        lm_codes, lm_scales, vocab, rows, dst_codes, dst_scales, dst_row_scales);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_draft_head_nvfp4(const __nv_bfloat16* x, std::int32_t rows,
                             const std::uint8_t* codes, const std::uint8_t* scales,
                             const float* row_scales, std::int32_t N, float* logits,
                             cudaStream_t stream) {
    if (rows <= 0) return;
    if ((N % 16) != 0) {
        throw std::invalid_argument("dflash_draft_head_nvfp4: requires N % 16 == 0");
    }
    if (rows <= 8) {
        dflash_draft_head_nvfp4_kernel<1><<<dim3(1u, unsigned(N / 16)), 128, 0, stream>>>(
            x, int(rows), codes, scales, row_scales, int(N), logits);
    } else if (rows <= 16) {
        dflash_draft_head_nvfp4_kernel<2><<<dim3(1u, unsigned(N / 16)), 128, 0, stream>>>(
            x, int(rows), codes, scales, row_scales, int(N), logits);
    } else {
        const unsigned blocks_x = static_cast<unsigned>((rows + 31) / 32);
        dflash_draft_head_nvfp4_kernel<4><<<dim3(blocks_x, unsigned(N / 16)), 128, 0, stream>>>(
            x, int(rows), codes, scales, row_scales, int(N), logits);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 11. NVFP4 DFlash2 MLP quantization + fused SwiGLU gate_up & down kernels

namespace {

__device__ __forceinline__ uint4 df_ld_evict_first_u4(const void* p, std::uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ std::uint16_t df_ld_evict_first_u16(const void* p, std::uint64_t pol) {
    std::uint16_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    return v;
}

// One CTA (256 threads) per output row; supports any K multiple of 16.
__launch_bounds__(256) __global__ void dflash_quantize_bf16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ src, int N, int K, bool interleave_halves,
    std::uint8_t* __restrict__ dst_codes, std::uint8_t* __restrict__ dst_scales,
    float* __restrict__ dst_row_scales) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= N) return;
    const int src_row = interleave_halves ? ((r & 1) ? (N / 2 + (r >> 1)) : (r >> 1)) : r;
    const __nv_bfloat16* srow = src + static_cast<std::int64_t>(src_row) * K;
    const int ngroups         = K / 16;
    const int tid             = static_cast<int>(threadIdx.x);

    __shared__ float warp_max[8];
    float local_max = 0.0f;
    for (int g = tid; g < ngroups; g += 256) {
        const __nv_bfloat16* p = srow + g * 16;
#pragma unroll
        for (int i = 0; i < 16; ++i) local_max = fmaxf(local_max, fabsf(__bfloat162float(p[i])));
    }
    for (int o = 16; o > 0; o >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    }
    if ((tid & 31) == 0) warp_max[tid >> 5] = local_max;
    __syncthreads();
    float rmax = (tid < 8) ? warp_max[tid] : 0.0f;
    if (tid < 32) {
        for (int o = 4; o > 0; o >>= 1) {
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o));
        }
        if (tid == 0) warp_max[0] = rmax;
    }
    __syncthreads();
    rmax = warp_max[0];

    const float row_scale = (rmax > 0.0f) ? (rmax / (6.0f * 256.0f)) : 1.0f;
    if (tid == 0) dst_row_scales[r] = row_scale;
    const float inv_row_scale = 1.0f / row_scale;

    for (int g = tid; g < ngroups; g += 256) {
        const __nv_bfloat16* p = srow + g * 16;
        float vals[16];
        float gmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            vals[i] = __bfloat162float(p[i]) * inv_row_scale;
            gmax    = fmaxf(gmax, fabsf(vals[i]));
        }
        const __nv_fp8_e4m3 gs_fp8 = __nv_fp8_e4m3(gmax * (1.0f / 6.0f));
        const float gs             = static_cast<float>(gs_fp8);
        const float inv_gs         = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
        dst_scales[static_cast<std::int64_t>(r) * ngroups + g] = gs_fp8.__x;

        std::uint8_t packed[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint8_t lo = quantize_e2m1_scalar(vals[2 * i] * inv_gs);
            const std::uint8_t hi = quantize_e2m1_scalar(vals[2 * i + 1] * inv_gs);
            packed[i]             = static_cast<std::uint8_t>((hi << 4) | lo);
        }
        *reinterpret_cast<uint2*>(dst_codes + static_cast<std::int64_t>(r) * (K / 2) + g * 8) =
            *reinterpret_cast<const uint2*>(packed);
    }
}

// DFlash2 MLP gate|up [12288, 2048] interleaved NVFP4 + fused SwiGLU -> BF16 [total_B, 6144].
template <int kChunks>
__global__ void __launch_bounds__(128, kChunks <= 4 ? 6 : 4)
    dflash_mlp_gate_up_nvfp4_swiglu_kernel(const __nv_bfloat16* __restrict__ x_all, int total_B,
                                           const std::uint8_t* __restrict__ codes,
                                           const std::uint8_t* __restrict__ scales,
                                           const float* __restrict__ row_scales,
                                           __nv_bfloat16* __restrict__ out_all) {
    constexpr int K      = 2048;
    constexpr int I      = 6144;
    constexpr int CB     = K / 2;
    constexpr int SB     = K / 16;
    constexpr int kWarps = 4;
    constexpr int kIters = (K / 128) / kWarps;  // 4
    __shared__ float red[kWarps][32][4];

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int g      = lane >> 2;  // 0..7 (even=gate, odd=up)
    const int t      = lane & 3;   // 0..3
    const int r0_tok = static_cast<int>(blockIdx.x) * (8 * kChunks);
    const int tile   = static_cast<int>(blockIdx.y);
    const int r0     = tile * 16 + g;
    const int r1     = r0 + 8;

    const bool reuse_l2        = (gridDim.x > 1);
    const std::uint64_t wpol   = reuse_l2 ? l2::policy<l2::Evict::last>() : l2::policy<l2::Evict::first>();
    const std::uint8_t* wrow0  = codes + static_cast<std::int64_t>(r0) * CB;
    const std::uint8_t* wsrow0 = scales + static_cast<std::int64_t>(r0) * SB;
    const std::uint8_t* wrow1  = codes + static_cast<std::int64_t>(r1) * CB;
    const std::uint8_t* wsrow1 = scales + static_cast<std::int64_t>(r1) * SB;

    auto load_w_step = [&](int c, uint4& q0, std::uint16_t& s0, uint4& q1, std::uint16_t& s1) {
        q0 = reuse_l2 ? df_ld_evict_last_u4(wrow0 + 16 * c, wpol)
                      : df_ld_evict_first_u4(wrow0 + 16 * c, wpol);
        s0 = df_ld_evict_first_u16(wsrow0 + 2 * c, wpol);
        q1 = reuse_l2 ? df_ld_evict_last_u4(wrow1 + 16 * c, wpol)
                      : df_ld_evict_first_u4(wrow1 + 16 * c, wpol);
        s1 = df_ld_evict_first_u16(wsrow1 + 2 * c, wpol);
    };
    auto load_x_step = [&](int ch, int c, std::uint32_t (&xv)[16]) {
        const int tok = r0_tok + ch * 8 + g;
        if (tok < total_B) {
            const std::uint8_t* xp =
                reinterpret_cast<const std::uint8_t*>(x_all + static_cast<std::int64_t>(tok) * K + 32 * c);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const uint4 xq = *reinterpret_cast<const uint4*>(xp + 16 * v);
                xv[4 * v + 0]  = xq.x;
                xv[4 * v + 1]  = xq.y;
                xv[4 * v + 2]  = xq.z;
                xv[4 * v + 3]  = xq.w;
            }
        } else {
#pragma unroll
            for (int v = 0; v < 16; ++v) xv[v] = 0u;
        }
    };

    uint4 nq0, nq1;
    std::uint16_t ns0, ns1;
    load_w_step(4 * warp + t, nq0, ns0, nq1, ns1);

    float d[kChunks][4];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) d[ch][0] = d[ch][1] = d[ch][2] = d[ch][3] = 0.0f;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int c             = 4 * (warp + it * kWarps) + t;
        const uint4 cq0         = nq0;
        const std::uint16_t cs0 = ns0;
        const uint4 cq1         = nq1;
        const std::uint16_t cs1 = ns1;
        if (it + 1 < kIters) {
            load_w_step(4 * (warp + (it + 1) * kWarps) + t, nq0, ns0, nq1, ns1);
        }
        std::uint32_t a[16], b[16];
        df_decode_nvfp4(cq0, cs0, a);
        df_decode_nvfp4(cq1, cs1, b);
#pragma unroll
        for (int ch = 0; ch < kChunks; ++ch) {
            if (r0_tok + ch * 8 < total_B) {
                std::uint32_t cx[16];
                load_x_step(ch, c, cx);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    df_mma_bf16(d[ch], a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], cx[2 * i],
                                cx[2 * i + 1]);
                }
            }
        }
    }

    const float f0 = row_scales[r0];
    const float f1 = row_scales[r1];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        if (ch > 0) __syncthreads();
#pragma unroll
        for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[ch][v];
        __syncthreads();
        if (warp == 0) {
            const int base_tok = r0_tok + ch * 8;
            const int B        = min(8, total_B - base_tok);
            if (B > 0) {
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int ww = 0; ww < kWarps; ++ww)
#pragma unroll
                    for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
                s[0] *= f0;
                s[1] *= f0;
                s[2] *= f1;
                s[3] *= f1;
                const float u0 = __shfl_xor_sync(0xffffffffu, s[0], 4);
                const float u1 = __shfl_xor_sync(0xffffffffu, s[1], 4);
                const float u2 = __shfl_xor_sync(0xffffffffu, s[2], 4);
                const float u3 = __shfl_xor_sync(0xffffffffu, s[3], 4);
                if ((g & 1) == 0) {
                    __nv_bfloat16* out = out_all + static_cast<std::int64_t>(base_tok) * I;
                    const int p0       = tile * 8 + (g >> 1);
                    const int p1       = p0 + 4;
                    const int n0       = 2 * t;
                    const int n1       = 2 * t + 1;
                    if (n0 < B) {
                        out[static_cast<std::int64_t>(n0) * I + p0] =
                            __float2bfloat16_rn((s[0] / (1.0f + expf(-s[0]))) * u0);
                        out[static_cast<std::int64_t>(n0) * I + p1] =
                            __float2bfloat16_rn((s[2] / (1.0f + expf(-s[2]))) * u2);
                    }
                    if (n1 < B) {
                        out[static_cast<std::int64_t>(n1) * I + p0] =
                            __float2bfloat16_rn((s[1] / (1.0f + expf(-s[1]))) * u1);
                        out[static_cast<std::int64_t>(n1) * I + p1] =
                            __float2bfloat16_rn((s[3] / (1.0f + expf(-s[3]))) * u3);
                    }
                }
            }
        }
    }
}

// DFlash2 MLP down_proj [2048, 6144] NVFP4 -> BF16 [total_B, 2048].
template <int kChunks>
__global__ void __launch_bounds__(256, kChunks <= 4 ? 4 : 2)
    dflash_mlp_down_nvfp4_kernel(const __nv_bfloat16* __restrict__ x_all, int total_B,
                                 const std::uint8_t* __restrict__ codes,
                                 const std::uint8_t* __restrict__ scales,
                                 const float* __restrict__ row_scales,
                                 __nv_bfloat16* __restrict__ out_all) {
    constexpr int K      = 6144;
    constexpr int N      = 2048;
    constexpr int CB     = K / 2;
    constexpr int SB     = K / 16;
    constexpr int kWarps = 8;
    constexpr int kIters = (K / 128) / kWarps;  // 6
    __shared__ float red[kWarps][32][4];

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int r0_tok = static_cast<int>(blockIdx.x) * (8 * kChunks);
    const int tile   = static_cast<int>(blockIdx.y);
    const int r0     = tile * 16 + g;
    const int r1     = r0 + 8;

    const bool reuse_l2        = (gridDim.x > 1);
    const std::uint64_t wpol   = reuse_l2 ? l2::policy<l2::Evict::last>() : l2::policy<l2::Evict::first>();
    const std::uint8_t* wrow0  = codes + static_cast<std::int64_t>(r0) * CB;
    const std::uint8_t* wsrow0 = scales + static_cast<std::int64_t>(r0) * SB;
    const std::uint8_t* wrow1  = codes + static_cast<std::int64_t>(r1) * CB;
    const std::uint8_t* wsrow1 = scales + static_cast<std::int64_t>(r1) * SB;

    auto load_w_step = [&](int c, uint4& q0, std::uint16_t& s0, uint4& q1, std::uint16_t& s1) {
        q0 = reuse_l2 ? df_ld_evict_last_u4(wrow0 + 16 * c, wpol)
                      : df_ld_evict_first_u4(wrow0 + 16 * c, wpol);
        s0 = df_ld_evict_first_u16(wsrow0 + 2 * c, wpol);
        q1 = reuse_l2 ? df_ld_evict_last_u4(wrow1 + 16 * c, wpol)
                      : df_ld_evict_first_u4(wrow1 + 16 * c, wpol);
        s1 = df_ld_evict_first_u16(wsrow1 + 2 * c, wpol);
    };
    auto load_x_step = [&](int ch, int c, std::uint32_t (&xv)[16]) {
        const int tok = r0_tok + ch * 8 + g;
        if (tok < total_B) {
            const std::uint8_t* xp =
                reinterpret_cast<const std::uint8_t*>(x_all + static_cast<std::int64_t>(tok) * K + 32 * c);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const uint4 xq = *reinterpret_cast<const uint4*>(xp + 16 * v);
                xv[4 * v + 0]  = xq.x;
                xv[4 * v + 1]  = xq.y;
                xv[4 * v + 2]  = xq.z;
                xv[4 * v + 3]  = xq.w;
            }
        } else {
#pragma unroll
            for (int v = 0; v < 16; ++v) xv[v] = 0u;
        }
    };

    uint4 nq0, nq1;
    std::uint16_t ns0, ns1;
    load_w_step(4 * warp + t, nq0, ns0, nq1, ns1);

    float d[kChunks][4];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) d[ch][0] = d[ch][1] = d[ch][2] = d[ch][3] = 0.0f;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int c             = 4 * (warp + it * kWarps) + t;
        const uint4 cq0         = nq0;
        const std::uint16_t cs0 = ns0;
        const uint4 cq1         = nq1;
        const std::uint16_t cs1 = ns1;
        if (it + 1 < kIters) {
            load_w_step(4 * (warp + (it + 1) * kWarps) + t, nq0, ns0, nq1, ns1);
        }
        std::uint32_t a[16], b[16];
        df_decode_nvfp4(cq0, cs0, a);
        df_decode_nvfp4(cq1, cs1, b);
#pragma unroll
        for (int ch = 0; ch < kChunks; ++ch) {
            if (r0_tok + ch * 8 < total_B) {
                std::uint32_t cx[16];
                load_x_step(ch, c, cx);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    df_mma_bf16(d[ch], a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], cx[2 * i],
                                cx[2 * i + 1]);
                }
            }
        }
    }

    const float f0 = row_scales[r0];
    const float f1 = row_scales[r1];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        if (ch > 0) __syncthreads();
#pragma unroll
        for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[ch][v];
        __syncthreads();
        if (warp == 0) {
            const int base_tok = r0_tok + ch * 8;
            const int B        = min(8, total_B - base_tok);
            if (B > 0) {
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int ww = 0; ww < kWarps; ++ww)
#pragma unroll
                    for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
                __nv_bfloat16* out = out_all + static_cast<std::int64_t>(base_tok) * N;
                const int n0       = 2 * t;
                const int n1       = 2 * t + 1;
                if (n0 < B) {
                    out[static_cast<std::int64_t>(n0) * N + r0] = __float2bfloat16_rn(s[0] * f0);
                    out[static_cast<std::int64_t>(n0) * N + r1] = __float2bfloat16_rn(s[2] * f1);
                }
                if (n1 < B) {
                    out[static_cast<std::int64_t>(n1) * N + r0] = __float2bfloat16_rn(s[1] * f0);
                    out[static_cast<std::int64_t>(n1) * N + r1] = __float2bfloat16_rn(s[3] * f1);
                }
            }
        }
    }
}

// DFlash2 NVFP4 linear [N, 2048] -> BF16 [total_B, N] (used for qkv_proj [2560,2048] and o_proj [2048,2048]).
template <int kChunks>
__global__ void __launch_bounds__(128, kChunks <= 4 ? 6 : 4)
    dflash_linear_k2048_nvfp4_kernel(const __nv_bfloat16* __restrict__ x_all, int total_B,
                                     const std::uint8_t* __restrict__ codes,
                                     const std::uint8_t* __restrict__ scales,
                                     const float* __restrict__ row_scales, int N,
                                     __nv_bfloat16* __restrict__ out_all) {
    constexpr int K      = 2048;
    constexpr int CB     = K / 2;
    constexpr int SB     = K / 16;
    constexpr int kWarps = 4;
    constexpr int kIters = (K / 128) / kWarps;  // 4
    __shared__ float red[kWarps][32][4];

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int r0_tok = static_cast<int>(blockIdx.x) * (8 * kChunks);
    const int tile   = static_cast<int>(blockIdx.y);
    const int r0     = tile * 16 + g;
    const int r1     = r0 + 8;

    const bool reuse_l2        = (gridDim.x > 1);
    const std::uint64_t wpol   = reuse_l2 ? l2::policy<l2::Evict::last>() : l2::policy<l2::Evict::first>();
    const std::uint8_t* wrow0  = codes + static_cast<std::int64_t>(r0) * CB;
    const std::uint8_t* wsrow0 = scales + static_cast<std::int64_t>(r0) * SB;
    const std::uint8_t* wrow1  = codes + static_cast<std::int64_t>(r1) * CB;
    const std::uint8_t* wsrow1 = scales + static_cast<std::int64_t>(r1) * SB;

    auto load_w_step = [&](int c, uint4& q0, std::uint16_t& s0, uint4& q1, std::uint16_t& s1) {
        q0 = reuse_l2 ? df_ld_evict_last_u4(wrow0 + 16 * c, wpol)
                      : df_ld_evict_first_u4(wrow0 + 16 * c, wpol);
        s0 = df_ld_evict_first_u16(wsrow0 + 2 * c, wpol);
        q1 = reuse_l2 ? df_ld_evict_last_u4(wrow1 + 16 * c, wpol)
                      : df_ld_evict_first_u4(wrow1 + 16 * c, wpol);
        s1 = df_ld_evict_first_u16(wsrow1 + 2 * c, wpol);
    };
    auto load_x_step = [&](int ch, int c, std::uint32_t (&xv)[16]) {
        const int tok = r0_tok + ch * 8 + g;
        if (tok < total_B) {
            const std::uint8_t* xp =
                reinterpret_cast<const std::uint8_t*>(x_all + static_cast<std::int64_t>(tok) * K + 32 * c);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const uint4 xq = *reinterpret_cast<const uint4*>(xp + 16 * v);
                xv[4 * v + 0]  = xq.x;
                xv[4 * v + 1]  = xq.y;
                xv[4 * v + 2]  = xq.z;
                xv[4 * v + 3]  = xq.w;
            }
        } else {
#pragma unroll
            for (int v = 0; v < 16; ++v) xv[v] = 0u;
        }
    };

    uint4 nq0, nq1;
    std::uint16_t ns0, ns1;
    load_w_step(4 * warp + t, nq0, ns0, nq1, ns1);

    float d[kChunks][4];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) d[ch][0] = d[ch][1] = d[ch][2] = d[ch][3] = 0.0f;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int c             = 4 * (warp + it * kWarps) + t;
        const uint4 cq0         = nq0;
        const std::uint16_t cs0 = ns0;
        const uint4 cq1         = nq1;
        const std::uint16_t cs1 = ns1;
        if (it + 1 < kIters) {
            load_w_step(4 * (warp + (it + 1) * kWarps) + t, nq0, ns0, nq1, ns1);
        }
        std::uint32_t a[16], b[16];
        df_decode_nvfp4(cq0, cs0, a);
        df_decode_nvfp4(cq1, cs1, b);
#pragma unroll
        for (int ch = 0; ch < kChunks; ++ch) {
            if (r0_tok + ch * 8 < total_B) {
                std::uint32_t cx[16];
                load_x_step(ch, c, cx);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    df_mma_bf16(d[ch], a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], cx[2 * i],
                                cx[2 * i + 1]);
                }
            }
        }
    }

    const float f0 = row_scales[r0];
    const float f1 = row_scales[r1];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        if (ch > 0) __syncthreads();
#pragma unroll
        for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[ch][v];
        __syncthreads();
        if (warp == 0) {
            const int base_tok = r0_tok + ch * 8;
            const int B        = min(8, total_B - base_tok);
            if (B > 0) {
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int ww = 0; ww < kWarps; ++ww)
#pragma unroll
                    for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
                __nv_bfloat16* out = out_all + static_cast<std::int64_t>(base_tok) * N;
                const int n0       = 2 * t;
                const int n1       = 2 * t + 1;
                if (n0 < B) {
                    out[static_cast<std::int64_t>(n0) * N + r0] = __float2bfloat16_rn(s[0] * f0);
                    out[static_cast<std::int64_t>(n0) * N + r1] = __float2bfloat16_rn(s[2] * f1);
                }
                if (n1 < B) {
                    out[static_cast<std::int64_t>(n1) * N + r0] = __float2bfloat16_rn(s[1] * f0);
                    out[static_cast<std::int64_t>(n1) * N + r1] = __float2bfloat16_rn(s[3] * f1);
                }
            }
        }
    }
}

}  // namespace

void dflash_quantize_bf16_to_nvfp4(const __nv_bfloat16* src, std::int32_t N, std::int32_t K,
                                   bool interleave_halves, std::uint8_t* dst_codes,
                                   std::uint8_t* dst_scales, float* dst_row_scales,
                                   cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 16) != 0) {
        throw std::invalid_argument("dflash_quantize_bf16_to_nvfp4: invalid dimensions");
    }
    dflash_quantize_bf16_to_nvfp4_kernel<<<dim3(unsigned(N)), 256, 0, stream>>>(
        src, int(N), int(K), interleave_halves, dst_codes, dst_scales, dst_row_scales);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_mlp_gate_up_nvfp4_swiglu(const __nv_bfloat16* x, std::int32_t B,
                                     const std::uint8_t* codes, const std::uint8_t* scales,
                                     const float* row_scales, __nv_bfloat16* out,
                                     cudaStream_t stream) {
    if (B <= 0) {
        throw std::invalid_argument("dflash_mlp_gate_up_nvfp4_swiglu: B must be > 0");
    }
    if (B <= 8) {
        dflash_mlp_gate_up_nvfp4_swiglu_kernel<1><<<dim3(1u, 12288 / 16), 128, 0, stream>>>(
            x, int(B), codes, scales, row_scales, out);
    } else if (B <= 16) {
        dflash_mlp_gate_up_nvfp4_swiglu_kernel<2><<<dim3(1u, 12288 / 16), 128, 0, stream>>>(
            x, int(B), codes, scales, row_scales, out);
    } else {
        const unsigned bx = static_cast<unsigned>((B + 31) / 32);
        dflash_mlp_gate_up_nvfp4_swiglu_kernel<4><<<dim3(bx, 12288 / 16), 128, 0, stream>>>(
            x, int(B), codes, scales, row_scales, out);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dflash_mlp_down_nvfp4(const __nv_bfloat16* x, std::int32_t B, const std::uint8_t* codes,
                           const std::uint8_t* scales, const float* row_scales,
                           __nv_bfloat16* out, cudaStream_t stream) {
    if (B <= 0) {
        throw std::invalid_argument("dflash_mlp_down_nvfp4: B must be > 0");
    }
    if (B <= 8) {
        dflash_mlp_down_nvfp4_kernel<1><<<dim3(1u, 2048 / 16), 256, 0, stream>>>(
            x, int(B), codes, scales, row_scales, out);
    } else if (B <= 16) {
        dflash_mlp_down_nvfp4_kernel<2><<<dim3(1u, 2048 / 16), 256, 0, stream>>>(
            x, int(B), codes, scales, row_scales, out);
    } else {
        const unsigned bx = static_cast<unsigned>((B + 31) / 32);
        dflash_mlp_down_nvfp4_kernel<4><<<dim3(bx, 2048 / 16), 256, 0, stream>>>(
            x, int(B), codes, scales, row_scales, out);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dflash_linear_k2048_nvfp4(const __nv_bfloat16* x, std::int32_t B, const std::uint8_t* codes,
                               const std::uint8_t* scales, const float* row_scales, std::int32_t N,
                               __nv_bfloat16* out, cudaStream_t stream) {
    if (B <= 0 || (N % 16) != 0) {
        throw std::invalid_argument("dflash_linear_k2048_nvfp4: invalid B or N");
    }
    if (B <= 8) {
        dflash_linear_k2048_nvfp4_kernel<1><<<dim3(1u, unsigned(N / 16)), 128, 0, stream>>>(
            x, int(B), codes, scales, row_scales, int(N), out);
    } else if (B <= 16) {
        dflash_linear_k2048_nvfp4_kernel<2><<<dim3(1u, unsigned(N / 16)), 128, 0, stream>>>(
            x, int(B), codes, scales, row_scales, int(N), out);
    } else {
        const unsigned bx = static_cast<unsigned>((B + 31) / 32);
        dflash_linear_k2048_nvfp4_kernel<4><<<dim3(bx, unsigned(N / 16)), 128, 0, stream>>>(
            x, int(B), codes, scales, row_scales, int(N), out);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
