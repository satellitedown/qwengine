#include "kernels/dflash/dmtp.h"

#include "core/device.h"
#include "kernels/common/math.cuh"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/warp.cuh"

#include <climits>
#include "kernels/head/sampling_device.cuh"

#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr float kEps = 1e-6f;

__device__ __forceinline__ float bf16_round(float v) { return __bfloat162float(__float2bfloat16(v)); }

// Partial NeoX RoPE over the first 64 of 256 dims: inv_freq_i = 1e7^(-2i/64), i < 32.
__device__ __forceinline__ void dmtp_rope_sincos(std::int32_t pos, int i, float& sine,
                                                 float& cosine) {
    constexpr double kLnTheta  = 16.11809565095831977;  // ln(1e7)
    constexpr double kInvTwoPi = 1.59154943091895336e-01;
    constexpr double kTwoPi    = 6.28318530717958648e+00;
    const double inv           = exp(-double(i) * (2.0 / double(kDmtpRotaryDim)) * kLnTheta);
    const double angle         = double(pos) * inv;
    const float reduced        = float(angle - nearbyint(angle * kInvTwoPi) * kTwoPi);
    sincosf(reduced, &sine, &cosine);
}

// One 256-wide head (128 threads, dims tid and tid + 128): zero-centered RMSNorm (w = FP32 1 + w),
// BF16-rounded, then partial RoPE at `pos`; the thread's two values in y0 / y1.
__device__ __forceinline__ void norm_rope_values(const __nv_bfloat16* __restrict__ src,
                                                 const float* __restrict__ w, std::int32_t pos,
                                                 float* red, float* xs, float& y0, float& y1) {
    const int tid  = static_cast<int>(threadIdx.x);
    const float x0 = __bfloat162float(src[tid]);
    const float x1 = __bfloat162float(src[tid + 128]);
    const float ss = warp_sum(x0 * x0 + x1 * x1);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    const float rstd = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / 256.0f) + kEps);
    xs[tid]          = bf16_round(x0 * rstd * w[tid]);
    xs[tid + 128]    = bf16_round(x1 * rstd * w[tid + 128]);
    __syncthreads();
    float y = xs[tid];
    if (tid < kDmtpRotaryDim) {
        const int half = kDmtpRotaryDim / 2;
        float s, c;
        dmtp_rope_sincos(pos, tid & (half - 1), s, c);
        y = tid < half ? xs[tid] * c - xs[tid + half] * s : xs[tid] * c + xs[tid - half] * s;
    }
    y0 = y;
    y1 = xs[tid + 128];
}

__device__ __forceinline__ void norm_rope_head(const __nv_bfloat16* __restrict__ src,
                                               const float* __restrict__ w, std::int32_t pos,
                                               __nv_bfloat16* __restrict__ dst, float* red,
                                               float* xs) {
    float y0, y1;
    norm_rope_values(src, w, pos, red, xs, y0, y1);
    dst[threadIdx.x]       = __float2bfloat16(y0);
    dst[threadIdx.x + 128] = __float2bfloat16(y1);
}

// qwengine-fast: FP8 full-context cache. One 256-wide head (BF16-valued y0 / y1 per thread) stored
// as E4M3 bytes with a per-(token, head) scale amax / 448; the value read back is byte * scale.
__device__ __forceinline__ void store_fp8_head(float y0, float y1, unsigned char* __restrict__ dst,
                                               float* __restrict__ scale_out, float* red) {
    const int tid = static_cast<int>(threadIdx.x);
    const float m = warp_max(fmaxf(fabsf(y0), fabsf(y1)));
    if ((tid & 31) == 0) red[tid >> 5] = m;
    __syncthreads();
    const float amax  = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    const float scale = amax > 0.0f ? amax / 448.0f : 1.0f;
    dst[tid]          = __nv_fp8_e4m3(y0 / scale).__x;
    dst[tid + 128]    = __nv_fp8_e4m3(y1 / scale).__x;
    if (tid == 0) *scale_out = scale;
}

// ---------------------------------------------------------------------------
// 1. Context K/V write

__global__ void dmtp_ctx_kv_write_kernel(const __nv_bfloat16* __restrict__ kv_raw,
                                         const float* __restrict__ k_norm,
                                         const std::int32_t* __restrict__ pos0_dev,
                                         const std::int32_t* __restrict__ valid_count_dev,
                                         std::int32_t min_row, std::int32_t pos0_host,
                                         std::int32_t cache_mask, __nv_bfloat16* __restrict__ k_cache,
                                         __nv_bfloat16* __restrict__ v_cache,
                                         float* __restrict__ fp8_scales) {
    const int t = static_cast<int>(blockIdx.x) + min_row;
    if (valid_count_dev && t >= *valid_count_dev) return;
    const std::int32_t pos  = (pos0_dev ? *pos0_dev : pos0_host) + t;
    const std::int32_t slot = pos & cache_mask;
    const int head          = static_cast<int>(blockIdx.y);  // 0,1 K; 2,3 V
    const int tid           = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* row = kv_raw + static_cast<std::int64_t>(t - min_row) * (2 * kDmtpKvDim);
    if (head >= kDmtpKvHeads) {
        const int vh             = head - kDmtpKvHeads;
        const __nv_bfloat16* src = row + kDmtpKvDim + vh * kDmtpHeadDim;
        const std::int64_t off   = static_cast<std::int64_t>(slot) * kDmtpKvDim + vh * kDmtpHeadDim;
        if (fp8_scales) {
            __shared__ float vred[4];
            store_fp8_head(__bfloat162float(src[tid]), __bfloat162float(src[tid + 128]),
                           reinterpret_cast<unsigned char*>(v_cache) + off,
                           fp8_scales + static_cast<std::int64_t>(slot) * 4 + 2 + vh, vred);
            return;
        }
        __nv_bfloat16* dst = v_cache + off;
        dst[tid]       = src[tid];
        dst[tid + 128] = src[tid + 128];
        return;
    }
    __shared__ float red[4];
    __shared__ float xs[kDmtpHeadDim];
    const std::int64_t off = static_cast<std::int64_t>(slot) * kDmtpKvDim + head * kDmtpHeadDim;
    if (fp8_scales) {
        float y0, y1;
        norm_rope_values(row + head * kDmtpHeadDim, k_norm, pos, red, xs, y0, y1);
        store_fp8_head(bf16_round(y0), bf16_round(y1), reinterpret_cast<unsigned char*>(k_cache) + off,
                       fp8_scales + static_cast<std::int64_t>(slot) * 4 + head, red);
        return;
    }
    norm_rope_head(row + head * kDmtpHeadDim, k_norm, pos, k_cache + off, red, xs);
}

// ---------------------------------------------------------------------------
// 2. T1 selection (+ block frontier)

__global__ void dmtp_t1_select_kernel(const float* __restrict__ vals,
                                      const std::int32_t* __restrict__ ids,
                                      const SamplingConfig* __restrict__ cfg_ptr,
                                      const std::int32_t* __restrict__ pos0_dev,
                                      const std::int32_t* __restrict__ add_count_dev,
                                      const std::uint32_t* __restrict__ seq_dev,
                                      std::int32_t* __restrict__ frontier_out,
                                      std::int32_t* __restrict__ t1_out,
                                      DraftDistribution* __restrict__ dist_out) {
    if (threadIdx.x != 0) return;
    const std::int32_t frontier = *pos0_dev + (add_count_dev ? *add_count_dev : 0);
    *frontier_out               = frontier;
    const SamplingConfig cfg    = *cfg_ptr;
    constexpr int kN            = 16;
    if (!(cfg.temperature > 0.0f)) {
        *t1_out = ids[0];
        if (dist_out) dist_out->n = 0;
        return;
    }
    float probs[kN];
    const float u = sampling_uniform(cfg.seed, frontier, kSamplePurposeDraft, seq_dev ? *seq_dev : 0u);
    float mx = vals[0];
    for (int c = 1; c < kN; ++c) mx = fmaxf(mx, vals[c]);
    float sum = 0.0f;
    const float inv_t = 1.0f / cfg.temperature;
    for (int c = 0; c < kN; ++c) {
        probs[c] = expf((vals[c] - mx) * inv_t);
        sum += probs[c];
    }
    const float inv_sum = sum > 0.0f ? (1.0f / sum) : (1.0f / float(kN));
    int best = kN - 1;
    float cdf = 0.0f;
    for (int c = 0; c < kN; ++c) {
        probs[c] *= inv_sum;
        cdf += probs[c];
        if (best == kN - 1 && u <= cdf) best = c;
    }
    *t1_out = ids[best];
    if (dist_out) {
        dist_out->n = kN;
        for (int c = 0; c < kN; ++c) {
            dist_out->ids[c]   = ids[c];
            dist_out->probs[c] = probs[c];
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Block embedding into four FP32 streams

__global__ void dmtp_embed_block_kernel(const __nv_bfloat16* __restrict__ embed_table,
                                        const std::int32_t* __restrict__ anchor_dev,
                                        const std::int32_t* __restrict__ t1_dev,
                                        const __nv_bfloat16* __restrict__ delta,
                                        float* __restrict__ S) {
    const int s   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);  // 8 dims each
    const std::int32_t tok = s == 0 ? *anchor_dev : (s == 1 ? *t1_dev : kDmtpMaskBase + s - 1);
    const uint4 ev = reinterpret_cast<const uint4*>(embed_table + static_cast<std::int64_t>(tok) * kDmtpHidden)[tid];
    const auto* eb = reinterpret_cast<const __nv_bfloat16*>(&ev);
    float v[8];
    if (s == 1) {
        const uint4 dv = reinterpret_cast<const uint4*>(delta)[tid];
        const auto* db = reinterpret_cast<const __nv_bfloat16*>(&dv);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = bf16_round(__bfloat162float(eb[i]) + __bfloat162float(db[i]));
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(eb[i]);
    }
    float* row = S + static_cast<std::int64_t>(s) * 4 * kDmtpHidden + tid * 8;
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        float4* dst = reinterpret_cast<float4*>(row + st * kDmtpHidden);
        dst[0]      = make_float4(v[0], v[1], v[2], v[3]);
        dst[1]      = make_float4(v[4], v[5], v[6], v[7]);
    }
}

// ---------------------------------------------------------------------------
// 4. Block Q/K norm + RoPE, V split

__global__ void dmtp_qk_norm_rope_kernel(const __nv_bfloat16* __restrict__ qkvg,
                                         const float* __restrict__ q_norm,
                                         const float* __restrict__ k_norm,
                                         const std::int32_t* __restrict__ frontier_dev,
                                         __nv_bfloat16* __restrict__ q_out,
                                         __nv_bfloat16* __restrict__ k_out,
                                         __nv_bfloat16* __restrict__ v_out) {
    const int t    = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);  // 0..15 Q, 16..17 K, 18..19 V
    const int tid  = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* row = qkvg + static_cast<std::int64_t>(t) * kDmtpQkvgRows;
    const __nv_bfloat16* kv  = row + 2 * kDmtpQDim;
    if (head >= kDmtpQHeads + kDmtpKvHeads) {
        const int vh             = head - kDmtpQHeads - kDmtpKvHeads;
        const __nv_bfloat16* src = kv + kDmtpKvDim + vh * kDmtpHeadDim;
        __nv_bfloat16* dst       = v_out + static_cast<std::int64_t>(t) * kDmtpKvDim + vh * kDmtpHeadDim;
        dst[tid]       = src[tid];
        dst[tid + 128] = src[tid + 128];
        return;
    }
    __shared__ float red[4];
    __shared__ float xs[kDmtpHeadDim];
    const std::int32_t pos = *frontier_dev + t;
    if (head < kDmtpQHeads) {
        norm_rope_head(row + head * kDmtpHeadDim, q_norm, pos,
                       q_out + static_cast<std::int64_t>(t) * kDmtpQDim + head * kDmtpHeadDim, red, xs);
    } else {
        const int kh = head - kDmtpQHeads;
        norm_rope_head(kv + kh * kDmtpHeadDim, k_norm, pos,
                       k_out + static_cast<std::int64_t>(t) * kDmtpKvDim + kh * kDmtpHeadDim, red, xs);
    }
}

// ---------------------------------------------------------------------------
// 5. Split-K GQA attention. CTA = (split, kv head); warp j = block query j; lane = dims
// lane*8..+7 of all 8 query heads of the kv head (16 KV tile keys staged in shared memory).

constexpr int kTileKeys = 16;

__device__ __forceinline__ void load8(const __nv_bfloat16* p, float* out) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    const auto* b   = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = __bfloat162float(b[i]);
}

// Sums 8 per-lane partials over the warp. Returns, in every lane, the 8 full sums.
__device__ __forceinline__ void warp_sum8(const float* v, float* out, int lane) {
    const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0, b2 = (lane & 4) != 0;
    float w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float send = b4 ? v[i] : v[i + 4];
        const float keep = b4 ? v[i + 4] : v[i];
        w[i]             = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
    float x[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float send = b3 ? w[i] : w[i + 2];
        const float keep = b3 ? w[i + 2] : w[i];
        x[i]             = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    float y = (b2 ? x[1] : x[0]) + __shfl_xor_sync(0xffffffffu, b2 ? x[0] : x[1], 4);
    y += __shfl_xor_sync(0xffffffffu, y, 2);
    y += __shfl_xor_sync(0xffffffffu, y, 1);
    // Lane holds head (b4 ? 4 : 0) + (b3 ? 2 : 0) + (b2 ? 1 : 0).
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const int src = ((h >> 2) & 1) * 16 + ((h >> 1) & 1) * 8 + (h & 1) * 4;
        out[h]        = __shfl_sync(0xffffffffu, y, src);
    }
}

__launch_bounds__(256) __global__
    void dmtp_attn_split_kernel(const __nv_bfloat16* __restrict__ q,
                                const __nv_bfloat16* __restrict__ k_block,
                                const __nv_bfloat16* __restrict__ v_block,
                                const __nv_bfloat16* __restrict__ k_cache,
                                const __nv_bfloat16* __restrict__ v_cache,
                                const std::int32_t* __restrict__ frontier_dev, std::int32_t B,
                                std::int32_t lookback, std::int32_t cache_mask,
                                std::int32_t splits, float* __restrict__ split_ws) {
    constexpr int kHeads = kDmtpQHeads / kDmtpKvHeads;  // 8
    const int split      = static_cast<int>(blockIdx.x);
    const int kvh        = static_cast<int>(blockIdx.y);
    const int j          = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const bool active    = j < B;

    const std::int32_t frontier = *frontier_dev;
    const std::int32_t lo_all   = lookback < 0 ? 0 : max(0, frontier - lookback);
    const std::int32_t hi_all   = frontier + B - 1;
    const std::int32_t per      = (hi_all - lo_all + splits) / splits;
    const std::int32_t k_begin  = lo_all + split * per;
    const std::int32_t k_end    = min(hi_all + 1, k_begin + per);

    auto out_ptr = [&](int h) {
        return split_ws + ((static_cast<std::int64_t>(j) * kDmtpQHeads + kvh * kHeads + h) * splits + split) *
                              kDmtpSplitStride;
    };
    if (k_begin >= k_end) {
        if (active && lane == 0) {
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                out_ptr(h)[kDmtpHeadDim]     = -INFINITY;
                out_ptr(h)[kDmtpHeadDim + 1] = 0.0f;
            }
        }
        return;
    }
    const std::int32_t my_lo = lookback < 0 ? 0 : max(0, frontier + j - lookback);

    constexpr float kScale = 0.0625f;  // 1 / sqrt(256)
    float qr[kHeads][8];
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        if (active) {
            load8(q + (static_cast<std::int64_t>(j) * kDmtpQHeads + kvh * kHeads + h) * kDmtpHeadDim + lane * 8,
                  qr[h]);
#pragma unroll
            for (int i = 0; i < 8; ++i) qr[h][i] *= kScale;
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) qr[h][i] = 0.0f;
        }
    }
    float o[kHeads][8];
    float m[kHeads], l[kHeads];
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        m[h] = -INFINITY;
        l[h] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) o[h][i] = 0.0f;
    }

    __shared__ __align__(16) __nv_bfloat16 s_k[kTileKeys][kDmtpHeadDim];
    __shared__ __align__(16) __nv_bfloat16 s_v[kTileKeys][kDmtpHeadDim];

    for (std::int32_t p0 = k_begin; p0 < k_end; p0 += kTileKeys) {
        const int count = min(kTileKeys, k_end - p0);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int idx = static_cast<int>(threadIdx.x) * 2 + r;  // 0..511
            const int key = idx >> 5;
            const int col = (idx & 31) * 8;
            if (key < count) {
                const std::int32_t p = p0 + key;
                const __nv_bfloat16* kp;
                const __nv_bfloat16* vp;
                if (p < frontier) {
                    const std::int64_t off =
                        static_cast<std::int64_t>(p & cache_mask) * kDmtpKvDim + kvh * kDmtpHeadDim + col;
                    kp = k_cache + off;
                    vp = v_cache + off;
                } else {
                    const std::int64_t off =
                        static_cast<std::int64_t>(p - frontier) * kDmtpKvDim + kvh * kDmtpHeadDim + col;
                    kp = k_block + off;
                    vp = v_block + off;
                }
                *reinterpret_cast<uint4*>(&s_k[key][col]) = *reinterpret_cast<const uint4*>(kp);
                *reinterpret_cast<uint4*>(&s_v[key][col]) = *reinterpret_cast<const uint4*>(vp);
            }
        }
        __syncthreads();
        if (active) {
            for (int tk = max(0, my_lo - p0); tk < count; ++tk) {
                float kf[8];
                load8(&s_k[tk][lane * 8], kf);
                float part[kHeads];
#pragma unroll
                for (int h = 0; h < kHeads; ++h) {
                    float acc = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc = fmaf(qr[h][i], kf[i], acc);
                    part[h] = acc;
                }
                float dot[kHeads];
                warp_sum8(part, dot, lane);
                float vf[8];
                load8(&s_v[tk][lane * 8], vf);
#pragma unroll
                for (int h = 0; h < kHeads; ++h) {
                    const float m_new = fmaxf(m[h], dot[h]);
                    const float a     = m[h] == -INFINITY ? 0.0f : __expf(m[h] - m_new);
                    const float w     = __expf(dot[h] - m_new);
                    l[h]              = fmaf(l[h], a, w);
                    m[h]              = m_new;
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[h][i] = fmaf(o[h][i], a, w * vf[i]);
                }
            }
        }
        __syncthreads();
    }
    if (!active) return;
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        float* out = out_ptr(h);
        reinterpret_cast<float4*>(out + lane * 8)[0] = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
        reinterpret_cast<float4*>(out + lane * 8)[1] = make_float4(o[h][4], o[h][5], o[h][6], o[h][7]);
        if (lane == 0) {
            out[kDmtpHeadDim]     = m[h];
            out[kDmtpHeadDim + 1] = l[h];
        }
    }
}

__launch_bounds__(32) __global__
    void dmtp_attn_merge_kernel(const float* __restrict__ split_ws, std::int32_t splits,
                                const __nv_bfloat16* __restrict__ qkvg,
                                __nv_bfloat16* __restrict__ attn_out) {
    const int h    = static_cast<int>(blockIdx.x);
    const int j    = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const float* base =
        split_ws + (static_cast<std::int64_t>(j) * kDmtpQHeads + h) * splits * kDmtpSplitStride;

    float m_max = -INFINITY;
    for (int s = lane; s < splits; s += 32) {
        const float* p = base + static_cast<std::int64_t>(s) * kDmtpSplitStride;
        if (p[kDmtpHeadDim + 1] > 0.0f) m_max = fmaxf(m_max, p[kDmtpHeadDim]);
    }
    m_max = warp_max(m_max);

    float acc[8] = {};
    float l_tot  = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float* p = base + static_cast<std::int64_t>(s) * kDmtpSplitStride;
        const float ls = p[kDmtpHeadDim + 1];
        if (!(ls > 0.0f)) continue;
        const float w = __expf(p[kDmtpHeadDim] - m_max);
        l_tot         = fmaf(ls, w, l_tot);
        const float4 a = reinterpret_cast<const float4*>(p + lane * 8)[0];
        const float4 b = reinterpret_cast<const float4*>(p + lane * 8)[1];
        acc[0] = fmaf(a.x, w, acc[0]);
        acc[1] = fmaf(a.y, w, acc[1]);
        acc[2] = fmaf(a.z, w, acc[2]);
        acc[3] = fmaf(a.w, w, acc[3]);
        acc[4] = fmaf(b.x, w, acc[4]);
        acc[5] = fmaf(b.y, w, acc[5]);
        acc[6] = fmaf(b.z, w, acc[6]);
        acc[7] = fmaf(b.w, w, acc[7]);
    }
    const float inv_l = 1.0f / l_tot;
    float gate[8];
    load8(qkvg + static_cast<std::int64_t>(j) * kDmtpQkvgRows + kDmtpQDim + h * kDmtpHeadDim + lane * 8,
          gate);
    uint4 ov;
    auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float a = bf16_round(acc[i] * inv_l);
        ob[i]         = __float2bfloat16(a * (1.0f / (1.0f + __expf(-gate[i]))));
    }
    *reinterpret_cast<uint4*>(attn_out + (static_cast<std::int64_t>(j) * kDmtpQHeads + h) * kDmtpHeadDim +
                              lane * 8) = ov;
}

// ---------------------------------------------------------------------------
// 5b. Tensor-core block attention. Per KV head the 8 block queries x 8 query heads form 64 rows
// (row = j * 8 + h); warp w owns rows 16w..16w+15 (queries 2w, 2w+1). One CTA per (split, KV
// head) streams 16-key chunks of K/V through a 2-stage cp.async pipeline: S = Q K^T (BF16 MMA,
// FP32 accumulate), masked online softmax in exp2 units, O += P V with P (BF16) taken straight
// from the score fragments.

constexpr int kMmaWarps     = 4;
constexpr int kMmaThreads   = kMmaWarps * 32;
constexpr int kGroupHeads   = kDmtpQHeads / kDmtpKvHeads;  // 8
constexpr int kMmaRows      = kDmtpBlock * kGroupHeads;    // 64
constexpr int kChunk        = 16;
constexpr int kSmemStride   = kDmtpHeadDim + 8;  // halves per row: conflict-free ldmatrix
constexpr float kScaleLog2e = 0.0625f * 1.4426950408889634f;
constexpr float kLn2        = 0.6931471805599453f;

__device__ __forceinline__ float dmtp_exp2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
static_assert(2 * 2 * kChunk <= kMmaRows, "two K/V stages fit in the Q staging rows");

__device__ __forceinline__ void dmtp_load_chunk(__nv_bfloat16* sk, __nv_bfloat16* sv,
                                                const __nv_bfloat16* __restrict__ k_block,
                                                const __nv_bfloat16* __restrict__ v_block,
                                                const __nv_bfloat16* __restrict__ k_cache,
                                                const __nv_bfloat16* __restrict__ v_cache,
                                                std::int32_t p0, std::int32_t k_end,
                                                std::int32_t frontier, std::int32_t cache_mask,
                                                int kvh) {
    for (int i = static_cast<int>(threadIdx.x); i < kChunk * 32; i += kMmaThreads) {
        const int key            = i >> 5;
        const int part           = i & 31;
        const std::int32_t p     = p0 + key;
        const int col            = kvh * kDmtpHeadDim + part * 8;
        const __nv_bfloat16* kp  = k_cache;
        const __nv_bfloat16* vp  = v_cache;
        int bytes                = 0;  // keys past the split: zero-filled (P = 0 never meets NaN)
        if (p < k_end) {
            bytes = 16;
            if (p < frontier) {
                const std::int64_t off = static_cast<std::int64_t>(p & cache_mask) * kDmtpKvDim + col;
                kp = k_cache + off;
                vp = v_cache + off;
            } else {
                const std::int64_t off = static_cast<std::int64_t>(p - frontier) * kDmtpKvDim + col;
                kp = k_block + off;
                vp = v_block + off;
            }
        }
        cp_async_zfill<16, Cache::cg>(sk + key * kSmemStride + part * 8, kp, bytes);
        cp_async_zfill<16, Cache::cg>(sv + key * kSmemStride + part * 8, vp, bytes);
    }
    cp_commit();
}

// qwengine-fast: FP8 context cache (E4M3 [slots][2][256] K and V, scales FP32 [slots][4] =
// k0 k1 v0 v1). A raw stage holds one chunk's K bytes, V bytes and scale rows; only context keys
// (p < frontier) are fetched, the rest zero-fill.
constexpr int kRawKv    = kChunk * kDmtpHeadDim;      // bytes of one chunk's K (or V) for one head
constexpr int kRawStage = 2 * kRawKv + kChunk * 16;  // K | V | scale rows
static_assert(2 * kChunk * kSmemStride * 2 + 2 * kRawStage <= kMmaRows * kSmemStride * 2,
              "the BF16 stage and two raw FP8 stages fit in the Q staging area");

__device__ __forceinline__ void dmtp_load_chunk_fp8(unsigned char* raw,
                                                    const unsigned char* __restrict__ k_cache,
                                                    const unsigned char* __restrict__ v_cache,
                                                    const float* __restrict__ scales, std::int32_t p0,
                                                    std::int32_t k_end, std::int32_t frontier,
                                                    std::int32_t cache_mask, int kvh) {
    for (int i = static_cast<int>(threadIdx.x); i < kChunk * 16; i += kMmaThreads) {
        const int key        = i >> 4;
        const int part       = i & 15;
        const std::int32_t p = p0 + key;
        const bool live      = p < k_end && p < frontier;
        const std::int64_t off =
            live ? static_cast<std::int64_t>(p & cache_mask) * kDmtpKvDim + kvh * kDmtpHeadDim + part * 16 : 0;
        cp_async_zfill<16, Cache::cg>(raw + key * kDmtpHeadDim + part * 16, k_cache + off, live ? 16 : 0);
        cp_async_zfill<16, Cache::cg>(raw + kRawKv + key * kDmtpHeadDim + part * 16, v_cache + off,
                                      live ? 16 : 0);
    }
    if (threadIdx.x < kChunk) {
        const std::int32_t p = p0 + static_cast<int>(threadIdx.x);
        const bool live      = p < k_end && p < frontier;
        const float* src     = live ? scales + static_cast<std::int64_t>(p & cache_mask) * 4 : scales;
        cp_async_zfill<16, Cache::cg>(raw + 2 * kRawKv + threadIdx.x * 16, src, live ? 16 : 0);
    }
    cp_commit();
}

__device__ __forceinline__ unsigned fp8x2_to_bf16x2(unsigned short v) {
    const __half2_raw h    = __nv_cvt_fp8x2_to_halfraw2(v, __NV_E4M3);
    const float2 f         = __half22float2(*reinterpret_cast<const __half2*>(&h));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const unsigned*>(&b);
}

// Raw stage -> the BF16 K/V stage (unscaled E4M3 values, exact in BF16); block keys
// (frontier <= p < k_end) come straight from k_block / v_block.
__device__ __forceinline__ void dmtp_convert_chunk_fp8(__nv_bfloat16* sk, __nv_bfloat16* sv,
                                                       const unsigned char* raw,
                                                       const __nv_bfloat16* __restrict__ k_block,
                                                       const __nv_bfloat16* __restrict__ v_block,
                                                       std::int32_t p0, std::int32_t k_end,
                                                       std::int32_t frontier, int kvh) {
    for (int i = static_cast<int>(threadIdx.x); i < 2 * kChunk * 16; i += kMmaThreads) {
        const int is_v       = i >= kChunk * 16;
        const int j          = i - is_v * kChunk * 16;
        const int key        = j >> 4;
        const int part       = j & 15;
        const std::int32_t p = p0 + key;
        __nv_bfloat16* dst   = (is_v ? sv : sk) + key * kSmemStride + part * 16;
        uint4 lo, hi;
        if (p >= frontier && p < k_end) {
            const __nv_bfloat16* src =
                (is_v ? v_block : k_block) + static_cast<std::int64_t>(p - frontier) * kDmtpKvDim +
                kvh * kDmtpHeadDim + part * 16;
            lo = load_vec<uint4>(src);
            hi = load_vec<uint4>(src + 8);
        } else {
            const uint4 r = load_vec<uint4>(raw + is_v * kRawKv + key * kDmtpHeadDim + part * 16);
            lo = make_uint4(fp8x2_to_bf16x2(r.x & 0xffffu), fp8x2_to_bf16x2(r.x >> 16),
                            fp8x2_to_bf16x2(r.y & 0xffffu), fp8x2_to_bf16x2(r.y >> 16));
            hi = make_uint4(fp8x2_to_bf16x2(r.z & 0xffffu), fp8x2_to_bf16x2(r.z >> 16),
                            fp8x2_to_bf16x2(r.w & 0xffffu), fp8x2_to_bf16x2(r.w >> 16));
        }
        store_vec(dst, lo);
        store_vec(dst + 8, hi);
    }
}

template <bool kFp8>
__launch_bounds__(kMmaThreads, 2) __global__
    void dmtp_attn_mma_kernel(const __nv_bfloat16* __restrict__ q,
                              const __nv_bfloat16* __restrict__ k_block,
                              const __nv_bfloat16* __restrict__ v_block,
                              const __nv_bfloat16* __restrict__ k_cache,
                              const __nv_bfloat16* __restrict__ v_cache,
                              const std::int32_t* __restrict__ frontier_dev, std::int32_t B,
                              std::int32_t lookback, std::int32_t cache_mask, std::int32_t splits,
                              float* __restrict__ split_ws, const float* __restrict__ cache_scales) {
    __shared__ __align__(16) __nv_bfloat16 smem[kMmaRows * kSmemStride];
    const int split  = static_cast<int>(blockIdx.x);
    const int kvh    = static_cast<int>(blockIdx.y);
    const int thread = static_cast<int>(threadIdx.x);
    const int warp   = thread >> 5;
    const int lane   = thread & 31;
    const int g      = lane >> 2;
    const int c      = lane & 3;

    // Split range: whole chunks of the [lo_all, frontier + B) key range.
    const std::int32_t frontier = *frontier_dev;
    const std::int32_t lo_all   = lookback < 0 ? 0 : max(0, frontier - lookback);
    const std::int32_t end_all  = frontier + B;
    const std::int32_t chunks   = (end_all - lo_all + kChunk - 1) / kChunk;
    const std::int32_t per      = (chunks + splits - 1) / splits;
    const std::int32_t k_begin  = lo_all + split * per * kChunk;
    const std::int32_t k_end    = min(end_all, k_begin + per * kChunk);
    auto out_ptr = [&](int j, int h) {
        return split_ws +
               ((static_cast<std::int64_t>(j) * kDmtpQHeads + kvh * kGroupHeads + h) * splits + split) *
                   kDmtpSplitStride;
    };
    if (k_begin >= k_end) {
        if (thread < kMmaRows && (thread >> 3) < B) {
            float* out              = out_ptr(thread >> 3, thread & 7);
            out[kDmtpHeadDim]       = -INFINITY;
            out[kDmtpHeadDim + 1]   = 0.0f;
        }
        return;
    }

    // Q rows -> registers (A fragments, 16 k-steps); rows of queries j >= B are zero.
    for (int i = thread; i < kMmaRows * 32; i += kMmaThreads) {
        const int row = i >> 5;
        const int j   = row >> 3;
        uint4 v       = make_uint4(0u, 0u, 0u, 0u);
        if (j < B) {
            v = load_vec<uint4>(q + (static_cast<std::int64_t>(j) * kDmtpQHeads + kvh * kGroupHeads + (row & 7)) *
                                        kDmtpHeadDim + (i & 31) * 8);
        }
        store_vec(smem + row * kSmemStride + (i & 31) * 8, v);
    }
    __syncthreads();
    unsigned qa[kDmtpHeadDim / 16][4];
#pragma unroll
    for (int ks = 0; ks < kDmtpHeadDim / 16; ++ks) {
        const int offset = (warp * 16 + (lane & 15)) * kSmemStride + ks * 16 + (lane >> 4) * 8;
        ldmatrix_x4(qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], smem_addr(smem + offset));
    }
    __syncthreads();

    const int j0              = warp * 2;  // query of rows g; rows g + 8 belong to j0 + 1
    const std::int32_t vis0   = lookback < 0 ? INT_MIN : frontier + j0 - lookback;
    const std::int32_t vis1   = lookback < 0 ? INT_MIN : frontier + j0 + 1 - lookback;
    float o[kDmtpHeadDim / 8][4] = {};
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    const int nchunks = (k_end - k_begin + kChunk - 1) / kChunk;
    auto stage_k      = [&](int st) { return smem + st * 2 * kChunk * kSmemStride; };
    // FP8: one BF16 K/V stage (rows 0..31), then two raw stages.
    auto raw_stage = [&](int st) {
        return reinterpret_cast<unsigned char*>(smem + 2 * kChunk * kSmemStride) + st * kRawStage;
    };
    const auto* k8 = reinterpret_cast<const unsigned char*>(k_cache);
    const auto* v8 = reinterpret_cast<const unsigned char*>(v_cache);
    auto load = [&](int c_index) {
        const std::int32_t p = k_begin + c_index * kChunk;
        if constexpr (kFp8) {
            dmtp_load_chunk_fp8(raw_stage(c_index & 1), k8, v8, cache_scales, p, k_end, frontier, cache_mask,
                                kvh);
        } else {
            __nv_bfloat16* nk = stage_k(c_index & 1);
            dmtp_load_chunk(nk, nk + kChunk * kSmemStride, k_block, v_block, k_cache, v_cache, p, k_end,
                            frontier, cache_mask, kvh);
        }
    };
    load(0);
    for (int ch = 0; ch < nchunks; ++ch) {
        if (ch + 1 < nchunks) {
            load(ch + 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        const __nv_bfloat16* sk = stage_k(kFp8 ? 0 : (ch & 1));
        const __nv_bfloat16* sv = sk + kChunk * kSmemStride;
        const float* sc         = nullptr;  // FP8: scale rows of this chunk's keys
        if constexpr (kFp8) {
            dmtp_convert_chunk_fp8(smem, smem + kChunk * kSmemStride, raw_stage(ch & 1), k_block, v_block,
                                   k_begin + ch * kChunk, k_end, frontier, kvh);
            sc = reinterpret_cast<const float*>(raw_stage(ch & 1) + 2 * kRawKv);
            __syncthreads();
        }

        float s[2][4] = {};
#pragma unroll
        for (int ks = 0; ks < kDmtpHeadDim / 16; ks += 2) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3,
                            smem_addr(sk + (nt * 8 + (lane & 7)) * kSmemStride + ks * 16 + (lane >> 3) * 8));
                mma_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], qa[ks][0], qa[ks][1], qa[ks][2],
                         qa[ks][3], b0, b1);
                mma_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], qa[ks + 1][0], qa[ks + 1][1],
                         qa[ks + 1][2], qa[ks + 1][3], b2, b3);
            }
        }

        // Mask + scale (log2 units), then the online softmax of rows g (r = 0) and g + 8 (r = 1).
        const std::int32_t p0 = k_begin + ch * kChunk;
        float mx[2]           = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const std::int32_t p = p0 + nt * 8 + 2 * c + e;
                const bool ok        = p < k_end;
                const bool ctx       = p < frontier;
                float k_scale        = kScaleLog2e;
                if constexpr (kFp8) {
                    if (ctx) k_scale *= sc[(nt * 8 + 2 * c + e) * 4 + kvh];
                }
                s[nt][e]     = ok && (!ctx || p >= vis0) ? s[nt][e] * k_scale : -INFINITY;
                s[nt][2 + e] = ok && (!ctx || p >= vis1) ? s[nt][2 + e] * k_scale : -INFINITY;
                mx[0]        = fmaxf(mx[0], s[nt][e]);
                mx[1]        = fmaxf(mx[1], s[nt][2 + e]);
            }
        }
        float alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
            const float m_new = fmaxf(m_run[r], mx[r]);
            const float m_use = m_new == -INFINITY ? 0.0f : m_new;
            alpha[r]          = (m_run[r] == -INFINITY) ? 0.0f : dmtp_exp2_approx(m_run[r] - m_use);
            float sum         = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float& v = s[nt][2 * r + e];
                    v        = (v == -INFINITY) ? 0.0f : dmtp_exp2_approx(v - m_use);
                    sum += v;
                }
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            l_run[r] = l_run[r] * alpha[r] + sum;
            m_run[r] = m_new;
        }
#pragma unroll
        for (int n = 0; n < kDmtpHeadDim / 8; ++n) {
            o[n][0] *= alpha[0];
            o[n][1] *= alpha[0];
            o[n][2] *= alpha[1];
            o[n][3] *= alpha[1];
        }
        if constexpr (kFp8) {
            // P V with V = bytes * v_scale: fold the context keys' scale into P (after l is summed).
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int key = nt * 8 + 2 * c + e;
                    if (p0 + key < frontier) {
                        const float v_scale = sc[key * 4 + 2 + kvh];
                        s[nt][e] *= v_scale;
                        s[nt][2 + e] *= v_scale;
                    }
                }
            }
        }
        const unsigned a0 = pack_bf16x2(s[0][0], s[0][1]);
        const unsigned a1 = pack_bf16x2(s[0][2], s[0][3]);
        const unsigned a2 = pack_bf16x2(s[1][0], s[1][1]);
        const unsigned a3 = pack_bf16x2(s[1][2], s[1][3]);
#pragma unroll
        for (int np = 0; np < kDmtpHeadDim / 16; ++np) {
            const int key = (lane & 7) + (((lane >> 3) & 1) << 3);
            const int dim = np * 16 + ((lane >> 4) << 3);
            unsigned b0, b1, b2, b3;
            ldmatrix_x4_t(b0, b1, b2, b3, smem_addr(sv + key * kSmemStride + dim));
            mma_bf16(o[2 * np][0], o[2 * np][1], o[2 * np][2], o[2 * np][3], a0, a1, a2, a3, b0, b1);
            mma_bf16(o[2 * np + 1][0], o[2 * np + 1][1], o[2 * np + 1][2], o[2 * np + 1][3], a0, a1,
                     a2, a3, b2, b3);
        }
        __syncthreads();  // this stage's reads are done before the next prefetch overwrites it
    }

    // Partials: O (unnormalized), m in natural-log units (the merge uses exp), l.
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int j = j0 + r;
        if (j >= B) continue;
        float* out = out_ptr(j, g);
#pragma unroll
        for (int n = 0; n < kDmtpHeadDim / 8; ++n) {
            store_vec(out + n * 8 + 2 * c, make_float2(o[n][2 * r], o[n][2 * r + 1]));
        }
        if (c == 0) {
            out[kDmtpHeadDim]     = m_run[r] * kLn2;
            out[kDmtpHeadDim + 1] = l_run[r];
        }
    }
}

// Split merge: one CTA per (query head, block row), thread d owns output dim d; warp 0 forms the
// split weights once, then every dim accumulates the live splits.
__launch_bounds__(kDmtpHeadDim) __global__
    void dmtp_attn_merge_wide_kernel(const float* __restrict__ split_ws, std::int32_t splits,
                                     const __nv_bfloat16* __restrict__ qkvg,
                                     __nv_bfloat16* __restrict__ attn_out) {
    __shared__ float weight[kDmtpFullSplits];
    __shared__ int active_splits[kDmtpFullSplits];
    __shared__ int n_active;
    __shared__ float inv_total;
    const int h = static_cast<int>(blockIdx.x);
    const int j = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(threadIdx.x);
    const float* base =
        split_ws + (static_cast<std::int64_t>(j) * kDmtpQHeads + h) * splits * kDmtpSplitStride;
    if (t < 32) {
        float m_max = -INFINITY;
        for (int s = t; s < splits; s += 32) {
            const float* p = base + static_cast<std::int64_t>(s) * kDmtpSplitStride;
            if (p[kDmtpHeadDim + 1] > 0.0f) m_max = fmaxf(m_max, p[kDmtpHeadDim]);
        }
        m_max       = warp_max(m_max);
        float l_tot = 0.0f;
        int live_base = 0;
        for (int s0 = 0; s0 < splits; s0 += 32) {
            const int s = s0 + t;
            float ls = 0.0f;
            float w  = 0.0f;
            if (s < splits) {
                const float* p = base + static_cast<std::int64_t>(s) * kDmtpSplitStride;
                ls = p[kDmtpHeadDim + 1];
                if (ls > 0.0f) {
                    w = __expf(p[kDmtpHeadDim] - m_max);
                    l_tot = fmaf(ls, w, l_tot);
                }
            }
            const bool live = w != 0.0f;
            const unsigned mask = __ballot_sync(0xffffffffu, live);
            if (live) {
                const int pos = live_base + __popc(mask & ((1u << t) - 1u));
                active_splits[pos] = s;
                weight[pos]        = w;
            }
            live_base += __popc(mask);
        }
        l_tot = warp_sum(l_tot);
        if (t == 0) {
            n_active  = live_base;
            inv_total = 1.0f / l_tot;
        }
    }
    __syncthreads();
    float acc = 0.0f;
    const int na = n_active;
    for (int i = 0; i < na; ++i) {
        acc = fmaf(base[static_cast<std::int64_t>(active_splits[i]) * kDmtpSplitStride + t], weight[i], acc);
    }
    const float a    = bf16_round(acc * inv_total);
    const float gate = __bfloat162float(
        qkvg[static_cast<std::int64_t>(j) * kDmtpQkvgRows + kDmtpQDim + h * kDmtpHeadDim + t]);
    attn_out[(static_cast<std::int64_t>(j) * kDmtpQHeads + h) * kDmtpHeadDim + t] =
        __float2bfloat16(a * (1.0f / (1.0f + __expf(-gate))));
}

// ---------------------------------------------------------------------------
// 6. Side-1 conv + clamp + hyper-connection combine

__global__ void dmtp_conv_finish_combine_kernel(const __nv_bfloat16* __restrict__ sub_out,
                                                const __nv_bfloat16* __restrict__ proj_out,
                                                const __nv_bfloat16* __restrict__ base_kernel,
                                                const float* __restrict__ inj, float clip,
                                                float* __restrict__ S) {
    constexpr int kGroups = kDmtpHidden / 16;  // 128
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int g   = tid >> 1;
    const __nv_bfloat16* proj_row = proj_out + static_cast<std::int64_t>(t) * 512;
    const float d0 = __bfloat162float(proj_row[2 * kGroups + g]);
    const float d1 = __bfloat162float(proj_row[3 * kGroups + g]);
    float b0[8], b1[8], x0[8], x1[8] = {};
    load8(base_kernel + 2 * kDmtpHidden + tid * 8, b0);
    load8(base_kernel + 3 * kDmtpHidden + tid * 8, b1);
    load8(sub_out + static_cast<std::int64_t>(t) * kDmtpHidden + tid * 8, x0);
    if (t >= 1) load8(sub_out + static_cast<std::int64_t>(t - 1) * kDmtpHidden + tid * 8, x1);
    float a[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = (b0[i] + d0) * x0[i];
        if (t >= 1) acc += (b1[i] + d1) * x1[i];
        a[i] = bf16_round(acc);
        if (clip > 0.0f) a[i] = fminf(fmaxf(a[i], -clip), clip);
    }
    const float4 gates = reinterpret_cast<const float4*>(inj)[t];
    const float gs[4]  = {gates.x, gates.y, gates.z, gates.w};
    float* row         = S + static_cast<std::int64_t>(t) * 4 * kDmtpHidden + tid * 8;
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        float4* p = reinterpret_cast<float4*>(row + st * kDmtpHidden);
        float4 u  = p[0];
        float4 v  = p[1];
        u.x = fmaf(a[0], gs[st], u.x);
        u.y = fmaf(a[1], gs[st], u.y);
        u.z = fmaf(a[2], gs[st], u.z);
        u.w = fmaf(a[3], gs[st], u.w);
        v.x = fmaf(a[4], gs[st], v.x);
        v.y = fmaf(a[5], gs[st], v.y);
        v.z = fmaf(a[6], gs[st], v.z);
        v.w = fmaf(a[7], gs[st], v.w);
        p[0] = u;
        p[1] = v;
    }
}

}  // namespace

void dmtp_ctx_kv_write(const __nv_bfloat16* kv_raw, const float* k_norm,
                       const std::int32_t* pos0_dev, const std::int32_t* valid_count_dev,
                       std::int32_t T, std::int32_t min_row, std::int32_t pos0_host,
                       std::int32_t cache_mask, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                       cudaStream_t stream, float* fp8_scales) {
    const std::int32_t rows = T - min_row;
    if (rows <= 0) return;
    dmtp_ctx_kv_write_kernel<<<dim3(unsigned(rows), 2 * kDmtpKvHeads), 128, 0, stream>>>(
        kv_raw, k_norm, pos0_dev, valid_count_dev, min_row, pos0_host, cache_mask, k_cache, v_cache,
        fp8_scales);
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_t1_select(const float* vals, const std::int32_t* ids, const SamplingConfig* config,
                    const std::int32_t* pos0_dev, const std::int32_t* add_count_dev,
                    const std::uint32_t* seq_dev, std::int32_t* frontier_out,
                    std::int32_t* t1_out, DraftDistribution* dist_out, cudaStream_t stream) {
    dmtp_t1_select_kernel<<<1, 32, 0, stream>>>(vals, ids, config, pos0_dev, add_count_dev, seq_dev,
                                                frontier_out, t1_out, dist_out);
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_embed_block(const __nv_bfloat16* embed_table, const std::int32_t* anchor_dev,
                      const std::int32_t* t1_dev, const __nv_bfloat16* delta, float* S,
                      cudaStream_t stream) {
    dmtp_embed_block_kernel<<<kDmtpBlock, 256, 0, stream>>>(embed_table, anchor_dev, t1_dev, delta, S);
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_qk_norm_rope(const __nv_bfloat16* qkvg, const float* q_norm, const float* k_norm,
                       const std::int32_t* frontier_dev, std::int32_t B, __nv_bfloat16* q_out,
                       __nv_bfloat16* k_out, __nv_bfloat16* v_out, cudaStream_t stream) {
    dmtp_qk_norm_rope_kernel<<<dim3(unsigned(B), kDmtpQHeads + 2 * kDmtpKvHeads), 128, 0, stream>>>(
        qkvg, q_norm, k_norm, frontier_dev, q_out, k_out, v_out);
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_block,
                    const __nv_bfloat16* v_block, const __nv_bfloat16* k_cache,
                    const __nv_bfloat16* v_cache, const std::int32_t* frontier_dev, std::int32_t B,
                    std::int32_t lookback, std::int32_t cache_mask, std::int32_t splits,
                    const __nv_bfloat16* qkvg, __nv_bfloat16* attn_out, float* split_ws,
                    cudaStream_t stream, const float* cache_scales) {
    if (B < 1 || B > kDmtpBlock) throw std::invalid_argument("dmtp_attention: B must be 1..8");
    if (splits < 1 || splits > kDmtpFullSplits) throw std::invalid_argument("dmtp_attention: splits");
    const dim3 grid(unsigned(splits), kDmtpKvHeads);
    if (cache_scales) {
        dmtp_attn_mma_kernel<true><<<grid, kMmaThreads, 0, stream>>>(
            q, k_block, v_block, k_cache, v_cache, frontier_dev, B, lookback, cache_mask, splits, split_ws,
            cache_scales);
    } else {
        dmtp_attn_mma_kernel<false><<<grid, kMmaThreads, 0, stream>>>(
            q, k_block, v_block, k_cache, v_cache, frontier_dev, B, lookback, cache_mask, splits, split_ws,
            nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
    dmtp_attn_merge_wide_kernel<<<dim3(kDmtpQHeads, unsigned(B)), kDmtpHeadDim, 0, stream>>>(
        split_ws, splits, qkvg, attn_out);
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_attention_reference(const __nv_bfloat16* q, const __nv_bfloat16* k_block,
                              const __nv_bfloat16* v_block, const __nv_bfloat16* k_cache,
                              const __nv_bfloat16* v_cache, const std::int32_t* frontier_dev,
                              std::int32_t B, std::int32_t lookback, std::int32_t cache_mask,
                              std::int32_t splits, const __nv_bfloat16* qkvg,
                              __nv_bfloat16* attn_out, float* split_ws, cudaStream_t stream) {
    if (B < 1 || B > kDmtpBlock) throw std::invalid_argument("dmtp_attention: B must be 1..8");
    if (splits < 1 || splits > kDmtpFullSplits) throw std::invalid_argument("dmtp_attention: splits");
    dmtp_attn_split_kernel<<<dim3(unsigned(splits), kDmtpKvHeads), 256, 0, stream>>>(
        q, k_block, v_block, k_cache, v_cache, frontier_dev, B, lookback, cache_mask, splits, split_ws);
    CUDA_CHECK(cudaGetLastError());
    dmtp_attn_merge_kernel<<<dim3(kDmtpQHeads, unsigned(B)), 32, 0, stream>>>(split_ws, splits, qkvg,
                                                                            attn_out);
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_conv_finish_combine(const __nv_bfloat16* sub_out, const __nv_bfloat16* proj_out,
                              const __nv_bfloat16* base_kernel, const float* inj, float clip,
                              std::int32_t B, float* S, cudaStream_t stream) {
    dmtp_conv_finish_combine_kernel<<<dim3(unsigned(B)), 256, 0, stream>>>(sub_out, proj_out,
                                                                          base_kernel, inj, clip, S);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
