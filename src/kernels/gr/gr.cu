#include "kernels/gr/gr.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.cuh"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"

#include <cooperative_groups.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr int kHidden  = dims::kHidden;   // 2560
constexpr int kStreams = dims::kStreams;  // 4
constexpr int kWidth   = kHidden * kStreams;
constexpr int kVector  = 8;                     // dims per thread per stream
constexpr int kThreads = kHidden / kVector;     // 320
constexpr int kWarps   = kThreads / 32;         // 10
static_assert(kHidden % (kVector * 32) == 0);

// Sums four per-thread values over the CTA; every thread receives the totals.
__device__ __forceinline__ float4 block_sum4(float4 v, float4* scratch) {
    v.x = warp_sum(v.x);
    v.y = warp_sum(v.y);
    v.z = warp_sum(v.z);
    v.w = warp_sum(v.w);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float4 total = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        const float4 s = scratch[w];
        total.x += s.x;
        total.y += s.y;
        total.z += s.z;
        total.w += s.w;
    }
    __syncthreads();
    return total;
}

template <bool Inject>
__global__ __launch_bounds__(kThreads) void gr_norm_kernel(const float* __restrict__ x,
                                                           const float* __restrict__ hc_norm,
                                                           const __nv_bfloat16* __restrict__ inject,
                                                           __nv_bfloat16* __restrict__ xn,
                                                           float* __restrict__ inj) {
    __shared__ float4 scratch[kWarps];
    const int token = static_cast<int>(blockIdx.x);
    const int d0    = static_cast<int>(threadIdx.x) * kVector;
    const float* xt = x + static_cast<std::int64_t>(token) * kWidth;

    float v[kStreams][kVector];
    float ss[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float4 a = load_vec<float4>(xt + s * kHidden + d0);
        const float4 b = load_vec<float4>(xt + s * kHidden + d0 + 4);
        v[s][0] = a.x, v[s][1] = a.y, v[s][2] = a.z, v[s][3] = a.w;
        v[s][4] = b.x, v[s][5] = b.y, v[s][6] = b.z, v[s][7] = b.w;
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < kVector; ++i) acc = fmaf(v[s][i], v[s][i], acc);
        ss[s] = acc;
    }
    const float4 sums = block_sum4(make_float4(ss[0], ss[1], ss[2], ss[3]), scratch);
    const float rs[kStreams] = {rsqrtf(sums.x / kHidden + dims::kRmsEps),
                                rsqrtf(sums.y / kHidden + dims::kRmsEps),
                                rsqrtf(sums.z / kHidden + dims::kRmsEps),
                                rsqrtf(sums.w / kHidden + dims::kRmsEps)};

    __nv_bfloat16* xnt = xn + static_cast<std::int64_t>(token) * kWidth;
    float rounded[kStreams][kVector];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float4 ha = load_vec<float4>(hc_norm + s * kHidden + d0);
        const float4 hb = load_vec<float4>(hc_norm + s * kHidden + d0 + 4);
        const float h[kVector] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
        std::uint32_t packed[kVector / 2];
#pragma unroll
        for (int i = 0; i < kVector; i += 2) {
            const __nv_bfloat16 lo = __float2bfloat16_rn(v[s][i] * rs[s] * h[i]);
            const __nv_bfloat16 hi = __float2bfloat16_rn(v[s][i + 1] * rs[s] * h[i + 1]);
            rounded[s][i]          = __bfloat162float(lo);
            rounded[s][i + 1]      = __bfloat162float(hi);
            packed[i / 2] = static_cast<std::uint32_t>(__bfloat16_as_ushort(lo)) |
                            (static_cast<std::uint32_t>(__bfloat16_as_ushort(hi)) << 16);
        }
        store_vec(xnt + s * kHidden + d0, make_uint4(packed[0], packed[1], packed[2], packed[3]));
    }

    if constexpr (Inject) {
        float dot[kStreams] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int r = 0; r < kStreams; ++r) {
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const uint4 w = load_vec<uint4>(inject + static_cast<std::int64_t>(r) * kWidth +
                                                s * kHidden + d0);
                const float2 w0 = bf16x2_bits_to_float2(w.x);
                const float2 w1 = bf16x2_bits_to_float2(w.y);
                const float2 w2 = bf16x2_bits_to_float2(w.z);
                const float2 w3 = bf16x2_bits_to_float2(w.w);
                const float wf[kVector] = {w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y};
#pragma unroll
                for (int i = 0; i < kVector; ++i) dot[r] = fmaf(wf[i], rounded[s][i], dot[r]);
            }
        }
        const float4 total = block_sum4(make_float4(dot[0], dot[1], dot[2], dot[3]), scratch);
        if (threadIdx.x == 0) {
            store_vec(inj + static_cast<std::int64_t>(token) * kStreams,
                      make_float4(2.f * sigmoid(total.x * 0.25f), 2.f * sigmoid(total.y * 0.25f),
                                  2.f * sigmoid(total.z * 0.25f), 2.f * sigmoid(total.w * 0.25f)));
        }
    }
}

// ------------------------------------------------------------------ fused norm + GR down
namespace cg = cooperative_groups;

constexpr int kDownRows      = dims::kGrLowRank;        // 256
constexpr int kRLd           = dims::kGrLowRankPadded;  // 256
constexpr int kFuseWarps     = dims::kHidden / 256;     // 8 K sub-slices of 256 inside a stream
constexpr int kFuseThreads   = kFuseWarps * 32;         // 256
constexpr int kFuseValues    = 8;                       // per lane: one 8-byte FP8 code pack
constexpr int kFuseSlice     = 32 * kFuseValues;        // 256 values per warp
constexpr int kFuseRows      = 8;                       // default down rows per cluster
constexpr int kFuseChunk     = 4;                   // max tokens per register chunk
constexpr int kFuseMaxTokens = 16;
static_assert(kFuseWarps * kFuseSlice == kHidden);

__device__ __forceinline__ uint2 load_codes_cg(const std::uint8_t* p) {
    uint2 v;
    asm volatile("ld.global.cg.L2::256B.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

// E4M3 x8 (little-endian bytes) -> FP32, exact.
__device__ __forceinline__ void decode_e4m3x8(uint2 q, float (&w)[kFuseValues]) {
    const std::uint32_t words[2] = {q.x, q.y};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        __nv_fp8x2_e4m3 lo, hi;
        lo.__x = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
        hi.__x = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
        const float2 a = static_cast<float2>(lo), b = static_cast<float2>(hi);
        w[4 * i] = a.x, w[4 * i + 1] = a.y, w[4 * i + 2] = b.x, w[4 * i + 3] = b.y;
    }
}

__device__ __forceinline__ void load_f32x8(const float* p, float (&v)[kFuseValues]) {
    const float4 a = load_vec<float4>(p), b = load_vec<float4>(p + 4);
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}

// Lane dot of eight weights with eight BF16-rounded FP32 activations.
__device__ __forceinline__ float dot8_f32(const float (&w)[kFuseValues],
                                          const float (&x)[kFuseValues]) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < kFuseValues; ++i) a = fmaf(w[i], x[i], a);
    return a;
}

// Lane dot of eight weights with eight packed BF16 activations.
__device__ __forceinline__ float dot8(const float (&w)[kFuseValues], const uint4& xb) {
    const std::uint32_t words[4] = {xb.x, xb.y, xb.z, xb.w};
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = bf16x2_bits_to_float2(words[i]);
        a = fmaf(w[2 * i], f.x, a);
        a = fmaf(w[2 * i + 1], f.y, a);
    }
    return a;
}

// Cluster rank s = stream s. Warp w / lane l own the eight values at s*2560 + w*256 + l*8 of every
// row; every lane keeps the FuseRows rows' code packs in registers for all tokens.
template <bool Inject, int Chunk, int FuseRows = kFuseRows, bool Exact = (Chunk < kFuseChunk)>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(kFuseThreads)
gr_norm_down_kernel(const float* __restrict__ x, int tokens, const float* __restrict__ hc_norm,
                    const __nv_bfloat16* __restrict__ inject, const std::uint8_t* __restrict__ codes,
                    const __nv_bfloat16* __restrict__ scales, __nv_bfloat16* __restrict__ xn,
                    float* __restrict__ inj, __nv_bfloat16* __restrict__ r) {
    if constexpr (Exact) tokens = Chunk;
    const std::int64_t t_base = static_cast<std::int64_t>(blockIdx.y) * Chunk;
    if (t_base > 0) {
        x  += t_base * kWidth;
        xn += t_base * kWidth;
        if (Inject && inj != nullptr) inj += t_base * 4;
        r  += t_base * kRLd;
    }
    cg::cluster_group cluster = cg::this_cluster();
    const int s      = static_cast<int>(cluster.block_rank());
    const int group  = static_cast<int>(blockIdx.x) / 4;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int d0     = warp * kFuseSlice + lane * kFuseValues;  // offset inside stream s
    const int k0     = s * kHidden + d0;                         // offset inside a 10240 row
    const bool owner = group == 0;  // cluster 0 also writes Xn and reduces inj
    constexpr int kRowsAll = FuseRows + 4;
    constexpr int kScratchTokens = Exact ? Chunk : kFuseMaxTokens;

    __shared__ float s_ss[kFuseWarps][kScratchTokens];
    __shared__ float s_part[kFuseWarps][kRowsAll][Chunk];
    __shared__ float s_cta[4][kRowsAll][kScratchTokens];  // rank 0 only: stream partials

    // Every CTA writes its partials into rank 0's shared memory, which therefore must be running:
    // arrive now, wait right before the first remote store (normally long satisfied by then).
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    // Weights first: they do not depend on X (and are requested before pdl_wait()), as are the
    // inject rows (cluster 0) and the row scales of the epilogue (rank 0, thread i < FuseRows *
    // tokens finishes row i / tokens).
    uint2 wq[FuseRows];
#pragma unroll
    for (int j = 0; j < FuseRows; ++j)
        wq[j] = load_codes_cg(codes + static_cast<std::int64_t>(group * FuseRows + j) * kWidth + k0);
    float h[kFuseValues];
    load_f32x8(hc_norm + k0, h);
    uint4 iw[4] = {};
    if (Inject && owner) {
#pragma unroll
        for (int q = 0; q < 4; ++q) iw[q] = load_vec<uint4>(inject + static_cast<std::int64_t>(q) * kWidth + k0);
    }
    static_assert(FuseRows * kFuseMaxTokens <= kFuseThreads, "one epilogue item per thread");
    const float row_scale = __bfloat162float(
        scales[group * FuseRows + min(static_cast<int>(threadIdx.x) / tokens, FuseRows - 1)]);
    pdl_wait();
    // Trigger gr_up right after our predecessor finishes so gr_up prefetches over Pass 1+2 without
    // 3-way co-scheduling against moe_down / outproj.
    pdl_trigger();

    // Pass 1: per-token sum of squares of stream s (lane chain, warp butterfly, warps in order).
    // For Chunk <= 5, all tokens fit in float xv[Chunk][8] registers for pass 2; for Chunk >= 6,
    // keep tokens 0..3 in xv[4][8] and pack all Chunk normalized tokens into uint4 xb[Chunk]
    // (32 regs for Chunk=8 instead of 64) so FuseRows=8 runs at half the clusters and L2 X traffic.
    constexpr bool kPackExact = Exact && (Chunk >= 6);
    constexpr int kXvSlots    = kPackExact ? 4 : Chunk;
    float xv[kXvSlots][kFuseValues];
    const float* const xs = pdl_coherent(x);
    auto x_at = [&](int t) {
        return xs + (static_cast<std::int64_t>(t) * kStreams + s) * kHidden + d0;
    };
    auto lane_ss = [&](const float (&v)[kFuseValues]) {
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < kFuseValues; ++i) ss = fmaf(v[i], v[i], ss);
        return ss;
    };
    auto sum_squares = [&](int t, const float (&v)[kFuseValues]) {
        const float ss = warp_sum(lane_ss(v));
        if (lane == 0) s_ss[warp][t] = ss;
    };
#pragma unroll
    for (int u = 0; u < kXvSlots; ++u) {
        if (Exact || u < tokens) load_f32x8(x_at(u), xv[u]);
    }
    if constexpr (Chunk >= 3 && Chunk <= 8) {
        float ss4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int u = 0; u < (Chunk < 4 ? Chunk : 4); ++u)
            ss4[u] = (Exact || u < tokens) ? lane_ss(xv[u]) : 0.f;
        const float s4 = warp_sum4(ss4[0], ss4[1], ss4[2], ss4[3], lane);
        if ((lane & 7) == 0 && (lane >> 3) < tokens) s_ss[warp][lane >> 3] = s4;
        if constexpr (Chunk == 5) {
            if (Exact || 4 < tokens) sum_squares(4, xv[4]);
        } else if constexpr (Chunk >= 6) {
            float ss8[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int u = 4; u < Chunk; ++u) {
                float v[kFuseValues];
                load_f32x8(x_at(u), v);
                ss8[u - 4] = lane_ss(v);
            }
            const float s8 = warp_sum4(ss8[0], ss8[1], ss8[2], ss8[3], lane);
            if ((lane & 7) == 0 && (4 + (lane >> 3)) < tokens) s_ss[warp][4 + (lane >> 3)] = s8;
        }
    } else {
#pragma unroll
        for (int u = 0; u < Chunk; ++u) {
            if (Exact || u < tokens) sum_squares(u, xv[u]);
        }
    }
    if constexpr (!Exact) {
        for (int t = Chunk; t < tokens; ++t) {
            float v[kFuseValues];
            load_f32x8(x_at(t), v);
            sum_squares(t, v);
        }
    }
    __syncthreads();

    if constexpr (kPackExact) {
        // Exact packed-BF16 fast path for T=6..8 with FuseRows=8: pack normalized BF16 into
        // uint4 xb[Chunk] (32 regs for T=8), letting h[] and xv[] die before the 8-row dot loop.
        uint4 xb[Chunk];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < kFuseWarps; ++w) sum += s_ss[w][u];
            const float rs = rsqrtf(sum / kHidden + dims::kRmsEps);
            std::uint32_t packed[kFuseValues / 2];
#pragma unroll
            for (int i = 0; i < kFuseValues; i += 2) {
                packed[i / 2] = pack_bf16x2(xv[u][i] * rs * h[i], xv[u][i + 1] * rs * h[i + 1]);
            }
            xb[u] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
            if (owner) store_vec(xn + static_cast<std::int64_t>(u) * kWidth + k0, xb[u]);
        }
#pragma unroll
        for (int u = 4; u < Chunk; ++u) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < kFuseWarps; ++w) sum += s_ss[w][u];
            const float rs = rsqrtf(sum / kHidden + dims::kRmsEps);
            float v[kFuseValues];
            load_f32x8(x_at(u), v);
            std::uint32_t packed[kFuseValues / 2];
#pragma unroll
            for (int i = 0; i < kFuseValues; i += 2) {
                packed[i / 2] = pack_bf16x2(v[i] * rs * h[i], v[i + 1] * rs * h[i + 1]);
            }
            xb[u] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
            if (owner) store_vec(xn + static_cast<std::int64_t>(u) * kWidth + k0, xb[u]);
        }
#pragma unroll
        for (int j = 0; j < FuseRows; ++j) {
            float w[kFuseValues];
            decode_e4m3x8(wq[j], w);
            float a[Chunk];
#pragma unroll
            for (int u = 0; u < Chunk; ++u) a[u] = dot8(w, xb[u]);
            const float s4 = warp_sum4(a[0], a[1], a[2], a[3], lane);
            if ((lane & 7) == 0) s_part[warp][j][lane >> 3] = s4;
            const float s8 = warp_sum4(a[4], a[5], Chunk >= 7 ? a[6] : 0.f,
                                       Chunk >= 8 ? a[7] : 0.f, lane);
            if ((lane & 7) == 0 && (4 + (lane >> 3)) < Chunk)
                s_part[warp][j][4 + (lane >> 3)] = s8;
        }
        if (Inject && owner) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint4 iwq              = iw[q];
                const std::uint32_t words[4] = {iwq.x, iwq.y, iwq.z, iwq.w};
                float w[kFuseValues];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = bf16x2_bits_to_float2(words[i]);
                    w[2 * i] = f.x, w[2 * i + 1] = f.y;
                }
                float a[Chunk];
#pragma unroll
                for (int u = 0; u < Chunk; ++u) a[u] = dot8(w, xb[u]);
                const float s4 = warp_sum4(a[0], a[1], a[2], a[3], lane);
                if ((lane & 7) == 0) s_part[warp][FuseRows + q][lane >> 3] = s4;
                const float s8 = warp_sum4(a[4], a[5], Chunk >= 7 ? a[6] : 0.f,
                                           Chunk >= 8 ? a[7] : 0.f, lane);
                if ((lane & 7) == 0 && (4 + (lane >> 3)) < Chunk)
                    s_part[warp][FuseRows + q][4 + (lane >> 3)] = s8;
            }
        }
        __syncthreads();
        const int rows_here = (Inject && owner) ? kRowsAll : FuseRows;
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
        if (static_cast<int>(threadIdx.x) < rows_here * Chunk) {
            const int j = static_cast<int>(threadIdx.x) / Chunk;
            const int u = static_cast<int>(threadIdx.x) % Chunk;
            float v     = 0.f;
#pragma unroll
            for (int w = 0; w < kFuseWarps; ++w) v += s_part[w][j][u];
            *cluster.map_shared_rank(&s_cta[s][j][u], 0) = v;
        }
    } else if constexpr (Exact) {
        // Exact single-chunk fast path: overwrite xv[u] in-place with BF16-rounded floats so h[]
        // dies immediately and dot8_f32 avoids repeated BF16 unpack instructions across FuseRows.
#pragma unroll
        for (int u = 0; u < Chunk; ++u) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < kFuseWarps; ++w) sum += s_ss[w][u];
            const float rs = rsqrtf(sum / kHidden + dims::kRmsEps);
            std::uint32_t packed[kFuseValues / 2];
#pragma unroll
            for (int i = 0; i < kFuseValues; i += 2) {
                const std::uint32_t p2 = pack_bf16x2(xv[u][i] * rs * h[i], xv[u][i + 1] * rs * h[i + 1]);
                packed[i / 2]          = p2;
                const float2 f         = bf16x2_bits_to_float2(p2);
                xv[u][i]               = f.x;
                xv[u][i + 1]           = f.y;
            }
            if (owner) {
                store_vec(xn + static_cast<std::int64_t>(u) * kWidth + k0,
                          make_uint4(packed[0], packed[1], packed[2], packed[3]));
            }
        }
#pragma unroll
        for (int j = 0; j < FuseRows; ++j) {
            float w[kFuseValues];
            decode_e4m3x8(wq[j], w);
            float a[Chunk];
#pragma unroll
            for (int u = 0; u < Chunk; ++u) a[u] = dot8_f32(w, xv[u]);
            if constexpr (Chunk >= 3 && Chunk <= 8) {
                const float s4 = warp_sum4(a[0], a[1], a[2], Chunk >= 4 ? a[3] : 0.f, lane);
                if ((lane & 7) == 0 && (lane >> 3) < (Chunk < 4 ? Chunk : 4))
                    s_part[warp][j][lane >> 3] = s4;
                if constexpr (Chunk == 5) {
                    const float s5 = warp_sum(a[4]);
                    if (lane == 0) s_part[warp][j][4] = s5;
                } else if constexpr (Chunk >= 6) {
                    const float s8 = warp_sum4(a[4], a[5], Chunk >= 7 ? a[6] : 0.f,
                                               Chunk >= 8 ? a[7] : 0.f, lane);
                    if ((lane & 7) == 0 && (4 + (lane >> 3)) < Chunk)
                        s_part[warp][j][4 + (lane >> 3)] = s8;
                }
            } else {
#pragma unroll
                for (int u = 0; u < Chunk; ++u) a[u] = warp_sum(a[u]);
                if (lane == 0) {
#pragma unroll
                    for (int u = 0; u < Chunk; ++u) s_part[warp][j][u] = a[u];
                }
            }
        }
        if (Inject && owner) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint4 iwq              = iw[q];
                const std::uint32_t words[4] = {iwq.x, iwq.y, iwq.z, iwq.w};
                float w[kFuseValues];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = bf16x2_bits_to_float2(words[i]);
                    w[2 * i] = f.x, w[2 * i + 1] = f.y;
                }
                float a[Chunk];
#pragma unroll
                for (int u = 0; u < Chunk; ++u) a[u] = dot8_f32(w, xv[u]);
                if constexpr (Chunk >= 3 && Chunk <= 8) {
                    const float s4 = warp_sum4(a[0], a[1], a[2], Chunk >= 4 ? a[3] : 0.f, lane);
                    if ((lane & 7) == 0 && (lane >> 3) < (Chunk < 4 ? Chunk : 4))
                        s_part[warp][FuseRows + q][lane >> 3] = s4;
                    if constexpr (Chunk == 5) {
                        const float s5 = warp_sum(a[4]);
                        if (lane == 0) s_part[warp][FuseRows + q][4] = s5;
                    } else if constexpr (Chunk >= 6) {
                        const float s8 = warp_sum4(a[4], a[5], Chunk >= 7 ? a[6] : 0.f,
                                                   Chunk >= 8 ? a[7] : 0.f, lane);
                        if ((lane & 7) == 0 && (4 + (lane >> 3)) < Chunk)
                            s_part[warp][FuseRows + q][4 + (lane >> 3)] = s8;
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < Chunk; ++u) a[u] = warp_sum(a[u]);
                    if (lane == 0) {
#pragma unroll
                        for (int u = 0; u < Chunk; ++u) s_part[warp][FuseRows + q][u] = a[u];
                    }
                }
            }
        }
        __syncthreads();
        const int rows_here = (Inject && owner) ? kRowsAll : FuseRows;
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
        if (static_cast<int>(threadIdx.x) < rows_here * Chunk) {
            const int j = static_cast<int>(threadIdx.x) / Chunk;
            const int u = static_cast<int>(threadIdx.x) % Chunk;
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < kFuseWarps; ++w) v += s_part[w][j][u];
            *cluster.map_shared_rank(&s_cta[s][j][u], 0) = v;
        }
    } else {
        // Multi-chunk path for tokens in [5, 16].
        for (int t0 = 0; t0 < tokens; t0 += Chunk) {
            const int nt = min(Chunk, tokens - t0);
            uint4 xb[Chunk];
#pragma unroll
            for (int u = 0; u < Chunk; ++u) {
                xb[u] = make_uint4(0, 0, 0, 0);
                if (u >= nt) continue;
                const int t = t0 + u;
                float sum = 0.f;
#pragma unroll
                for (int w = 0; w < kFuseWarps; ++w) sum += s_ss[w][t];
                const float rs = rsqrtf(sum / kHidden + dims::kRmsEps);
                float v[kFuseValues];
                if (t0 == 0) {
#pragma unroll
                    for (int i = 0; i < kFuseValues; ++i) v[i] = xv[u][i];
                } else {
                    load_f32x8(x_at(t), v);
                }
                std::uint32_t packed[kFuseValues / 2];
#pragma unroll
                for (int i = 0; i < kFuseValues; i += 2) {
                    packed[i / 2] = pack_bf16x2(v[i] * rs * h[i], v[i + 1] * rs * h[i + 1]);
                }
                xb[u] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
                if (owner) store_vec(xn + static_cast<std::int64_t>(t) * kWidth + k0, xb[u]);
            }
#pragma unroll
            for (int j = 0; j < FuseRows; ++j) {
                float w[kFuseValues];
                decode_e4m3x8(wq[j], w);
                float a[Chunk];
#pragma unroll
                for (int u = 0; u < Chunk; ++u) a[u] = dot8(w, xb[u]);
                const float s4 = warp_sum4(a[0], a[1], a[2], a[3], lane);
                if ((lane & 7) == 0) s_part[warp][j][lane >> 3] = s4;
            }
            if (Inject && owner) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint4 iwq              = iw[q];
                    const std::uint32_t words[4] = {iwq.x, iwq.y, iwq.z, iwq.w};
                    float w[kFuseValues];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f = bf16x2_bits_to_float2(words[i]);
                        w[2 * i] = f.x, w[2 * i + 1] = f.y;
                    }
                    float a[Chunk];
#pragma unroll
                    for (int u = 0; u < Chunk; ++u) a[u] = dot8(w, xb[u]);
                    const float s4 = warp_sum4(a[0], a[1], a[2], a[3], lane);
                    if ((lane & 7) == 0) s_part[warp][FuseRows + q][lane >> 3] = s4;
                }
            }
            __syncthreads();
            const int rows_here = (Inject && owner) ? kRowsAll : FuseRows;
            if (t0 == 0) asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
            if (static_cast<int>(threadIdx.x) < rows_here * Chunk) {
                const int j = static_cast<int>(threadIdx.x) / Chunk;
                const int u = static_cast<int>(threadIdx.x) % Chunk;
                if (u < nt) {
                    float v = 0.f;
#pragma unroll
                    for (int w = 0; w < kFuseWarps; ++w) v += s_part[w][j][u];
                    *cluster.map_shared_rank(&s_cta[s][j][t0 + u], 0) = v;
                }
            }
            __syncthreads();
        }
    }

    // Rank 0 sums the four stream partials (streams in order) and runs the epilogues; the other
    // CTAs may exit once their stores are released.
    cluster.sync();
    if (s != 0) return;
    for (int i = static_cast<int>(threadIdx.x); i < FuseRows * tokens; i += kFuseThreads) {
        const int j = i / tokens, t = i % tokens;
        float v = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) v += s_cta[q][j][t];
        const int row = group * FuseRows + j;
        v *= row_scale;
        r[static_cast<std::int64_t>(t) * kRLd + row] = __float2bfloat16_rn(silu(v * 0.25f));
    }
    if (Inject && owner) {
        for (int i = static_cast<int>(threadIdx.x); i < 4 * tokens; i += kFuseThreads) {
            const int q = i / tokens, t = i % tokens;
            float v = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) v += s_cta[c][FuseRows + q][t];
            inj[static_cast<std::int64_t>(t) * kStreams + q] = 2.f * sigmoid(v * 0.25f);
        }
    }
}

bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15) == 0; }

} // namespace

void gr_norm(const float* X, std::int32_t tokens, const float* hc_norm,
             const __nv_bfloat16* inject, __nv_bfloat16* Xn, float* inj, cudaStream_t stream) {
    if (tokens <= 0) throw std::invalid_argument("gr_norm: tokens must be positive");
    if (X == nullptr || hc_norm == nullptr || Xn == nullptr || (inject != nullptr && inj == nullptr)) {
        throw std::invalid_argument("gr_norm: null pointer");
    }
    if (!aligned16(X) || !aligned16(hc_norm) || !aligned16(Xn) ||
        (inject != nullptr && (!aligned16(inject) || !aligned16(inj)))) {
        throw std::invalid_argument("gr_norm: pointers must be 16-byte aligned");
    }
    if (inject != nullptr) {
        gr_norm_kernel<true><<<tokens, kThreads, 0, stream>>>(X, hc_norm, inject, Xn, inj);
    } else {
        gr_norm_kernel<false><<<tokens, kThreads, 0, stream>>>(X, hc_norm, nullptr, Xn, nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace {
template <bool Inject, int Chunk, int FuseRows = kFuseRows, bool Exact = (Chunk < kFuseChunk)>
void launch_norm_down(const float* X, std::int32_t tokens, const float* hc_norm,
                      const __nv_bfloat16* inject, const std::uint8_t* codes,
                      const __nv_bfloat16* scales, __nv_bfloat16* Xn, float* inj, __nv_bfloat16* r,
                      cudaStream_t stream, std::int32_t y_chunks = 1) {
    constexpr int kClusters = kDownRows / FuseRows;
    CUDA_CHECK(pdl_launch(gr_norm_down_kernel<Inject, Chunk, FuseRows, Exact>,
                          dim3(static_cast<unsigned>(kClusters * 4),
                               static_cast<unsigned>(y_chunks), 1u),
                          dim3(kFuseThreads), 0, stream, X, int(tokens), hc_norm, inject, codes,
                          scales, Xn, inj, r));
}

template <bool Inject>
void dispatch_norm_down(const float* X, std::int32_t tokens, const float* hc_norm,
                        const __nv_bfloat16* inject, const std::uint8_t* codes,
                        const __nv_bfloat16* scales, __nv_bfloat16* Xn, float* inj,
                        __nv_bfloat16* r, cudaStream_t stream) {
    if (tokens > 8 && (tokens % 8) == 0) {
        launch_norm_down<Inject, 8, 8, true>(X, 8, hc_norm, inject, codes, scales, Xn, inj, r,
                                             stream, tokens / 8);
        return;
    }
    if (tokens == 1) {
        launch_norm_down<Inject, 1, 4, true>(X, tokens, hc_norm, inject, codes, scales, Xn, inj, r,
                                             stream);
    } else if (tokens == 2) {
        launch_norm_down<Inject, 2, 4, true>(X, tokens, hc_norm, inject, codes, scales, Xn, inj, r,
                                             stream);
    } else if (tokens == 3) {
        launch_norm_down<Inject, 3, 8, true>(X, tokens, hc_norm, inject, codes, scales, Xn, inj, r,
                                             stream);
    } else if (tokens == 4) {
        launch_norm_down<Inject, 4, 8, true>(X, tokens, hc_norm, inject, codes, scales, Xn, inj, r,
                                             stream);
    } else if (tokens == 5) {
        launch_norm_down<Inject, 5, 8, true>(X, tokens, hc_norm, inject, codes, scales, Xn, inj, r,
                                             stream);
    } else if (tokens == 6) {
        launch_norm_down<Inject, 6, 8, true>(X, tokens, hc_norm, inject, codes, scales, Xn, inj, r,
                                             stream);
    } else if (tokens == 7) {
        launch_norm_down<Inject, 7, 8, true>(X, tokens, hc_norm, inject, codes, scales, Xn, inj, r,
                                             stream);
    } else if (tokens == 8) {
        launch_norm_down<Inject, 8, 8, true>(X, tokens, hc_norm, inject, codes, scales, Xn, inj, r,
                                             stream);
    } else {
        launch_norm_down<Inject, kFuseChunk, 8, false>(X, tokens, hc_norm, inject, codes, scales,
                                                       Xn, inj, r, stream);
    }
}
} // namespace

void gr_norm_down(const float* X, std::int32_t tokens, const float* hc_norm,
                  const __nv_bfloat16* inject, const std::uint8_t* down_codes,
                  const __nv_bfloat16* down_scales, __nv_bfloat16* Xn, float* inj,
                  __nv_bfloat16* r, cudaStream_t stream) {
    if (tokens <= 0 || tokens > kGrNormDownMaxTokens || (tokens > 16 && (tokens % 8) != 0))
        throw std::invalid_argument("gr_norm_down: tokens must be in [1, 16] or multiple of 8 <= 64");
    if (X == nullptr || hc_norm == nullptr || Xn == nullptr || down_codes == nullptr ||
        down_scales == nullptr || r == nullptr || (inject != nullptr && inj == nullptr)) {
        throw std::invalid_argument("gr_norm_down: null pointer");
    }
    if (!aligned16(X) || !aligned16(hc_norm) || !aligned16(Xn) || !aligned16(down_codes) ||
        (inject != nullptr && (!aligned16(inject) || !aligned16(inj)))) {
        throw std::invalid_argument("gr_norm_down: pointers must be 16-byte aligned");
    }
    if (inject != nullptr) {
        dispatch_norm_down<true>(X, tokens, hc_norm, inject, down_codes, down_scales, Xn, inj, r,
                                 stream);
    } else {
        dispatch_norm_down<false>(X, tokens, hc_norm, nullptr, down_codes, down_scales, Xn,
                                  nullptr, r, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace {

constexpr int kDownKSplits = 16;  // 8192 / 16 = 512 K per CTA (4 warps x 128 K = 8 MMA steps)

__device__ __forceinline__ std::uint32_t gr_e4m3x2_to_bf16x2(std::uint16_t bits) {
    __nv_fp8x2_e4m3 fp;
    fp.__x = static_cast<__nv_fp8x2_storage_t>(bits);
    const float2 f = static_cast<float2>(fp);
    return pack_bf16x2(f.x, f.y);
}

template <int kTileTokens>
__global__ void __launch_bounds__(128, 4)
gr_down_ksplit_mma_kernel(const __nv_bfloat16* __restrict__ Xn, int tokens,
                          const std::uint8_t* __restrict__ codes, float* __restrict__ partials) {
    constexpr int kWarps     = 4;
    constexpr int kTokenMmas = kTileTokens / 8;
    constexpr int kSliceK    = kWidth / kDownKSplits;  // 512
    constexpr int kWarpK     = kSliceK / kWarps;       // 128
    constexpr int kSteps     = kWarpK / 16;            // 8

    __shared__ float red[kWarps][kTokenMmas][32][4];

    const int row_base = static_cast<int>(blockIdx.x) * 16;
    const int k_split  = static_cast<int>(blockIdx.y);
    const int tok_base = static_cast<int>(blockIdx.z) * kTileTokens;
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int gid      = lane >> 2;  // 0..7
    const int lid      = lane & 3;   // 0..3

    const int row0   = row_base + gid;
    const int row1   = row0 + 8;
    const int k_base = k_split * kSliceK + warp * kWarpK;

    const std::uint8_t* c0_ptr = codes + static_cast<std::int64_t>(row0) * kWidth + k_base;
    const std::uint8_t* c1_ptr = codes + static_cast<std::int64_t>(row1) * kWidth + k_base;

    // Preload all 128 FP8 bytes/row across the 4-lane group with 4 vectorized 16-byte loads.
    const uint4 w0_a = *reinterpret_cast<const uint4*>(c0_ptr + lid * 16);
    const uint4 w0_b = *reinterpret_cast<const uint4*>(c0_ptr + 64 + lid * 16);
    const uint4 w1_a = *reinterpret_cast<const uint4*>(c1_ptr + lid * 16);
    const uint4 w1_b = *reinterpret_cast<const uint4*>(c1_ptr + 64 + lid * 16);

    float acc[kTokenMmas][4];
#pragma unroll
    for (int tm = 0; tm < kTokenMmas; ++tm) {
        acc[tm][0] = 0.0f;
        acc[tm][1] = 0.0f;
        acc[tm][2] = 0.0f;
        acc[tm][3] = 0.0f;
    }

#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
        const int koff     = step * 16;
        const int src_lane = (gid << 2) + (step & 3);
        const uint4& w0v   = (step < 4) ? w0_a : w0_b;
        const uint4& w1v   = (step < 4) ? w1_a : w1_b;
        const std::uint32_t w0x = __shfl_sync(0xffffffffu, w0v.x, src_lane);
        const std::uint32_t w0y = __shfl_sync(0xffffffffu, w0v.y, src_lane);
        const std::uint32_t w0z = __shfl_sync(0xffffffffu, w0v.z, src_lane);
        const std::uint32_t w0w = __shfl_sync(0xffffffffu, w0v.w, src_lane);
        const std::uint32_t w1x = __shfl_sync(0xffffffffu, w1v.x, src_lane);
        const std::uint32_t w1y = __shfl_sync(0xffffffffu, w1v.y, src_lane);
        const std::uint32_t w1z = __shfl_sync(0xffffffffu, w1v.z, src_lane);
        const std::uint32_t w1w = __shfl_sync(0xffffffffu, w1v.w, src_lane);
        const std::uint32_t lo0 = (lid < 2) ? w0x : w0y;
        const std::uint32_t hi0 = (lid < 2) ? w0z : w0w;
        const std::uint32_t lo1 = (lid < 2) ? w1x : w1y;
        const std::uint32_t hi1 = (lid < 2) ? w1z : w1w;
        const std::uint16_t w0_lo =
            (lid & 1) ? static_cast<std::uint16_t>(lo0 >> 16) : static_cast<std::uint16_t>(lo0 & 0xffffu);
        const std::uint16_t w0_hi =
            (lid & 1) ? static_cast<std::uint16_t>(hi0 >> 16) : static_cast<std::uint16_t>(hi0 & 0xffffu);
        const std::uint16_t w1_lo =
            (lid & 1) ? static_cast<std::uint16_t>(lo1 >> 16) : static_cast<std::uint16_t>(lo1 & 0xffffu);
        const std::uint16_t w1_hi =
            (lid & 1) ? static_cast<std::uint16_t>(hi1 >> 16) : static_cast<std::uint16_t>(hi1 & 0xffffu);
        const std::uint32_t a0 = gr_e4m3x2_to_bf16x2(w0_lo);
        const std::uint32_t a1 = gr_e4m3x2_to_bf16x2(w1_lo);
        const std::uint32_t a2 = gr_e4m3x2_to_bf16x2(w0_hi);
        const std::uint32_t a3 = gr_e4m3x2_to_bf16x2(w1_hi);

        const int k_global = k_base + koff;
#pragma unroll
        for (int tm = 0; tm < kTokenMmas; ++tm) {
            const int tok = tok_base + tm * 8 + gid;
            std::uint32_t b0 = 0u, b1 = 0u;
            if (tok < tokens) {
                const __nv_bfloat16* xp = Xn + static_cast<std::int64_t>(tok) * kWidth + k_global;
                b0 = *reinterpret_cast<const std::uint32_t*>(xp + 2 * lid);
                b1 = *reinterpret_cast<const std::uint32_t*>(xp + 2 * lid + 8);
            }
            mma_bf16(acc[tm][0], acc[tm][1], acc[tm][2], acc[tm][3], a0, a1, a2, a3, b0, b1);
        }
    }

#pragma unroll
    for (int tm = 0; tm < kTokenMmas; ++tm) {
        red[warp][tm][lane][0] = acc[tm][0];
        red[warp][tm][lane][1] = acc[tm][1];
        red[warp][tm][lane][2] = acc[tm][2];
        red[warp][tm][lane][3] = acc[tm][3];
    }
    __syncthreads();

    if (warp == 0) {
        float* dst_split = partials + static_cast<std::int64_t>(k_split) * tokens * kRLd;
#pragma unroll
        for (int tm = 0; tm < kTokenMmas; ++tm) {
            float s0 = red[0][tm][lane][0] + red[1][tm][lane][0] + red[2][tm][lane][0] + red[3][tm][lane][0];
            float s1 = red[0][tm][lane][1] + red[1][tm][lane][1] + red[2][tm][lane][1] + red[3][tm][lane][1];
            float s2 = red[0][tm][lane][2] + red[1][tm][lane][2] + red[2][tm][lane][2] + red[3][tm][lane][2];
            float s3 = red[0][tm][lane][3] + red[1][tm][lane][3] + red[2][tm][lane][3] + red[3][tm][lane][3];
            const int tok0 = tok_base + tm * 8 + 2 * lid;
            if (tok0 < tokens) {
                dst_split[static_cast<std::int64_t>(tok0) * kRLd + row0] = s0;
                dst_split[static_cast<std::int64_t>(tok0) * kRLd + row1] = s2;
            }
            if (tok0 + 1 < tokens) {
                dst_split[static_cast<std::int64_t>(tok0 + 1) * kRLd + row0] = s1;
                dst_split[static_cast<std::int64_t>(tok0 + 1) * kRLd + row1] = s3;
            }
        }
    }
}

__global__ void __launch_bounds__(256)
gr_down_ksplit_reduce_kernel(const float* __restrict__ partials, int tokens,
                             const __nv_bfloat16* __restrict__ scales,
                             __nv_bfloat16* __restrict__ r) {
    const int tok = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(threadIdx.x);
    float sum     = 0.0f;
#pragma unroll
    for (int ks = 0; ks < kDownKSplits; ++ks) {
        sum += partials[(static_cast<std::int64_t>(ks) * tokens + tok) * kRLd + row];
    }
    const float v = sum * __bfloat162float(scales[row]);
    r[static_cast<std::int64_t>(tok) * kRLd + row] = __float2bfloat16_rn(silu(v * 0.25f));
}

} // namespace

void gr_down_ksplit_mma(const __nv_bfloat16* Xn, std::int32_t tokens,
                        const std::uint8_t* down_codes, const __nv_bfloat16* down_scales,
                        float* partials, __nv_bfloat16* r, cudaStream_t stream) {
    if (tokens <= 0 || tokens > 128) {
        throw std::invalid_argument("gr_down_ksplit_mma: tokens must be in [1, 128]");
    }
    if (tokens <= 32) {
        gr_down_ksplit_mma_kernel<32><<<dim3(kDownRows / 16, kDownKSplits, 1), 128, 0, stream>>>(
            Xn, int(tokens), down_codes, partials);
    } else {
        const unsigned z_tiles = static_cast<unsigned>((tokens + 63) / 64);
        gr_down_ksplit_mma_kernel<64><<<dim3(kDownRows / 16, kDownKSplits, z_tiles), 128, 0,
                                        stream>>>(Xn, int(tokens), down_codes, partials);
    }
    CUDA_CHECK(cudaGetLastError());
    gr_down_ksplit_reduce_kernel<<<dim3(unsigned(tokens)), kRLd, 0, stream>>>(
        partials, int(tokens), down_scales, r);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace qwengine::kernels
