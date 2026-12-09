// Prefill grouped NVFP4 MoE kernels for Qwen4-35B-A3B.
// Adapted from ingine:native/src/kernels/prefill/{moe,wgemm}.cu (Apache-2.0):
//   H = 2048, I = 512, E = 256, TOPK = 8.
//   Softmax-renormalized top-8 routing, on-the-fly NVFP4 decoding into BF16 MMA tiles,
//   separate gate/up scale_2 per expert, standard SwiGLU, fused shared-expert + 4-stream GR write.

#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.h"
#include "kernels/common/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr int kHidden  = dims::kHidden;       // 2048
constexpr int kInter   = dims::kExpertInter;  // 512
constexpr int kExperts = dims::kExperts;      // 256
constexpr int kTopK    = dims::kTopK;         // 8

__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src,
                                           int src_bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                 :
                 : "r"(smem_addr(smem_dst)), "l"(gmem_src));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }

template <int Groups>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups));
}

__device__ __forceinline__ float bf_lo(std::uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(std::uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

__device__ __forceinline__ std::uint16_t f2bf_bits(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ std::uint32_t pack_bf16x2(float lo, float hi) {
    return std::uint32_t(f2bf_bits(lo)) | (std::uint32_t(f2bf_bits(hi)) << 16);
}

__device__ __forceinline__ float2 e4m3x2_to_float2(std::uint16_t u) {
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u), __NV_E4M3);
    return __half22float2(*reinterpret_cast<__half2*>(&h));
}

template <int Chunks>
__device__ __forceinline__ int swz(int row, int chunk) {
    return row * (Chunks * 8) + ((chunk ^ (row & 7)) << 3);
}

int moe_tile_rows(int T) {
    if (T <= 32) return 8;
    if (T <= 64) return 16;
    if (T <= 128) return 32;
    return T <= 512 ? 32 : 128;
}

int moe_max_tiles_for(int T, int tr) {
    const int pairs = T * kTopK;
    return std::min(kExperts, pairs) + pairs / tr;
}

int moe_tiles_capacity(int max_T) {
    return std::max({moe_max_tiles_for(std::min(max_T, 32), 8),
                     moe_max_tiles_for(std::min(max_T, 128), 16),
                     moe_max_tiles_for(std::min(max_T, 512), 32),
                     moe_max_tiles_for(max_T, 128)});
}

// ------------------------------------------------------------------------------------- router

__global__ void prefill_topk_kernel(const float* __restrict__ logits, int ld, int T,
                                    int* __restrict__ idx, float* __restrict__ wts,
                                    int* __restrict__ counts) {
    const int t = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (t >= T) return;
    const float* row = logits + static_cast<std::int64_t>(t) * ld;

    float v[8];
    float vmax = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = row[lane + i * 32];
        vmax = fmaxf(vmax, v[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));

    float p[8];
    float psum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = expf(v[i] - vmax);
        psum += p[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);
    const float inv_sum = 1.0f / psum;
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] *= inv_sum;

    int sel_e[kTopK];
    float sel_w[kTopK];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float best = -INFINITY;
        int be = kExperts;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int id = lane + i * 32;
            if (p[i] > best || (p[i] == best && id < be)) {
                best = p[i];
                be = id;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ob > best || (ob == best && oe < be)) {
                best = ob;
                be = oe;
            }
        }
        sel_e[k] = be;
        sel_w[k] = best;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (lane + i * 32 == be) p[i] = -INFINITY;
        }
    }

    if (lane == 0) {
        float wsum = 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) wsum += sel_w[k];
        const float inv_w = wsum > 0.0f ? (1.0f / wsum) : 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            idx[static_cast<std::size_t>(t) * kTopK + k] = sel_e[k];
            wts[static_cast<std::size_t>(t) * kTopK + k] = sel_w[k] * inv_w;
            atomicAdd(counts + sel_e[k], 1);
        }
    }
}

__global__ void __launch_bounds__(1024)
prefill_route_kernel(const int* __restrict__ idx, int T, int TR, MoePrefillWorkspace w) {
    pdl_trigger();
    __shared__ int offs[kExperts], cursor[kExperts];
    __shared__ int warp_c[8], warp_t[8], warp_c_off[8], warp_t_off[8];
    const int tid = static_cast<int>(threadIdx.x);

    // Parallel 256-thread prefix sum over expert counts and tile counts (8 warps x 32 lanes).
    int my_c = 0, my_t = 0, c_inc = 0, t_inc = 0;
    if (tid < kExperts) {
        my_c  = w.counts[tid];
        my_t  = (my_c + TR - 1) / TR;
        c_inc = my_c;
        t_inc = my_t;
        const int lane = tid & 31;
        const int warp = tid >> 5;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int nc = __shfl_up_sync(0xffffffffu, c_inc, d);
            const int nt = __shfl_up_sync(0xffffffffu, t_inc, d);
            if (lane >= d) {
                c_inc += nc;
                t_inc += nt;
            }
        }
        if (lane == 31) {
            warp_c[warp] = c_inc;
            warp_t[warp] = t_inc;
        }
        cursor[tid] = 0;
    }
    __syncthreads();
    if (tid < 32) {
        int wc = (tid < 8) ? warp_c[tid] : 0;
        int wt = (tid < 8) ? warp_t[tid] : 0;
        int wc_inc = wc, wt_inc = wt;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int nwc = __shfl_up_sync(0xffffffffu, wc_inc, d);
            const int nwt = __shfl_up_sync(0xffffffffu, wt_inc, d);
            if (tid >= d) {
                wc_inc += nwc;
                wt_inc += nwt;
            }
        }
        if (tid < 8) {
            warp_c_off[tid] = wc_inc - wc;
            warp_t_off[tid] = wt_inc - wt;
            if (tid == 7) {
                *w.tiles_n = wt_inc;
            }
        }
    }
    __syncthreads();
    if (tid < kExperts) {
        const int warp = tid >> 5;
        const int o    = warp_c_off[warp] + (c_inc - my_c);
        const int tl   = warp_t_off[warp] + (t_inc - my_t);
        offs[tid]      = o;
        for (int i = 0; i * TR < my_c; ++i) {
            w.tiles[tl + i] = make_int4(tid, o + i * TR, min(TR, my_c - i * TR), 0);
        }
    }
    __syncthreads();
    for (int p = tid; p < T * kTopK; p += static_cast<int>(blockDim.x)) {
        const int e = idx[p];
        const int pos = offs[e] + atomicAdd(&cursor[e], 1);
        w.pair_token[pos] = p / kTopK;
        w.pair_dst[pos] = p;
    }
}

// ------------------------------------------------------------------------------------- grouped GEMM

enum class Mode { Up, Down };

constexpr int TN = 128, BK = 64, AS = 3, NT = 256, KCH = BK / 8;

__device__ __forceinline__ std::uint32_t bf16x2_from_e2m1x2(std::uint32_t byte_val) {
    std::uint32_t r;
    asm("{\n"
        ".reg .b8 b0;\n"
        "cvt.u8.u32 b0, %1;\n"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "}"
        : "=r"(r)
        : "r"(byte_val));
    return r;
}

template <int K, int TM>
struct Cfg {
    static constexpr int CODE_ROW = K / 2;
    static constexpr int SCALE_ROW = K / 16;
    static constexpr int WK = 128;
    static constexpr int R = WK / BK;   // 2
    static constexpr int KC = K / WK;   // 16 (Up) or 4 (Down)
    static constexpr bool SWIZZLE_W = (TM == 16);
    static constexpr int WS = (TM == 32) ? 6 : 3;
    static_assert(R * (WS - 1) >= AS);
    static constexpr int WCODE = WK / 2;                          // 64
    static constexpr int WSTRIDE = SWIZZLE_W ? WCODE : WCODE + 16;  // 64 (2 CTAs/SM) or 80
    static constexpr int W_BYTES = TN * WSTRIDE;
    static constexpr int A_BYTES = TM * BK * 2;
    static constexpr int SC_BYTES = TN * SCALE_ROW;
    static constexpr int OFF_W = AS * A_BYTES;
    static constexpr int OFF_SC = OFF_W + WS * W_BYTES;
    static constexpr int SMEM = (OFF_SC + SC_BYTES + 15) / 16 * 16;
    static_assert(K % WK == 0 && SMEM <= 101376);
};

struct GemmArgs {
    const std::uint8_t* codes = nullptr;
    const std::uint8_t* scales = nullptr;
    const float* factors0 = nullptr;  // gate_factor (Up) or w2_factor (Down)
    const float* factors1 = nullptr;  // up_factor (Up) or w2_factor (Down)
    const std::uint16_t* a = nullptr;
    MoePrefillWorkspace w;
    std::uint16_t* out = nullptr;
};

template <int MT, int TM, class After>
__device__ __forceinline__ void mma_step(float (&acc)[TM / 16][2][4], const std::uint16_t* A,
                                         const unsigned (&b)[BK / 16][2][2], int lane,
                                         After&& after) {
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
        unsigned a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        smem_addr(A + swz<KCH>(mt * 16 + (lane & 15), kk * 2 + (lane >> 4))));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            mma_bf16(acc[mt][0], a[mt], b[kk][0][0], b[kk][0][1]);
            mma_bf16(acc[mt][1], a[mt], b[kk][1][0], b[kk][1][1]);
        }
        after(kk);
    }
}

template <Mode MODE, int K, int TM>
__global__ void __launch_bounds__(NT, TM == 16 ? 2 : 1) wgemm_kernel(const GemmArgs g) {
    constexpr int KS = K / BK;
    constexpr int NE = MODE == Mode::Up ? 2 * kInter : kHidden;
    using C = Cfg<K, TM>;
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::OFF_W;
    std::uint8_t* sc_smem = smem + C::OFF_SC;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;

    constexpr int NTILES_N = NE / TN;
    const int tile_idx = static_cast<int>(blockIdx.x) / NTILES_N;
    if (tile_idx >= *g.w.tiles_n) return;
    const int4 tile = g.w.tiles[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;
    const int n0 = (static_cast<int>(blockIdx.x) % NTILES_N) * TN;
    const std::uint8_t* code_tile = g.codes + (static_cast<std::int64_t>(e) * NE + n0) * C::CODE_ROW;
    const std::uint8_t* scale_tile =
        g.scales + (static_cast<std::int64_t>(e) * NE + n0) * C::SCALE_ROW;

    constexpr int kLoadA = (TM + 31) / 32;
    const std::uint16_t* arow[kLoadA];
#pragma unroll
    for (int i = 0; i < kLoadA; ++i) {
        const int r = (tid >> 3) + 32 * i;
        const int rr = r < n ? r : 0;
        if constexpr (MODE == Mode::Up) {
            arow[i] = g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * K;
        } else {
            arow[i] = g.a + static_cast<std::size_t>(pb + rr) * K;
        }
    }

    auto load_a = [&](int ks) {
        std::uint16_t* A = reinterpret_cast<std::uint16_t*>(a_smem + (ks % AS) * C::A_BYTES);
#pragma unroll
        for (int i = 0; i < kLoadA; ++i) {
            const int r = (tid >> 3) + 32 * i, c = tid & 7;
            if (TM >= 32 || r < TM) {
                cp_async16(A + swz<KCH>(r, c), arow[i] + ks * BK + c * 8, r < n ? 16 : 0);
            }
        }
    };
    auto load_w = [&](int chunk) {
        unsigned char* ws = w_smem + (chunk % C::WS) * C::W_BYTES;
        constexpr int CPR = C::WCODE / 16;
#pragma unroll
        for (int i = 0; i < TN * CPR / NT; ++i) {
            const int id = tid + i * NT, row = id / CPR, ch = id % CPR;
            const int sw_ch = C::SWIZZLE_W ? (ch ^ (row & 3)) : ch;
            cp_async16(ws + row * C::WSTRIDE + sw_ch * 16,
                       code_tile + static_cast<std::int64_t>(row) * C::CODE_ROW + chunk * C::WCODE +
                           ch * 16);
        }
    };
    auto issue = [&](int j) {
        if (j < KS) load_a(j);
        cp_commit();
    };

    for (int id = tid; id < C::SC_BYTES / 4; id += NT) {
        cp_async4(sc_smem + id * 4,
                  scale_tile + (id * 4 / C::SCALE_ROW) * static_cast<std::int64_t>(C::SCALE_ROW) +
                      (id * 4) % C::SCALE_ROW);
    }
#pragma unroll
    for (int j = 0; j < C::WS - 1; ++j)
        if (j < C::KC) load_w(j);
#pragma unroll
    for (int j = 0; j < AS - 1; ++j) issue(j);

    const int c = lane & 3;
    const float f0 = __ldg(g.factors0 + e);
    const float f1 = MODE == Mode::Up ? __ldg(g.factors1 + e) : f0;
    const int mact = min((n + 15) / 16, TM / 16);
    float acc[TM / 16][2][4];
#pragma unroll
    for (int a = 0; a < TM / 16; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b)
            acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;

    auto scales_of = [&](int ks, __nv_bfloat162 (&sc)[2][4]) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            const std::uint32_t s4 =
                *reinterpret_cast<const std::uint32_t*>(sc_smem + row * C::SCALE_ROW + ks * 4);
            const float2 lo = e4m3x2_to_float2(std::uint16_t(s4 & 0xffff));
            const float2 hi = e4m3x2_to_float2(std::uint16_t(s4 >> 16));
            sc[nt][0] = __float2bfloat162_rn(lo.x);
            sc[nt][1] = __float2bfloat162_rn(lo.y);
            sc[nt][2] = __float2bfloat162_rn(hi.x);
            sc[nt][3] = __float2bfloat162_rn(hi.y);
        }
    };
    // Native Blackwell NVFP4 -> BF16x2 decode without global factor (hoisted to FP32 epilogue):
    // E2M1 (3 sig bits) x E4M3 (4 sig bits) = 7 sig bits, 100% exact in BF16 (8 sig bits).
    auto decode = [&](int ks, int kk, const __nv_bfloat162 (&sc)[2][4], unsigned (&b)[BK / 16][2][2]) {
        const unsigned char* ws = w_smem + ((ks / C::R) % C::WS) * C::W_BYTES;
        const int kc = (ks % C::R) * BK + kk * 16;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            const __nv_bfloat162 s = sc[nt][kk];
            const int w_off = C::SWIZZLE_W ? ((((kc >> 5) ^ (row & 3)) << 4) + ((kc >> 1) & 8))
                                           : (kc / 2);
            const uint2 wd = *reinterpret_cast<const uint2*>(ws + row * C::WSTRIDE + w_off);
            const std::uint32_t h0 = bf16x2_from_e2m1x2((wd.x >> (8 * c)) & 0xffu);
            const std::uint32_t h1 = bf16x2_from_e2m1x2((wd.y >> (8 * c)) & 0xffu);
            const __nv_bfloat162 p0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h0), s);
            const __nv_bfloat162 p1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h1), s);
            b[kk][nt][0] = *reinterpret_cast<const unsigned*>(&p0);
            b[kk][nt][1] = *reinterpret_cast<const unsigned*>(&p1);
            asm volatile("" : "+r"(b[kk][nt][0]), "+r"(b[kk][nt][1]));
        }
    };

    unsigned bcur[BK / 16][2][2], bnext[BK / 16][2][2];
#pragma unroll 1
    for (int ks = 0; ks < KS; ++ks) {
        cp_wait<AS - 2>();
        __syncthreads();
        const int chunk = ks / C::R;
        if (ks % C::R == 0 && chunk + C::WS - 1 < C::KC) load_w(chunk + C::WS - 1);
        issue(ks + AS - 1);
        if (ks == 0) {
            __nv_bfloat162 sc0[2][4];
            scales_of(0, sc0);
#pragma unroll
            for (int kk = 0; kk < BK / 16; ++kk) decode(0, kk, sc0, bcur);
        }
        const std::uint16_t* A =
            reinterpret_cast<const std::uint16_t*>(a_smem + (ks % AS) * C::A_BYTES);
        const bool more = ks + 1 < KS;
        __nv_bfloat162 scn[2][4];
        if (more) scales_of(ks + 1, scn);
        auto after = [&](int kk) {
            if (more) decode(ks + 1, kk, scn, bnext);
        };
        switch (mact) {
        case 1: if constexpr (1 <= TM / 16) mma_step<1, TM>(acc, A, bcur, lane, after); break;
        case 2: if constexpr (2 <= TM / 16) mma_step<2, TM>(acc, A, bcur, lane, after); break;
        case 3: if constexpr (3 <= TM / 16) mma_step<3, TM>(acc, A, bcur, lane, after); break;
        case 4: if constexpr (4 <= TM / 16) mma_step<4, TM>(acc, A, bcur, lane, after); break;
        case 5: if constexpr (5 <= TM / 16) mma_step<5, TM>(acc, A, bcur, lane, after); break;
        case 6: if constexpr (6 <= TM / 16) mma_step<6, TM>(acc, A, bcur, lane, after); break;
        case 7: if constexpr (7 <= TM / 16) mma_step<7, TM>(acc, A, bcur, lane, after); break;
        default: mma_step<TM / 16, TM>(acc, A, bcur, lane, after); break;
        }
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                bcur[kk][nt][0] = bnext[kk][nt][0];
                bcur[kk][nt][1] = bnext[kk][nt][1];
            }
    }
    cp_wait<0>();

#pragma unroll
    for (int mt = 0; mt < TM / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cl = warp * 16 + nt * 8 + c * 2;
                const float c0 = acc[mt][nt][2 * half] * f0;
                const float c1 = acc[mt][nt][2 * half + 1] * f1;
                if constexpr (MODE == Mode::Up) {
                    const float v = (c0 / (1.f + expf(-c0))) * c1;
                    g.out[static_cast<std::size_t>(pb + row) * kInter + (n0 + cl) / 2] =
                        f2bf_bits(v);
                } else {
                    const int dst = g.w.pair_dst[pb + row];
                    *reinterpret_cast<std::uint32_t*>(
                        g.out + static_cast<std::size_t>(dst) * kHidden + n0 + cl) =
                        pack_bf16x2(c0, c1);
                }
            }
        }
    }
}

template <Mode MODE, int K, int TM>
void launch_wgemm(const GemmArgs& g, int grid, cudaStream_t stream) {
    constexpr int SMEM = Cfg<K, TM>::SMEM;
    static const cudaError_t attr = cudaFuncSetAttribute(
        wgemm_kernel<MODE, K, TM>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (attr != cudaSuccess) throw std::runtime_error("moe_prefill: shared memory attribute failed");
    wgemm_kernel<MODE, K, TM><<<grid, NT, SMEM, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------ grouped TM=8 register-direct
// For batched decode/verify (T <= 64), >99.9% of active experts have <= 8 tokens.
// Direct-to-register NVFP4 decode + mma.m16n8k16 with Evict::first L2 streaming + 6 CTAs/SM
// matches moe_decode's HBM efficiency without SMEM weight staging or L2 cache thrashing.

__device__ __forceinline__ uint4 g8_ld_stream_u4(const void* p, std::uint64_t pol) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ std::uint16_t g8_ld_scale2(const void* p, std::uint64_t pol) {
    std::uint16_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ void g8_decode_nvfp4(uint4 q, std::uint16_t s, std::uint32_t (&o)[16]) {
    std::uint32_t s2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(s2) : "h"(s));
    const float2 sf          = __half22float2(*reinterpret_cast<const __half2*>(&s2));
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

__device__ __forceinline__ void g8_mma_bf16(float (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                            std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                            std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct G8WFrag {
    uint4 q0, q1;
    std::uint16_t s0, s1;
};

template <int K>
__device__ __forceinline__ void g8_load_w(G8WFrag& f, const std::uint8_t* codes,
                                          const std::uint8_t* scales, int c, std::uint64_t pol) {
    constexpr int CB = K / 2;
    constexpr int SB = K / 16;
    f.q0             = g8_ld_stream_u4(codes + 16 * c, pol);
    f.s0             = g8_ld_scale2(scales + 2 * c, pol);
    f.q1             = g8_ld_stream_u4(codes + 8 * CB + 16 * c, pol);
    f.s1             = g8_ld_scale2(scales + 8 * SB + 2 * c, pol);
}

__device__ __forceinline__ void g8_load_x(const __nv_bfloat16* xrow, int c, std::uint32_t (&xv)[16]) {
    if (xrow) {
        const std::uint8_t* xp = reinterpret_cast<const std::uint8_t*>(xrow + 32 * c);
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
}

template <int kChunks>
__global__ void __launch_bounds__(128, kChunks <= 2 ? 6 : 4)
moe_grouped_up_kernel(const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ w13,
                      const std::uint8_t* __restrict__ w13_scale,
                      const float* __restrict__ gate_factor, const float* __restrict__ up_factor,
                      MoePrefillWorkspace ws) {
    constexpr int K      = kHidden;     // 2048
    constexpr int R      = 2 * kInter;  // 1024
    constexpr int CB     = K / 2;
    constexpr int SB     = K / 16;
    constexpr int kWarps = 4;
    constexpr int kIters = (K / 128) / kWarps;  // 4
    __shared__ float red[kWarps][32][4];

    pdl_wait();
    pdl_trigger();
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *pdl_coherent(ws.tiles_n)) return;
    const int4 tile = pdl_coherent(ws.tiles)[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int tile_n = static_cast<int>(blockIdx.x);

    const std::size_t row = static_cast<std::size_t>(e) * R + tile_n * 16 + g;
    const __nv_bfloat16* xrows[kChunks];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        const int r = ch * 8 + g;
        xrows[ch] =
            (r < n) ? (x + static_cast<std::size_t>(pdl_coherent(ws.pair_token)[pb + r]) * K)
                    : nullptr;
    }
    const std::uint64_t wpol  = l2::policy<l2::Evict::first>();
    const std::uint8_t* wrow  = w13 + row * CB;
    const std::uint8_t* wsrow = w13_scale + row * SB;

    G8WFrag nxt;
    g8_load_w<K>(nxt, wrow, wsrow, 4 * warp + t, wpol);
    float d[kChunks][4];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) d[ch][0] = d[ch][1] = d[ch][2] = d[ch][3] = 0.f;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int c      = 4 * (warp + it * kWarps) + t;
        const G8WFrag cw = nxt;
        if (it + 1 < kIters) {
            g8_load_w<K>(nxt, wrow, wsrow, 4 * (warp + (it + 1) * kWarps) + t, wpol);
        }
        std::uint32_t a[16], b[16];
        g8_decode_nvfp4(cw.q0, cw.s0, a);
        g8_decode_nvfp4(cw.q1, cw.s1, b);
#pragma unroll
        for (int ch = 0; ch < kChunks; ++ch) {
            if (ch == 0 || ch * 8 < n) {
                std::uint32_t xv[16];
                g8_load_x(xrows[ch], c, xv);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    g8_mma_bf16(d[ch], a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], xv[2 * i],
                                xv[2 * i + 1]);
                }
            }
        }
    }

    const float factor = (g & 1) ? up_factor[e] : gate_factor[e];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        if (ch > 0 && ch * 8 >= n) break;
        if (ch > 0) __syncthreads();
#pragma unroll
        for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[ch][v];
        __syncthreads();
        if (warp == 0) {
            float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ww = 0; ww < kWarps; ++ww)
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] *= factor;
            const float u0 = __shfl_xor_sync(0xffffffffu, s[0], 4);
            const float u1 = __shfl_xor_sync(0xffffffffu, s[1], 4);
            const float u2 = __shfl_xor_sync(0xffffffffu, s[2], 4);
            const float u3 = __shfl_xor_sync(0xffffffffu, s[3], 4);
            if ((g & 1) == 0) {
                const int p0 = tile_n * 8 + (g >> 1);
                const int p1 = p0 + 4;
                const int n0 = ch * 8 + 2 * t;
                const int n1 = n0 + 1;
                if (n0 < n) {
                    ws.act[static_cast<std::size_t>(pb + n0) * kInter + p0] =
                        __float2bfloat16_rn((s[0] / (1.f + expf(-s[0]))) * u0);
                    ws.act[static_cast<std::size_t>(pb + n0) * kInter + p1] =
                        __float2bfloat16_rn((s[2] / (1.f + expf(-s[2]))) * u2);
                }
                if (n1 < n) {
                    ws.act[static_cast<std::size_t>(pb + n1) * kInter + p0] =
                        __float2bfloat16_rn((s[1] / (1.f + expf(-s[1]))) * u1);
                    ws.act[static_cast<std::size_t>(pb + n1) * kInter + p1] =
                        __float2bfloat16_rn((s[3] / (1.f + expf(-s[3]))) * u3);
                }
            }
        }
    }
}

template <int kChunks>
__global__ void __launch_bounds__(128, kChunks <= 2 ? 6 : 4)
moe_grouped_down_kernel(const std::uint8_t* __restrict__ w2,
                        const std::uint8_t* __restrict__ w2_scale,
                        const float* __restrict__ w2_factor, MoePrefillWorkspace ws) {
    constexpr int K      = kInter;   // 512
    constexpr int R      = kHidden;  // 2048
    constexpr int CB     = K / 2;    // 256
    constexpr int SB     = K / 16;   // 32
    constexpr int kKW    = 2;
    constexpr int kIters = (K / 128) / kKW;  // 2
    __shared__ float red[2][kKW][32][4];

    pdl_wait();
    pdl_trigger();
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *pdl_coherent(ws.tiles_n)) return;
    const int4 tile = pdl_coherent(ws.tiles)[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int rg     = warp >> 1;  // 0 or 1 (16 rows each -> 32 rows/CTA)
    const int kw     = warp & 1;   // 0 or 1 (2 K-warps x 2 iters = 512 K)
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int r0_out = static_cast<int>(blockIdx.x) * 32 + rg * 16 + g;
    const int r1_out = r0_out + 8;

    const std::size_t row = static_cast<std::size_t>(e) * R + r0_out;
    const __nv_bfloat16* xrows[kChunks];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        const int r = ch * 8 + g;
        xrows[ch] =
            (r < n) ? (pdl_coherent(ws.act) + static_cast<std::size_t>(pb + r) * K) : nullptr;
    }
    const std::uint64_t wpol  = l2::policy<l2::Evict::first>();
    const std::uint8_t* wrow  = w2 + row * CB;
    const std::uint8_t* wsrow = w2_scale + row * SB;

    G8WFrag nxt;
    g8_load_w<K>(nxt, wrow, wsrow, 4 * kw + t, wpol);
    float d[kChunks][4];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) d[ch][0] = d[ch][1] = d[ch][2] = d[ch][3] = 0.f;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int c      = 4 * (kw + it * kKW) + t;
        const G8WFrag cw = nxt;
        if (it + 1 < kIters) {
            g8_load_w<K>(nxt, wrow, wsrow, 4 * (kw + (it + 1) * kKW) + t, wpol);
        }
        std::uint32_t a[16], b[16];
        g8_decode_nvfp4(cw.q0, cw.s0, a);
        g8_decode_nvfp4(cw.q1, cw.s1, b);
#pragma unroll
        for (int ch = 0; ch < kChunks; ++ch) {
            if (ch == 0 || ch * 8 < n) {
                std::uint32_t xv[16];
                g8_load_x(xrows[ch], c, xv);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    g8_mma_bf16(d[ch], a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], xv[2 * i],
                                xv[2 * i + 1]);
                }
            }
        }
    }

    const float wf = w2_factor[e];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        if (ch > 0 && ch * 8 >= n) break;
        if (ch > 0) __syncthreads();
#pragma unroll
        for (int v = 0; v < 4; ++v) red[rg][kw][lane][v] = d[ch][v];
        __syncthreads();
        if (kw == 0) {
            const float s0 = (red[rg][0][lane][0] + red[rg][1][lane][0]) * wf;
            const float s1 = (red[rg][0][lane][1] + red[rg][1][lane][1]) * wf;
            const float s2 = (red[rg][0][lane][2] + red[rg][1][lane][2]) * wf;
            const float s3 = (red[rg][0][lane][3] + red[rg][1][lane][3]) * wf;
            const int n0   = ch * 8 + 2 * t;
            const int n1   = n0 + 1;
            if (n0 < n) {
                const int dst = ws.pair_dst[pb + n0];
                ws.down[static_cast<std::size_t>(dst) * kHidden + r0_out] = __float2bfloat16_rn(s0);
                ws.down[static_cast<std::size_t>(dst) * kHidden + r1_out] = __float2bfloat16_rn(s2);
            }
            if (n1 < n) {
                const int dst = ws.pair_dst[pb + n1];
                ws.down[static_cast<std::size_t>(dst) * kHidden + r0_out] = __float2bfloat16_rn(s1);
                ws.down[static_cast<std::size_t>(dst) * kHidden + r1_out] = __float2bfloat16_rn(s3);
            }
        }
    }
}

// Combine: sum_{k=0..7} wts[t,k] * down[t,k] + y_shared[t] -> 4-stream GR write into X.
__global__ void __launch_bounds__(kHidden / 4)
prefill_combine_gr_kernel(const uint2* __restrict__ down, const float* __restrict__ wts,
                          const float* __restrict__ y_shared, const float* __restrict__ inj,
                          float* __restrict__ X) {
    pdl_wait();
    const int t = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x);  // 0..511, owns channels 4c..4c+3
    const uint2* down_c = pdl_coherent(down);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const uint2 d = down_c[(static_cast<std::size_t>(t) * kTopK + k) * (kHidden / 4) + c];
        const float wk = wts[static_cast<std::size_t>(t) * kTopK + k];
        acc[0] = fmaf(bf_lo(d.x), wk, acc[0]);
        acc[1] = fmaf(bf_hi(d.x), wk, acc[1]);
        acc[2] = fmaf(bf_lo(d.y), wk, acc[2]);
        acc[3] = fmaf(bf_hi(d.y), wk, acc[3]);
    }
    if (y_shared != nullptr) {
        const float4 ys =
            *reinterpret_cast<const float4*>(y_shared + static_cast<std::size_t>(t) * kHidden + 4 * c);
        acc[0] += ys.x;
        acc[1] += ys.y;
        acc[2] += ys.z;
        acc[3] += ys.w;
    }
    const float4 g = *reinterpret_cast<const float4*>(inj + static_cast<std::size_t>(t) * 4);
    const float gs[4] = {g.x, g.y, g.z, g.w};
#pragma unroll
    for (int s = 0; s < dims::kStreams; ++s) {
        float4* dst = reinterpret_cast<float4*>(
            X + (static_cast<std::size_t>(t) * dims::kStreams + s) * kHidden + 4 * c);
        float4 xv = *dst;
        xv.x = fmaf(gs[s], acc[0], xv.x);
        xv.y = fmaf(gs[s], acc[1], xv.y);
        xv.z = fmaf(gs[s], acc[2], xv.z);
        xv.w = fmaf(gs[s], acc[3], xv.w);
        *dst = xv;
    }
}

}  // namespace

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens) {
    if (max_tokens <= 0) return 0;
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t tiles = static_cast<std::size_t>(moe_tiles_capacity(max_tokens));
    std::size_t off = 0;
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);                 // idx
    off = align_up<256>(off + sizeof(float) * pairs);                        // wts
    off = align_up<256>(off + sizeof(std::int32_t) * kExperts);              // counts
    off = align_up<256>(off + sizeof(std::int32_t));                         // tiles_n
    off = align_up<256>(off + sizeof(int4) * tiles);                         // tiles
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);                 // pair_token
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);                 // pair_dst
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kInter);       // act
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kHidden);      // down
    return off;
}

MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens) {
    auto* p = static_cast<std::uint8_t*>(base);
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t tiles = static_cast<std::size_t>(moe_tiles_capacity(max_tokens));
    MoePrefillWorkspace ws{};
    std::size_t off = 0;
    ws.idx = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);
    ws.wts = reinterpret_cast<float*>(p + off);
    off = align_up<256>(off + sizeof(float) * pairs);
    ws.counts = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * kExperts);
    ws.tiles_n = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t));
    ws.tiles = reinterpret_cast<int4*>(p + off);
    off = align_up<256>(off + sizeof(int4) * tiles);
    ws.pair_token = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);
    ws.pair_dst = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);
    ws.act = reinterpret_cast<__nv_bfloat16*>(p + off);
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kInter);
    ws.down = reinterpret_cast<__nv_bfloat16*>(p + off);
    return ws;
}

void moe_prefill_experts(const __nv_bfloat16* x, const float* router_logits,
                         std::int32_t router_ld, std::int32_t T, const Nvfp4Experts& experts,
                         const MoePrefillWorkspace& ws, cudaStream_t stream) {
    if (T <= 0) return;
    CUDA_CHECK(cudaMemsetAsync(ws.counts, 0, sizeof(std::int32_t) * kExperts, stream));
    prefill_topk_kernel<<<(T + 7) / 8, 256, 0, stream>>>(router_logits, router_ld, T, ws.idx,
                                                         ws.wts, ws.counts);
    CUDA_CHECK(cudaGetLastError());
    const int tm = moe_tile_rows(T);
    const int max_tiles = moe_max_tiles_for(T, tm);
    CUDA_CHECK(pdl_launch(prefill_route_kernel, dim3(1), dim3(1024), 0, stream, ws.idx, T, tm, ws));

    if (T <= 128) {
        if (tm == 8) {
            CUDA_CHECK(pdl_launch(moe_grouped_up_kernel<1>,
                                  dim3(static_cast<unsigned>(2 * kInter / 16),
                                       static_cast<unsigned>(max_tiles)),
                                  dim3(128), 0, stream, x, experts.w13, experts.w13_scale,
                                  experts.w13_gate_factor, experts.w13_up_factor, ws));
            CUDA_CHECK(pdl_launch(moe_grouped_down_kernel<1>,
                                  dim3(static_cast<unsigned>(kHidden / 32),
                                       static_cast<unsigned>(max_tiles)),
                                  dim3(128), 0, stream, experts.w2, experts.w2_scale,
                                  experts.w2_factor, ws));
        } else if (tm == 16) {
            CUDA_CHECK(pdl_launch(moe_grouped_up_kernel<2>,
                                  dim3(static_cast<unsigned>(2 * kInter / 16),
                                       static_cast<unsigned>(max_tiles)),
                                  dim3(128), 0, stream, x, experts.w13, experts.w13_scale,
                                  experts.w13_gate_factor, experts.w13_up_factor, ws));
            CUDA_CHECK(pdl_launch(moe_grouped_down_kernel<2>,
                                  dim3(static_cast<unsigned>(kHidden / 32),
                                       static_cast<unsigned>(max_tiles)),
                                  dim3(128), 0, stream, experts.w2, experts.w2_scale,
                                  experts.w2_factor, ws));
        } else {
            CUDA_CHECK(pdl_launch(moe_grouped_up_kernel<4>,
                                  dim3(static_cast<unsigned>(2 * kInter / 16),
                                       static_cast<unsigned>(max_tiles)),
                                  dim3(128), 0, stream, x, experts.w13, experts.w13_scale,
                                  experts.w13_gate_factor, experts.w13_up_factor, ws));
            CUDA_CHECK(pdl_launch(moe_grouped_down_kernel<4>,
                                  dim3(static_cast<unsigned>(kHidden / 32),
                                       static_cast<unsigned>(max_tiles)),
                                  dim3(128), 0, stream, experts.w2, experts.w2_scale,
                                  experts.w2_factor, ws));
        }
        return;
    }

    GemmArgs up_args;
    up_args.codes = experts.w13;
    up_args.scales = experts.w13_scale;
    up_args.factors0 = experts.w13_gate_factor;
    up_args.factors1 = experts.w13_up_factor;
    up_args.a = reinterpret_cast<const std::uint16_t*>(x);
    up_args.w = ws;
    up_args.out = reinterpret_cast<std::uint16_t*>(ws.act);
    if (tm == 32) {
        launch_wgemm<Mode::Up, kHidden, 32>(up_args, (2 * kInter / TN) * max_tiles, stream);
    } else {
        launch_wgemm<Mode::Up, kHidden, 128>(up_args, (2 * kInter / TN) * max_tiles, stream);
    }

    GemmArgs dn_args;
    dn_args.codes = experts.w2;
    dn_args.scales = experts.w2_scale;
    dn_args.factors0 = experts.w2_factor;
    dn_args.factors1 = experts.w2_factor;
    dn_args.a = reinterpret_cast<const std::uint16_t*>(ws.act);
    dn_args.w = ws;
    dn_args.out = reinterpret_cast<std::uint16_t*>(ws.down);
    if (tm == 32) {
        launch_wgemm<Mode::Down, kInter, 32>(dn_args, (kHidden / TN) * max_tiles, stream);
    } else {
        launch_wgemm<Mode::Down, kInter, 128>(dn_args, (kHidden / TN) * max_tiles, stream);
    }
}

void moe_prefill_combine(std::int32_t T, const float* y_shared, const float* inj, float* X,
                         const MoePrefillWorkspace& ws, cudaStream_t stream) {
    if (T <= 0) return;
    CUDA_CHECK(pdl_launch(prefill_combine_gr_kernel, dim3(static_cast<unsigned>(T)),
                          dim3(kHidden / 4), 0, stream, reinterpret_cast<const uint2*>(ws.down),
                          ws.wts, y_shared, inj, X));
}

void moe_prefill(const __nv_bfloat16* x, const float* router_logits, std::int32_t router_ld,
                 std::int32_t T, const Nvfp4Experts& experts, const float* y_shared,
                 const float* inj, float* X, const MoePrefillWorkspace& ws, cudaStream_t stream) {
    if (T <= 0) return;
    moe_prefill_experts(x, router_logits, router_ld, T, experts, ws, stream);
    moe_prefill_combine(T, y_shared, inj, X, ws, stream);
}

}  // namespace qwengine::kernels
