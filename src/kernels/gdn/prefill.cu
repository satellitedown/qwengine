// GDN prefill recurrence: chunked (WY) form over the leading T - T%64 tokens using L2-resident
// macro-stripes, shared Q/K-head preparation, FP32 WY forward substitution, FP32 register-resident
// recurrent state S, and pipelined cp.async + BF16 Tensor Core MMA (FP32 accumulate); exact
// per-token FP32 recurrence handles the <64-token tail.
//
// Per chunk of 64 tokens and value head h (Q/K head h / kGroup), with G_t = sum_{s<=t} g_s:
//   L[i][j]   = beta_i e^{G_i-G_j} (k_i . k_j)          (i > j)
//   Aqk[i][j] = e^{G_i-G_j} (q_i . k_j)                 (i >= j)
//   (I + L) [U | W] = [beta v | beta e^{G} k]           (exact FP32 forward substitution)
//   v_new     = U - W S^T
//   o_t       = scale * (e^{G_t} (q_t S^T) + sum_{s<=t} Aqk[t][s] v_new_s)
//   S         = S e^{G_63} + sum_t (v_new_t e^{G_63-G_t}) k_t^T
// with S stored [v][k] in FP32 and q, k L2-normalized in FP32.

#include "kernels/gdn/gdn.h"
#include "kernels/gdn/layout.h"
#include "kernels/gdn/recurrent.cuh"

#include "core/device.h"
#include "kernels/common/kernel_attributes.cuh"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace gdn {

// ---------------------------------------------------------------------------------------------
// Direct per-token form for the prefill tail and short prefills (any width, eager). q/k are the
// raw BF16 columns of the conv output and are L2-normalized in-kernel.

struct DirectParams {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    std::int64_t qk_ld;
    const __nv_bfloat16* v;
    std::int64_t v_ld;
    const float* g;
    const float* beta;
    const float* state_read;
    float* state_write;
    __nv_bfloat16* out;
    std::int32_t width;
};

__device__ __forceinline__ void load_normalized_lane(float (&key)[kQkPerLane],
                                                     const __nv_bfloat16* base,
                                                     std::uint32_t dqk_base, int lane) {
    const RawQkLane raw = load_raw_qk_lane(base, dqk_base);
    const float scale   = head_l2_scale(lane_sumsq(raw.value), lane);
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) { key[c] = raw.value[c] * scale; }
}

__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gdn_direct_kernel(const __grid_constant__ DirectParams p) {
    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const std::uint32_t value_head = blockIdx.x;
    const std::uint32_t qk_head    = value_head / kGroup;
    const std::uint32_t dv_base =
        static_cast<std::uint32_t>(blockIdx.z * kBlockDv + warp * kDvPerWarp);
    const std::uint32_t dqk_base = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset = static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;
    const int owned_row            = (lane >> 3) & (kDvPerWarp - 1);

    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, p.state_read + head_offset, dv_base, dqk_base);

    for (std::int32_t token = 0; token < p.width; ++token) {
        float key[kQkPerLane];
        load_normalized_lane(key, p.k + token * p.qk_ld + qk_head * kStateDim, dqk_base, lane);
        const std::int64_t gate = static_cast<std::int64_t>(token) * kValueHeadCount + value_head;
        const float alpha       = expf(p.g[gate]);
        const float beta        = p.beta[gate];
        const float v_r = __bfloat162float(p.v[token * p.v_ld + value_head * kStateDim + dv_base +
                                               owned_row]);

        float partial[kDvPerWarp];
        row_partials(state, key, partial);
        const float owned_delta = gdn_delta(beta, v_r, alpha, gdn_row_sums(partial, lane));
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            const float delta = __shfl_sync(kFullWarpMask, owned_delta, r * 8);
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
            }
        }

        float query[kQkPerLane];
        load_normalized_lane(query, p.q + token * p.qk_ld + qk_head * kStateDim, dqk_base, lane);
        row_partials(state, query, partial);
        const float attn_val = gdn_row_sums(partial, lane);
        if ((lane & 7) == 0) {
            p.out[static_cast<std::int64_t>(token) * gdn_dims::kValueDim +
                  static_cast<std::int64_t>(value_head) * kStateDim + dv_base + owned_row] =
                __float2bfloat16(attn_val * kOutputScale);
        }
    }
    store_state_tile(state, p.state_write + head_offset, dv_base, dqk_base);
}

} // namespace gdn

namespace {

using namespace gdn_dims;

constexpr int kBT           = 64;   // chunk tokens
constexpr int kD            = 128;  // head dim
constexpr int kPadD         = kD + 8;   // 136 bf16 = 272 B (16B aligned, conflict-free ldmatrix)
constexpr int kPadA         = kBT + 8;  // 72 bf16 = 144 B
constexpr int kVTile        = 32;       // value rows per scan CTA -> 32*4 = 128 CTAs (1 wave on 170 SMs)
constexpr int kPadV         = kVTile + 8;  // 40 bf16 = 80 B
constexpr int kThreads      = 256;
constexpr int kQkGroup      = kValueHeads / kQkHeads;  // 2 value heads per Q/K head
// 16 chunks = 1024 tokens -> ~28.3 MiB workspace, fitting inside L2 cache between prepare & scan.
constexpr int kStripeChunks = 16;
constexpr int kStripeTokens = kStripeChunks * kBT;
constexpr std::size_t kAlign = 256;

static_assert(kValueHeads % kQkHeads == 0);
static_assert(kD % kVTile == 0);
static_assert(kBT == 64 && kD == 128);

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("gdn_prefill: ") + message); }
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

__device__ __forceinline__ std::uint32_t pack_bf2(float lo, float hi) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const std::uint32_t*>(&p);
}

__device__ __forceinline__ float2 unpack_bf2(std::uint32_t u) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
}

// Contiguous per-(chunk, head) workspace layout for cache-friendly DMA inside each macro-stripe.
struct ChunkBuffers {
    __nv_bfloat16* qn;   // [C][kQkHeads][64][128]
    __nv_bfloat16* kn;   // [C][kQkHeads][64][128]
    __nv_bfloat16* U;    // [C][kValueHeads][64][128]
    __nv_bfloat16* W;    // [C][kValueHeads][64][128]
    __nv_bfloat16* aqk;  // [C][kValueHeads][64][64]
    float* eg;           // [C][kValueHeads][64]
    float* ekd;          // [C][kValueHeads][64]
    float* dlast;        // [C][kValueHeads]
};

struct PrefillLayout {
    gdn::LayoutRegion qn, kn, U, W, aqk, eg, ekd, dlast;
    std::size_t total = 0;
};

PrefillLayout plan_prefill(std::int32_t tokens) {
    PrefillLayout layout{};
    const std::int32_t full = std::min(tokens / kChunk * kChunk, kStripeTokens);
    if (full == 0) { return layout; }
    const std::size_t chunks = static_cast<std::size_t>(full / kChunk);
    gdn::LayoutBuilder b;
    layout.qn    = b.add(chunks * kQkHeads * kBT * kD * sizeof(__nv_bfloat16), kAlign, "GDN qn");
    layout.kn    = b.add(chunks * kQkHeads * kBT * kD * sizeof(__nv_bfloat16), kAlign, "GDN kn");
    layout.U     = b.add(chunks * kValueHeads * kBT * kD * sizeof(__nv_bfloat16), kAlign, "GDN U");
    layout.W     = b.add(chunks * kValueHeads * kBT * kD * sizeof(__nv_bfloat16), kAlign, "GDN W");
    layout.aqk   = b.add(chunks * kValueHeads * kBT * kBT * sizeof(__nv_bfloat16), kAlign, "GDN Aqk");
    layout.eg    = b.add(chunks * kValueHeads * kBT * sizeof(float), kAlign, "GDN e^G");
    layout.ekd   = b.add(chunks * kValueHeads * kBT * sizeof(float), kAlign, "GDN key decay");
    layout.dlast = b.add(chunks * kValueHeads * sizeof(float), kAlign, "GDN chunk decay");
    layout.total = b.finish(kAlign, "GDN prefill workspace");
    return layout;
}

// Stage 1, one CTA per (chunk, Q/K head): fuses Q/K L2-norm, computes K K^T and Q K^T once via
// BF16 Tensor Core MMA (FP32 accumulate), then solves WY (exact FP32 forward substitution) for
// all kQkGroup value heads sharing that Q/K head. L reuses Qs shared memory after Q K^T.
struct PrepareSmem {
    static constexpr int kKsBytes    = kBT * kPadD * sizeof(__nv_bfloat16);  // 17408 B
    static constexpr int kQsBytes    = kBT * kPadD * sizeof(__nv_bfloat16);  // 17408 B (>= 64*64*4)
    static constexpr int kKkLowElems = kBT * (kBT - 1) / 2;                  // 2016 strictly lower tri
    static constexpr int kKkLowBytes = kKkLowElems * sizeof(float);          // 8064 B (16B aligned)
    static constexpr int kOffKs      = 0;
    static constexpr int kOffQs      = kOffKs + kKsBytes;
    static constexpr int kOffKkLow   = kOffQs + kQsBytes;
    static constexpr int kOffG       = kOffKkLow + kKkLowBytes;
    static constexpr int kOffBt      = kOffG + kQkGroup * kBT * sizeof(float);
    static constexpr int kOffBtEg    = kOffBt + kQkGroup * kBT * sizeof(float);
    static constexpr int kTotalBytes = kOffBtEg + kQkGroup * kBT * sizeof(float);  // 44416 B (2 CTAs/SM)
};
static_assert(PrepareSmem::kQsBytes >= kBT * kBT * static_cast<int>(sizeof(float)));
static_assert(PrepareSmem::kTotalBytes <= 48 * 1024);

__device__ __forceinline__ int tri_idx(int r, int j) { return ((r * (r - 1)) >> 1) + j; }

__global__ void __launch_bounds__(kThreads, 2)
    chunk_prepare_kernel(const __nv_bfloat16* __restrict__ conv_out, const float* __restrict__ g,
                         const float* __restrict__ beta, ChunkBuffers ws) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* const Ks     = reinterpret_cast<__nv_bfloat16*>(smem_raw + PrepareSmem::kOffKs);
    auto* const Qs     = reinterpret_cast<__nv_bfloat16*>(smem_raw + PrepareSmem::kOffQs);
    auto* const L      = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffQs);
    auto* const KkLow  = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffKkLow);
    auto* const G_all  = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffG);
    auto* const Bt_all = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffBt);
    auto* const BE_all = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffBtEg);

    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int chunk       = static_cast<int>(blockIdx.x);
    const int qh          = static_cast<int>(blockIdx.y);
    const std::int64_t t0 = static_cast<std::int64_t>(chunk) * kBT;

    __nv_bfloat16* const kn_dst =
        ws.kn + (static_cast<std::int64_t>(chunk) * kQkHeads + qh) * (kBT * kD);
    __nv_bfloat16* const qn_dst =
        ws.qn + (static_cast<std::int64_t>(chunk) * kQkHeads + qh) * (kBT * kD);

    // Fused L2-normalization of k (rows 0..63) and q (rows 64..127) -> SMEM + contiguous ws.
    const std::uint32_t d = static_cast<std::uint32_t>(lane * 4);
    for (int row = warp; row < 2 * kBT; row += 8) {
        const bool is_q          = row >= kBT;
        const int r              = is_q ? row - kBT : row;
        const std::int64_t off   = (t0 + r) * kConvChannels + (is_q ? 0 : kKeyDim) + qh * kD;
        const gdn::RawQkLane raw = gdn::load_raw_qk_lane(conv_out + off, d);
        const float scale        = gdn::head_l2_scale(gdn::lane_sumsq(raw.value), lane);
        const uint2 packed       = make_uint2(pack_bf2(raw.value[0] * scale, raw.value[1] * scale),
                                              pack_bf2(raw.value[2] * scale, raw.value[3] * scale));
        store_vec((is_q ? Qs : Ks) + r * kPadD + d, packed);
        store_vec((is_q ? qn_dst : kn_dst) + r * kD + d, packed);
    }

    // Parallel prefix sums of G, Bt, BtEg for all kQkGroup value heads in one pass (2 warps/head).
    static_assert(kQkGroup * 2 <= kThreads / 32);
    if (tid < kQkGroup * kBT) {
        const int gh = tid / kBT;
        const int tt = tid % kBT;
        const int h  = qh * kQkGroup + gh;
        Bt_all[tid]  = beta[(t0 + tt) * kValueHeads + h];
        float gv     = g[(t0 + tt) * kValueHeads + h];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, gv, off);
            if (lane >= off) { gv += prev; }
        }
        G_all[tid] = gv;
    }
    __syncthreads();
    if (tid < kQkGroup * kBT) {
        const int gh = tid / kBT;
        const int tt = tid % kBT;
        if (tt >= 32) { G_all[tid] += G_all[gh * kBT + 31]; }
    }
    __syncthreads();
    if (tid < kQkGroup * kBT) {
        const int gh          = tid / kBT;
        const int tt          = tid % kBT;
        const int h           = qh * kQkGroup + gh;
        const std::int64_t ch = static_cast<std::int64_t>(chunk) * kValueHeads + h;
        const float gv        = G_all[tid];
        const float glast     = G_all[gh * kBT + (kBT - 1)];
        const float eg        = expf(gv);
        BE_all[tid]           = Bt_all[tid] * eg;
        ws.eg[ch * kBT + tt]  = eg;
        ws.ekd[ch * kBT + tt] = expf(glast - gv);
        if (tt == 0) { ws.dlast[ch] = expf(glast); }
    }

    // K K^T and Q K^T via BF16 m16n8k16 MMA (FP32 accumulate), shared across kQkGroup value heads.
    // Emit ws.aqk for all value heads, materialize L for gh=0, and stash strictly lower-triangular
    // K K^T into SMEM so both kk[4][4] and qk[4][4] die before the x[64] forward-substitution loop
    // (eliminating the 128 B local stack spill while staying at 2 CTAs/SM).
    {
        const int wt = warp >> 1;
        const int wc = warp & 1;
        const int mg = lane >> 2;
        const int mc = lane & 3;
        float kk[4][4] = {};
        float qk[4][4] = {};
#pragma unroll
        for (int ks = 0; ks < kD / 16; ++ks) {
            const int a_row = wt * 16 + (lane & 15);
            const int a_col = ks * 16 + (lane >> 4) * 8;
            unsigned ak0, ak1, ak2, ak3, aq0, aq1, aq2, aq3;
            ldmatrix_x4(ak0, ak1, ak2, ak3, smem_addr(Ks + a_row * kPadD + a_col));
            ldmatrix_x4(aq0, aq1, aq2, aq3, smem_addr(Qs + a_row * kPadD + a_col));
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int b_row = wc * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int b_col = ks * 16 + ((lane >> 3) & 1) * 8;
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, smem_addr(Ks + b_row * kPadD + b_col));
                mma_bf16(kk[2 * np][0], kk[2 * np][1], kk[2 * np][2], kk[2 * np][3],
                         ak0, ak1, ak2, ak3, b0, b1);
                mma_bf16(kk[2 * np + 1][0], kk[2 * np + 1][1], kk[2 * np + 1][2], kk[2 * np + 1][3],
                         ak0, ak1, ak2, ak3, b2, b3);
                mma_bf16(qk[2 * np][0], qk[2 * np][1], qk[2 * np][2], qk[2 * np][3],
                         aq0, aq1, aq2, aq3, b0, b1);
                mma_bf16(qk[2 * np + 1][0], qk[2 * np + 1][1], qk[2 * np + 1][2], qk[2 * np + 1][3],
                         aq0, aq1, aq2, aq3, b2, b3);
            }
        }
        __syncthreads();  // Qs is now free and aliased by L; G_all/Bt_all are ready.

        const int r0 = wt * 16 + mg;
        const int r1 = r0 + 8;
        // Stash strictly lower-triangular kk for gh >= 1.
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int j0 = wc * 32 + nt * 8 + 2 * mc;
            const int j1 = j0 + 1;
            if (r0 > j0) KkLow[tri_idx(r0, j0)] = kk[nt][0];
            if (r0 > j1) KkLow[tri_idx(r0, j1)] = kk[nt][1];
            if (r1 > j0) KkLow[tri_idx(r1, j0)] = kk[nt][2];
            if (r1 > j1) KkLow[tri_idx(r1, j1)] = kk[nt][3];
        }
        // Emit ws.aqk for all value heads and build L for gh = 0 while kk/qk are in registers.
#pragma unroll
        for (int gh = 0; gh < kQkGroup; ++gh) {
            const int h                  = qh * kQkGroup + gh;
            const std::int64_t ch        = static_cast<std::int64_t>(chunk) * kValueHeads + h;
            const float* const G         = G_all + gh * kBT;
            const float* const Bt        = Bt_all + gh * kBT;
            __nv_bfloat16* const aqk_dst = ws.aqk + ch * (kBT * kBT);
            const float gr0 = G[r0], gr1 = G[r1];
            const float br0 = Bt[r0], br1 = Bt[r1];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int j0    = wc * 32 + nt * 8 + 2 * mc;
                const int j1    = j0 + 1;
                const float gj0 = G[j0], gj1 = G[j1];
                const float d00 = r0 >= j0 ? expf(gr0 - gj0) : 0.0f;
                const float d01 = r0 >= j1 ? expf(gr0 - gj1) : 0.0f;
                const float d10 = r1 >= j0 ? expf(gr1 - gj0) : 0.0f;
                const float d11 = r1 >= j1 ? expf(gr1 - gj1) : 0.0f;
                if (gh == 0) {
                    store_vec(L + r0 * kBT + j0,
                              make_float2(r0 > j0 ? br0 * kk[nt][0] * d00 : 0.0f,
                                          r0 > j1 ? br0 * kk[nt][1] * d01 : 0.0f));
                    store_vec(L + r1 * kBT + j0,
                              make_float2(r1 > j0 ? br1 * kk[nt][2] * d10 : 0.0f,
                                          r1 > j1 ? br1 * kk[nt][3] * d11 : 0.0f));
                }
                store_vec(aqk_dst + r0 * kBT + j0,
                          pack_bf2(r0 >= j0 ? qk[nt][0] * d00 : 0.0f,
                                   r0 >= j1 ? qk[nt][1] * d01 : 0.0f));
                store_vec(aqk_dst + r1 * kBT + j0,
                          pack_bf2(r1 >= j0 ? qk[nt][2] * d10 : 0.0f,
                                   r1 >= j1 ? qk[nt][3] * d11 : 0.0f));
            }
        }
    }
    __syncthreads();  // L for gh = 0 and KkLow are visible; kk and qk are dead.

    const __nv_bfloat16* const v_base = conv_out + 2 * kKeyDim;
    const bool is_u                   = tid < kD;
    const int col                     = tid & (kD - 1);

    for (int gh = 0; gh < kQkGroup; ++gh) {
        const int h           = qh * kQkGroup + gh;
        const std::int64_t ch = static_cast<std::int64_t>(chunk) * kValueHeads + h;
        const float* const G  = G_all + gh * kBT;
        const float* const Bt = Bt_all + gh * kBT;
        const float* const BE = BE_all + gh * kBT;

        if (gh > 0) {
            for (int idx = tid; idx < kBT * kBT; idx += kThreads) {
                const int r = idx >> 6;
                const int j = idx & 63;
                L[idx]      = (r > j) ? Bt[r] * KkLow[tri_idx(r, j)] * expf(G[r] - G[j]) : 0.0f;
            }
            __syncthreads();
        }

        // Exact FP32 forward substitution: columns 0..127 solve U, 128..255 solve W.
        const __nv_bfloat16* const vcol =
            v_base + t0 * kConvChannels + static_cast<std::int64_t>(h) * kD + col;
        __nv_bfloat16* const dst = (is_u ? ws.U : ws.W) + ch * (kBT * kD) + col;
        float x[kBT - 1];
#pragma unroll
        for (int i = 0; i < kBT; ++i) {
            float rhs = is_u
                ? Bt[i] * __bfloat162float(vcol[static_cast<std::int64_t>(i) * kConvChannels])
                : BE[i] * __bfloat162float(Ks[i * kPadD + col]);
#pragma unroll
            for (int j = 0; j < i; ++j) { rhs = fmaf(-L[i * kBT + j], x[j], rhs); }
            if (i < kBT - 1) { x[i] = rhs; }
            dst[i * kD] = __float2bfloat16_rn(rhs);
        }
        if (gh + 1 < kQkGroup) { __syncthreads(); }
    }
}

// Stage 2, one CTA per (value head, 32-row value tile) = 128 CTAs (1 wave on 170 SMs), sequential
// over chunks inside a stripe. Recurrent state S[32][128] lives in FP32 registers (16 regs/thread)
// across the whole stripe; W, Q, K, and Aqk stream via cp.async straight from L2 cache.
struct ScanSmem {
    static constexpr int kSBytes     = kVTile * kPadD * sizeof(__nv_bfloat16);  // 8704 B
    static constexpr int kBufBytes   = kBT * kPadD * sizeof(__nv_bfloat16);     // 17408 B
    static constexpr int kABytes     = kBT * kPadA * sizeof(__nv_bfloat16);     // 9216 B
    static constexpr int kVnBytes    = kBT * kPadV * sizeof(__nv_bfloat16);     // 5120 B
    static constexpr int kOffS       = 0;
    static constexpr int kOffBuf0    = kOffS + kSBytes;
    static constexpr int kOffBuf1    = kOffBuf0 + kBufBytes;
    static constexpr int kOffA       = kOffBuf1 + kBufBytes;
    static constexpr int kOffVn      = kOffA + kABytes;
    static constexpr int kOffVnDec   = kOffVn + kVnBytes;
    static constexpr int kOffEg      = kOffVnDec + kVnBytes;
    static constexpr int kOffEkd     = kOffEg + kBT * sizeof(float);
    static constexpr int kTotalBytes = kOffEkd + kBT * sizeof(float);           // 63488 B
};

__device__ __forceinline__ void cp_tile_64x128(__nv_bfloat16* dst,
                                               const __nv_bfloat16* __restrict__ src, int tid) {
    // 64 * 16 = 1024 chunks of 16 bytes (8 bf16) -> 4 chunks per thread.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * kThreads;
        const int r   = idx >> 4;
        const int c8  = (idx & 15) << 3;
        cp_async<16, Cache::ca>(dst + r * kPadD + c8, src + r * kD + c8);
    }
}

__device__ __forceinline__ void cp_tile_64x64(__nv_bfloat16* dst,
                                              const __nv_bfloat16* __restrict__ src, int tid) {
    // 64 * 8 = 512 chunks of 16 bytes (8 bf16) -> 2 chunks per thread.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * kThreads;
        const int r   = idx >> 3;
        const int c8  = (idx & 7) << 3;
        cp_async<16, Cache::ca>(dst + r * kPadA + c8, src + r * kBT + c8);
    }
}

__global__ void __launch_bounds__(kThreads, 1)
    chunk_scan_kernel(const float* state_in, float* state_out, __nv_bfloat16* __restrict__ out,
                      ChunkBuffers ws, int chunks) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* const S_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffS);
    auto* const buf0   = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffBuf0);
    auto* const buf1   = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffBuf1);
    auto* const A_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffA);
    auto* const Vn     = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffVn);
    auto* const Vn_dec = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffVnDec);
    auto* const eg     = reinterpret_cast<float*>(smem_raw + ScanSmem::kOffEg);
    auto* const ekd    = reinterpret_cast<float*>(smem_raw + ScanSmem::kOffEkd);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg   = lane >> 2;
    const int mc   = lane & 3;
    const int h    = static_cast<int>(blockIdx.x);
    const int qh   = h / kQkGroup;
    const int v0   = static_cast<int>(blockIdx.y) * kVTile;
    const std::int64_t state_base = (static_cast<std::int64_t>(h) * kD + v0) * kD;

    // Warp mapping for S[32][128] (Phase c): 2 V-warps (16 rows) x 4 K-warps (32 cols = 4 n-tiles).
    const int wv = warp >> 2;
    const int wk = warp & 3;
    // Warp mapping for Phases a/b: 4 T-warps (16 tokens) x 2 V-warps (16 V-rows = 2 n-tiles).
    const int wt  = warp >> 1;
    const int wvp = warp & 1;

    float s_reg[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int sr0 = wv * 16 + mg;
        const int sr1 = sr0 + 8;
        const int sc  = wk * 32 + nt * 8 + 2 * mc;
        const float2 v_lo = load_vec<float2>(state_in + state_base + sr0 * kD + sc);
        const float2 v_hi = load_vec<float2>(state_in + state_base + sr1 * kD + sc);
        s_reg[nt][0] = v_lo.x;
        s_reg[nt][1] = v_lo.y;
        s_reg[nt][2] = v_hi.x;
        s_reg[nt][3] = v_hi.y;
    }

    // Kick off chunk 0 W load into buf0.
    cp_tile_64x128(buf0, ws.W + static_cast<std::int64_t>(h) * (kBT * kD), tid);
    cp_commit();

    const int tr0 = wt * 16 + mg;
    const int tr1 = tr0 + 8;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const std::int64_t ch  = static_cast<std::int64_t>(chunk) * kValueHeads + h;
        const std::int64_t cqh = static_cast<std::int64_t>(chunk) * kQkHeads + qh;
        const std::int64_t t0  = static_cast<std::int64_t>(chunk) * kBT;

        // Overlap S FP32->BF16 packing and eg/ekd loads with W[chunk] copy.
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int sr0 = wv * 16 + mg;
            const int sr1 = sr0 + 8;
            const int sc  = wk * 32 + nt * 8 + 2 * mc;
            store_vec(S_bf16 + sr0 * kPadD + sc, pack_bf2(s_reg[nt][0], s_reg[nt][1]));
            store_vec(S_bf16 + sr1 * kPadD + sc, pack_bf2(s_reg[nt][2], s_reg[nt][3]));
        }
        if (tid < kBT) {
            eg[tid]  = ws.eg[ch * kBT + tid];
            ekd[tid] = ws.ekd[ch * kBT + tid];
        }

        // Prefetch Q[chunk] -> buf1 and Aqk[chunk] -> A_bf16 while running Phase (a).
        cp_tile_64x128(buf1, ws.qn + cqh * (kBT * kD), tid);
        cp_tile_64x64(A_bf16, ws.aqk + ch * (kBT * kBT), tid);
        cp_commit();

        cp_wait<1>();
        __syncthreads();

        // (a) v_new = U - W S^T. Also write ekd-scaled Vn_dec so K streams unscaled in Phase (c).
        // Prefetch U from L2 before the W S^T MMA loop and ping-pong ldmatrix across ks.
        const float dl = ws.dlast[ch];
        {
            const __nv_bfloat16* const u_base = ws.U + ch * (kBT * kD) + v0;
            std::uint32_t u0_bits[2], u1_bits[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int vc = wvp * 16 + nt * 8 + 2 * mc;
                u0_bits[nt]  = load_vec<std::uint32_t>(u_base + tr0 * kD + vc);
                u1_bits[nt]  = load_vec<std::uint32_t>(u_base + tr1 * kD + vc);
            }
            float acc[2][4] = {};
            const int a_row = wt * 16 + (lane & 15);
            const int a_col0 = (lane >> 4) * 8;
            const int b_row = wvp * 16 + (lane & 7) + ((lane >> 4) << 3);
            const int b_col0 = ((lane >> 3) & 1) * 8;
            unsigned a[2][4], b[2][4];
            ldmatrix_x4(a[0][0], a[0][1], a[0][2], a[0][3],
                        smem_addr(buf0 + a_row * kPadD + a_col0));
            ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3],
                        smem_addr(S_bf16 + b_row * kPadD + b_col0));
#pragma unroll
            for (int ks = 0; ks < kD / 16; ++ks) {
                const int cur = ks & 1;
                if (ks + 1 < kD / 16) {
                    const int nxt = cur ^ 1;
                    ldmatrix_x4(a[nxt][0], a[nxt][1], a[nxt][2], a[nxt][3],
                                smem_addr(buf0 + a_row * kPadD + (ks + 1) * 16 + a_col0));
                    ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3],
                                smem_addr(S_bf16 + b_row * kPadD + (ks + 1) * 16 + b_col0));
                }
                mma_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                         a[cur][0], a[cur][1], a[cur][2], a[cur][3], b[cur][0], b[cur][1]);
                mma_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                         a[cur][0], a[cur][1], a[cur][2], a[cur][3], b[cur][2], b[cur][3]);
            }
            const float kd0 = ekd[tr0];
            const float kd1 = ekd[tr1];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int vc    = wvp * 16 + nt * 8 + 2 * mc;
                const float2 u0 = unpack_bf2(u0_bits[nt]);
                const float2 u1 = unpack_bf2(u1_bits[nt]);
                const float vn00 = u0.x - acc[nt][0];
                const float vn01 = u0.y - acc[nt][1];
                const float vn10 = u1.x - acc[nt][2];
                const float vn11 = u1.y - acc[nt][3];
                store_vec(Vn + tr0 * kPadV + vc, pack_bf2(vn00, vn01));
                store_vec(Vn + tr1 * kPadV + vc, pack_bf2(vn10, vn11));
                store_vec(Vn_dec + tr0 * kPadV + vc, pack_bf2(vn00 * kd0, vn01 * kd0));
                store_vec(Vn_dec + tr1 * kPadV + vc, pack_bf2(vn10 * kd1, vn11 * kd1));
            }
        }
        // Wait for Q (buf1) and Aqk (A_bf16) committed before Phase (a), then a single barrier
        // publishes Vn/Vn_dec + Q/Aqk and confirms buf0 (W) is free before prefetching K -> buf0.
        cp_wait<0>();
        __syncthreads();

        // Prefetch K[chunk] -> buf0 while running Phase (b).
        cp_tile_64x128(buf0, ws.kn + cqh * (kBT * kD), tid);
        cp_commit();

        // (b) o_t = scale * (e^{G_t} * (q_t S^T) + sum_{s<=t} Aqk[t][s] v_new_s).
        {
            float o[2][4] = {};
            const int a_row  = wt * 16 + (lane & 15);
            const int a_col0 = (lane >> 4) * 8;
            const int b_row  = wvp * 16 + (lane & 7) + ((lane >> 4) << 3);
            const int b_col0 = ((lane >> 3) & 1) * 8;
            unsigned a[2][4], b[2][4];
            ldmatrix_x4(a[0][0], a[0][1], a[0][2], a[0][3],
                        smem_addr(buf1 + a_row * kPadD + a_col0));
            ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3],
                        smem_addr(S_bf16 + b_row * kPadD + b_col0));
#pragma unroll
            for (int ks = 0; ks < kD / 16; ++ks) {
                const int cur = ks & 1;
                if (ks + 1 < kD / 16) {
                    const int nxt = cur ^ 1;
                    ldmatrix_x4(a[nxt][0], a[nxt][1], a[nxt][2], a[nxt][3],
                                smem_addr(buf1 + a_row * kPadD + (ks + 1) * 16 + a_col0));
                    ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3],
                                smem_addr(S_bf16 + b_row * kPadD + (ks + 1) * 16 + b_col0));
                }
                mma_bf16(o[0][0], o[0][1], o[0][2], o[0][3],
                         a[cur][0], a[cur][1], a[cur][2], a[cur][3], b[cur][0], b[cur][1]);
                mma_bf16(o[1][0], o[1][1], o[1][2], o[1][3],
                         a[cur][0], a[cur][1], a[cur][2], a[cur][3], b[cur][2], b[cur][3]);
            }
            const float eg0 = eg[tr0];
            const float eg1 = eg[tr1];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                o[nt][0] *= eg0;
                o[nt][1] *= eg0;
                o[nt][2] *= eg1;
                o[nt][3] *= eg1;
            }
            // Causal skip: Aqk is lower-triangular so token warp wt only reads blocks 0..wt.
            for (int ks = 0; ks <= wt; ++ks) {
                unsigned a0, a1, a2, a3, b0, b1, b2, b3;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(A_bf16 + a_row * kPadA + ks * 16 + a_col0));
                ldmatrix_x4_t(b0, b1, b2, b3,
                              smem_addr(Vn + (ks * 16 + (lane & 7) + (((lane >> 3) & 1) << 3)) * kPadV +
                                        wvp * 16 + a_col0));
                mma_bf16(o[0][0], o[0][1], o[0][2], o[0][3], a0, a1, a2, a3, b0, b1);
                mma_bf16(o[1][0], o[1][1], o[1][2], o[1][3], a0, a1, a2, a3, b2, b3);
            }
            const std::int64_t h_col = static_cast<std::int64_t>(h) * kD + v0;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int vc = wvp * 16 + nt * 8 + 2 * mc;
                store_vec(out + (t0 + tr0) * kValueDim + h_col + vc,
                          pack_bf2(o[nt][0] * gdn::kOutputScale, o[nt][1] * gdn::kOutputScale));
                store_vec(out + (t0 + tr1) * kValueDim + h_col + vc,
                          pack_bf2(o[nt][2] * gdn::kOutputScale, o[nt][3] * gdn::kOutputScale));
            }
        }

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_reg[nt][0] *= dl;
            s_reg[nt][1] *= dl;
            s_reg[nt][2] *= dl;
            s_reg[nt][3] *= dl;
        }

        cp_wait<0>();
        __syncthreads();  // K[chunk] ready in buf0.

        // (c) S = S e^{G_63} + Vn_dec^T K in FP32 registers (ping-pong b across np).
        {
            const int vn_r0 = (lane & 7) + ((lane >> 4) << 3);
            const int vn_c  = wv * 16 + ((lane >> 3) & 1) * 8;
            const int k_r0  = (lane & 7) + (((lane >> 3) & 1) << 3);
            const int k_c0  = wk * 32 + (lane >> 4) * 8;
#pragma unroll
            for (int ks = 0; ks < kBT / 16; ++ks) {
                unsigned a0, a1, a2, a3, b0, b1, b2, b3, bn0, bn1, bn2, bn3;
                ldmatrix_x4_t(a0, a1, a2, a3,
                              smem_addr(Vn_dec + (ks * 16 + vn_r0) * kPadV + vn_c));
                ldmatrix_x4_t(b0, b1, b2, b3,
                              smem_addr(buf0 + (ks * 16 + k_r0) * kPadD + k_c0));
                ldmatrix_x4_t(bn0, bn1, bn2, bn3,
                              smem_addr(buf0 + (ks * 16 + k_r0) * kPadD + k_c0 + 16));
                mma_bf16(s_reg[0][0], s_reg[0][1], s_reg[0][2], s_reg[0][3],
                         a0, a1, a2, a3, b0, b1);
                mma_bf16(s_reg[1][0], s_reg[1][1], s_reg[1][2], s_reg[1][3],
                         a0, a1, a2, a3, b2, b3);
                mma_bf16(s_reg[2][0], s_reg[2][1], s_reg[2][2], s_reg[2][3],
                         a0, a1, a2, a3, bn0, bn1);
                mma_bf16(s_reg[3][0], s_reg[3][1], s_reg[3][2], s_reg[3][3],
                         a0, a1, a2, a3, bn2, bn3);
            }
        }
        __syncthreads();  // Done reading buf0 (K).
        if (chunk + 1 < chunks) {
            const std::int64_t next_ch = static_cast<std::int64_t>(chunk + 1) * kValueHeads + h;
            cp_tile_64x128(buf0, ws.W + next_ch * (kBT * kD), tid);
            cp_commit();
        }
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int sr0 = wv * 16 + mg;
        const int sr1 = sr0 + 8;
        const int sc  = wk * 32 + nt * 8 + 2 * mc;
        store_vec(state_out + state_base + sr0 * kD + sc, make_float2(s_reg[nt][0], s_reg[nt][1]));
        store_vec(state_out + state_base + sr1 * kD + sc, make_float2(s_reg[nt][2], s_reg[nt][3]));
    }
}

} // namespace

std::size_t gdn_prefill_workspace_bytes(std::int32_t tokens) {
    require(tokens >= 1, "tokens must be positive");
    return plan_prefill(tokens).total;
}

void gdn_prefill(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                 const float* state_in, float* state_out, __nv_bfloat16* core,
                 std::int32_t tokens, void* workspace, std::size_t workspace_bytes,
                 cudaStream_t stream) {
    require(tokens >= 1, "tokens must be positive");
    require(aligned(conv_out, 16) && aligned(g, 4) && aligned(beta, 4) && aligned(state_in, 16) &&
                aligned(state_out, 16) && aligned(core, 16),
            "invalid tensor pointer");
    const std::int32_t full = tokens / kChunk * kChunk;
    const std::int32_t tail = tokens - full;

    if (full > 0) {
        const PrefillLayout layout = plan_prefill(full);
        require(workspace_bytes >= layout.total, "workspace too small");
        ChunkBuffers ws{};
        ws.qn    = static_cast<__nv_bfloat16*>(layout.qn.bind(workspace, workspace_bytes));
        ws.kn    = static_cast<__nv_bfloat16*>(layout.kn.bind(workspace, workspace_bytes));
        ws.U     = static_cast<__nv_bfloat16*>(layout.U.bind(workspace, workspace_bytes));
        ws.W     = static_cast<__nv_bfloat16*>(layout.W.bind(workspace, workspace_bytes));
        ws.aqk   = static_cast<__nv_bfloat16*>(layout.aqk.bind(workspace, workspace_bytes));
        ws.eg    = static_cast<float*>(layout.eg.bind(workspace, workspace_bytes));
        ws.ekd   = static_cast<float*>(layout.ekd.bind(workspace, workspace_bytes));
        ws.dlast = static_cast<float*>(layout.dlast.bind(workspace, workspace_bytes));

        if constexpr (ScanSmem::kTotalBytes > 48 * 1024) {
            ensure_dynamic_smem(chunk_scan_kernel, ScanSmem::kTotalBytes);
        }

        const float* cur_state = state_in;
        for (std::int32_t off = 0; off < full; off += kStripeTokens) {
            const std::int32_t stripe = std::min(kStripeTokens, full - off);
            const int chunks          = stripe / kChunk;
            chunk_prepare_kernel<<<dim3(static_cast<unsigned>(chunks), kQkHeads), kThreads,
                                   PrepareSmem::kTotalBytes, stream>>>(
                conv_out + static_cast<std::int64_t>(off) * kConvChannels,
                g + static_cast<std::int64_t>(off) * kValueHeads,
                beta + static_cast<std::int64_t>(off) * kValueHeads, ws);
            CUDA_CHECK(cudaGetLastError());

            chunk_scan_kernel<<<dim3(kValueHeads, kD / kVTile), kThreads, ScanSmem::kTotalBytes,
                                stream>>>(
                cur_state, state_out, core + static_cast<std::int64_t>(off) * kValueDim, ws,
                chunks);
            CUDA_CHECK(cudaGetLastError());
            cur_state = state_out;
        }
    }

    if (tail > 0) {
        const std::int64_t off = full;
        gdn::DirectParams p{};
        p.q           = conv_out + off * kConvChannels;
        p.k           = p.q + kKeyDim;
        p.qk_ld       = kConvChannels;
        p.v           = p.k + kKeyDim;
        p.v_ld        = kConvChannels;
        p.g           = g + off * kValueHeads;
        p.beta        = beta + off * kValueHeads;
        p.state_read  = full > 0 ? state_out : state_in;
        p.state_write = state_out;
        p.out         = core + off * kValueDim;
        p.width       = tail;
        gdn::gdn_direct_kernel<<<dim3(kValueHeads, 1, kHeadDim / gdn::kBlockDv),
                                 dim3(kWarpSize, gdn::kNumWarps), 0, stream>>>(p);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace qwengine::kernels
