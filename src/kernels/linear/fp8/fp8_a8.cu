// Modified for qwengine from cinference:src/ops/linear/fp8/fp8_a8.cu @ 383e5db. See NOTICE.
// Modified by satellitedown for Cinference: share the token quantization with fused producers.
// See NOTICE and upstream-provenance.json for upstream attribution.
// qwengine: raw pointers; the qwengine activation widths; thread count chosen per width.

#include "kernels/linear/fp8/fp8_a8.h"

#include "core/device.h"
#include "kernels/common/math.cuh"
#include "kernels/common/hadamard.cuh"
#include "kernels/common/memory.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/linear/fp8/fp8_a8_quantize.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels::detail {
namespace {

template <int InputRows, int Threads>
__global__ __launch_bounds__(Threads) void fp8_a8_quantize_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales) {
    static_assert((InputRows % (Threads * 2)) == 0);
    constexpr int pairs_per_token  = InputRows / 2;
    constexpr int pairs_per_thread = pairs_per_token / Threads;
    constexpr int warps            = Threads / 32;
    __shared__ float warp_maxima[warps];
    __shared__ float token_scale;

    const int token         = static_cast<int>(blockIdx.x);
    const int tid           = static_cast<int>(threadIdx.x);
    const int lane          = tid & 31;
    const int warp          = tid >> 5;
    const auto* input_pairs = reinterpret_cast<const std::uint32_t*>(
        input + static_cast<std::int64_t>(token) * InputRows);
    auto* output_pairs =
        reinterpret_cast<std::uint16_t*>(codes + static_cast<std::int64_t>(token) * InputRows);

    float2 values[pairs_per_thread];
    float maximum = 0.0F;
#pragma unroll
    for (int item = 0; item < pairs_per_thread; ++item) {
        const int pair = tid + item * Threads;
        values[item]   = bf16x2_bits_to_float2(input_pairs[pair]);
        maximum        = fmaxf(maximum, fabsf(values[item].x));
        maximum        = fmaxf(maximum, fabsf(values[item].y));
    }
    maximum = warp_max(maximum);
    if (lane == 0) { warp_maxima[warp] = maximum; }
    __syncthreads();
    if (warp == 0) {
        maximum = lane < warps ? warp_maxima[lane] : 0.0F;
        maximum = warp_max(maximum);
        if (lane == 0) { token_scale = fp8_a8_token_scale(maximum); }
    }
    __syncthreads();

    const float scale   = token_scale;
    const float inverse = fp8_a8_inverse_scale(scale);
#pragma unroll
    for (int item = 0; item < pairs_per_thread; ++item) {
        const int pair     = tid + item * Threads;
        output_pairs[pair] = fp8_a8_encode_pair(values[item], inverse);
    }
    if (tid == 0) { scales[token] = scale; }
}

template <int InputRows, int Threads>
void launch_exact(const __nv_bfloat16* x, std::int32_t tokens, Fp8A8Workspace workspace,
                  cudaStream_t stream) {
    fp8_a8_quantize_kernel<InputRows, Threads>
        <<<tokens, Threads, 0, stream>>>(x, workspace.codes, workspace.scales);
    CUDA_CHECK(cudaGetLastError());
}

constexpr std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t{255}; }

} // namespace

namespace {
constexpr int kInt8BlocksPerCta = 32;  // 32 quarter-warps (8 lanes/64-elem block) = 256 threads
constexpr int kInt8QuantThreads = kInt8BlocksPerCta * 8;

__device__ __forceinline__ std::uint32_t pack_s8x4(float a, float b, float c, float d, float inv) {
    auto enc = [inv](float v) -> std::uint32_t {
        int q = __float2int_rn(v * inv);
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
    };
    return enc(a) | (enc(b) << 8) | (enc(c) << 16) | (enc(d) << 24);
}

__global__ __launch_bounds__(kInt8QuantThreads) void int8_a8_quantize_block64_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales, std::int32_t tokens, std::int32_t k_blocks) {
    const std::int64_t blk_id =
        static_cast<std::int64_t>(blockIdx.x) * kInt8BlocksPerCta + (threadIdx.x >> 3);
    const std::int64_t total = static_cast<std::int64_t>(tokens) * k_blocks;
    if (blk_id >= total) return;

    const int qlane         = static_cast<int>(threadIdx.x) & 7;
    const std::int32_t tok  = static_cast<std::int32_t>(blk_id / k_blocks);
    const std::int32_t kb   = static_cast<std::int32_t>(blk_id - static_cast<std::int64_t>(tok) * k_blocks);
    const std::int64_t base = (static_cast<std::int64_t>(tok) * k_blocks + kb) * kInt8A8ScaleBlock + qlane * 8;

    const uint4 raw = load_vec<uint4>(input + base);
    const float2 v0 = bf16x2_bits_to_float2(raw.x);
    const float2 v1 = bf16x2_bits_to_float2(raw.y);
    const float2 v2 = bf16x2_bits_to_float2(raw.z);
    const float2 v3 = bf16x2_bits_to_float2(raw.w);
    float maximum = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))),
                          fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v3.x), fabsf(v3.y))));
    const unsigned qmask = 0xffu << (static_cast<unsigned>(threadIdx.x) & 24u);
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(qmask, maximum, off, 8));
    }
    const float scale = maximum > 0.0F ? (maximum * (1.0F / 127.0F)) : 0.0F;
    const float inv   = scale > 0.0F ? (1.0F / scale) : 0.0F;
    const uint2 packed = make_uint2(pack_s8x4(v0.x, v0.y, v1.x, v1.y, inv),
                                    pack_s8x4(v2.x, v2.y, v3.x, v3.y, inv));
    store_vec(codes + base, packed);
    if (qlane == 0) {
        scales[static_cast<std::int64_t>(kb) * tokens + tok] = scale;
    }
}
}  // namespace

std::size_t fp8_a8_workspace_bytes(std::int32_t tokens, std::int32_t input_rows) {
    if (tokens <= 0 || input_rows <= 0) {
        throw std::invalid_argument("fp8 A8 workspace: T and K must be positive");
    }
    const std::size_t k_blocks =
        (input_rows % kInt8A8ScaleBlock) == 0
            ? static_cast<std::size_t>(input_rows / kInt8A8ScaleBlock)
            : std::size_t{1};
    const std::size_t a8_bytes =
        align256(static_cast<std::size_t>(tokens) * static_cast<std::size_t>(input_rows)) +
        align256(static_cast<std::size_t>(tokens) * k_blocks * sizeof(float));
    // Also cover out-of-place H64 BF16 scratch for 9 <= T < 256 slices.
    const std::size_t h64_bf16_bytes =
        tokens < 256 ? align256(static_cast<std::size_t>(tokens) *
                                static_cast<std::size_t>(input_rows) * sizeof(__nv_bfloat16))
                     : std::size_t{0};
    return a8_bytes > h64_bf16_bytes ? a8_bytes : h64_bf16_bytes;
}

Fp8A8Workspace fp8_a8_workspace(void* base, std::size_t bytes, std::int32_t tokens,
                                std::int32_t input_rows) {
    const std::size_t need = fp8_a8_workspace_bytes(tokens, input_rows);
    if (base == nullptr || bytes < need) {
        throw std::invalid_argument("fp8 A8 linear: workspace is missing or too small");
    }
    if ((reinterpret_cast<std::uintptr_t>(base) & 255) != 0) {
        throw std::invalid_argument("fp8 A8 linear: workspace must be 256-byte aligned");
    }
    auto* bytes_base = static_cast<std::uint8_t*>(base);
    return {bytes_base,
            reinterpret_cast<float*>(bytes_base + align256(static_cast<std::size_t>(tokens) *
                                                           static_cast<std::size_t>(input_rows)))};
}

void launch_fp8_a8_quantize(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t input_rows,
                            Fp8A8Workspace workspace, cudaStream_t stream) {
    switch (input_rows) {
    case 384: return launch_exact<384, 64>(x, tokens, workspace, stream);
    case 640: return launch_exact<640, 64>(x, tokens, workspace, stream);
    case 2560: return launch_exact<2560, 256>(x, tokens, workspace, stream);
    case 6144: return launch_exact<6144, 256>(x, tokens, workspace, stream);
    case 10240: return launch_exact<10240, 256>(x, tokens, workspace, stream);
    default: throw std::invalid_argument("fp8 A8 quantize: unsupported K");
    }
}

void launch_int8_a8_quantize_block64(const __nv_bfloat16* x, std::int32_t tokens,
                                     std::int32_t input_rows, Fp8A8Workspace workspace,
                                     cudaStream_t stream) {
    if ((input_rows % kInt8A8ScaleBlock) != 0) {
        throw std::invalid_argument("int8 A8 quantize: K must be divisible by 64");
    }
    const std::int32_t k_blocks = input_rows / kInt8A8ScaleBlock;
    const std::int64_t total    = static_cast<std::int64_t>(tokens) * k_blocks;
    const unsigned grid         = static_cast<unsigned>((total + kInt8BlocksPerCta - 1) / kInt8BlocksPerCta);
    int8_a8_quantize_block64_kernel<<<grid, kInt8QuantThreads, 0, stream>>>(
        x, workspace.codes, workspace.scales, tokens, k_blocks);
    CUDA_CHECK(cudaGetLastError());
}

namespace {
// Single-pass in-register H64 + per-token INT8 quantize: 1 CTA per token, each thread holds
// `Items` chunks of 8 elements (8 lanes = 1 exact H64 block). Zero double-read from HBM!
template <int K, int Threads>
__global__ __launch_bounds__(Threads) void int8_a8_quantize_h64_token_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales) {
    static_assert((K % (Threads * 8)) == 0);
    constexpr int kItems = K / (Threads * 8);
    constexpr int kWarps = Threads / 32;
    __shared__ float s_wmax[kWarps];
    __shared__ float s_scale;

    const int tok  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* in_row = input + static_cast<std::int64_t>(tok) * K;
    std::uint8_t* out_row       = codes + static_cast<std::int64_t>(tok) * K;

    float vals[kItems][8];
    float amax = 0.0F;
#pragma unroll
    for (int it = 0; it < kItems; ++it) {
        const int off   = (it * Threads + tid) * 8;
        const uint4 raw = load_vec<uint4>(in_row + off);
        const float2 a0 = bf16x2_bits_to_float2(raw.x);
        const float2 a1 = bf16x2_bits_to_float2(raw.y);
        const float2 a2 = bf16x2_bits_to_float2(raw.z);
        const float2 a3 = bf16x2_bits_to_float2(raw.w);
        vals[it][0] = a0.x; vals[it][1] = a0.y;
        vals[it][2] = a1.x; vals[it][3] = a1.y;
        vals[it][4] = a2.x; vals[it][5] = a2.y;
        vals[it][6] = a3.x; vals[it][7] = a3.y;
        h64_inplace<8>(vals[it], lane);
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(vals[it][j]));
    }
    amax = warp_max(amax);
    if constexpr (kWarps > 1) {
        if (lane == 0) s_wmax[warp] = amax;
        __syncthreads();
        if (warp == 0) {
            amax = lane < kWarps ? s_wmax[lane] : 0.0F;
            amax = warp_max(amax);
            if (lane == 0) s_scale = amax > 0.0F ? (amax * (1.0F / 127.0F)) : 0.0F;
        }
        __syncthreads();
    } else {
        if (lane == 0) s_scale = amax > 0.0F ? (amax * (1.0F / 127.0F)) : 0.0F;
        __syncwarp();
    }
    const float scale = s_scale;
    const float inv   = scale > 0.0F ? (1.0F / scale) : 0.0F;
#pragma unroll
    for (int it = 0; it < kItems; ++it) {
        const int off = (it * Threads + tid) * 8;
        const uint2 packed = make_uint2(
            pack_s8x4(vals[it][0], vals[it][1], vals[it][2], vals[it][3], inv),
            pack_s8x4(vals[it][4], vals[it][5], vals[it][6], vals[it][7], inv));
        store_vec(out_row + off, packed);
    }
    if (tid == 0) scales[tok] = scale;
}

__global__ __launch_bounds__(256) void h64_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
    std::int32_t tokens, std::int32_t k_blocks) {
    pdl_trigger();
    const std::int64_t blk_id =
        static_cast<std::int64_t>(blockIdx.x) * 32 + (threadIdx.x >> 3);
    const std::int64_t total = static_cast<std::int64_t>(tokens) * k_blocks;
    if (blk_id >= total) return;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int qlane         = lane & 7;
    const std::int64_t base = blk_id * 64 + qlane * 8;
    pdl_wait();
    const uint4 raw = load_vec<uint4>(pdl_coherent(src) + base);
    const float2 a0 = bf16x2_bits_to_float2(raw.x);
    const float2 a1 = bf16x2_bits_to_float2(raw.y);
    const float2 a2 = bf16x2_bits_to_float2(raw.z);
    const float2 a3 = bf16x2_bits_to_float2(raw.w);
    float v[8] = {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y};
    h64_inplace<8>(v, lane);
    auto p2 = [](float x, float y) -> std::uint32_t {
        const __nv_bfloat162 b = __floats2bfloat162_rn(x, y);
        return *reinterpret_cast<const std::uint32_t*>(&b);
    };
    store_vec(dst + base, make_uint4(p2(v[0], v[1]), p2(v[2], v[3]), p2(v[4], v[5]), p2(v[6], v[7])));
}
}  // namespace

void launch_int8_a8_quantize_h64_token(const __nv_bfloat16* x, std::int32_t tokens,
                                       std::int32_t input_rows, Fp8A8Workspace workspace,
                                       cudaStream_t stream) {
    switch (input_rows) {
    case 256:
        int8_a8_quantize_h64_token_kernel<256, 32><<<tokens, 32, 0, stream>>>(
            x, workspace.codes, workspace.scales);
        break;
    case 512:
        int8_a8_quantize_h64_token_kernel<512, 64><<<tokens, 64, 0, stream>>>(
            x, workspace.codes, workspace.scales);
        break;
    case 2048:
        int8_a8_quantize_h64_token_kernel<2048, 256><<<tokens, 256, 0, stream>>>(
            x, workspace.codes, workspace.scales);
        break;
    case 4096:
        int8_a8_quantize_h64_token_kernel<4096, 256><<<tokens, 256, 0, stream>>>(
            x, workspace.codes, workspace.scales);
        break;
    case 8192:
        int8_a8_quantize_h64_token_kernel<8192, 512><<<tokens, 512, 0, stream>>>(
            x, workspace.codes, workspace.scales);
        break;
    default:
        throw std::invalid_argument("int8 H64 token quantize: unsupported K");
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_h64_bf16(const __nv_bfloat16* x, __nv_bfloat16* dst, std::int32_t tokens,
                     std::int32_t input_rows, cudaStream_t stream) {
    if ((input_rows % 64) != 0) throw std::invalid_argument("h64_bf16: K must be divisible by 64");
    const std::int32_t k_blocks = input_rows / 64;
    const std::int64_t total    = static_cast<std::int64_t>(tokens) * k_blocks;
    const unsigned grid         = static_cast<unsigned>((total + 31) / 32);
    CUDA_CHECK(pdl_launch(h64_bf16_kernel, dim3(grid), dim3(256), 0, stream, x, dst, tokens, k_blocks));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace qwengine::kernels::detail
