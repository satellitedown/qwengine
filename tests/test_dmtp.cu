// Unit tests for the DMTP drafter kernels (src/kernels/dflash/dmtp.cu), the MTP glue kernels
// (src/kernels/mtp/mtp.cu), and the MTP round transition (src/kernels/head/mtp_round.cu) against
// CPU reference oracles.
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dmtp.h"
#include "kernels/head/head.h"
#include "kernels/mtp/mtp.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qwengine;
using namespace qwengine::kernels;

namespace {

using bf16 = __nv_bfloat16;

float to_f32(bf16 x) { return __bfloat162float(x); }
bf16 to_bf16(float x) { return __float2bfloat16(x); }
float bf16_round_host(float v) { return to_f32(to_bf16(v)); }

template <typename T>
void upload_n(DeviceBuffer& d, const T* p, std::size_t n) {
    CUDA_CHECK(cudaMemcpy(d.p, p, n * sizeof(T), cudaMemcpyHostToDevice));
}

template <typename T>
void upload(DeviceBuffer& d, const std::vector<T>& v) {
    upload_n(d, v.data(), v.size());
}

template <typename T>
void upload_one(DeviceBuffer& d, const T& v) {
    upload_n(d, &v, 1);
}

template <typename T>
std::vector<T> download(const DeviceBuffer& d, std::size_t count) {
    std::vector<T> v(count);
    CUDA_CHECK(cudaMemcpy(v.data(), d.p, count * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

template <typename T>
T download_one(const DeviceBuffer& d) {
    T v;
    CUDA_CHECK(cudaMemcpy(&v, d.p, sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

std::vector<float> widen(const std::vector<bf16>& v) {
    std::vector<float> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = to_f32(v[i]);
    return out;
}

// |got - ref| <= atol + rtol * |ref| for every element.
void check_close(const char* name, const std::vector<float>& got, const std::vector<float>& ref,
                 float atol, float rtol) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "FAIL %s: size mismatch %zu vs %zu\n", name, got.size(), ref.size());
        std::exit(1);
    }
    float max_err     = 0.0f;
    std::size_t worst = 0;
    bool ok           = true;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const float e = std::fabs(got[i] - ref[i]);
        if (e > max_err) {
            max_err = e;
            worst   = i;
        }
        if (!(e <= atol + rtol * std::fabs(ref[i]))) ok = false;
    }
    if (!ok) {
        std::fprintf(stderr,
                     "FAIL %s: max_err=%.6f at idx %zu (got=%.6f ref=%.6f), tol=%.6g+%.6g*|ref|\n",
                     name, max_err, worst, got[worst], ref[worst], atol, rtol);
        std::exit(1);
    }
    std::printf("PASS %s (max_err=%.6f <= %.6g + %.6g*|ref|)\n", name, max_err, atol, rtol);
}

// Compare BF16 output against a float reference. Elements with written[i] == 0 must hold the
// input sentinel bit pattern (untouched cache slots / rows).
void check_bf16_mixed(const char* name, const std::vector<bf16>& got, const std::vector<float>& ref,
                      const std::vector<unsigned char>& written, std::uint16_t sentinel_bits,
                      float atol, float rtol) {
    if (got.size() != ref.size() || got.size() != written.size()) {
        std::fprintf(stderr, "FAIL %s: size mismatch\n", name);
        std::exit(1);
    }
    float max_err        = 0.0f;
    std::size_t worst    = 0;
    std::size_t n_untouched = 0;
    bool ok              = true;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!written[i]) {
            std::uint16_t bits = 0;
            std::memcpy(&bits, &got[i], sizeof(bits));
            if (bits != sentinel_bits) {
                std::fprintf(stderr, "FAIL %s: untouched idx %zu = 0x%04x (expected 0x%04x)\n",
                             name, i, unsigned(bits), unsigned(sentinel_bits));
                std::exit(1);
            }
            ++n_untouched;
            continue;
        }
        const float e = std::fabs(to_f32(got[i]) - ref[i]);
        if (e > max_err) {
            max_err = e;
            worst   = i;
        }
        if (!(e <= atol + rtol * std::fabs(ref[i]))) ok = false;
    }
    if (!ok) {
        std::fprintf(stderr,
                     "FAIL %s: max_err=%.6f at idx %zu (got=%.6f ref=%.6f), tol=%.6g+%.6g*|ref|\n",
                     name, max_err, worst, to_f32(got[worst]), ref[worst], atol, rtol);
        std::exit(1);
    }
    std::printf("PASS %s (max_err=%.6f, %zu untouched sentinel)\n", name, max_err, n_untouched);
}

// ---------------------------------------------------------------------------------------------
// Host mirrors of the kernel helpers.

// Counter RNG uniform in [0,1) keyed by (seed, position, purpose, sub). Mirrors
// sampling_uniform() in kernels/head/sampling_device.cuh, the documented key for dmtp_t1_select.
std::uint64_t splitmix64_host(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

float host_sampling_uniform(unsigned long long seed, int position, int purpose, unsigned int sub) {
    unsigned long long key = seed;
    key = splitmix64_host(key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(position)) *
                                0xD1B54A32D192ED03ull));
    key = splitmix64_host(key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(purpose)) << 21) ^
                          (static_cast<unsigned long long>(sub) * 0x2545F4914F6CDD1Dull));
    const unsigned int bits = static_cast<unsigned int>(key >> 40);
    return static_cast<float>(bits) * (1.0f / 16777216.0f);
}

// Partial NeoX RoPE over the first kDmtpRotaryDim of 256 dims: inv_freq_i = 1e7^(-2i/64).
void rope_sincos_host(std::int32_t pos, int i, float& s, float& c) {
    constexpr double kLnTheta  = 16.11809565095831977;  // ln(1e7)
    constexpr double kInvTwoPi = 1.59154943091895336e-01;
    constexpr double kTwoPi    = 6.28318530717958648e+00;
    const double inv           = std::exp(-double(i) * (2.0 / double(kDmtpRotaryDim)) * kLnTheta);
    const double angle         = double(pos) * inv;
    const float reduced        = static_cast<float>(angle - std::nearbyint(angle * kInvTwoPi) * kTwoPi);
    s = std::sin(reduced);
    c = std::cos(reduced);
}

// CPU reference for the 256-wide zero-centered head norm (w is the FP32 effective multiplier)
// followed by the partial RoPE. src holds the head's BF16 values as floats; y receives the FP32
// values before the final BF16 cast.
void norm_rope_ref(const float* src, const float* w, std::int32_t pos, std::vector<float>& y) {
    double ss = 0.0;
    for (int d = 0; d < kDmtpHeadDim; ++d) ss += double(src[d]) * double(src[d]);
    const float rstd = 1.0f / std::sqrt(static_cast<float>(ss / kDmtpHeadDim) + 1e-6f);
    float xs[kDmtpHeadDim];
    for (int d = 0; d < kDmtpHeadDim; ++d) xs[d] = bf16_round_host(src[d] * rstd * w[d]);
    y.assign(kDmtpHeadDim, 0.0f);
    constexpr int kHalf = kDmtpRotaryDim / 2;
    for (int d = 0; d < kDmtpRotaryDim; ++d) {
        float s, c;
        rope_sincos_host(pos, d & (kHalf - 1), s, c);
        if (d < kHalf) y[d] = xs[d] * c - xs[d + kHalf] * s;
        else y[d] = xs[d] * c + xs[d - kHalf] * s;
    }
    for (int d = kDmtpRotaryDim; d < kDmtpHeadDim; ++d) y[d] = xs[d];
}

// ---------------------------------------------------------------------------------------------
// dmtp_ctx_kv_write: BF16 ring/linear cache, verify path with min_row/valid_count/ring wrap.

void test_dmtp_ctx_kv_write_bf16() {
    constexpr int32_t T          = 8;
    constexpr int32_t min_row    = 3;
    constexpr int32_t pos0       = 4;
    constexpr int32_t valid      = 6;
    constexpr int32_t cache_mask = 7;
    constexpr int32_t slots      = cache_mask + 1;
    constexpr int32_t rows       = T - min_row;

    std::mt19937 rng(11);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<bf16> kv_raw(std::size_t(rows) * 2 * kDmtpKvDim);
    for (auto& v : kv_raw) v = to_bf16(dist(rng));
    std::vector<float> k_norm(kDmtpHeadDim);
    for (auto& w : k_norm) w = 1.0f + 0.1f * dist(rng);

    DeviceBuffer d_raw(kv_raw.size() * sizeof(bf16));
    DeviceBuffer d_knorm(k_norm.size() * sizeof(float));
    DeviceBuffer d_pos0(sizeof(int32_t)), d_valid(sizeof(int32_t));
    upload(d_raw, kv_raw);
    upload(d_knorm, k_norm);
    upload_one(d_pos0, pos0);
    upload_one(d_valid, valid);

    DeviceBuffer d_k(std::size_t(slots) * kDmtpKvDim * sizeof(bf16));
    DeviceBuffer d_v(std::size_t(slots) * kDmtpKvDim * sizeof(bf16));
    constexpr int kSentinel          = 0x5a;
    constexpr std::uint16_t kSentinelBits = 0x5a5a;
    d_k.fill(kSentinel);
    d_v.fill(kSentinel);

    dmtp_ctx_kv_write(static_cast<const bf16*>(d_raw.p),
                      static_cast<const float*>(d_knorm.p),
                      static_cast<const int32_t*>(d_pos0.p),
                      static_cast<const int32_t*>(d_valid.p), T, min_row, /*pos0_host=*/0,
                      cache_mask, static_cast<bf16*>(d_k.p), static_cast<bf16*>(d_v.p), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const std::size_t elems = std::size_t(slots) * kDmtpKvDim;
    std::vector<float> ref_k(elems, 0.0f), ref_v(elems, 0.0f);
    std::vector<unsigned char> wk(elems, 0), wv(elems, 0);
    std::vector<float> src(kDmtpHeadDim), y;
    for (int32_t t = min_row; t < valid; ++t) {
        const int32_t pos  = pos0 + t;
        const int32_t slot = pos & cache_mask;
        const bf16* row    = kv_raw.data() + std::size_t(t - min_row) * 2 * kDmtpKvDim;
        for (int h = 0; h < kDmtpKvHeads; ++h) {
            for (int d = 0; d < kDmtpHeadDim; ++d) src[d] = to_f32(row[h * kDmtpHeadDim + d]);
            norm_rope_ref(src.data(), k_norm.data(), pos, y);
            for (int d = 0; d < kDmtpHeadDim; ++d) {
                const std::size_t idx = std::size_t(slot) * kDmtpKvDim + h * kDmtpHeadDim + d;
                ref_k[idx]            = to_f32(to_bf16(y[d]));
                wk[idx]               = 1;
            }
        }
        for (int h = 0; h < kDmtpKvHeads; ++h) {
            for (int d = 0; d < kDmtpHeadDim; ++d) {
                const std::size_t idx = std::size_t(slot) * kDmtpKvDim + h * kDmtpHeadDim + d;
                ref_v[idx]            = to_f32(row[kDmtpKvDim + h * kDmtpHeadDim + d]);
                wv[idx]               = 1;
            }
        }
    }
    const auto got_k = download<bf16>(d_k, elems);
    const auto got_v = download<bf16>(d_v, elems);
    check_bf16_mixed("dmtp_ctx_kv_write bf16 K (norm+RoPE, ring wrap)", got_k, ref_k, wk,
                     kSentinelBits, 1e-3f, 0.02f);
    check_bf16_mixed("dmtp_ctx_kv_write bf16 V (exact copy)", got_v, ref_v, wv, kSentinelBits,
                     0.0f, 0.0f);
}

// ---------------------------------------------------------------------------------------------
// dmtp_ctx_kv_write: FP8 E4M3 cache + per-(token, head) scales, prefill path (min_row/pos0_host).

void test_dmtp_ctx_kv_write_fp8() {
    constexpr int32_t T          = 8;
    constexpr int32_t min_row    = 2;
    constexpr int32_t pos0_host  = 5;
    constexpr int32_t cache_mask = 7;
    constexpr int32_t slots      = cache_mask + 1;
    constexpr int32_t rows       = T - min_row;

    std::mt19937 rng(13);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<bf16> kv_raw(std::size_t(rows) * 2 * kDmtpKvDim);
    for (auto& v : kv_raw) v = to_bf16(dist(rng));
    std::vector<float> k_norm(kDmtpHeadDim);
    for (auto& w : k_norm) w = 1.0f + 0.1f * dist(rng);

    DeviceBuffer d_raw(kv_raw.size() * sizeof(bf16));
    DeviceBuffer d_knorm(k_norm.size() * sizeof(float));
    upload(d_raw, kv_raw);
    upload(d_knorm, k_norm);

    const std::size_t cache_bytes = std::size_t(slots) * kDmtpKvDim;
    DeviceBuffer d_k(cache_bytes);
    DeviceBuffer d_v(cache_bytes);
    DeviceBuffer d_scales(std::size_t(slots) * 4 * sizeof(float));
    constexpr int kSentinel = 0x5a;
    d_k.fill(kSentinel);
    d_v.fill(kSentinel);
    d_scales.fill(kSentinel);

    dmtp_ctx_kv_write(static_cast<const bf16*>(d_raw.p),
                      static_cast<const float*>(d_knorm.p), nullptr, nullptr, T, min_row, pos0_host,
                      cache_mask, reinterpret_cast<bf16*>(d_k.p), reinterpret_cast<bf16*>(d_v.p),
                      nullptr, static_cast<float*>(d_scales.p));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<unsigned char> got_k(cache_bytes), got_v(cache_bytes);
    CUDA_CHECK(cudaMemcpy(got_k.data(), d_k.p, cache_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_v.data(), d_v.p, cache_bytes, cudaMemcpyDeviceToHost));
    const auto got_scales = download<float>(d_scales, std::size_t(slots) * 4);

    std::vector<unsigned char> touched(std::size_t(slots), 0);
    std::vector<float> src(kDmtpHeadDim), y, vals(kDmtpHeadDim);
    float max_scale_err = 0.0f, max_quant_err = 0.0f;

    auto check_head = [&](const char* what, const unsigned char* bytes, const float* ref_vals,
                          float scale, float amax) {
        if (!(scale > 0.0f)) {
            std::fprintf(stderr, "FAIL dmtp_ctx_kv_write fp8 %s: non-positive scale %g\n", what,
                         scale);
            std::exit(1);
        }
        for (int d = 0; d < kDmtpHeadDim; ++d) {
            __nv_fp8_e4m3 q;
            q.__x = bytes[d];
            const float decoded = float(q) * scale;
            const float err     = std::fabs(decoded - ref_vals[d]);
            max_quant_err       = std::max(max_quant_err, err);
            if (!(err <= 0.08f * std::fabs(ref_vals[d]) + 0.002f * amax + 1e-5f)) {
                std::fprintf(stderr,
                             "FAIL dmtp_ctx_kv_write fp8 %s dim %d: decoded=%.6f ref=%.6f "
                             "amax=%.6f\n",
                             what, d, decoded, ref_vals[d], amax);
                std::exit(1);
            }
        }
    };

    for (int32_t t = min_row; t < T; ++t) {
        const int32_t pos  = pos0_host + t;
        const int32_t slot = pos & cache_mask;
        touched[std::size_t(slot)] = 1;
        const bf16* row            = kv_raw.data() + std::size_t(t - min_row) * 2 * kDmtpKvDim;
        for (int h = 0; h < kDmtpKvHeads; ++h) {
            for (int d = 0; d < kDmtpHeadDim; ++d) src[d] = to_f32(row[h * kDmtpHeadDim + d]);
            norm_rope_ref(src.data(), k_norm.data(), pos, y);
            float amax = 0.0f;
            for (int d = 0; d < kDmtpHeadDim; ++d) {
                vals[d] = bf16_round_host(y[d]);
                amax    = std::max(amax, std::fabs(vals[d]));
            }
            const float exp_scale = amax > 0.0f ? amax / 448.0f : 1.0f;
            const float scale_err = std::fabs(got_scales[std::size_t(slot) * 4 + h] - exp_scale);
            max_scale_err         = std::max(max_scale_err, scale_err);
            if (!(scale_err <= 1e-6f + 0.01f * exp_scale)) {
                std::fprintf(stderr, "FAIL dmtp_ctx_kv_write fp8 K scale: got=%.8g ref=%.8g\n",
                             got_scales[std::size_t(slot) * 4 + h], exp_scale);
                std::exit(1);
            }
            check_head("K", got_k.data() + std::size_t(slot) * kDmtpKvDim + h * kDmtpHeadDim,
                       vals.data(), exp_scale, amax);
        }
        for (int h = 0; h < kDmtpKvHeads; ++h) {
            float amax = 0.0f;
            for (int d = 0; d < kDmtpHeadDim; ++d) {
                vals[d] = to_f32(row[kDmtpKvDim + h * kDmtpHeadDim + d]);
                amax    = std::max(amax, std::fabs(vals[d]));
            }
            const float exp_scale = amax > 0.0f ? amax / 448.0f : 1.0f;
            const float scale_err =
                std::fabs(got_scales[std::size_t(slot) * 4 + 2 + h] - exp_scale);
            max_scale_err = std::max(max_scale_err, scale_err);
            if (!(scale_err <= 1e-6f + 0.01f * exp_scale)) {
                std::fprintf(stderr, "FAIL dmtp_ctx_kv_write fp8 V scale: got=%.8g ref=%.8g\n",
                             got_scales[std::size_t(slot) * 4 + 2 + h], exp_scale);
                std::exit(1);
            }
            check_head("V", got_v.data() + std::size_t(slot) * kDmtpKvDim + h * kDmtpHeadDim,
                       vals.data(), exp_scale, amax);
        }
    }
    const auto sentinel_bytes = std::vector<unsigned char>(std::size_t(kDmtpKvDim), kSentinel);
    for (int32_t s = 0; s < slots; ++s) {
        if (touched[std::size_t(s)]) continue;
        if (std::memcmp(got_k.data() + std::size_t(s) * kDmtpKvDim, sentinel_bytes.data(),
                        sentinel_bytes.size()) != 0 ||
            std::memcmp(got_v.data() + std::size_t(s) * kDmtpKvDim, sentinel_bytes.data(),
                        sentinel_bytes.size()) != 0 ||
            std::memcmp(got_scales.data() + std::size_t(s) * 4, sentinel_bytes.data(), 16) != 0) {
            std::fprintf(stderr, "FAIL dmtp_ctx_kv_write fp8: untouched slot %d was modified\n",
                         s);
            std::exit(1);
        }
    }
    std::printf("PASS dmtp_ctx_kv_write fp8 (scale_err<=%.2e, quant_err<=%.4f)\n", max_scale_err,
                max_quant_err);
}

// ---------------------------------------------------------------------------------------------
// dmtp_t1_select: greedy, sampled distribution + counter-RNG draw, frontier from add_count.

struct SelectOracle {
    int32_t frontier      = 0;
    int32_t t1            = 0;
    int32_t n             = 0;
    int32_t ids[16]       = {};
    float probs[16]       = {};
    float min_boundary    = 0.0f;
    float u               = 0.0f;
};

SelectOracle select_oracle(const float (&vals)[16], const int32_t (&ids)[16],
                           const SamplingConfig& cfg, int32_t pos0, const int32_t* add_count,
                           const std::uint32_t* seq) {
    SelectOracle o{};
    o.frontier = pos0 + (add_count != nullptr ? *add_count : 0);
    if (!(cfg.temperature > 0.0f)) {
        o.t1 = ids[0];
        o.n  = 0;
        return o;
    }
    o.u = host_sampling_uniform(cfg.seed, o.frontier, kSamplePurposeDraft,
                                seq != nullptr ? *seq : 0u);
    float mx = vals[0];
    for (int c = 1; c < 16; ++c) mx = std::fmax(mx, vals[c]);
    float probs[16];
    float sum = 0.0f;
    const float inv_t = 1.0f / cfg.temperature;
    for (int c = 0; c < 16; ++c) {
        probs[c] = std::exp((vals[c] - mx) * inv_t);
        sum += probs[c];
    }
    const float inv_sum = sum > 0.0f ? (1.0f / sum) : (1.0f / 16.0f);
    int best = 15;
    float cdf = 0.0f;
    float min_b = 1.0f;
    for (int c = 0; c < 16; ++c) {
        probs[c] *= inv_sum;
        cdf += probs[c];
        o.probs[c] = probs[c];
        o.ids[c]   = ids[c];
        min_b      = std::fmin(min_b, std::fabs(o.u - cdf));
        if (best == 15 && o.u <= cdf) best = c;
    }
    o.t1           = ids[best];
    o.n            = 16;
    o.min_boundary = min_b;
    return o;
}

void test_dmtp_t1_select() {
    std::mt19937 rng(31);
    std::normal_distribution<float> dist(0.0f, 2.0f);
    float vals[16];
    for (auto& v : vals) v = dist(rng);
    std::sort(vals, vals + 16, [](float a, float b) { return a > b; });
    int32_t ids[16];
    for (int i = 0; i < 16; ++i) ids[i] = 2000 + i * 13;

    DeviceBuffer d_vals(16 * sizeof(float));
    DeviceBuffer d_ids(16 * sizeof(int32_t));
    DeviceBuffer d_cfg(sizeof(SamplingConfig));
    DeviceBuffer d_pos0(4), d_add(4), d_seq(4);
    DeviceBuffer d_front(4), d_t1(4), d_dist(sizeof(DraftDistribution));
    upload_n(d_vals, vals, 16);
    upload_n(d_ids, ids, 16);

    SamplingConfig cfg{};
    cfg.temperature = 0.0f;
    {
        const int32_t pos0 = 50, add = 7;
        const uint32_t seq = 5;
        upload_one(d_pos0, pos0);
        upload_one(d_add, add);
        upload_one(d_seq, seq);
        upload_one(d_cfg, cfg);
        const SelectOracle o = select_oracle(vals, ids, cfg, pos0, &add, &seq);
        dmtp_t1_select(static_cast<const float*>(d_vals.p), static_cast<const int32_t*>(d_ids.p),
                       static_cast<const SamplingConfig*>(d_cfg.p),
                       static_cast<const int32_t*>(d_pos0.p),
                       static_cast<const int32_t*>(d_add.p),
                       static_cast<const uint32_t*>(d_seq.p),
                       static_cast<int32_t*>(d_front.p), static_cast<int32_t*>(d_t1.p),
                       static_cast<DraftDistribution*>(d_dist.p), nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        const int32_t frontier = download_one<int32_t>(d_front);
        const int32_t t1       = download_one<int32_t>(d_t1);
        const DraftDistribution adist = download_one<DraftDistribution>(d_dist);
        if (frontier != o.frontier || t1 != o.t1 || adist.n != 0) {
            std::fprintf(stderr,
                         "FAIL dmtp_t1_select greedy: frontier=%d(%d) t1=%d(%d) n=%d\n", frontier,
                         o.frontier, t1, o.t1, adist.n);
            std::exit(1);
        }
    }
    {
        const int32_t pos0 = 60;
        upload_one(d_pos0, pos0);
        dmtp_t1_select(static_cast<const float*>(d_vals.p), static_cast<const int32_t*>(d_ids.p),
                       static_cast<const SamplingConfig*>(d_cfg.p),
                       static_cast<const int32_t*>(d_pos0.p), nullptr, nullptr,
                       static_cast<int32_t*>(d_front.p), static_cast<int32_t*>(d_t1.p),
                       static_cast<DraftDistribution*>(d_dist.p), nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        const int32_t frontier = download_one<int32_t>(d_front);
        const int32_t t1       = download_one<int32_t>(d_t1);
        const DraftDistribution adist = download_one<DraftDistribution>(d_dist);
        if (frontier != pos0 || t1 != ids[0] || adist.n != 0) {
            std::fprintf(stderr, "FAIL dmtp_t1_select greedy (no add_count): frontier=%d t1=%d n=%d\n",
                         frontier, t1, adist.n);
            std::exit(1);
        }
    }
    std::printf("PASS dmtp_t1_select greedy\n");

    // Sampled: scan for seeds whose uniform draw is not within 1e-3 of a CDF boundary so the
    // exact device/host expf rounding cannot flip the selected bucket.
    SamplingConfig scfg{};
    scfg.temperature = 0.8f;
    int tested       = 0;
    const int32_t pos0 = 100, add = 5;
    const uint32_t seq = 12345;
    upload_one(d_pos0, pos0);
    upload_one(d_add, add);
    upload_one(d_seq, seq);
    for (unsigned long long seed = 7; seed < 4000 && tested < 3; ++seed) {
        scfg.seed            = seed;
        const SelectOracle o = select_oracle(vals, ids, scfg, pos0, &add, &seq);
        if (o.min_boundary < 1e-3f) continue;
        upload_one(d_cfg, scfg);
        dmtp_t1_select(static_cast<const float*>(d_vals.p), static_cast<const int32_t*>(d_ids.p),
                       static_cast<const SamplingConfig*>(d_cfg.p),
                       static_cast<const int32_t*>(d_pos0.p),
                       static_cast<const int32_t*>(d_add.p),
                       static_cast<const uint32_t*>(d_seq.p),
                       static_cast<int32_t*>(d_front.p), static_cast<int32_t*>(d_t1.p),
                       static_cast<DraftDistribution*>(d_dist.p), nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        const int32_t frontier = download_one<int32_t>(d_front);
        const int32_t t1       = download_one<int32_t>(d_t1);
        const DraftDistribution adist = download_one<DraftDistribution>(d_dist);
        if (frontier != o.frontier || t1 != o.t1 || adist.n != 16) {
            std::fprintf(stderr,
                         "FAIL dmtp_t1_select sampled seed=%llu: frontier=%d(%d) t1=%d(%d) n=%d "
                         "(u=%.7f)\n",
                         seed, frontier, o.frontier, t1, o.t1, adist.n, o.u);
            std::exit(1);
        }
        for (int c = 0; c < 16; ++c) {
            if (adist.ids[c] != o.ids[c] ||
                !(std::fabs(adist.probs[c] - o.probs[c]) <= 2e-5f + 1e-4f * o.probs[c])) {
                std::fprintf(stderr,
                             "FAIL dmtp_t1_select sampled seed=%llu dist[%d]: id=%d(%d) "
                             "p=%.7f(%.7f)\n",
                             seed, c, adist.ids[c], o.ids[c], adist.probs[c], o.probs[c]);
                std::exit(1);
            }
        }
        ++tested;
    }
    if (tested != 3) {
        std::fprintf(stderr, "FAIL dmtp_t1_select sampled: could not find 3 non-boundary seeds\n");
        std::exit(1);
    }
    {
        const int32_t pos0_null = 77;
        upload_one(d_pos0, pos0_null);
        bool found = false;
        for (unsigned long long seed = 11; seed < 4000 && !found; ++seed) {
            scfg.seed            = seed;
            const SelectOracle o = select_oracle(vals, ids, scfg, pos0_null, nullptr, nullptr);
            if (o.min_boundary < 1e-3f) continue;
            upload_one(d_cfg, scfg);
            dmtp_t1_select(static_cast<const float*>(d_vals.p),
                           static_cast<const int32_t*>(d_ids.p),
                           static_cast<const SamplingConfig*>(d_cfg.p),
                           static_cast<const int32_t*>(d_pos0.p), nullptr, nullptr,
                           static_cast<int32_t*>(d_front.p), static_cast<int32_t*>(d_t1.p),
                           static_cast<DraftDistribution*>(d_dist.p), nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            const int32_t frontier = download_one<int32_t>(d_front);
            const int32_t t1       = download_one<int32_t>(d_t1);
            const DraftDistribution adist = download_one<DraftDistribution>(d_dist);
            if (frontier != o.frontier || t1 != o.t1 || adist.n != 16) {
                std::fprintf(stderr,
                             "FAIL dmtp_t1_select sampled (no add/seq) seed=%llu: frontier=%d(%d) "
                             "t1=%d(%d) n=%d\n",
                             seed, frontier, o.frontier, t1, o.t1, adist.n);
                std::exit(1);
            }
            found = true;
        }
        if (!found) {
            std::fprintf(stderr, "FAIL dmtp_t1_select sampled (no add/seq): no seed found\n");
            std::exit(1);
        }
    }
    std::printf("PASS dmtp_t1_select sampled (3 seeds + null add/seq, dist ids/probs exact)\n");
}

// ---------------------------------------------------------------------------------------------
// dmtp_embed_block: 8 block rows broadcast to 4 FP32 streams, T1 residual on row 1.

void test_dmtp_embed_block() {
    constexpr int32_t first_tok  = kDmtpMaskBase - 2;  // rows 248278..248286: anchor, T1, mask ids
    constexpr int32_t anchor     = first_tok;
    constexpr int32_t t1         = first_tok + 1;
    constexpr int32_t table_rows = kDmtpBlock + 1;     // 9 rows
    constexpr int32_t last_tok   = kDmtpMaskBase + kDmtpBlock - 2;
    static_assert(last_tok - first_tok + 1 == table_rows, "table must cover every requested row");

    std::mt19937 rng(41);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<bf16> table(std::size_t(table_rows) * kDmtpHidden);
    for (auto& v : table) v = to_bf16(dist(rng));
    std::vector<bf16> delta(kDmtpHidden);
    for (auto& v : delta) v = to_bf16(dist(rng) * 0.5f);

    DeviceBuffer d_table(table.size() * sizeof(bf16));
    DeviceBuffer d_delta(delta.size() * sizeof(bf16));
    DeviceBuffer d_anchor(4), d_t1(4);
    upload(d_table, table);
    upload(d_delta, delta);
    upload_one(d_anchor, anchor);
    upload_one(d_t1, t1);

    const std::size_t s_elems = std::size_t(kDmtpBlock) * dims::kStreams * kDmtpHidden;
    DeviceBuffer d_S(s_elems * sizeof(float));
    d_S.fill(0xa5);

    // Only the rows referenced by anchor, T1 and the six mask ids are allocated; the kernel adds
    // tok * kDmtpHidden to the base pointer, so shift the base back by first_tok rows. The
    // resulting address is never dereferenced outside the allocation.
    const std::uintptr_t table_addr = reinterpret_cast<std::uintptr_t>(d_table.p);
    const std::uintptr_t shift =
        static_cast<std::uintptr_t>(first_tok) * kDmtpHidden * sizeof(bf16);
    const auto* embed_base = reinterpret_cast<const bf16*>(table_addr - shift);

    dmtp_embed_block(embed_base, static_cast<const int32_t*>(d_anchor.p),
                     static_cast<const int32_t*>(d_t1.p), static_cast<const bf16*>(d_delta.p),
                     static_cast<float*>(d_S.p), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto got = download<float>(d_S, s_elems);
    std::vector<float> ref(s_elems, 0.0f);
    for (int s = 0; s < kDmtpBlock; ++s) {
        const int32_t tok =
            s == 0 ? anchor : (s == 1 ? t1 : kDmtpMaskBase + s - 1);
        const int row = tok - first_tok;
        for (int d = 0; d < kDmtpHidden; ++d) {
            const float e = to_f32(table[std::size_t(row) * kDmtpHidden + d]);
            const float v = s == 1 ? bf16_round_host(e + to_f32(delta[d])) : e;
            for (int st = 0; st < dims::kStreams; ++st) {
                ref[(std::size_t(s) * dims::kStreams + st) * kDmtpHidden + d] = v;
            }
        }
    }
    check_close("dmtp_embed_block (8 rows x 4 streams, T1 residual)", got, ref, 0.0f, 0.0f);
}

// ---------------------------------------------------------------------------------------------
// dmtp_qk_norm_rope: 16 Q / 2 K heads normed + partial RoPE, 2 V heads copied.

void test_dmtp_qk_norm_rope() {
    constexpr int32_t B        = kDmtpBlock;
    constexpr int32_t frontier = 1234;

    std::mt19937 rng(51);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<bf16> qkvg(std::size_t(B) * kDmtpQkvgRows);
    for (auto& v : qkvg) v = to_bf16(dist(rng) * 0.7f);
    std::vector<float> q_norm(kDmtpHeadDim), k_norm(kDmtpHeadDim);
    for (auto& w : q_norm) w = 1.0f + 0.1f * dist(rng);
    for (auto& w : k_norm) w = 1.0f + 0.1f * dist(rng);

    DeviceBuffer d_qkvg(qkvg.size() * sizeof(bf16));
    DeviceBuffer d_qn(q_norm.size() * sizeof(float));
    DeviceBuffer d_kn(k_norm.size() * sizeof(float));
    DeviceBuffer d_front(sizeof(int32_t));
    upload(d_qkvg, qkvg);
    upload(d_qn, q_norm);
    upload(d_kn, k_norm);
    upload_one(d_front, frontier);

    const std::size_t q_elems = std::size_t(B) * kDmtpQDim;
    const std::size_t kv_elems = std::size_t(B) * kDmtpKvDim;
    DeviceBuffer d_q(q_elems * sizeof(bf16));
    DeviceBuffer d_k(kv_elems * sizeof(bf16));
    DeviceBuffer d_v(kv_elems * sizeof(bf16));
    d_q.fill(0x5a);
    d_k.fill(0x5a);
    d_v.fill(0x5a);

    dmtp_qk_norm_rope(static_cast<const bf16*>(d_qkvg.p), static_cast<const float*>(d_qn.p),
                      static_cast<const float*>(d_kn.p), static_cast<const int32_t*>(d_front.p), B,
                      static_cast<bf16*>(d_q.p), static_cast<bf16*>(d_k.p),
                      static_cast<bf16*>(d_v.p), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> ref_q(q_elems, 0.0f), ref_k(kv_elems, 0.0f), ref_v(kv_elems, 0.0f);
    std::vector<float> src(kDmtpHeadDim), y;
    for (int t = 0; t < B; ++t) {
        const bf16* row = qkvg.data() + std::size_t(t) * kDmtpQkvgRows;
        for (int h = 0; h < kDmtpQHeads; ++h) {
            for (int d = 0; d < kDmtpHeadDim; ++d) src[d] = to_f32(row[h * kDmtpHeadDim + d]);
            norm_rope_ref(src.data(), q_norm.data(), frontier + t, y);
            for (int d = 0; d < kDmtpHeadDim; ++d) {
                ref_q[std::size_t(t) * kDmtpQDim + h * kDmtpHeadDim + d] =
                    to_f32(to_bf16(y[d]));
            }
        }
        const bf16* kv = row + 2 * kDmtpQDim;
        for (int h = 0; h < kDmtpKvHeads; ++h) {
            for (int d = 0; d < kDmtpHeadDim; ++d) src[d] = to_f32(kv[h * kDmtpHeadDim + d]);
            norm_rope_ref(src.data(), k_norm.data(), frontier + t, y);
            for (int d = 0; d < kDmtpHeadDim; ++d) {
                ref_k[std::size_t(t) * kDmtpKvDim + h * kDmtpHeadDim + d] =
                    to_f32(to_bf16(y[d]));
            }
        }
        for (int h = 0; h < kDmtpKvHeads; ++h) {
            for (int d = 0; d < kDmtpHeadDim; ++d) {
                ref_v[std::size_t(t) * kDmtpKvDim + h * kDmtpHeadDim + d] =
                    to_f32(kv[kDmtpKvDim + h * kDmtpHeadDim + d]);
            }
        }
    }
    check_close("dmtp_qk_norm_rope Q (16 heads, norm+RoPE)",
                widen(download<bf16>(d_q, q_elems)), ref_q, 1e-3f, 0.02f);
    check_close("dmtp_qk_norm_rope K (2 heads, norm+RoPE)",
                widen(download<bf16>(d_k, kv_elems)), ref_k, 1e-3f, 0.02f);
    check_close("dmtp_qk_norm_rope V (exact copy)", widen(download<bf16>(d_v, kv_elems)), ref_v,
                0.0f, 0.0f);
}

// ---------------------------------------------------------------------------------------------
// dmtp_attention: split-K GQA + sigmoid gate, both the tensor-core launcher and the CUDA-core
// reference launcher against a CPU FP64 oracle.

struct CacheView {
    bool fp8                = false;
    const bf16* k_bf16      = nullptr;
    const bf16* v_bf16      = nullptr;
    const unsigned char* k_fp8 = nullptr;
    const unsigned char* v_fp8 = nullptr;
    const float* scales     = nullptr;  // [slots][4]: k0 k1 v0 v1

    float ctx_k(int slot, int kvh, int d) const {
        const std::size_t idx = std::size_t(slot) * kDmtpKvDim + kvh * kDmtpHeadDim + d;
        if (!fp8) return to_f32(k_bf16[idx]);
        __nv_fp8_e4m3 q;
        q.__x = k_fp8[idx];
        return float(q) * scales[std::size_t(slot) * 4 + kvh];
    }
    float ctx_v(int slot, int kvh, int d) const {
        const std::size_t idx = std::size_t(slot) * kDmtpKvDim + kvh * kDmtpHeadDim + d;
        if (!fp8) return to_f32(v_bf16[idx]);
        __nv_fp8_e4m3 q;
        q.__x = v_fp8[idx];
        return float(q) * scales[std::size_t(slot) * 4 + 2 + kvh];
    }
};

std::vector<float> attention_oracle(const std::vector<bf16>& q, const std::vector<bf16>& kb,
                                    const std::vector<bf16>& vb, const std::vector<bf16>& qkvg,
                                    const CacheView& cv, int32_t B, int32_t frontier,
                                    int32_t lookback, int32_t cache_mask) {
    constexpr int kHeads = kDmtpQHeads / kDmtpKvHeads;
    const double scale   = 0.0625;  // 1 / sqrt(kDmtpHeadDim)
    std::vector<float> ref(std::size_t(B) * kDmtpQDim, 0.0f);
    std::vector<float> keys, vals;
    std::vector<double> scores;
    std::vector<double> acc(kDmtpHeadDim, 0.0);

    for (int32_t j = 0; j < B; ++j) {
        const int32_t lo_j   = lookback < 0 ? 0 : std::max<int32_t>(0, frontier + j - lookback);
        const int32_t n_ctx  = frontier - lo_j;
        const int32_t n_keys = n_ctx + B;
        keys.assign(std::size_t(n_keys) * kDmtpHeadDim, 0.0f);
        vals.assign(std::size_t(n_keys) * kDmtpHeadDim, 0.0f);
        scores.assign(std::size_t(n_keys), 0.0);
        for (int kvh = 0; kvh < kDmtpKvHeads; ++kvh) {
            for (int i = 0; i < n_keys; ++i) {
                const int32_t p = i < n_ctx ? lo_j + i : frontier + (i - n_ctx);
                for (int d = 0; d < kDmtpHeadDim; ++d) {
                    float k, v;
                    if (p < frontier) {
                        const int slot = p & cache_mask;
                        k                = cv.ctx_k(slot, kvh, d);
                        v                = cv.ctx_v(slot, kvh, d);
                    } else {
                        const int b = p - frontier;
                        const std::size_t off =
                            std::size_t(b) * kDmtpKvDim + kvh * kDmtpHeadDim + d;
                        k = to_f32(kb[off]);
                        v = to_f32(vb[off]);
                    }
                    keys[std::size_t(i) * kDmtpHeadDim + d] = k;
                    vals[std::size_t(i) * kDmtpHeadDim + d] = v;
                }
            }
            for (int h = 0; h < kHeads; ++h) {
                const int hq = kvh * kHeads + h;
                const bf16* qrow =
                    q.data() + (std::size_t(j) * kDmtpQHeads + hq) * kDmtpHeadDim;
                double mx = -1e300;
                for (int i = 0; i < n_keys; ++i) {
                    const float* krow = keys.data() + std::size_t(i) * kDmtpHeadDim;
                    double dot        = 0.0;
                    for (int d = 0; d < kDmtpHeadDim; ++d) {
                        dot += double(to_f32(qrow[d])) * double(krow[d]);
                    }
                    scores[std::size_t(i)] = dot * scale;
                    mx                     = std::max(mx, scores[std::size_t(i)]);
                }
                std::fill(acc.begin(), acc.end(), 0.0);
                double sum = 0.0;
                for (int i = 0; i < n_keys; ++i) {
                    const double w = std::exp(scores[std::size_t(i)] - mx);
                    sum += w;
                    const float* vrow = vals.data() + std::size_t(i) * kDmtpHeadDim;
                    for (int d = 0; d < kDmtpHeadDim; ++d) acc[d] += w * double(vrow[d]);
                }
                const bf16* gate_row = qkvg.data() + std::size_t(j) * kDmtpQkvgRows + kDmtpQDim +
                                       std::size_t(hq) * kDmtpHeadDim;
                for (int d = 0; d < kDmtpHeadDim; ++d) {
                    const float attn  = static_cast<float>(acc[d] / sum);
                    const float a     = bf16_round_host(attn);
                    const float gate  = to_f32(gate_row[d]);
                    const float gated = a * (1.0f / (1.0f + std::exp(-gate)));
                    ref[(std::size_t(j) * kDmtpQHeads + hq) * kDmtpHeadDim + d] =
                        to_f32(to_bf16(gated));
                }
            }
        }
    }
    return ref;
}

void run_attention_case(const char* name, int32_t B, int32_t frontier, int32_t lookback,
                        int32_t cache_mask, int32_t splits, bool fp8, float atol, float rtol) {
    const int32_t slots = cache_mask + 1;
    std::mt19937 rng(61u + (fp8 ? 100u : 0u));
    std::normal_distribution<float> qdist(0.0f, 0.8f);
    std::normal_distribution<float> kvdist(0.0f, 1.0f);
    std::normal_distribution<float> gdist(0.0f, 0.5f);

    std::vector<bf16> q(std::size_t(B) * kDmtpQDim);
    for (auto& v : q) v = to_bf16(qdist(rng));
    std::vector<bf16> kb(std::size_t(B) * kDmtpKvDim), vb(std::size_t(B) * kDmtpKvDim);
    for (auto& v : kb) v = to_bf16(kvdist(rng));
    for (auto& v : vb) v = to_bf16(kvdist(rng));
    std::vector<bf16> qkvg(std::size_t(B) * kDmtpQkvgRows);
    for (auto& v : qkvg) v = to_bf16(gdist(rng));

    DeviceBuffer d_q(q.size() * sizeof(bf16));
    DeviceBuffer d_kb(kb.size() * sizeof(bf16));
    DeviceBuffer d_vb(vb.size() * sizeof(bf16));
    DeviceBuffer d_qkvg(qkvg.size() * sizeof(bf16));
    DeviceBuffer d_kc(std::size_t(slots) * kDmtpKvDim * sizeof(bf16));
    DeviceBuffer d_vc(std::size_t(slots) * kDmtpKvDim * sizeof(bf16));
    DeviceBuffer d_scales(std::size_t(slots) * 4 * sizeof(float));
    DeviceBuffer d_front(sizeof(int32_t));
    DeviceBuffer d_out(std::size_t(B) * kDmtpQDim * sizeof(bf16));
    DeviceBuffer d_ref(std::size_t(B) * kDmtpQDim * sizeof(bf16));
    DeviceBuffer d_ws(dmtp_attn_workspace_bytes());
    upload(d_q, q);
    upload(d_kb, kb);
    upload(d_vb, vb);
    upload(d_qkvg, qkvg);
    upload_one(d_front, frontier);

    std::vector<bf16> kc_bf, vc_bf;
    std::vector<unsigned char> kc_8, vc_8;
    std::vector<float> scales(std::size_t(slots) * 4, 0.0f);
    CacheView cv;
    if (!fp8) {
        kc_bf.resize(std::size_t(slots) * kDmtpKvDim);
        vc_bf.resize(kc_bf.size());
        for (auto& v : kc_bf) v = to_bf16(kvdist(rng));
        for (auto& v : vc_bf) v = to_bf16(kvdist(rng));
        upload(d_kc, kc_bf);
        upload(d_vc, vc_bf);
        cv.fp8    = false;
        cv.k_bf16 = kc_bf.data();
        cv.v_bf16 = vc_bf.data();
    } else {
        kc_8.resize(std::size_t(slots) * kDmtpKvDim);
        vc_8.resize(kc_8.size());
        for (auto& b : kc_8) {
            const __nv_fp8_e4m3 f(kvdist(rng));
            b = f.__x;
        }
        for (auto& b : vc_8) {
            const __nv_fp8_e4m3 f(kvdist(rng));
            b = f.__x;
        }
        for (std::size_t s = 0; s < scales.size(); ++s) {
            scales[s] = 0.8f + 0.4f * (static_cast<float>(rng() % 1000u) / 1000.0f);
        }
        CUDA_CHECK(cudaMemcpy(d_kc.p, kc_8.data(), kc_8.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vc.p, vc_8.data(), vc_8.size(), cudaMemcpyHostToDevice));
        upload(d_scales, scales);
        cv.fp8    = true;
        cv.k_fp8  = kc_8.data();
        cv.v_fp8  = vc_8.data();
        cv.scales = scales.data();
    }

    const float* cache_scales = fp8 ? static_cast<const float*>(d_scales.p) : nullptr;
    dmtp_attention(static_cast<const bf16*>(d_q.p), static_cast<const bf16*>(d_kb.p),
                   static_cast<const bf16*>(d_vb.p), static_cast<const bf16*>(d_kc.p),
                   static_cast<const bf16*>(d_vc.p), static_cast<const int32_t*>(d_front.p), B,
                   lookback, cache_mask, splits, static_cast<const bf16*>(d_qkvg.p),
                   static_cast<bf16*>(d_out.p), static_cast<float*>(d_ws.p), nullptr,
                   cache_scales);
    if (!fp8) {
        dmtp_attention_reference(static_cast<const bf16*>(d_q.p), static_cast<const bf16*>(d_kb.p),
                                 static_cast<const bf16*>(d_vb.p), static_cast<const bf16*>(d_kc.p),
                                 static_cast<const bf16*>(d_vc.p),
                                 static_cast<const int32_t*>(d_front.p), B, lookback, cache_mask,
                                 splits, static_cast<const bf16*>(d_qkvg.p),
                                 static_cast<bf16*>(d_ref.p), static_cast<float*>(d_ws.p), nullptr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto ref = attention_oracle(q, kb, vb, qkvg, cv, B, frontier, lookback, cache_mask);
    const auto got = widen(download<bf16>(d_out, std::size_t(B) * kDmtpQDim));
    check_close(name, got, ref, atol, rtol);
    if (!fp8) {
        const auto got_ref = widen(download<bf16>(d_ref, std::size_t(B) * kDmtpQDim));
        const std::string ref_name = std::string(name) + " [cuda-core reference]";
        check_close(ref_name.c_str(), got_ref, ref, atol, rtol);
    }
}

void test_dmtp_attention() {
    run_attention_case("dmtp_attention BF16 SWA (lookback=64, ring wrap, splits=5)", kDmtpBlock,
                       /*frontier=*/100, /*lookback=*/64, /*cache_mask=*/63, /*splits=*/5,
                       /*fp8=*/false, 6e-3f, 0.02f);
    run_attention_case("dmtp_attention BF16 full (lookback=-1, splits=3)", kDmtpBlock,
                       /*frontier=*/70, /*lookback=*/-1, /*cache_mask=*/63, /*splits=*/3,
                       /*fp8=*/false, 6e-3f, 0.02f);
    run_attention_case("dmtp_attention FP8 full (lookback=-1, splits=17>chunks)", kDmtpBlock,
                       /*frontier=*/70, /*lookback=*/-1, /*cache_mask=*/63, /*splits=*/17,
                       /*fp8=*/true, 6e-3f, 0.02f);
}

// ---------------------------------------------------------------------------------------------
// dmtp_conv_finish_combine: side-1 conv + BF16 round + clamp + hyper-connection combine.

void test_dmtp_conv_finish_combine() {
    constexpr int32_t B       = kDmtpBlock;
    constexpr int32_t H       = kDmtpHidden;
    constexpr int32_t kGroups = H / 16;
    std::mt19937 rng(73);
    // Small dyadic values keep every product and sum exact in FP32 and BF16 on host and device.
    const float big[]   = {-1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f};
    const float small[] = {-0.75f, -0.5f, -0.25f, 0.0f, 0.25f, 0.5f, 0.75f};
    std::uniform_int_distribution<int> pick_big(0, 6), pick_small(0, 6);

    std::vector<bf16> sub(std::size_t(B) * H), proj(std::size_t(B) * 512), base(4 * std::size_t(H));
    for (auto& v : sub) v = to_bf16(big[pick_big(rng)]);
    for (auto& v : proj) v = to_bf16(small[pick_small(rng)]);
    for (auto& v : base) v = to_bf16(small[pick_small(rng)]);
    std::vector<float> inj(std::size_t(B) * 4), s_init(std::size_t(B) * 4 * H);
    for (auto& v : inj) v = big[pick_big(rng)];
    for (auto& v : s_init) v = big[pick_big(rng)];

    DeviceBuffer d_sub(sub.size() * sizeof(bf16));
    DeviceBuffer d_proj(proj.size() * sizeof(bf16));
    DeviceBuffer d_base(base.size() * sizeof(bf16));
    DeviceBuffer d_inj(inj.size() * sizeof(float));
    DeviceBuffer d_S(s_init.size() * sizeof(float));
    upload(d_sub, sub);
    upload(d_proj, proj);
    upload(d_base, base);
    upload(d_inj, inj);

    const float clips[2] = {0.0f, 2.0f};
    for (float clip : clips) {
        upload(d_S, s_init);
        dmtp_conv_finish_combine(static_cast<const bf16*>(d_sub.p),
                                 static_cast<const bf16*>(d_proj.p),
                                 static_cast<const bf16*>(d_base.p),
                                 static_cast<const float*>(d_inj.p), clip, B,
                                 static_cast<float*>(d_S.p), nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto got = download<float>(d_S, s_init.size());
        std::vector<float> ref = s_init;
        std::size_t clamped    = 0;
        for (int t = 0; t < B; ++t) {
            for (int d = 0; d < H; ++d) {
                const int g = d / 16;
                float acc =
                    (to_f32(base[2 * std::size_t(H) + d]) +
                     to_f32(proj[std::size_t(t) * 512 + 2 * kGroups + g])) *
                    to_f32(sub[std::size_t(t) * H + d]);
                if (t >= 1) {
                    acc += (to_f32(base[3 * std::size_t(H) + d]) +
                            to_f32(proj[std::size_t(t) * 512 + 3 * kGroups + g])) *
                           to_f32(sub[std::size_t(t - 1) * H + d]);
                }
                float a = bf16_round_host(acc);
                if (clip > 0.0f) {
                    if (std::fabs(a) > clip) ++clamped;
                    a = std::fmin(std::fmax(a, -clip), clip);
                }
                for (int st = 0; st < dims::kStreams; ++st) {
                    ref[(std::size_t(t) * dims::kStreams + st) * H + d] +=
                        a * inj[std::size_t(t) * dims::kStreams + st];
                }
            }
        }
        if (clip > 0.0f && clamped == 0) {
            std::fprintf(stderr, "FAIL dmtp_conv_finish_combine: clamp path not exercised\n");
            std::exit(1);
        }
        char name[64];
        std::snprintf(name, sizeof(name), "dmtp_conv_finish_combine (clip=%.1f, clamped=%zu)", clip,
                      clamped);
        check_close(name, got, ref, 1e-5f, 1e-5f);
    }
}

// ---------------------------------------------------------------------------------------------
// mtp.cu: whole-row RMSNorm (BF16 and FP32 inputs) and the stream merge.

void test_rmsnorm_bf16() {
    std::mt19937 rng(81);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    {
        constexpr int32_t T = 8, n = dims::kHidden;
        std::vector<bf16> x(std::size_t(T) * n);
        for (auto& v : x) v = to_bf16(dist(rng));
        std::vector<float> mult(n);
        for (auto& m : mult) m = 1.0f + 0.1f * dist(rng);
        DeviceBuffer dx(x.size() * sizeof(bf16));
        DeviceBuffer dm(mult.size() * sizeof(float));
        DeviceBuffer dout(x.size() * sizeof(bf16));
        upload(dx, x);
        upload(dm, mult);
        rmsnorm_bf16(static_cast<const bf16*>(dx.p), T, n, static_cast<const float*>(dm.p),
                     static_cast<bf16*>(dout.p), nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto got = widen(download<bf16>(dout, x.size()));
        std::vector<float> ref(x.size(), 0.0f);
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int d = 0; d < n; ++d) {
                const double v = to_f32(x[std::size_t(t) * n + d]);
                ss += v * v;
            }
            const float r = 1.0f / std::sqrt(static_cast<float>(ss / n) + dims::kRmsEps);
            for (int d = 0; d < n; ++d) {
                ref[std::size_t(t) * n + d] =
                    to_f32(to_bf16(to_f32(x[std::size_t(t) * n + d]) * r * mult[d]));
            }
        }
        check_close("rmsnorm_bf16 (bf16 x, T=8, n=2048)", got, ref, 1e-3f, 0.02f);
    }
    {
        constexpr int32_t T = 4, n = dims::kStreamHidden;
        std::vector<float> x(std::size_t(T) * n);
        for (auto& v : x) v = dist(rng);
        std::vector<float> mult(n);
        for (auto& m : mult) m = 1.0f + 0.1f * dist(rng);
        DeviceBuffer dx(x.size() * sizeof(float));
        DeviceBuffer dm(mult.size() * sizeof(float));
        DeviceBuffer dout(std::size_t(T) * n * sizeof(bf16));
        upload(dx, x);
        upload(dm, mult);
        rmsnorm_bf16(static_cast<const float*>(dx.p), T, n, static_cast<const float*>(dm.p),
                     static_cast<bf16*>(dout.p), nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto got = widen(download<bf16>(dout, x.size()));
        std::vector<float> ref(x.size(), 0.0f);
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int d = 0; d < n; ++d) {
                const double v = x[std::size_t(t) * n + d];
                ss += v * v;
            }
            const float r = 1.0f / std::sqrt(static_cast<float>(ss / n) + dims::kRmsEps);
            for (int d = 0; d < n; ++d) {
                ref[std::size_t(t) * n + d] =
                    to_f32(to_bf16(x[std::size_t(t) * n + d] * r * mult[d]));
            }
        }
        check_close("rmsnorm_bf16 (float x, T=4, n=8192)", got, ref, 1e-3f, 0.02f);
    }
}

void test_mtp_merge_streams() {
    constexpr int32_t T = 8;
    std::mt19937 rng(91);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<bf16> h(std::size_t(T) * dims::kStreamHidden);
    std::vector<bf16> e(std::size_t(T) * dims::kHidden);
    for (auto& v : h) v = to_bf16(dist(rng));
    for (auto& v : e) v = to_bf16(dist(rng));

    DeviceBuffer d_h(h.size() * sizeof(bf16));
    DeviceBuffer d_e(e.size() * sizeof(bf16));
    DeviceBuffer d_x(std::size_t(T) * dims::kStreamHidden * sizeof(float));
    upload(d_h, h);
    upload(d_e, e);
    mtp_merge_streams(static_cast<const bf16*>(d_h.p), static_cast<const bf16*>(d_e.p), T,
                      static_cast<float*>(d_x.p), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto got = download<float>(d_x, std::size_t(T) * dims::kStreamHidden);
    std::vector<float> ref(got.size(), 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < dims::kStreams; ++s) {
            for (int d = 0; d < dims::kHidden; ++d) {
                const std::size_t hi =
                    std::size_t(t) * dims::kStreamHidden + std::size_t(s) * dims::kHidden + d;
                const std::size_t ei = std::size_t(t) * dims::kHidden + d;
                ref[hi] = bf16_round_host(to_f32(h[hi]) + to_f32(e[ei]));
            }
        }
    }
    check_close("mtp_merge_streams (T=8, 4x2048 streams)", got, ref, 0.0f, 0.0f);
}

// ---------------------------------------------------------------------------------------------
// mtp_round.cu: next-round transition.

void run_round_case(const char* name, int32_t k, const std::vector<int32_t>& verify_ids,
                    int32_t next_anchor, int32_t accepted, int32_t frontier, int32_t remaining,
                    int32_t licensed, int32_t max_context) {
    const int steps = std::max(k - 1, 1);
    DeviceBuffer d_verify(std::size_t(k + 1) * sizeof(int32_t));
    DeviceBuffer d_anchor(4), d_accepted(4), d_frontier(4), d_remaining(4), d_licensed(4);
    DeviceBuffer d_align(std::size_t(k + 1) * sizeof(int32_t));
    DeviceBuffer d_extent(4);
    DeviceBuffer d_pos(std::size_t(steps) * sizeof(int32_t));
    DeviceBuffer d_valid(std::size_t(steps) * sizeof(int32_t));
    upload_n(d_verify, verify_ids.data(), verify_ids.size());
    upload_one(d_anchor, next_anchor);
    upload_one(d_accepted, accepted);
    upload_one(d_frontier, frontier);
    upload_one(d_remaining, remaining);
    upload_one(d_licensed, licensed);
    d_align.fill(0);
    d_extent.fill(0);
    d_pos.fill(0);
    d_valid.fill(0);

    mtp_prepare_next_round(
        static_cast<const int32_t*>(d_verify.p), k, static_cast<const int32_t*>(d_anchor.p),
        static_cast<const int32_t*>(d_accepted.p), static_cast<const int32_t*>(d_frontier.p),
        static_cast<const int32_t*>(d_remaining.p), static_cast<const int32_t*>(d_licensed.p),
        max_context, static_cast<int32_t*>(d_align.p), static_cast<int32_t*>(d_extent.p),
        static_cast<int32_t*>(d_pos.p), static_cast<int32_t*>(d_valid.p), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto got_align = download<int32_t>(d_align, std::size_t(k + 1));
    const int32_t got_extent   = download_one<int32_t>(d_extent);
    const auto got_pos         = download<int32_t>(d_pos, std::size_t(steps));
    const auto got_valid       = download<int32_t>(d_valid, std::size_t(steps));

    const int a = accepted < 0 ? 0 : (accepted > k ? k : accepted);
    std::vector<int32_t> ref_align(std::size_t(k + 1));
    for (int j = 0; j <= k; ++j) {
        ref_align[std::size_t(j)] =
            j < a ? verify_ids[std::size_t(j + 1)] : next_anchor;
    }
    const int rem            = remaining - licensed;
    const int budget_extent  = rem > 1 ? rem - 1 : 0;
    const int context_extent = max_context - frontier - 1;
    int next = budget_extent < context_extent ? budget_extent : context_extent;
    next     = next < 0 ? 0 : (next > k ? k : next);
    std::vector<int32_t> ref_pos(std::size_t(steps), 0);
    std::vector<int32_t> ref_valid(std::size_t(steps), 0);
    for (int s = 0; s < steps; ++s) {
        ref_pos[std::size_t(s)]   = frontier + s;
        ref_valid[std::size_t(s)] = (s + 1 < next) ? 1 : 0;
    }
    if (got_extent != next) {
        std::fprintf(stderr, "FAIL %s: next_extent=%d ref=%d\n", name, got_extent, next);
        std::exit(1);
    }
    for (int j = 0; j <= k; ++j) {
        if (got_align[std::size_t(j)] != ref_align[std::size_t(j)]) {
            std::fprintf(stderr, "FAIL %s: alignment_ids[%d]=%d ref=%d\n", name, j,
                         got_align[std::size_t(j)], ref_align[std::size_t(j)]);
            std::exit(1);
        }
    }
    for (int s = 0; s < steps; ++s) {
        if (got_pos[std::size_t(s)] != ref_pos[std::size_t(s)] ||
            got_valid[std::size_t(s)] != ref_valid[std::size_t(s)]) {
            std::fprintf(stderr, "FAIL %s: ar[%d]=(%d,%d) ref=(%d,%d)\n", name, s,
                         got_pos[std::size_t(s)], got_valid[std::size_t(s)],
                         ref_pos[std::size_t(s)], ref_valid[std::size_t(s)]);
            std::exit(1);
        }
    }
    std::printf("PASS %s\n", name);
}

void test_mtp_prepare_next_round() {
    run_round_case("mtp_prepare_next_round k=7 accept 3 budget-limited", /*k=*/7,
                   {10, 11, 12, 13, 14, 15, 16, 17}, /*next_anchor=*/999, /*accepted=*/3,
                   /*frontier=*/120, /*remaining=*/64, /*licensed=*/4, /*max_context=*/8192);
    run_round_case("mtp_prepare_next_round k=7 accept all context-limited", /*k=*/7,
                   {200, 201, 202, 203, 204, 205, 206, 207}, /*next_anchor=*/555, /*accepted=*/7,
                   /*frontier=*/8188, /*remaining=*/64, /*licensed=*/2, /*max_context=*/8192);
    run_round_case("mtp_prepare_next_round k=7 clamped accepted=0", /*k=*/7,
                   {30, 31, 32, 33, 34, 35, 36, 37}, /*next_anchor=*/44, /*accepted=*/-2,
                   /*frontier=*/10, /*remaining=*/5, /*licensed=*/4, /*max_context=*/8192);
    run_round_case("mtp_prepare_next_round k=7 accepted>k remaining<licensed", /*k=*/7,
                   {70, 71, 72, 73, 74, 75, 76, 77}, /*next_anchor=*/88, /*accepted=*/10,
                   /*frontier=*/500, /*remaining=*/2, /*licensed=*/5, /*max_context=*/8192);
    run_round_case("mtp_prepare_next_round k=1 single step", /*k=*/1, {400, 401},
                   /*next_anchor=*/402, /*accepted=*/0, /*frontier=*/3, /*remaining=*/10,
                   /*licensed=*/1, /*max_context=*/8192);

    bool threw = false;
    try {
        mtp_prepare_next_round(nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 8192,
                               nullptr, nullptr, nullptr, nullptr, nullptr);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) {
        std::fprintf(stderr, "FAIL mtp_prepare_next_round: k=0 did not throw\n");
        std::exit(1);
    }
    std::printf("PASS mtp_prepare_next_round argument validation (k=0 throws)\n");
}

}  // namespace

int main() {
    test_dmtp_ctx_kv_write_bf16();
    test_dmtp_ctx_kv_write_fp8();
    test_dmtp_t1_select();
    test_dmtp_embed_block();
    test_dmtp_qk_norm_rope();
    test_dmtp_attention();
    test_dmtp_conv_finish_combine();
    test_rmsnorm_bf16();
    test_mtp_merge_streams();
    test_mtp_prepare_next_round();
    std::printf("ALL DMTP + MTP KERNEL UNIT TESTS PASSED\n");
    return 0;
}
