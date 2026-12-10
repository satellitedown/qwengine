#include "model/dmtp_weights.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwengine::model {
namespace {

using nlohmann::json;
namespace k = qwengine::kernels;

constexpr std::uint64_t kAlign = 256;
constexpr std::uint64_t align_up(std::uint64_t v) { return (v + kAlign - 1) & ~(kAlign - 1); }

json read_config(const std::filesystem::path& dir) {
    std::ifstream in(dir / "config.json");
    if (!in) throw std::runtime_error("dmtp: cannot open " + (dir / "config.json").string());
    return json::parse(in);
}

void check_config(const json& j) {
    const json& dc = j.at("dflash_config");
    auto expect = [](std::int64_t got, std::int64_t want, const char* name) {
        if (got != want) {
            throw std::runtime_error(std::string("dmtp: ") + name + " is " + std::to_string(got) +
                                     ", qwengine requires " + std::to_string(want));
        }
    };
    expect(j.at("hidden_size").get<std::int64_t>(), k::kDmtpHidden, "hidden_size");
    expect(j.at("num_hidden_layers").get<std::int64_t>(), k::kDmtpLayers, "num_hidden_layers");
    expect(j.at("intermediate_size").get<std::int64_t>(), k::kDmtpInter, "intermediate_size");
    expect(j.at("num_attention_heads").get<std::int64_t>(), k::kDmtpQHeads, "num_attention_heads");
    expect(j.at("num_key_value_heads").get<std::int64_t>(), k::kDmtpKvHeads, "num_key_value_heads");
    expect(j.at("head_dim").get<std::int64_t>(), k::kDmtpHeadDim, "head_dim");
    expect(j.at("sliding_window").get<std::int64_t>(), k::kDmtpRing + 1, "sliding_window");
    expect(dc.at("block_size").get<std::int64_t>(), k::kDmtpBlock, "block_size");
    expect(dc.at("mask_token_id").get<std::int64_t>(), k::kDmtpMaskBase, "mask_token_id");
    expect(dc.value("hc_count", 0), dims::kStreams, "hc_count");
    if (std::abs(j.value("rope_theta", 0.0) - 1e7) > 1.0) throw std::runtime_error("dmtp: rope_theta must be 1e7");
    if (std::abs(j.value("rms_norm_eps", 0.0) - 1e-6) > 1e-9) throw std::runtime_error("dmtp: rms_norm_eps must be 1e-6");
    const auto tids = dc.at("target_layer_ids").get<std::vector<std::int32_t>>();
    if (tids != std::vector<std::int32_t>{0, 10, 20, 30, 39}) {
        throw std::runtime_error("dmtp: target_layer_ids must be [0, 10, 20, 30, 39]");
    }
    const auto types = j.at("layer_types").get<std::vector<std::string>>();
    for (int l = 0; l < k::kDmtpLayers; ++l) {
        const std::string want = l + 1 < k::kDmtpLayers ? "sliding_attention" : "full_attention";
        if (types.at(std::size_t(l)) != want) throw std::runtime_error("dmtp: layer_types must be 4 sliding + 1 full");
    }
    if (j.value("is_causal", true)) throw std::runtime_error("dmtp: the draft must be non-causal");
}

enum class Kind { Fp8, Bf16Ptr, Bf16Mat, F32, F32OnePlus };

struct PlanItem {
    Kind kind;
    std::int32_t n = 0;
    std::int32_t k = 0;
    std::vector<std::string> srcs;
    bool hc_up_permute       = false;
    std::uint64_t off        = 0;
    std::uint64_t scale_off  = 0;
    void* dst                = nullptr;
};

void read_bf16_concat(const SafetensorsModel& model, const std::vector<std::string>& srcs,
                      std::int64_t expect_elems, std::uint16_t* dst) {
    std::int64_t done = 0;
    for (const auto& name : srcs) {
        const auto ref = model.at(name);
        if (ref->dtype != "BF16") throw std::runtime_error("dmtp: expected BF16 for " + name);
        const std::int64_t elems = ref->numel();
        if (done + elems > expect_elems) throw std::runtime_error("dmtp: size overflow reading " + name);
        ref.file->read(*ref.tensor, dst + done);
        done += elems;
    }
    if (done != expect_elems) throw std::runtime_error("dmtp: element count mismatch for " + srcs.front());
}

float bf16_bits_to_f32(std::uint16_t b) {
    const std::uint32_t u = std::uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// HC input_mix_weight_up [4 * 2048, 256] (stream-major row s * 2048 + d) -> dim-major d * 4 + s.
void permute_hc_up(std::vector<std::uint16_t>& w) {
    std::vector<std::uint16_t> out(w.size());
    for (int s = 0; s < dims::kStreams; ++s) {
        for (int d = 0; d < dims::kHidden; ++d) {
            std::memcpy(out.data() + (std::size_t(d) * dims::kStreams + std::size_t(s)) * dims::kGrLowRank,
                        w.data() + (std::size_t(s) * dims::kHidden + std::size_t(d)) * dims::kGrLowRank,
                        std::size_t(dims::kGrLowRank) * sizeof(std::uint16_t));
        }
    }
    w.swap(out);
}

}  // namespace

bool DmtpWeights::is_dmtp_dir(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::exists(dir / "config.json", ec)) return false;
    const json j = read_config(dir);
    if (!j.contains("dflash_config") || !j.at("dflash_config").value("use_hc", false)) return false;
    return SafetensorsModel(dir).contains("mtp_prefix_conditioner.proj.weight");
}

DmtpWeights DmtpWeights::load(const std::filesystem::path& dir, cudaStream_t stream) {
    const auto t0 = std::chrono::steady_clock::now();
    check_config(read_config(dir));
    SafetensorsModel sf(dir);
    DmtpWeights w;

    std::vector<PlanItem> plan;
    std::uint64_t fp8_cur = 0, misc_cur = 0;
    auto take = [](std::uint64_t& cur, std::uint64_t bytes) {
        const std::uint64_t off = align_up(cur);
        cur                     = off + bytes;
        return off;
    };
    auto add_fp8 = [&](Fp8Weight* dst, std::int32_t n, std::int32_t kk, std::vector<std::string> srcs,
                       bool permute = false) {
        PlanItem it{Kind::Fp8, n, kk, std::move(srcs)};
        it.hc_up_permute = permute;
        it.off           = take(fp8_cur, std::uint64_t(n) * std::uint64_t(kk));
        it.scale_off     = take(fp8_cur, std::uint64_t(n) * sizeof(__nv_bfloat16));
        it.dst           = dst;
        plan.push_back(std::move(it));
    };
    auto add_bf16 = [&](Kind kind, void* dst, std::int32_t n, std::int32_t kk, std::string src) {
        PlanItem it{kind, n, kk, {std::move(src)}};
        it.off = take(misc_cur, std::uint64_t(n) * std::uint64_t(kk) * sizeof(__nv_bfloat16));
        it.dst = dst;
        plan.push_back(std::move(it));
    };
    auto add_f32 = [&](F32Weight* dst, std::int32_t n, std::string src, bool one_plus) {
        PlanItem it{one_plus ? Kind::F32OnePlus : Kind::F32, n, 1, {std::move(src)}};
        it.off = take(misc_cur, std::uint64_t(n) * sizeof(float));
        it.dst = dst;
        plan.push_back(std::move(it));
    };
    auto add_gr = [&](GrWeights& g, const std::string& p, bool inject) {
        add_f32(&g.hc_norm, dims::kStreamHidden, p + ".hc_norm.weight", true);
        add_fp8(&g.down, dims::kGrLowRank, dims::kStreamHidden, {p + ".input_mix_weight_down.weight"});
        add_fp8(&g.up, dims::kStreamHidden, dims::kGrLowRankPadded, {p + ".input_mix_weight_up.weight"}, true);
        if (inject) {
            add_bf16(Kind::Bf16Mat, &g.inject, dims::kStreams, dims::kStreamHidden,
                     p + ".block_inject_weight.weight");
        }
    };

    constexpr std::int32_t H = k::kDmtpHidden;
    add_fp8(&w.fc_, H, k::kDmtpTaps * H, {"fc.weight"});
    add_f32(&w.hidden_norm_, H, "hidden_norm.weight", true);
    add_f32(&w.hc_mixer_.hc_norm, dims::kStreamHidden, "hc_mixer.hc_norm.weight", true);
    add_fp8(&w.hc_mixer_.down, dims::kGrLowRank, dims::kStreamHidden, {"hc_mixer.input_mix_weight_down.weight"});
    add_fp8(&w.hc_mixer_.up, dims::kStreamHidden, dims::kGrLowRankPadded,
            {"hc_mixer.input_mix_weight_up.weight"}, true);
    for (int l = 0; l < k::kDmtpLayers; ++l) {
        DmtpLayerWeights& L = w.layers_[std::size_t(l)];
        const std::string p = "layers." + std::to_string(l) + ".";
        add_gr(L.attn_hc, p + "attn_hc", true);
        add_gr(L.mlp_hc, p + "mlp_hc", true);
        add_bf16(Kind::Bf16Ptr, &L.attention_conv.base_kernel, 4, H, p + "attention_conv.base_kernel");
        add_fp8(&L.attention_conv.kernel_projection, 512, H, {p + "attention_conv.kernel_projection.weight"});
        add_bf16(Kind::Bf16Ptr, &L.mlp_conv.base_kernel, 4, H, p + "mlp_conv.base_kernel");
        add_fp8(&L.mlp_conv.kernel_projection, 512, H, {p + "mlp_conv.kernel_projection.weight"});
        add_fp8(&L.qkvg, k::kDmtpQkvgRows, H,
                {p + "self_attn.q_proj.weight", p + "self_attn.output_gate_proj.weight",
                 p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"});
        add_f32(&L.q_norm, k::kDmtpHeadDim, p + "self_attn.q_norm.weight", true);
        add_f32(&L.k_norm, k::kDmtpHeadDim, p + "self_attn.k_norm.weight", true);
        add_fp8(&L.o_proj, H, k::kDmtpQDim, {p + "self_attn.o_proj.weight"});
        add_fp8(&L.gate_up, 2 * k::kDmtpInter, H, {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"});
        add_fp8(&L.down_proj, H, k::kDmtpInter, {p + "mlp.down_proj.weight"});
    }
    add_f32(&w.cond_.norm, H, "mtp_prefix_conditioner.norm.weight", false);
    add_bf16(Kind::Bf16Mat, &w.cond_.down, 256, H, "mtp_prefix_conditioner.down_proj.weight");
    add_bf16(Kind::Bf16Mat, &w.cond_.proj, H, 256, "mtp_prefix_conditioner.proj.weight");
    add_bf16(Kind::Bf16Mat, &w.selector_.hidden_projection, 256, H, "candidate_selector.hidden_projection.weight");
    add_bf16(Kind::Bf16Ptr, &w.selector_.predecessor_codebook, dims::kVocab, 256,
             "candidate_selector.predecessor_codebook");
    add_bf16(Kind::Bf16Ptr, &w.selector_.successor_codebook, dims::kVocab, 256,
             "candidate_selector.successor_codebook");

    w.fp8_  = DeviceBuffer(align_up(fp8_cur));
    w.misc_ = DeviceBuffer(align_up(misc_cur));
    auto* fp8_base  = static_cast<std::uint8_t*>(w.fp8_.p);
    auto* misc_base = static_cast<std::uint8_t*>(w.misc_.p);

    std::size_t max_elems = 0;
    for (const auto& it : plan) max_elems = std::max(max_elems, std::size_t(it.n) * std::size_t(it.k));
    DeviceBuffer d_stage(max_elems * sizeof(std::uint16_t));
    std::vector<std::uint16_t> host;
    std::vector<float> host_f32;

    for (const auto& it : plan) {
        const std::int64_t elems = std::int64_t(it.n) * it.k;
        host.resize(std::size_t(elems));
        read_bf16_concat(sf, it.srcs, elems, host.data());
        const std::size_t bytes = std::size_t(elems) * sizeof(std::uint16_t);
        switch (it.kind) {
        case Kind::Fp8: {
            if (it.hc_up_permute) permute_hc_up(host);
            CUDA_CHECK(cudaMemcpyAsync(d_stage.p, host.data(), bytes, cudaMemcpyHostToDevice, stream));
            auto* codes  = fp8_base + it.off;
            auto* scales = reinterpret_cast<__nv_bfloat16*>(fp8_base + it.scale_off);
            k::quantize_bf16_to_fp8_row(static_cast<const __nv_bfloat16*>(d_stage.p), it.n, it.k, codes,
                                        scales, stream);
            auto* dst = static_cast<Fp8Weight*>(it.dst);
            *dst      = Fp8Weight{codes, scales, nullptr, it.n, it.k};
            break;
        }
        case Kind::Bf16Ptr:
        case Kind::Bf16Mat: {
            auto* d = reinterpret_cast<__nv_bfloat16*>(misc_base + it.off);
            CUDA_CHECK(cudaMemcpyAsync(d, host.data(), bytes, cudaMemcpyHostToDevice, stream));
            if (it.kind == Kind::Bf16Ptr) {
                *static_cast<const __nv_bfloat16**>(it.dst) = d;
            } else {
                *static_cast<Bf16Weight*>(it.dst) = Bf16Weight{d, it.n, it.k};
            }
            break;
        }
        case Kind::F32:
        case Kind::F32OnePlus: {
            const float bias = it.kind == Kind::F32OnePlus ? 1.0f : 0.0f;
            host_f32.resize(std::size_t(it.n));
            for (std::int32_t i = 0; i < it.n; ++i) host_f32[std::size_t(i)] = bias + bf16_bits_to_f32(host[std::size_t(i)]);
            auto* d = reinterpret_cast<float*>(misc_base + it.off);
            CUDA_CHECK(cudaMemcpyAsync(d, host_f32.data(), std::size_t(it.n) * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
            *static_cast<F32Weight*>(it.dst) = F32Weight{d, it.n};
            break;
        }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    for (auto& L : w.layers_) {
        const std::size_t row0 = std::size_t(2 * k::kDmtpQDim);
        L.kv = Fp8Weight{L.qkvg.codes + row0 * std::size_t(H), L.qkvg.scales + row0, nullptr,
                         2 * k::kDmtpKvDim, H};
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("loaded DMTP ({}) in {:.2f}s: {:.1f} MiB VRAM (fp8 {:.1f} + bf16/f32 {:.1f})",
                 dir.filename().string(), secs, double(w.vram_bytes()) / double(1 << 20),
                 double(w.fp8_.bytes) / double(1 << 20), double(w.misc_.bytes) / double(1 << 20));
    return w;
}

}  // namespace qwengine::model
