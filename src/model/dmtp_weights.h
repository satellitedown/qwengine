#pragma once

// Device-resident weights of a DMTP draft checkpoint (Piggy12/Qwen4-35B-A3B-dmtp): a 5-layer
// hyper-connection DFlash2 block (D = 256, output gate, non-causal) fed by target taps
// [0, 10, 20, 30, 39] plus a rank-256 T1 conditioner on the native MTP head hidden.
//   - Linear projections (fc, HC down/up, conv projections, fused q|gate|k|v, o, gate|up, down):
//     FP8-E4M3 row-scaled, quantized on GPU at load.
//   - Zero-centered norms (hc_norm, hidden_norm, q/k norm): FP32 (1 + w). Conditioner norm: FP32 w.
//   - HC inject, conv base kernels, conditioner GEMVs, selector projection + codebooks: BF16.

#include "core/arena.h"
#include "kernels/dflash/dmtp.h"
#include "model/weights.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>

namespace qwengine::model {

struct DmtpConvWeights {
    const __nv_bfloat16* base_kernel = nullptr;  // BF16 [2 side][2 tap][2048]
    Fp8Weight kernel_projection;                 // [512, 2048]
};

struct DmtpLayerWeights {
    GrWeights attn_hc;
    GrWeights mlp_hc;
    DmtpConvWeights attention_conv;
    DmtpConvWeights mlp_conv;
    Fp8Weight qkvg;       // [9216, 2048] = q [4096] | output_gate [4096] | k [512] | v [512]
    Fp8Weight kv;         // [1024, 2048] zero-copy view of qkvg rows 8192..9215
    F32Weight q_norm;     // [256], 1 + w
    F32Weight k_norm;     // [256], 1 + w
    Fp8Weight o_proj;     // [2048, 4096]
    Fp8Weight gate_up;    // [1024, 2048] = gate [512] | up [512]
    Fp8Weight down_proj;  // [2048, 512]
};

struct DmtpConditionerWeights {
    F32Weight norm;   // [2048], plain w (not zero-centered)
    Bf16Weight down;  // [256, 2048]
    Bf16Weight proj;  // [2048, 256]
};

struct DmtpSelectorWeights {
    Bf16Weight hidden_projection;                          // [256, 2048]
    const __nv_bfloat16* predecessor_codebook = nullptr;  // BF16 [248320, 256]
    const __nv_bfloat16* successor_codebook   = nullptr;  // BF16 [248320, 256]
};

class DmtpWeights {
public:
    // True when `dir` holds a DMTP checkpoint (config dflash_config.use_hc and a T1 conditioner).
    static bool is_dmtp_dir(const std::filesystem::path& dir);
    static DmtpWeights load(const std::filesystem::path& dir, cudaStream_t stream);

    DmtpWeights()                                  = default;
    DmtpWeights(DmtpWeights&&) noexcept            = default;
    DmtpWeights& operator=(DmtpWeights&&) noexcept = default;

    [[nodiscard]] bool loaded() const noexcept { return fc_.codes != nullptr; }
    [[nodiscard]] const Fp8Weight& fc() const noexcept { return fc_; }
    [[nodiscard]] const F32Weight& hidden_norm() const noexcept { return hidden_norm_; }
    [[nodiscard]] const MixerWeights& hc_mixer() const noexcept { return hc_mixer_; }
    [[nodiscard]] const DmtpLayerWeights& layer(int i) const { return layers_.at(std::size_t(i)); }
    [[nodiscard]] const DmtpConditionerWeights& conditioner() const noexcept { return cond_; }
    [[nodiscard]] const DmtpSelectorWeights& selector() const noexcept { return selector_; }
    [[nodiscard]] std::uint64_t vram_bytes() const noexcept { return fp8_.bytes + misc_.bytes; }

    // Tap slot 0..3 when main decoder layer `l` reads the completed stream of target layer
    // 0 / 10 / 20 / 30 (l = 1, 11, 21, 31); -1 otherwise. Tap 4 (layer 39) is the final mixer.
    [[nodiscard]] static std::int32_t tap_slot_for_layer(std::int32_t l) noexcept {
        switch (l) {
        case 1: return 0;
        case 11: return 1;
        case 21: return 2;
        case 31: return 3;
        default: return -1;
        }
    }

private:
    DeviceBuffer fp8_;
    DeviceBuffer misc_;
    Fp8Weight fc_;
    F32Weight hidden_norm_;
    MixerWeights hc_mixer_;
    std::array<DmtpLayerWeights, kernels::kDmtpLayers> layers_{};
    DmtpConditionerWeights cond_;
    DmtpSelectorWeights selector_;
};

}  // namespace qwengine::model
