// [512,2048] BF16-store projection (DFlash2 conv kernel_projection & context kv_proj).
// Narrow N=512: 2 rows/CTA (RowWarps=1, RowsPerWarp=2) x KSplit=4 -> 256 CTAs (128 threads, 1 phase)
// saturating all 170 SMs on RTX 5090 instead of 32-CTA Tile8.
#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"

namespace qwengine::kernels::detail {
namespace {
using Geometry       = Fp8Geometry<512, 2048>;
constexpr auto kKind = LinearEpilogue::StoreBf16;

using Gemv = Fp8GemvSchedule<1, 2, 16, 1, Fp8CodeCache::Default, 1, 4, 4>;
using C2   = Fp8SimtSchedule<1, 2, 16, 2, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 4>;
using C4   = Fp8SimtSchedule<1, 2, 16, 4, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 4>;
using C8   = Fp8SimtSchedule<1, 2, 16, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 4>;
using Tile16 = Fp8A16KSplitSchedule<8, 16, 2>;
using Tile32 = Fp8A16KSplitSchedule<4, 32, 2, Fp8A16KSplitCache::Default,
                                    Fp8A16KSplitCache::Streaming,
                                    Fp8A16KSplitActivationStage::ActiveOnly, 2>;
using Tile64 = Fp8A16KSplitSchedule<4, 64, 2, Fp8A16KSplitCache::Default,
                                    Fp8A16KSplitCache::Streaming,
                                    Fp8A16KSplitActivationStage::ActiveOnly, 1>;

Fp8LaunchFn select_a16(std::int32_t tokens) {
    if (tokens == 1) return launch_fp8_gemv<Geometry, kKind, Gemv>;
    if (tokens <= 2) return launch_fp8_simt<Geometry, kKind, 2, C2>;
    if (tokens <= 4) return launch_fp8_simt<Geometry, kKind, 4, C4>;
    if (tokens <= 8) return launch_fp8_simt<Geometry, kKind, 8, C8>;
    if (tokens <= 16) return launch_fp8_ksplit<Geometry, kKind, 16, Tile16>;
    if (tokens <= 32) return launch_fp8_ksplit<Geometry, kKind, 32, Tile32>;
    return launch_fp8_ksplit<Geometry, kKind, 64, Tile64>;
}

void launch_a16(const Fp8Call& call) {
    if (call.tokens <= 64) return select_a16(call.tokens)(call);
    launch_fp8_a16_narrow<Geometry, kKind, launch_fp8_a16_chunks<64, select_a16, Geometry>>(call);
}
} // namespace

const Fp8ShapeEntry kFp8N512K2048{
    512, 2048, kKind, launch_a16,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 128, Fp8A8DefaultSchedule>, 32};
} // namespace qwengine::kernels::detail
