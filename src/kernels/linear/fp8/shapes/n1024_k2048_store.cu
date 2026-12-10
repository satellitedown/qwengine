// [1024,2048] BF16-store projection (DMTP draft context K|V per layer); schedules in k2048_store.cuh.
#include "kernels/linear/fp8/shapes/k2048_store.cuh"
namespace qwengine::kernels::detail {
const Fp8ShapeEntry kFp8N1024K2048Store{1024, 2048, k2048_store::kKind,
                                        k2048_store::launch_a16<1024>,
                                        k2048_store::launch_a8<1024, 32>, kFp8AutoNeverA8};
} // namespace qwengine::kernels::detail
