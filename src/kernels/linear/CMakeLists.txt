# Dense FP8-row and BF16 projections with fused epilogues (see linear.h).
add_library(qwengine_kernels_linear STATIC
  linear_fp8.cpp
  linear_bf16.cu
  quantize.cu
  fp8/fp8_a8.cu
  fp8/shapes/n12288_k2048.cu
  fp8/shapes/n9216_k2048.cu
  fp8/shapes/n2048_k4096.cu
  fp8/shapes/n1024_k2048.cu
  fp8/shapes/n2048_k512.cu
  fp8/shapes/n256_k8192.cu
  fp8/shapes/n8192_k256.cu
  fp8/shapes/n8192_k2048.cu
  fp8/shapes/n2048_k2048.cu
  fp8/shapes/n248320_k2048.cu
  fp8/shapes/n32768_k2048.cu
  fp8/shapes/n512_k2048.cu
  fp8/shapes/n2560_k2048.cu
  fp8/shapes/n12288_k2048_swiglu.cu
  fp8/shapes/n2048_k6144.cu
  fp8/shapes/n2048_k10240.cu
  fp8/shapes/n1024_k2048_store.cu
  fp8/shapes/n2048_k4096_store.cu
  fp8/shapes/n2048_k512_store.cu
)
qwengine_cuda_target(qwengine_kernels_linear)
qwengine_internal_includes(qwengine_kernels_linear)
target_link_libraries(qwengine_kernels_linear PUBLIC qwengine_core CUDA::cublasLt)
