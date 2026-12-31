add_executable(test_nvfp4_moe test_nvfp4_moe.cu)
qwengine_cuda_target(test_nvfp4_moe)
qwengine_oracle_target(test_nvfp4_moe)
qwengine_internal_includes(test_nvfp4_moe)
target_link_libraries(test_nvfp4_moe PRIVATE
  qwengine_kernels_moe
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)
add_test(NAME nvfp4_moe COMMAND test_nvfp4_moe)

add_executable(test_ple_and_kernels test_ple_and_kernels.cu)
qwengine_cuda_target(test_ple_and_kernels)
qwengine_oracle_target(test_ple_and_kernels)
qwengine_internal_includes(test_ple_and_kernels)
target_link_libraries(test_ple_and_kernels PRIVATE
  qwengine_kernels_qsa
  qwengine_kernels_ple
  qwengine_kernels_gr
  qwengine_kernels_gdn
  qwengine_kernels_head
  qwengine_kernels_linear
  qwengine_io
  qwengine_core
  CUDA::cudart)
add_test(NAME ple_and_kernels COMMAND test_ple_and_kernels)

add_executable(test_text_and_spec test_text_and_spec.cpp)
qwengine_internal_includes(test_text_and_spec)
target_link_libraries(test_text_and_spec PRIVATE
  qwengine_text
  qwengine_speculation
  qwengine_serve_protocol)
add_test(NAME text_and_spec COMMAND test_text_and_spec)

add_executable(test_tool_call_recovery test_tool_call_recovery.cpp)
qwengine_internal_includes(test_tool_call_recovery)
target_link_libraries(test_tool_call_recovery PRIVATE
  qwengine_text
  qwengine_serve_protocol)
add_test(NAME tool_call_recovery COMMAND test_tool_call_recovery)

add_executable(test_interactive_fast_lane test_interactive_fast_lane.cpp)
qwengine_internal_includes(test_interactive_fast_lane)
target_link_libraries(test_interactive_fast_lane PRIVATE
  qwengine_text
  qwengine_serve_protocol)
add_test(NAME interactive_fast_lane COMMAND test_interactive_fast_lane)

add_executable(test_dflash2 test_dflash2.cu)
qwengine_cuda_target(test_dflash2)
qwengine_oracle_target(test_dflash2)
qwengine_internal_includes(test_dflash2)
target_link_libraries(test_dflash2 PRIVATE
  qwengine_kernels_dflash
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)
add_test(NAME dflash2 COMMAND test_dflash2)

add_executable(test_loop test_loop.cu)
qwengine_cuda_target(test_loop)
qwengine_oracle_target(test_loop)
qwengine_internal_includes(test_loop)
target_link_libraries(test_loop PRIVATE
  qwengine_model
  qwengine_kernels_loop
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)
add_test(NAME loop COMMAND test_loop)

add_executable(test_draft_shape test_draft_shape.cu)
qwengine_cuda_target(test_draft_shape)
qwengine_oracle_target(test_draft_shape)
qwengine_internal_includes(test_draft_shape)
target_link_libraries(test_draft_shape PRIVATE
  qwengine_core
  CUDA::cudart)
add_test(NAME draft_shape COMMAND test_draft_shape)

add_executable(test_kv_k4v4 test_kv_k4v4.cu)
qwengine_cuda_target(test_kv_k4v4)
qwengine_oracle_target(test_kv_k4v4)
qwengine_internal_includes(test_kv_k4v4)
target_link_libraries(test_kv_k4v4 PRIVATE
  qwengine_model
  qwengine_kernels_qsa
  qwengine_core
  CUDA::cudart)
add_test(NAME kv_k4v4 COMMAND test_kv_k4v4)

add_executable(test_kv_disk_cache test_kv_disk_cache.cpp)
qwengine_internal_includes(test_kv_disk_cache)
target_link_libraries(test_kv_disk_cache PRIVATE
  qwengine_engine
  qwengine_core
  CUDA::cudart)
add_test(NAME kv_disk_cache COMMAND test_kv_disk_cache)

add_executable(test_vision test_vision.cu)
qwengine_cuda_target(test_vision)
qwengine_oracle_target(test_vision)
qwengine_internal_includes(test_vision)
target_link_libraries(test_vision PRIVATE
  qwengine_kernels_vision
  qwengine_kernels_qsa
  qwengine_text
  qwengine_serve_protocol
  qwengine_core
  CUDA::cudart)
add_test(NAME vision COMMAND test_vision)

add_executable(test_batching test_batching.cu)
qwengine_cuda_target(test_batching)
qwengine_oracle_target(test_batching)
qwengine_internal_includes(test_batching)
target_link_libraries(test_batching PRIVATE
  qwengine_model
  qwengine_kernels_qsa
  qwengine_kernels_ple
  qwengine_kernels_gdn
  qwengine_core
  CUDA::cudart)
add_test(NAME batching COMMAND test_batching)

add_executable(test_dmtp test_dmtp.cu)
qwengine_cuda_target(test_dmtp)
qwengine_oracle_target(test_dmtp)
qwengine_internal_includes(test_dmtp)
target_link_libraries(test_dmtp PRIVATE
  qwengine_kernels_dflash
  qwengine_kernels_mtp
  qwengine_kernels_head
  qwengine_core
  CUDA::cudart)
add_test(NAME dmtp COMMAND test_dmtp)

add_executable(test_safetensors test_safetensors.cpp)
qwengine_internal_includes(test_safetensors)
target_link_libraries(test_safetensors PRIVATE
  qwengine_core
  CUDA::cudart)
add_test(NAME safetensors COMMAND test_safetensors)

add_executable(test_cli_options test_cli_options.cpp)
qwengine_internal_includes(test_cli_options)
target_link_libraries(test_cli_options PRIVATE
  qwengine_cli_options
  qwengine_bench_support)
add_test(NAME cli_options COMMAND test_cli_options)

add_executable(test_http_server test_http_server.cpp)
qwengine_internal_includes(test_http_server)
target_link_libraries(test_http_server PRIVATE
  qwengine_serve_protocol)
add_test(NAME http_server COMMAND test_http_server)

# CPU-only tests run freely in parallel. GPU tests share one resource lock so ctest -j never runs
# several GPU workloads at once and exhausts device memory on 24 GB cards.
set(_qw_cpu_tests text_and_spec tool_call_recovery interactive_fast_lane kv_disk_cache
  safetensors cli_options http_server)
set_tests_properties(${_qw_cpu_tests} PROPERTIES LABELS "cpu")
foreach(_qw_gpu_test nvfp4_moe ple_and_kernels dflash2 loop draft_shape kv_k4v4 vision batching
  dmtp)
  set_tests_properties(${_qw_gpu_test} PROPERTIES LABELS "gpu" RESOURCE_LOCK gpu)
endforeach()
