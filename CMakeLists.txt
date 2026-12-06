# Modified for qwengine from cinference:CMakeLists.txt @ 383e5db. See NOTICE.
cmake_minimum_required(VERSION 3.28)

# qwengine targets NVIDIA Blackwell GPUs: sm_120a (RTX 5090) and sm_121a (DGX Spark / GB10).
# Set and validate the architecture before CUDA compiler detection.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(_qwengine_default_arch 120a)
  find_program(_qwengine_nvidia_smi nvidia-smi)
  if(_qwengine_nvidia_smi)
    execute_process(
      COMMAND "${_qwengine_nvidia_smi}" --query-gpu=compute_cap --format=csv,noheader
      OUTPUT_VARIABLE _qwengine_gpu_cap
      RESULT_VARIABLE _qwengine_smi_rc
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(_qwengine_smi_rc EQUAL 0)
      string(REGEX REPLACE "\n.*" "" _qwengine_gpu_cap "${_qwengine_gpu_cap}")
      string(STRIP "${_qwengine_gpu_cap}" _qwengine_gpu_cap)
      if(_qwengine_gpu_cap STREQUAL "12.1")
        set(_qwengine_default_arch 121a)
      elseif(_qwengine_gpu_cap STREQUAL "12.0")
        set(_qwengine_default_arch 120a)
      endif()
    endif()
  endif()
  set(CMAKE_CUDA_ARCHITECTURES "${_qwengine_default_arch}" CACHE STRING "CUDA architectures to build")
endif()
foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
  if(NOT _arch STREQUAL "120a" AND NOT _arch STREQUAL "121a")
    message(FATAL_ERROR
      "qwengine supports only CMAKE_CUDA_ARCHITECTURES in {120a, 121a}; got "
      "'${CMAKE_CUDA_ARCHITECTURES}'")
  endif()
endforeach()

project(qwengine LANGUAGES C CXX CUDA)

option(QWENGINE_BUILD_TESTS "Build qwengine tests" OFF)
option(QWENGINE_BUILD_BENCH "Build qwengine-bench" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS qwengine_link=1)
  set(CMAKE_JOB_POOL_LINK qwengine_link)
endif()

include(cmake/Dependencies.cmake)

add_subdirectory(src)
add_subdirectory(apps)
if(QWENGINE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
