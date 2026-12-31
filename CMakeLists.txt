# Modified for qwengine from cinference:CMakeLists.txt @ 383e5db. See NOTICE.
cmake_minimum_required(VERSION 3.28)

# Validate CMAKE_CUDA_ARCHITECTURES before CUDA compiler detection.
# Supported targets: Ampere (80, 86 / RTX 3090), Ada (89 / RTX 4090), Hopper (90),
# Blackwell (100, 100a, 120, 120a / RTX 5090, 121, 121a / DGX Spark GB10), optional -real/-virtual
# suffixes, or semicolon-separated multi-arch lists (e.g. "86;89;120a").
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(_qw_default_arch 120a)
  find_program(_qw_nvidia_smi nvidia-smi)
  if(_qw_nvidia_smi)
    execute_process(
      COMMAND "${_qw_nvidia_smi}" --query-gpu=compute_cap --format=csv,noheader
      OUTPUT_VARIABLE _qw_gpu_cap
      RESULT_VARIABLE _qw_smi_rc
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(_qw_smi_rc EQUAL 0)
      string(REGEX REPLACE "\n.*" "" _qw_gpu_cap "${_qw_gpu_cap}")
      string(STRIP "${_qw_gpu_cap}" _qw_gpu_cap)
      if(_qw_gpu_cap STREQUAL "8.0")
        set(_qw_default_arch 80)
      elseif(_qw_gpu_cap STREQUAL "8.6")
        set(_qw_default_arch 86)
      elseif(_qw_gpu_cap STREQUAL "8.9")
        set(_qw_default_arch 89)
      elseif(_qw_gpu_cap STREQUAL "9.0")
        set(_qw_default_arch 90)
      elseif(_qw_gpu_cap STREQUAL "10.0")
        set(_qw_default_arch 100)
      elseif(_qw_gpu_cap STREQUAL "12.0")
        set(_qw_default_arch 120a)
      elseif(_qw_gpu_cap STREQUAL "12.1")
        set(_qw_default_arch 121a)
      else()
        message(WARNING
          "nvidia-smi reported unsupported compute capability '${_qw_gpu_cap}'; defaulting to 120a. "
          "Set CMAKE_CUDA_ARCHITECTURES explicitly.")
      endif()
    endif()
  endif()
  message(STATUS "qwengine: auto-selected CMAKE_CUDA_ARCHITECTURES=${_qw_default_arch}")
  set(CMAKE_CUDA_ARCHITECTURES "${_qw_default_arch}" CACHE STRING "CUDA architectures to build")
endif()

set(_qw_enable_sm90 0)
set(_qw_has_pre_sm90 0)
set(_qw_enable_fp8_mma 0)
foreach(_qw_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
  if(NOT _qw_arch MATCHES "^(80|86|89|90|90a|100|100a|120|120a|121|121a)(-(real|virtual))?$")
    message(FATAL_ERROR
      "Unsupported CMAKE_CUDA_ARCHITECTURES entry '${_qw_arch}' in '${CMAKE_CUDA_ARCHITECTURES}'. "
      "Supported architectures: 80, 86, 89, 90, 90a, 100, 100a, 120, 120a, 121, 121a (with optional -real/-virtual).")
  endif()
  string(REGEX REPLACE "^([0-9]+).*$" "\\1" _qw_arch_num "${_qw_arch}")
  if(_qw_arch_num GREATER_EQUAL 90)
    set(_qw_enable_sm90 1)
  else()
    set(_qw_has_pre_sm90 1)
  endif()
  if(_qw_arch_num GREATER_EQUAL 89)
    set(_qw_enable_fp8_mma 1)
  endif()
endforeach()

project(qwengine LANGUAGES C CXX CUDA)

add_compile_definitions(
  QWENGINE_ENABLE_SM90_FEATURES=${_qw_enable_sm90}
  QWENGINE_HAS_PRE_SM90=${_qw_has_pre_sm90}
  QWENGINE_ENABLE_FP8_MMA=${_qw_enable_fp8_mma}
)

option(QWENGINE_BUILD_TESTS "Build qwengine tests" OFF)
option(QWENGINE_BUILD_BENCH "Build qwengine-bench" ON)
option(QWENGINE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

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

# First-party warnings. Third-party targets are added by Dependencies.cmake above, so options set
# here reach only the project's own sources.
if(MSVC)
  add_compile_options(
    $<$<COMPILE_LANGUAGE:C,CXX>:/W4>
    "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xcompiler=/W4>")
  if(QWENGINE_WARNINGS_AS_ERRORS)
    add_compile_options(
      $<$<COMPILE_LANGUAGE:C,CXX>:/WX>
      "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xcompiler=/WX>")
  endif()
else()
  add_compile_options(
    $<$<COMPILE_LANGUAGE:C,CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:C,CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
  if(QWENGINE_WARNINGS_AS_ERRORS)
    add_compile_options(
      $<$<COMPILE_LANGUAGE:C,CXX>:-Werror>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror>)
  endif()
endif()

add_subdirectory(src)
add_subdirectory(apps)
if(QWENGINE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
