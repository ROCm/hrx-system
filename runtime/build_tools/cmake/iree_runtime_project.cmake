# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

list(APPEND CMAKE_MODULE_PATH
  "${CMAKE_CURRENT_LIST_DIR}/../../../build_tools/amdgpu"
  "${CMAKE_CURRENT_LIST_DIR}"
)

option(IREE_BUILD_TESTS "Build IREE runtime unit tests and CTS targets." ON)
option(IREE_BUILD_BENCHMARKS "Build IREE runtime benchmarks." ON)

set(IREE_BUILD_SAMPLES OFF CACHE BOOL "" FORCE)
set(IREE_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(IREE_BUILD_PYTHON_BINDINGS OFF CACHE BOOL "" FORCE)

option(IREE_ENABLE_RUNTIME_TRACING "Enables instrumented runtime tracing." OFF)
set(IREE_TRACING_PROVIDER_DEFAULT "tracy" CACHE STRING
  "Default tracing implementation.")
set(IREE_TRACING_PROVIDER ${IREE_TRACING_PROVIDER_DEFAULT} CACHE STRING
  "Chooses which built-in tracing implementation is used when tracing is enabled.")
set(IREE_TRACING_PROVIDER_H "" CACHE STRING
  "Header file for custom tracing providers.")
set(IREE_TRACING_MODE_DEFAULT "2" CACHE STRING
  "Default tracing feature/verbosity mode. See iree/base/tracing.h for more.")
set(IREE_TRACING_MODE ${IREE_TRACING_MODE_DEFAULT} CACHE STRING
  "Tracing feature/verbosity mode. See iree/base/tracing.h for more.")

option(IREE_SYNCHRONIZATION_DISABLE_UNSAFE
  "Disables synchronization primitives for single-threaded bare-metal targets only."
  OFF)
option(IREE_ENABLE_POSIX "Builds IREE with POSIX support." ON)
option(IREE_ENABLE_LIBBACKTRACE
  "Enables libbacktrace for Linux stack traces." OFF)

option(IREE_NET_RDMA
  "Build native RDMA resource and registration support." OFF)
if(IREE_NET_RDMA AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "IREE_NET_RDMA requires Linux rdma-core")
endif()

set(IREE_CODEC_HOST OFF)
if(CMAKE_SYSTEM_NAME MATCHES "^(Linux|Darwin|Windows)$")
  set(IREE_CODEC_HOST ON)
endif()
set(_IREE_CODEC_IMAGE_FORMATS png jpeg gif webp)
set(_IREE_CODEC_AUDIO_FORMATS wav mp3 flac)
# Leave implied selections out of the cache so they follow project selection
# on reconfigure. An explicitly empty list selects only the built-in formats.
if(IREE_CODEC_HOST AND _IREE_CODEC_DEFAULTS)
  if(NOT DEFINED IREE_CODEC_IMAGE_CODECS)
    set(IREE_CODEC_IMAGE_CODECS ${_IREE_CODEC_IMAGE_FORMATS})
  endif()
  if(NOT DEFINED IREE_CODEC_AUDIO_CODECS)
    set(IREE_CODEC_AUDIO_CODECS ${_IREE_CODEC_AUDIO_FORMATS})
  endif()
endif()
if((IREE_CODEC_IMAGE_CODECS OR IREE_CODEC_AUDIO_CODECS) AND NOT IREE_CODEC_HOST)
  message(FATAL_ERROR
    "Optional runtime codecs require Linux, macOS, or Windows. Set IREE_CODEC_IMAGE_CODECS= and IREE_CODEC_AUDIO_CODECS= to retain built-in formats.")
endif()
foreach(_codec IN LISTS IREE_CODEC_IMAGE_CODECS)
  if(NOT _codec IN_LIST _IREE_CODEC_IMAGE_FORMATS)
    message(FATAL_ERROR "Unknown runtime image codec: ${_codec}")
  endif()
endforeach()
foreach(_codec IN LISTS IREE_CODEC_AUDIO_CODECS)
  if(NOT _codec IN_LIST _IREE_CODEC_AUDIO_FORMATS)
    message(FATAL_ERROR "Unknown runtime audio codec: ${_codec}")
  endif()
endforeach()
foreach(_codec IN LISTS _IREE_CODEC_IMAGE_FORMATS)
  string(TOUPPER "${_codec}" _codec_upper)
  set(IREE_CODEC_IMAGE_CODEC_${_codec_upper} OFF)
  if(_codec IN_LIST IREE_CODEC_IMAGE_CODECS)
    set(IREE_CODEC_IMAGE_CODEC_${_codec_upper} ON)
  endif()
endforeach()
set(IREE_CODEC_AUDIO_DECODING OFF)
foreach(_codec IN LISTS _IREE_CODEC_AUDIO_FORMATS)
  string(TOUPPER "${_codec}" _codec_upper)
  set(IREE_CODEC_AUDIO_CODEC_${_codec_upper} OFF)
  if(_codec IN_LIST IREE_CODEC_AUDIO_CODECS)
    set(IREE_CODEC_AUDIO_CODEC_${_codec_upper} ON)
    set(IREE_CODEC_AUDIO_DECODING ON)
  endif()
endforeach()

set(IREE_ALLOCATOR_SYSTEM "libc" CACHE STRING
  "System allocator implementation: libc, mimalloc, or custom.")
set_property(CACHE IREE_ALLOCATOR_SYSTEM PROPERTY STRINGS libc mimalloc custom)
if(NOT IREE_ALLOCATOR_SYSTEM MATCHES "^(libc|mimalloc|custom)$")
  message(FATAL_ERROR
    "Unknown IREE_ALLOCATOR_SYSTEM='${IREE_ALLOCATOR_SYSTEM}'. "
    "Expected libc, mimalloc, or custom.")
endif()
set(IREE_RUNTIME_OPTIMIZATION_PROFILE "" CACHE STRING
  "Runtime optimization profile to apply. One of '', 'lto', 'size'.")
set(IREE_LTO_MODE "full" CACHE STRING
  "LTO type, 'thin' or 'full'. Only consulted on clang-like compilers.")
option(IREE_ENABLE_RUNTIME_COVERAGE
  "Enable LLVM code coverage of the runtime." OFF)
set(IREE_RUNTIME_COVERAGE_OBJECTS "" CACHE STRING
  "Archives, objects, or binaries to use as coverage data sources.")
set_property(GLOBAL PROPERTY IREE_RUNTIME_COVERAGE_TARGETS "")

set(IREE_HOST_BIN_DIR "" CACHE PATH
  "Path to directory containing IREE host tools to use instead of building them.")

set(IREE_EXTERNAL_HAL_DRIVERS "" CACHE STRING
  "Semicolon-separated external HAL driver modules to compose into the runtime.")
set(IREE_HAL_EXECUTABLE_LOADER_EXTRA_DEPS "" CACHE STRING "")

option(IREE_HAL_DRIVER_DEFAULTS
  "Default value for opt-in runtime HAL drivers." OFF)
if(NOT DEFINED IREE_HAL_DRIVER_TASK_DEFAULT)
  set(IREE_HAL_DRIVER_TASK_DEFAULT ${IREE_TARGET_HAS_THREADS})
endif()
if(NOT DEFINED IREE_HAL_DRIVER_VULKAN_DEFAULT)
  set(IREE_HAL_DRIVER_VULKAN_DEFAULT ${IREE_HAL_DRIVER_DEFAULTS})
endif()
if(NOT DEFINED IREE_HAL_DRIVER_WEBGPU_DEFAULT)
  set(IREE_HAL_DRIVER_WEBGPU_DEFAULT ${IREE_HAL_DRIVER_DEFAULTS})
endif()
option(IREE_HAL_DRIVER_TASK
  "Enables the task runtime HAL driver."
  ${IREE_HAL_DRIVER_TASK_DEFAULT})
if(IREE_HAL_DRIVER_TASK AND NOT IREE_TARGET_HAS_THREADS)
  message(FATAL_ERROR
    "IREE_HAL_DRIVER_TASK requires native thread creation support")
endif()
option(IREE_HAL_DRIVER_VULKAN
  "Enables the Vulkan runtime HAL driver."
  ${IREE_HAL_DRIVER_VULKAN_DEFAULT})
option(IREE_HAL_DRIVER_WEBGPU
  "Enables the WebGPU runtime HAL driver."
  ${IREE_HAL_DRIVER_WEBGPU_DEFAULT})
option(IREE_HAL_DRIVER_AMD
  "Default value for the native libamdf AMD GPU and XDNA HAL engines." ON)
option(IREE_HAL_DRIVER_AMD_GPU
  "Enables the native AMD GPU HAL (amdgpu, rdna, and cdna)."
  ${IREE_HAL_DRIVER_AMD})
option(IREE_HAL_DRIVER_AMD_XDNA
  "Enables the native AMD XDNA HAL (xdna)."
  ${IREE_HAL_DRIVER_AMD})

option(IREE_HAL_EXECUTABLE_LOADER_DEFAULTS
  "Sets the default value for all runtime HAL executable loaders." ON)
set(IREE_HAL_EXECUTABLE_LOADER_EMBEDDED_ELF_DEFAULT
  ${IREE_HAL_EXECUTABLE_LOADER_DEFAULTS})
set(IREE_HAL_EXECUTABLE_LOADER_SYSTEM_LIBRARY_DEFAULT
  ${IREE_HAL_EXECUTABLE_LOADER_DEFAULTS})
option(IREE_HAL_EXECUTABLE_LOADER_EMBEDDED_ELF
  "Enables the embedded dynamic library loader for the task HAL driver."
  ${IREE_HAL_EXECUTABLE_LOADER_EMBEDDED_ELF_DEFAULT})
option(IREE_HAL_EXECUTABLE_LOADER_SYSTEM_LIBRARY
  "Enables the system dynamic library loader for the task HAL driver."
  ${IREE_HAL_EXECUTABLE_LOADER_SYSTEM_LIBRARY_DEFAULT})

set(IREE_HAL_AMD_GPU_TARGETS
  "gfx9-generic;gfx90a;gfx9-4-generic;gfx10-1-generic;gfx10-3-generic;gfx11-generic;gfx12-generic"
  CACHE STRING
  "AMD GPU target selectors supported by the libamdf-backed runtime build.")

include(binary)
include(selectors)
include(iree_cli_test)
include(iree_external_hal_driver)
include(iree_runtime_amdgpu_toolchain)
include(iree_runtime_hal_cts_testdata)
include(iree_runtime_hal_cts_test_suite)
include(iree_wasm_library)
include(iree_runtime_tracing)

function(iree_runtime_configure_project)
  if(IREE_CODEC_AUDIO_DECODING)
    iree_configure_miniaudio()
  endif()
  if(IREE_CODEC_IMAGE_CODEC_PNG)
    iree_configure_libpng()
  endif()
  if(IREE_CODEC_IMAGE_CODEC_JPEG)
    iree_configure_libjpeg_turbo()
  endif()
  if(IREE_CODEC_IMAGE_CODEC_GIF)
    iree_configure_giflib()
  endif()
  if(IREE_CODEC_IMAGE_CODEC_WEBP)
    iree_configure_libwebp()
  endif()
  if((IREE_HAL_DRIVER_AMD_GPU OR IREE_HAL_DRIVER_AMD_XDNA) AND NOT AMDF_BUILD)
    message(FATAL_ERROR "The native AMD HAL engines require AMDF_BUILD")
  endif()
  iree_runtime_configure_amdgpu_toolchain()
  if(IREE_ENABLE_RUNTIME_TRACING AND IREE_TRACING_MODE GREATER 0 AND
      IREE_TRACING_PROVIDER STREQUAL "tracy")
    include("${IREE_SOURCE_DIR}/build_tools/third_party/tracy_client/tracy_client.cmake")
  endif()
endfunction()
