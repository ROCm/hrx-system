# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

include_guard(GLOBAL)

# Product tools can serve as build tools when their static compiler has all
# requested representations. A shared tool links the runtime that embeds the
# output and would introduce a cycle. Cross builds supply IREE_HOST_BIN_DIR.
function(_loom_amdgpu_host_tools out_link out_compile)
  set(_use_product ${LOOM_ARTIFACT_AMDGPU_ELF})
  foreach(_processor IN LISTS ARGN)
    string(TOUPPER "${_LOOM_AMDGPU_DESCRIPTOR_SET_CAPABILITY_BY_TARGET_${_processor}}"
      _capability)
    if(NOT LOOM_ARCH_AMDGPU_${_capability})
      set(_use_product FALSE)
    endif()
  endforeach()
  if(IREE_HOST_BIN_DIR OR CMAKE_CROSSCOMPILING OR
      (_use_product AND NOT LOOM_LINK_SHARED_TOOLS))
    _loom_host_tool(_link loom-link)
    _loom_host_tool(_compile loom-compile)
  else()
    # A separate cache keeps this compiler out of the installed products.
    # One native build serves all images requiring the same host profiles.
    string(SHA256 _key "${ARGN}")
    string(SUBSTRING "${_key}" 0 12 _key)
    set(_project "loom_host_${_key}")
    set(_directory "${IREE_BINARY_DIR}/${_project}")
    set(_link "${_directory}/bin/loom-link${CMAKE_EXECUTABLE_SUFFIX}")
    set(_compile "${_directory}/bin/loom-compile${CMAKE_EXECUTABLE_SUFFIX}")
    if(NOT TARGET "${_project}")
      include(ExternalProject)
      set(_options)
      foreach(_option IN ITEMS
          CMAKE_C_COMPILER CMAKE_CXX_COMPILER CMAKE_ASM_COMPILER
          CMAKE_AR CMAKE_RANLIB CMAKE_LINKER CMAKE_RC_COMPILER CMAKE_MT
          CMAKE_MAKE_PROGRAM CMAKE_TOOLCHAIN_FILE
          CMAKE_C_COMPILER_LAUNCHER CMAKE_CXX_COMPILER_LAUNCHER
          CMAKE_PREFIX_PATH Python3_EXECUTABLE
          IREE_DEPENDENCY_MODE IREE_ROCM_DEPENDENCY_MODE IREE_ROCM_PATH)
        if(DEFINED ${_option})
          string(REPLACE ";" "|" _value "${${_option}}")
          list(APPEND _options "-D${_option}=${_value}")
        endif()
      endforeach()
      list(JOIN ARGN "|" _targets)
      ExternalProject_Add("${_project}"
        SOURCE_DIR "${IREE_SOURCE_DIR}"
        BINARY_DIR "${_directory}"
        EXCLUDE_FROM_ALL TRUE
        DOWNLOAD_COMMAND ""
        UPDATE_COMMAND ""
        INSTALL_COMMAND ""
        LIST_SEPARATOR "|"
        CMAKE_ARGS ${_options}
          -DCMAKE_BUILD_TYPE=Release
          "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE=${_directory}/bin"
          -DIREE_BUILD_TESTS=OFF -DIREE_BUILD_BENCHMARKS=OFF
          -DIREE_HAL_DRIVER_DEFAULTS=OFF -DIREE_HAL_DRIVER_AMD=OFF
          -DAMDF_BUILD=OFF -DLIBHRX_BUILD=OFF
          -DIREE_CODEC_IMAGE_CODECS= -DIREE_CODEC_AUDIO_CODECS=
          # CMake configures the entire Loom graph. The GPU preset includes
          # the VM compiler needed by the model host even in a tools build.
          -DLOOM_BUILD=ON -DLOOM_TARGET_ALL_AMD_GPU=ON
          -DLOOM_MEDIA_IMAGE_INPUT=OFF
          "-DLOOM_ARCH_AMDGPU_TARGETS=${_targets}"
        BUILD_COMMAND "${CMAKE_COMMAND}" --build <BINARY_DIR> --config Release
          --target loom_tools_loom-link_loom-link loom_tools_loom-compile_loom-compile
        # The nested build graph owns compiler sources and incremental rebuilds.
        BUILD_ALWAYS TRUE
        BUILD_BYPRODUCTS "${_link}" "${_compile}"
      )
      foreach(_tool IN ITEMS link compile)
        add_executable("${_project}_${_tool}" IMPORTED GLOBAL)
        set_target_properties("${_project}_${_tool}" PROPERTIES
          IMPORTED_LOCATION "${_${_tool}}")
        add_dependencies("${_project}_${_tool}" "${_project}")
      endforeach()
    endif()
    set(_link "$<TARGET_FILE:${_project}_link>")
    set(_compile "$<TARGET_FILE:${_project}_compile>")
  endif()
  set(${out_link} "${_link}" PARENT_SCOPE)
  set(${out_compile} "${_compile}" PARENT_SCOPE)
endfunction()
