# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

include_guard(GLOBAL)

# Product tools can serve as build tools when their static compiler has all
# requested representations. A shared tool links the runtime that embeds the
# output and would introduce a cycle. Cross builds supply IREE_HOST_BIN_DIR.
function(_loom_kernel_host_tools out_link out_compile amdgpu_targets spirv)
  set(_use_product TRUE)
  if((amdgpu_targets AND NOT LOOM_ARTIFACT_AMDGPU_ELF) OR
      (spirv AND NOT LOOM_ARTIFACT_SPIRV_BINARY))
    set(_use_product FALSE)
  endif()
  foreach(_processor IN LISTS amdgpu_targets)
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
    # Collect the capabilities of all embedded images before configuring one
    # private compiler. Independent consumers need no knowledge of each other.
    if(NOT TARGET loom_host_link)
      add_executable(loom_host_link IMPORTED GLOBAL)
      add_executable(loom_host_compile IMPORTED GLOBAL)
      cmake_language(DEFER DIRECTORY "${IREE_SOURCE_DIR}" CALL _loom_build_host_tools)
    endif()
    if(amdgpu_targets)
      set_property(TARGET loom_host_compile APPEND PROPERTY
        LOOM_HOST_AMDGPU_TARGETS ${amdgpu_targets})
    endif()
    if(spirv)
      set_property(TARGET loom_host_compile PROPERTY LOOM_HOST_SPIRV ON)
    endif()
    set(_link "$<TARGET_FILE:loom_host_link>")
    set(_compile "$<TARGET_FILE:loom_host_compile>")
  endif()
  set(${out_link} "${_link}" PARENT_SCOPE)
  set(${out_compile} "${_compile}" PARENT_SCOPE)
endfunction()

function(_loom_build_host_tools)
  include(ExternalProject)
  get_property(_processors TARGET loom_host_compile PROPERTY LOOM_HOST_AMDGPU_TARGETS)
  get_property(_spirv TARGET loom_host_compile PROPERTY LOOM_HOST_SPIRV)
  set(_amdgpu OFF)
  if(_processors)
    set(_amdgpu ON)
    list(REMOVE_DUPLICATES _processors)
  endif()
  list(JOIN _processors "|" _targets)
  set(_directory "${IREE_BINARY_DIR}/loom_host")
  set(_link "${_directory}/bin/loom-link${CMAKE_EXECUTABLE_SUFFIX}")
  set(_compile "${_directory}/bin/loom-compile${CMAKE_EXECUTABLE_SUFFIX}")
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
  ExternalProject_Add(loom_host_tools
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
      -DIREE_HAL_DRIVER_VULKAN=OFF -DAMDF_BUILD=OFF -DLIBHRX_BUILD=OFF
      -DIREE_CODEC_IMAGE_CODECS= -DIREE_CODEC_AUDIO_CODECS=
      # Each preset includes the VM compiler required by the Loom model host.
      -DLOOM_BUILD=ON -DLOOM_MEDIA_IMAGE_INPUT=OFF
      "-DLOOM_TARGET_ALL_SPIRV=${_spirv}"
      "-DLOOM_TARGET_ALL_AMD_GPU=${_amdgpu}"
      "-DLOOM_ARCH_AMDGPU_TARGETS=${_targets}"
    BUILD_COMMAND "${CMAKE_COMMAND}" --build <BINARY_DIR> --config Release
      --target loom_tools_loom-link_loom-link loom_tools_loom-compile_loom-compile
    # The nested build graph owns compiler sources and incremental rebuilds.
    BUILD_ALWAYS TRUE
    BUILD_BYPRODUCTS "${_link}" "${_compile}"
  )
  foreach(_tool IN ITEMS link compile)
    set_target_properties("loom_host_${_tool}" PROPERTIES
      IMPORTED_LOCATION "${_${_tool}}")
    add_dependencies("loom_host_${_tool}" loom_host_tools)
  endforeach()
endfunction()
