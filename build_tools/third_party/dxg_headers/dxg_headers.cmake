# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

include(iree_third_party_helpers)

# Locates an installed header directory when package discovery is permitted.
# Explicit cache paths take precedence over the sysroot search so a build can
# name an unpackaged header distribution without changing the dependency mode.
function(_iree_dxg_find_system_headers out_var cache_var header doc)
  cmake_parse_arguments(PARSE_ARGV 4 _ARGS "" "" "PATH_SUFFIXES")
  set(${out_var} "" PARENT_SCOPE)
  iree_dependency_package_discovery_allowed(_package_discovery_allowed)
  if(NOT _package_discovery_allowed)
    return()
  endif()
  set(_suffix_args)
  if(_ARGS_PATH_SUFFIXES)
    set(_suffix_args PATH_SUFFIXES ${_ARGS_PATH_SUFFIXES})
  endif()
  find_path(${cache_var} NAMES "${header}" ${_suffix_args} DOC "${doc}")
  mark_as_advanced(${cache_var})
  if(${cache_var})
    set(${out_var} "${${cache_var}}" PARENT_SCOPE)
  endif()
endfunction()

# Declares the public headers used by the Linux DXG transport. Package mode
# uses the DirectX-Headers WSL stubs and libdxg headers installed in the target
# sysroot (or named by IREE_DIRECTX_WSL_STUBS_INCLUDE_DIR and
# IREE_LIBDXG_INCLUDE_DIR); pinned mode fetches the locked revisions.
function(iree_configure_amdf_dxg_headers)
  if(TARGET iree::third_party::amdf_dxg_headers)
    return()
  endif()
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR
     NOT IREE_ARCH STREQUAL "x86_64")
    message(FATAL_ERROR
      "Linux DXG headers are available only for x86-64 Linux")
  endif()

  _iree_dxg_find_system_headers(_wsl_stubs_include_dir
    IREE_DIRECTX_WSL_STUBS_INCLUDE_DIR "basetsd.h"
    "Directory containing the DirectX-Headers WSL stub headers (basetsd.h)"
    PATH_SUFFIXES wsl/stubs)
  _iree_dxg_find_system_headers(_libdxg_include_dir
    IREE_LIBDXG_INCLUDE_DIR "dxg/d3dkmthk.h"
    "Directory containing the libdxg headers (dxg/d3dkmthk.h)")

  if(_wsl_stubs_include_dir AND _libdxg_include_dir)
    set(_wsl_stubs_include "${_wsl_stubs_include_dir}")
    set(_libdxg_include "${_libdxg_include_dir}")
  else()
    iree_dependency_pinned_source_allowed(_pinned_source_allowed)
    if(NOT _pinned_source_allowed)
      set(_missing)
      if(NOT _wsl_stubs_include_dir)
        list(APPEND _missing "DirectX-Headers WSL stubs (basetsd.h)")
      endif()
      if(NOT _libdxg_include_dir)
        list(APPEND _missing "libdxg (dxg/d3dkmthk.h)")
      endif()
      list(JOIN _missing " and " _missing_text)
      message(FATAL_ERROR
        "IREE_DEPENDENCY_MODE=${IREE_DEPENDENCY_MODE} requires the Linux DXG "
        "headers ${_missing_text} in the target sysroot. Set "
        "IREE_DIRECTX_WSL_STUBS_INCLUDE_DIR and IREE_LIBDXG_INCLUDE_DIR to "
        "name an installation outside the sysroot.")
    endif()
    foreach(_DEPENDENCY directx_headers libdxg_headers)
      iree_populate_locked_fetch_content(${_DEPENDENCY}
        _${_DEPENDENCY}_SOURCE_DIR)
    endforeach()
    set(_wsl_stubs_include "${_directx_headers_SOURCE_DIR}/include/wsl/stubs")
    set(_libdxg_include "${_libdxg_headers_SOURCE_DIR}/include")
  endif()

  add_library(iree_amdf_directx_wsl_stubs INTERFACE)
  target_include_directories(iree_amdf_directx_wsl_stubs SYSTEM INTERFACE
    "$<BUILD_INTERFACE:${_wsl_stubs_include}>")
  add_library(iree::third_party::amdf_directx_wsl_stubs ALIAS
    iree_amdf_directx_wsl_stubs)

  add_library(iree_amdf_dxg_headers INTERFACE)
  target_include_directories(iree_amdf_dxg_headers SYSTEM INTERFACE
    "$<BUILD_INTERFACE:${_libdxg_include}>")
  target_link_libraries(iree_amdf_dxg_headers INTERFACE
    iree::third_party::amdf_directx_wsl_stubs)
  add_library(iree::third_party::amdf_dxg_headers ALIAS
    iree_amdf_dxg_headers)

endfunction()
