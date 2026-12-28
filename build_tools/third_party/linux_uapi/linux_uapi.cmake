# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

include(iree_third_party_helpers)

# Assemble only the selected driver protocols. Fundamental Linux types and
# ioctl encoding remain supplied by the target platform's sysroot.
#
# Package dependency mode uses the driver protocol headers already present in
# the target sysroot (for example a distribution's kernel UAPI header package)
# and builds nothing into the build tree. Pinned mode copies the locked header
# revisions into `_deps/linux_uapi/include`, which precedes the sysroot on the
# include path. Auto mode prefers the sysroot and falls back to pinned copies.
function(_iree_linux_uapi_copy_file dependency)
  iree_populate_locked_file(${dependency} _source_file)
  iree_get_locked_dependency_property(
    _relative_path ${dependency} DOWNLOADED_FILE_PATH)
  configure_file("${_source_file}"
    "${CMAKE_BINARY_DIR}/_deps/linux_uapi/include/${_relative_path}" COPYONLY)
endfunction()

# Sets `out_var` to TRUE when every listed header is provided by the target
# sysroot and package discovery is permitted. In package mode a missing header
# is a configuration error; in auto mode the caller falls back to pinned copies.
function(_iree_linux_uapi_find_system_headers out_var dependency)
  iree_dependency_package_discovery_allowed(_package_discovery_allowed)
  if(NOT _package_discovery_allowed)
    set(${out_var} FALSE PARENT_SCOPE)
    return()
  endif()
  set(_missing)
  foreach(_header IN LISTS ARGN)
    string(MAKE_C_IDENTIFIER "${_header}" _header_id)
    find_path(IREE_LINUX_UAPI_${_header_id}_INCLUDE_DIR
      NAMES "${_header}"
      DOC "Directory containing the ${_header} Linux UAPI header")
    mark_as_advanced(IREE_LINUX_UAPI_${_header_id}_INCLUDE_DIR)
    if(NOT IREE_LINUX_UAPI_${_header_id}_INCLUDE_DIR)
      list(APPEND _missing "${_header}")
    endif()
  endforeach()
  if(NOT _missing)
    set(${out_var} TRUE PARENT_SCOPE)
    return()
  endif()
  iree_dependency_pinned_source_allowed(_pinned_source_allowed)
  if(NOT _pinned_source_allowed)
    list(JOIN _missing ", " _missing_text)
    message(FATAL_ERROR
      "IREE_DEPENDENCY_MODE=${IREE_DEPENDENCY_MODE} requires the Linux UAPI "
      "header(s) ${_missing_text} for ${dependency} in the target sysroot "
      "(for example from the kernel or libdrm development headers).")
  endif()
  set(${out_var} FALSE PARENT_SCOPE)
endfunction()

function(_iree_linux_uapi_add_target name system_headers)
  add_library(iree_${name} INTERFACE)
  if(NOT system_headers)
    target_include_directories(iree_${name} SYSTEM INTERFACE
      "${CMAKE_BINARY_DIR}/_deps/linux_uapi/include")
  endif()
  target_link_libraries(iree_${name} INTERFACE ${ARGN})
  add_library(iree::third_party::${name} ALIAS iree_${name})
endfunction()

function(iree_configure_linux_udmabuf_uapi)
  if(TARGET iree::third_party::linux_udmabuf_uapi)
    return()
  endif()
  _iree_linux_uapi_find_system_headers(_system linux_udmabuf_uapi
    linux/udmabuf.h)
  if(NOT _system)
    _iree_linux_uapi_copy_file(linux_udmabuf_header)
  endif()
  _iree_linux_uapi_add_target(linux_udmabuf_uapi ${_system})
endfunction()

function(iree_configure_linux_drm_uapi)
  if(TARGET iree::third_party::linux_drm_uapi)
    return()
  endif()
  _iree_linux_uapi_find_system_headers(_system linux_drm_uapi
    drm/drm.h drm/drm_mode.h)
  if(NOT _system)
    iree_dependency_require_pinned_source_allowed("libdrm_headers")
    iree_populate_locked_fetch_content(libdrm_headers _source_dir)
    foreach(_header drm.h drm_mode.h)
      # Both spellings are part of the upstream driver header include contracts.
      foreach(_directory drm libdrm)
        configure_file("${_source_dir}/include/drm/${_header}"
          "${CMAKE_BINARY_DIR}/_deps/linux_uapi/include/${_directory}/${_header}"
          COPYONLY)
      endforeach()
    endforeach()
  endif()
  _iree_linux_uapi_add_target(linux_drm_uapi ${_system})
endfunction()

function(iree_configure_linux_amdgpu_uapi)
  if(TARGET iree::third_party::linux_amdgpu_uapi)
    return()
  endif()
  iree_configure_linux_drm_uapi()
  _iree_linux_uapi_find_system_headers(_system linux_amdgpu_uapi
    drm/amdgpu_drm.h)
  if(NOT _system)
    iree_dependency_require_pinned_source_allowed("libdrm_headers")
    iree_populate_locked_fetch_content(libdrm_headers _source_dir)
    configure_file("${_source_dir}/include/drm/amdgpu_drm.h"
      "${CMAKE_BINARY_DIR}/_deps/linux_uapi/include/drm/amdgpu_drm.h" COPYONLY)
  endif()
  _iree_linux_uapi_add_target(linux_amdgpu_uapi ${_system}
    iree::third_party::linux_drm_uapi)
endfunction()

function(iree_configure_linux_kfd_uapi)
  if(TARGET iree::third_party::linux_kfd_uapi)
    return()
  endif()
  iree_configure_linux_drm_uapi()
  _iree_linux_uapi_find_system_headers(_system linux_kfd_uapi
    linux/kfd_ioctl.h linux/kfd_sysfs.h)
  if(NOT _system)
    _iree_linux_uapi_copy_file(linux_kfd_ioctl_header)
    _iree_linux_uapi_copy_file(linux_kfd_sysfs_header)
  endif()
  _iree_linux_uapi_add_target(linux_kfd_uapi ${_system}
    iree::third_party::linux_drm_uapi)
endfunction()

function(iree_configure_linux_xdna_uapi)
  if(TARGET iree::third_party::linux_xdna_uapi)
    return()
  endif()
  iree_configure_linux_drm_uapi()
  _iree_linux_uapi_find_system_headers(_system linux_xdna_uapi
    drm/amdxdna_accel.h linux/const.h linux/stddef.h)
  if(NOT _system)
    _iree_linux_uapi_copy_file(linux_xdna_header)
    _iree_linux_uapi_copy_file(linux_const_header)
    _iree_linux_uapi_copy_file(linux_stddef_header)
  endif()
  _iree_linux_uapi_add_target(linux_xdna_uapi ${_system}
    iree::third_party::linux_drm_uapi)
endfunction()

function(iree_configure_linux_io_uapi)
  if(TARGET iree::third_party::linux_io_uapi)
    return()
  endif()
  # Sources include <linux/io_uring.h>; whether the zero-copy receive
  # definitions live inline or in <linux/io_uring/zcrx.h> depends on the
  # kernel release, so only the included header is required here.
  _iree_linux_uapi_find_system_headers(_system linux_io_uapi
    linux/io_uring.h linux/stat.h linux/stddef.h)
  if(NOT _system)
    _iree_linux_uapi_copy_file(linux_io_uring_header)
    _iree_linux_uapi_copy_file(linux_io_uring_zcrx_header)
    _iree_linux_uapi_copy_file(linux_stat_header)
    _iree_linux_uapi_copy_file(linux_stddef_header)
  endif()
  _iree_linux_uapi_add_target(linux_io_uapi ${_system})
endfunction()
