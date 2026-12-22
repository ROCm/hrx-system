# Copyright 2026 The IREE Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

include(iree_third_party_helpers)

# Resolve the host tools only when building the embedded dashboard. A consumer
# configuring another Loom target does not need Node or a package manager.
set(_stage "${CMAKE_CURRENT_BINARY_DIR}/tools")
set(_sources pack.mjs codec.mjs unpack.mjs run_pack.py)
foreach(_file IN ITEMS package.json pnpm-lock.yaml pnpm-workspace.yaml ${_sources})
  configure_file("${_file}" "${_stage}/${_file}" COPYONLY)
endforeach()

# Package dependency mode uses the distribution's Node modules through Node's
# global resolution paths. Pinned mode installs the locked tool set beside the
# packer; auto mode prefers installed modules and falls back to the lock file.
set(_system_modules FALSE)
iree_dependency_package_discovery_allowed(_package_discovery_allowed)
if(_package_discovery_allowed)
  find_program(_loom_node NAMES node nodejs)
  if(_loom_node)
    execute_process(
      COMMAND "${_loom_node}" -e
        "require('rollup'); require('terser'); require('clean-css'); require('html-minifier-terser');"
      RESULT_VARIABLE _probe_result
      OUTPUT_QUIET
      ERROR_QUIET
    )
    if(_probe_result EQUAL 0)
      set(_system_modules TRUE)
    endif()
  endif()
endif()

set(_pack_inputs)
if(NOT _system_modules)
  iree_dependency_require_pinned_source_allowed("dashboard build tools")
  find_program(_loom_pnpm NAMES pnpm pnpm.cmd)
  if(_loom_pnpm)
    set(_install "${_loom_pnpm}")
  else()
    set(_install corepack pnpm)
  endif()
  set(_installed "${_stage}/node_modules/.loom-installed")
  add_custom_command(
    OUTPUT "${_installed}"
    COMMAND ${_install} install --frozen-lockfile --ignore-scripts
    COMMAND "${CMAKE_COMMAND}" -E touch "${_installed}"
    DEPENDS "${_stage}/package.json" "${_stage}/pnpm-lock.yaml" "${_stage}/pnpm-workspace.yaml"
    WORKING_DIRECTORY "${_stage}"
    COMMENT "Install locked dashboard build tools"
    VERBATIM
  )
  list(APPEND _pack_inputs "${_installed}")
endif()

set(IREE_PACKAGE_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(IREE_PACKAGE_ROOT_PREFIX "iree/build_tools/serve_web")
list(TRANSFORM _sources PREPEND "${_stage}/")
iree_py_library(
  NAME pack
  MAIN "${_stage}/run_pack.py"
  SRCS ${_sources} ${_pack_inputs}
)
