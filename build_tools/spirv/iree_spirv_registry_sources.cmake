# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

include(iree_third_party_helpers)

# Resolves the SPIR-V core grammar and the Vulkan XML registry consumed by the
# generated SPIR-V target sources. Package mode uses the registries installed
# with the SPIRV-Headers and Vulkan-Headers packages in the target sysroot;
# pinned mode fetches the locked header revisions.
function(_iree_spirv_find_system_registry_sources
    out_spirv_grammar out_vulkan_registry)
  set(${out_spirv_grammar} "" PARENT_SCOPE)
  set(${out_vulkan_registry} "" PARENT_SCOPE)
  iree_dependency_package_discovery_allowed(_package_discovery_allowed)
  if(NOT _package_discovery_allowed)
    return()
  endif()
  find_file(IREE_SPIRV_CORE_GRAMMAR
    NAMES spirv.core.grammar.json
    PATH_SUFFIXES spirv/unified1 include/spirv/unified1
    DOC "SPIRV-Headers unified core grammar (spirv.core.grammar.json)")
  find_file(IREE_VULKAN_REGISTRY
    NAMES vk.xml
    PATH_SUFFIXES vulkan/registry share/vulkan/registry registry
    DOC "Vulkan-Headers XML registry (vk.xml)")
  mark_as_advanced(IREE_SPIRV_CORE_GRAMMAR IREE_VULKAN_REGISTRY)
  if(IREE_SPIRV_CORE_GRAMMAR AND IREE_VULKAN_REGISTRY)
    set(${out_spirv_grammar} "${IREE_SPIRV_CORE_GRAMMAR}" PARENT_SCOPE)
    set(${out_vulkan_registry} "${IREE_VULKAN_REGISTRY}" PARENT_SCOPE)
  endif()
endfunction()

function(iree_get_spirv_registry_sources out_spirv_grammar out_vulkan_registry)
  if(NOT out_spirv_grammar OR NOT out_vulkan_registry)
    message(FATAL_ERROR
      "iree_get_spirv_registry_sources requires two output variables")
  endif()

  _iree_spirv_find_system_registry_sources(_spirv_grammar _vulkan_registry)
  if(_spirv_grammar AND _vulkan_registry)
    set(${out_spirv_grammar} "${_spirv_grammar}" PARENT_SCOPE)
    set(${out_vulkan_registry} "${_vulkan_registry}" PARENT_SCOPE)
    return()
  endif()

  iree_dependency_require_pinned_source_allowed("SPIR-V registry generation")
  iree_populate_locked_fetch_content(
    spirv_headers _spirv_headers_source_dir)
  set(_spirv_grammar
    "${_spirv_headers_source_dir}/include/spirv/unified1/spirv.core.grammar.json")
  if(NOT EXISTS "${_spirv_grammar}")
    message(FATAL_ERROR
      "Pinned SPIRV-Headers source has no core grammar: "
      "${_spirv_headers_source_dir}")
  endif()
  iree_populate_locked_fetch_content(
    vulkan_headers _vulkan_headers_source_dir)
  set(_vulkan_registry
    "${_vulkan_headers_source_dir}/registry/vk.xml")
  if(NOT EXISTS "${_vulkan_registry}")
    message(FATAL_ERROR
      "Pinned Vulkan-Headers source has no registry/vk.xml: "
      "${_vulkan_headers_source_dir}")
  endif()
  set(${out_spirv_grammar} "${_spirv_grammar}" PARENT_SCOPE)
  set(${out_vulkan_registry} "${_vulkan_registry}" PARENT_SCOPE)
endfunction()
