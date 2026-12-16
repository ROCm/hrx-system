# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/loom_host_tools.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/loom_module.cmake")

# Mirrors loom_kernel_binary's relocatable source module, resolved link, and
# target-owned kernel emission. Libraries retain their independently declared
# transitive closure until loom_finalize_module_libraries resolves the graph.
function(loom_kernel_binary)
  iree_package_source_dir(_IREE_PACKAGE_SOURCE_DIR)
  # Each stage declares its tool and complete module inputs. Consumer dependency
  # closures add redundant order-only edges to every generated artifact.
  set(CMAKE_ADD_CUSTOM_COMMAND_DEPENDS_EXPLICIT_ONLY ON)
  cmake_parse_arguments(
    _RULE
    "TESTONLY;HOST_SPIRV"
    "NAME;COMPONENT;TARGET;OUTPUT"
    "SRCS;LIBRARIES;ROOTS;CONFIGS;HOST_AMDGPU_TARGETS"
    ${ARGN}
  )
  if(_RULE_TESTONLY AND NOT IREE_BUILD_TESTS)
    return()
  endif()
  if(_RULE_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR
      "loom_kernel_binary has unknown arguments: ${_RULE_UNPARSED_ARGUMENTS}")
  endif()
  if(NOT _RULE_NAME OR NOT _RULE_TARGET)
    message(FATAL_ERROR "loom_kernel_binary requires NAME and TARGET")
  endif()
  if(NOT _RULE_SRCS AND NOT _RULE_LIBRARIES)
    message(FATAL_ERROR "loom_kernel_binary requires SRCS or LIBRARIES")
  endif()
  if(NOT _RULE_OUTPUT)
    set(_RULE_OUTPUT "${_RULE_NAME}")
  endif()
  if(NOT _RULE_COMPONENT)
    file(RELATIVE_PATH _PACKAGE_PATH "${PROJECT_SOURCE_DIR}" "${_IREE_PACKAGE_SOURCE_DIR}")
    set(_RULE_COMPONENT "//${_PACKAGE_PATH}:${_RULE_NAME}")
  endif()

  iree_package_target_name(_PROFILE "${_RULE_TARGET}")
  get_target_property(_AVAILABLE "${_PROFILE}" LOOM_PROFILE_AVAILABLE)
  get_target_property(_COMPILER_TARGET "${_PROFILE}" LOOM_COMPILER_TARGET)
  if(_RULE_HOST_AMDGPU_TARGETS OR _RULE_HOST_SPIRV)
    _loom_kernel_host_tools(_LINK_TOOL _COMPILE_TOOL
      "${_RULE_HOST_AMDGPU_TARGETS}" "${_RULE_HOST_SPIRV}")
  elseif(_AVAILABLE)
    _loom_host_tool(_LINK_TOOL loom-link)
    _loom_host_tool(_COMPILE_TOOL loom-compile)
  else()
    message(FATAL_ERROR
      "loom_kernel_binary ${_RULE_NAME} requires available profile ${_RULE_TARGET}")
  endif()
  _loom_link_input_paths(_SOURCES _SOURCE_TARGETS _SOURCE_FILES ${_RULE_SRCS})
  _loom_link_input_paths(_LIBRARY_PATHS _LIBRARY_TARGETS _LIBRARY_FILES ${_RULE_LIBRARIES})

  iree_package_name(_PACKAGE_NAME)
  set(_TARGET "${_PACKAGE_NAME}_${_RULE_NAME}")
  set(_LIBRARIES "$<TARGET_PROPERTY:${_TARGET},LOOM_MODULE_DIRECT_LIBRARIES>")
  set(_TRANSITIVE_LIBRARIES "$<TARGET_GENEX_EVAL:${_TARGET},$<TARGET_PROPERTY:${_TARGET},LOOM_MODULE_TRANSITIVE_LIBRARIES>>")
  set(_TRANSITIVE_ARGS "$<$<BOOL:${_TRANSITIVE_LIBRARIES}>:--transitive-library=$<JOIN:${_TRANSITIVE_LIBRARIES},$<SEMICOLON>--transitive-library=>>")
  iree_package_binary_dir(_IREE_PACKAGE_BINARY_DIR)
  set(_STEM "${_IREE_PACKAGE_BINARY_DIR}/${_RULE_NAME}")
  set(_OUTPUT "${_IREE_PACKAGE_BINARY_DIR}/${_RULE_OUTPUT}")
  set(_COMPILE_REPORT "${_STEM}.compile.json")
  set(_LINKED_MODULE "${_STEM}.linked.loombc")
  get_filename_component(_OUTPUT_DIRECTORY "${_OUTPUT}" DIRECTORY)
  file(MAKE_DIRECTORY "${_OUTPUT_DIRECTORY}")
  set(_DIRECT_MODULES ${_LIBRARIES})
  set(_BYTECODE_ARGS
    "--to=bc"
    "--module-name=${_RULE_COMPONENT}"
    "$<$<NOT:$<CONFIG:Debug>>:--strip-debug>"
  )

  if(_SOURCES)
    set(_SOURCE_MODULE "${_STEM}.sources.loombc")
    set(_DEPENDENCY_REPORT "${_STEM}.sources.dependencies.json")
    set(_ARGS
      "--mode=merge"
      "--strict-deps"
      "--dependency-component=${_RULE_COMPONENT}"
      "--dependency-report=${_DEPENDENCY_REPORT}"
      ${_BYTECODE_ARGS}
      "--output=${_SOURCE_MODULE}"
      ${_SOURCES}
    )
    list(APPEND _ARGS "$<$<BOOL:${_LIBRARIES}>:--library=$<JOIN:${_LIBRARIES},$<SEMICOLON>--library=>>")
    list(APPEND _ARGS "${_TRANSITIVE_ARGS}")
    add_custom_command(
      OUTPUT "${_SOURCE_MODULE}" "${_DEPENDENCY_REPORT}"
      COMMAND "${_LINK_TOOL}" "${_ARGS}"
      DEPENDS "${_LINK_TOOL}" ${_SOURCES} "${_LIBRARIES}" "${_TRANSITIVE_LIBRARIES}"
      WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
      COMMENT "Assembling Loom sources for ${_RULE_NAME}"
      VERBATIM COMMAND_EXPAND_LISTS
    )
    list(APPEND _DIRECT_MODULES "${_SOURCE_MODULE}")
  endif()

  set(_ARGS
    "--mode=link"
    "--strip-check"
    "--require-resolved-config"
    ${_BYTECODE_ARGS}
    "--output=${_LINKED_MODULE}"
  )
  if(_RULE_ROOTS)
    list(APPEND _ARGS "$<$<BOOL:${_DIRECT_MODULES}>:--library=$<JOIN:${_DIRECT_MODULES},$<SEMICOLON>--library=>>")
    foreach(_ROOT IN LISTS _RULE_ROOTS)
      list(APPEND _ARGS "--root=${_ROOT}")
    endforeach()
  else()
    list(APPEND _ARGS "$<$<BOOL:${_DIRECT_MODULES}>:--root-library=$<JOIN:${_DIRECT_MODULES},$<SEMICOLON>--root-library=>>")
  endif()
  list(APPEND _ARGS "${_TRANSITIVE_ARGS}")
  foreach(_CONFIG IN LISTS _RULE_CONFIGS)
    list(APPEND _ARGS "--config=${_CONFIG}")
  endforeach()
  list(APPEND _ARGS "--target=${_COMPILER_TARGET}")
  add_custom_command(
    OUTPUT "${_LINKED_MODULE}"
    COMMAND "${_LINK_TOOL}" "${_ARGS}"
    DEPENDS "${_LINK_TOOL}" "${_DIRECT_MODULES}" "${_TRANSITIVE_LIBRARIES}"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    COMMENT "Linking Loom kernel ${_RULE_NAME}"
    VERBATIM COMMAND_EXPAND_LISTS
  )
  add_custom_command(
    OUTPUT "${_OUTPUT}" "${_COMPILE_REPORT}"
    COMMAND "${_COMPILE_TOOL}"
      "${_LINKED_MODULE}"
      "--target=${_COMPILER_TARGET}"
      "--output=${_OUTPUT}"
      "--compile-report=details"
      "--compile-report-output=${_COMPILE_REPORT}"
    DEPENDS "${_COMPILE_TOOL}" "${_LINKED_MODULE}"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    COMMENT "Compiling Loom kernel ${_RULE_OUTPUT}"
    VERBATIM
  )

  add_custom_target("${_TARGET}" SOURCES "${_OUTPUT}" "${_COMPILE_REPORT}")
  set_property(TARGET "${_TARGET}" PROPERTY LOOM_MODULE_LIBRARY_FILES "${_LIBRARY_FILES}")
  set_property(TARGET "${_TARGET}" PROPERTY LOOM_MODULE_LIBRARY_TARGETS "${_LIBRARY_TARGETS}")
  set_property(TARGET "${_TARGET}" PROPERTY LOOM_MODULE_SOURCE_TARGETS "${_SOURCE_TARGETS}")
  set_property(GLOBAL APPEND PROPERTY LOOM_MODULE_TARGETS "${_TARGET}")
  foreach(_INPUT_TARGET IN LISTS _SOURCE_TARGETS _LIBRARY_TARGETS)
    iree_register_target_dependency(TARGET "${_TARGET}" DEPENDENCY "${_INPUT_TARGET}")
  endforeach()
  foreach(_INPUT IN LISTS _SOURCES _LIBRARY_PATHS)
    iree_generated_output_add_consumer("${_INPUT}" "${_TARGET}")
  endforeach()
  iree_register_generated_output_producer("${_TARGET}"
    OUTPUTS "${_OUTPUT}" "${_COMPILE_REPORT}")
endfunction()
