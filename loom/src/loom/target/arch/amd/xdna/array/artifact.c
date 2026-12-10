// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/array/artifact.h"

#include "loom/codegen/low/diagnostics.h"
#include "loom/codegen/low/target_binding.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"

static const loom_target_bundle_t* loom_xdna_entry_contract(
    const loom_xdna_artifact_backend_t* backend, iree_string_view_t name) {
  for (iree_host_size_t i = 0; i < backend->contract_count; ++i) {
    const loom_target_bundle_t* bundle = backend->contracts[i];
    if (iree_string_view_equal(name, bundle->config->contract_set.spelling)) {
      return bundle;
    }
  }
  return NULL;
}

static iree_status_t loom_xdna_conflicting_deployment(
    const loom_target_emit_request_t* request, const loom_op_t* op,
    iree_string_view_t name, iree_string_view_t actual, const loom_op_t* origin,
    iree_string_view_t expected) {
  const loom_diagnostic_param_t params[] = {loom_param_string(name),
                                            loom_param_string(actual),
                                            loom_param_string(expected)};
  const loom_diagnostic_related_op_t related = {
      .label = IREE_SV("artifact profile selected here"), .op = origin};
  const loom_diagnostic_emission_t emission = {
      .op = op,
      .error = LOOM_ERR_XDNA_055,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params),
      .related_ops = &related,
      .related_op_count = 1};
  return iree_diagnostic_emit(request->diagnostic_emitter, &emission);
}

iree_status_t loom_xdna_emit_artifact(
    const loom_target_emit_request_t* request,
    const loom_xdna_artifact_backend_t* const* backends,
    iree_host_size_t backend_count, bool* out_emitted,
    loom_target_emit_artifact_t* out_artifact) {
  *out_emitted = false;
  *out_artifact = (loom_target_emit_artifact_t){0};
  if (request->artifact_manifest.mode !=
      LOOM_TARGET_ARTIFACT_MANIFEST_MODE_NONE) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "XDNA entry metadata is embedded in the ELF. "
        "Separate sidecar artifact manifests are not supported");
  }

  loom_module_t* module = request->module;
  loom_xdna_sources_t sources = {0};
  loom_symbol_fact_table_initialize(&sources.symbols, request->scratch_arena);
  IREE_RETURN_IF_ERROR(loom_target_function_version_snapshot_build(
      module, request->function_versions, request->scratch_arena,
      &sources.versions));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      request->scratch_arena, module->symbols.count, sizeof(*sources.entries),
      (void**)&sources.entries));

  const loom_xdna_artifact_backend_t* backend = NULL;
  const loom_op_t* deployment_origin = NULL;
  iree_string_view_t deployment_key = iree_string_view_empty();
  const loom_op_t* first_function = NULL;
  iree_string_view_t first_contract = IREE_SV("<none>");
  const loom_symbol_t* symbol = NULL;
  loom_module_for_each_symbol(module, symbol) {
    const loom_op_t* op = symbol->defining_op;
    if (!op || !loom_low_func_def_isa(op) ||
        !iree_any_bit_set(symbol->flags, LOOM_SYMBOL_FLAG_RETAIN)) {
      continue;
    }
    const loom_func_like_t function = loom_func_like_const_cast(module, op);
    const iree_string_view_t name =
        loom_string_table_get(&module->strings, symbol->name_id);
    const loom_string_id_t contract_id = loom_func_like_repr_contract(function);
    const iree_string_view_t contract =
        contract_id == LOOM_STRING_ID_INVALID
            ? IREE_SV("<none>")
            : loom_string_table_get(&module->strings, contract_id);
    if (!first_function) {
      first_function = op;
      first_contract = contract;
    }
    if (loom_func_like_abi(function) != LOOM_TARGET_ABI_ARRAY_PROGRAM) {
      continue;
    }
    const loom_target_bundle_t* bundle = NULL;
    for (iree_host_size_t i = 0; i < backend_count; ++i) {
      bundle = loom_xdna_entry_contract(backends[i], contract);
      if (!bundle) {
        continue;
      }
      if (backend && backend != backends[i]) {
        const loom_xdna_entry_t* first = &sources.entries[0];
        return loom_xdna_conflicting_deployment(
            request, op, name, contract, first->function_op,
            first->contract->config->contract_set.spelling);
      }
      backend = backends[i];
      break;
    }
    if (!bundle) {
      continue;
    }
    const loom_symbol_id_t id =
        (loom_symbol_id_t)(symbol - module->symbols.entries);
    const loom_target_function_version_t* version =
        loom_target_function_version_snapshot_at(&sources.versions, id);
    loom_low_resolved_target_t target = {0};
    IREE_RETURN_IF_ERROR(loom_low_resolve_function_target(
        module, &sources.symbols, op,
        version ? version->function_target_facts : NULL,
        request->low_descriptor_registry, request->diagnostic_emitter,
        &target));
    if (!target.descriptor_set) {
      return iree_ok_status();
    }
    const iree_string_view_t key =
        target.target_facts ? backend->deployment_key(target.target_facts)
                            : iree_string_view_empty();
    if (!iree_string_view_is_empty(key)) {
      if (!sources.deployment) {
        sources.deployment = target.target_facts;
        deployment_origin = op;
        deployment_key = key;
      } else if (!iree_string_view_equal(key, deployment_key)) {
        return loom_xdna_conflicting_deployment(
            request, op, name, key, deployment_origin, deployment_key);
      }
    }
    sources.entries[sources.count++] = (loom_xdna_entry_t){
        .function_op = op, .name = name, .contract = bundle};
  }
  if (!backend) {
    const iree_string_view_t name =
        first_function
            ? loom_low_diagnostic_function_name(module, first_function)
            : IREE_SV("<unknown>");
    const loom_diagnostic_param_t params[] = {
        loom_param_string(name), loom_param_string(first_contract)};
    const loom_diagnostic_emission_t emission = {
        .op = first_function,
        .error = LOOM_ERR_XDNA_053,
        .params = params,
        .param_count = IREE_ARRAYSIZE(params)};
    return iree_diagnostic_emit(request->diagnostic_emitter, &emission);
  }
  if (!sources.deployment) {
    const loom_diagnostic_param_t params[] = {
        loom_param_string(sources.entries[0].name)};
    const loom_diagnostic_emission_t emission = {
        .op = sources.entries[0].function_op,
        .error = LOOM_ERR_XDNA_054,
        .params = params,
        .param_count = IREE_ARRAYSIZE(params)};
    return iree_diagnostic_emit(request->diagnostic_emitter, &emission);
  }
  IREE_RETURN_IF_ERROR(backend->compile(request, &sources, out_emitted,
                                        &out_artifact->contents));
  if (*out_emitted) {
    if (iree_any_bit_set(request->flags,
                         LOOM_TARGET_EMIT_REQUEST_FLAG_RETAIN_TARGET_BUNDLE)) {
      out_artifact->target_bundle = backend->contracts[0];
    }
    out_artifact->target_artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_ELF;
  }
  return iree_ok_status();
}
