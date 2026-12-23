// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/emit/artifact.h"

#include "iree/io/vec_stream.h"
#include "loom/error/parameter.h"
#include "loom/target/arch/amd/xdna/aie2/array/plan.h"
#include "loom/target/arch/amd/xdna/aie2/emit/product.h"
#include "loom/target/arch/amd/xdna/aie2/facts.h"
#include "loom/target/arch/amd/xdna/aie2/profile.h"
#include "loom/target/arch/amd/xdna/aie2/records/target_records.h"
#include "loom/target/arch/amd/xdna/array/artifact.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"
#include "loom/target/profile.h"
#include "loom/target/reporting/report.h"

static const loom_xdna_deployment_t* loom_aie2_entry_deployment(
    const loom_target_facts_t* facts) {
  return ((const loom_aie2_target_facts_t*)facts)->deployment;
}

static iree_string_view_t loom_aie2_product_issue_requirement(
    loom_aie2_product_issue_kind_t kind) {
  switch (kind) {
    case LOOM_AIE2_PRODUCT_ISSUE_FAMILY:
      return IREE_SV("an AIE2/Phoenix array family");
    case LOOM_AIE2_PRODUCT_ISSUE_COLUMN_COUNT:
      return IREE_SV("an admitted NPU1 partition column count");
    case LOOM_AIE2_PRODUCT_ISSUE_HEADER_COLUMN_COUNT:
      return IREE_SV("a canonical Phoenix transaction header column byte");
    case LOOM_AIE2_PRODUCT_ISSUE_CHAIN_LIMIT:
      return IREE_SV("an invocation chain within the 32-command driver limit");
    case LOOM_AIE2_PRODUCT_ISSUE_ENTRY_NAME:
      return IREE_SV("a bounded nonempty transaction entry name");
    case LOOM_AIE2_PRODUCT_ISSUE_BINDING:
      return IREE_SV("representable transaction binding contracts");
    case LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_UNRESOLVED:
      return IREE_SV("an assembled native core program for each planned entry");
    case LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_ENTRY:
      return IREE_SV("a defined amd.xdna.aie2.core program entry");
    case LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_COMPILE:
      return IREE_SV("a compilable AIE2 core program");
    case LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_CALL_FIXUP:
      return IREE_SV("resolved native core call fixups");
    case LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_CODE:
      return IREE_SV("core program bytes within tile program memory");
    case LOOM_AIE2_PRODUCT_ISSUE_REGISTER_CONFLICT:
      return IREE_SV("non-conflicting AIE2 register programming");
    case LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION:
      return IREE_SV("representable native transaction operations");
    case LOOM_AIE2_PRODUCT_ISSUE_TABLE_COUNT:
      return IREE_SV("transaction metadata tables within record limits");
    case LOOM_AIE2_PRODUCT_ISSUE_SERIALIZE:
      return IREE_SV("a valid transaction product description");
    case LOOM_AIE2_PRODUCT_ISSUE_NONE:
      break;
  }
  return IREE_SV("a valid AIE2 transaction product");
}

static iree_status_t loom_aie2_emit_product_issue(
    const loom_target_emit_request_t* request, const loom_op_t* op,
    const loom_aie2_product_issue_t* issue) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(loom_aie2_product_issue_requirement(issue->kind))};
  const loom_diagnostic_emission_t emission = {
      .op = op,
      .error = LOOM_ERR_XDNA_051,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params),
  };
  return iree_diagnostic_emit(request->diagnostic_emitter, &emission);
}

static iree_status_t loom_aie2_compile_entries(
    const loom_target_emit_request_t* request, loom_xdna_sources_t* sources,
    bool* out_emitted, iree_byte_sequence_t** out_contents) {
  const loom_xdna_deployment_t* deployment = sources->deployment;
  if (request->compile_report) {
    loom_target_compile_report_initialize_if_empty(request->compile_report,
                                                   request->allocator);
    request->compile_report->artifact_kind =
        LOOM_TARGET_COMPILE_ARTIFACT_KIND_HAL_EXECUTABLE;
    request->compile_report->target_family_name =
        loom_aie2_target_profile_type.name;
    request->compile_report->target_key = deployment->key;
  }
  if (sources->count == 0) {
    const loom_diagnostic_param_t params[] = {loom_param_string(
        IREE_SV("at least one AIE2 transaction product entry"))};
    const loom_diagnostic_emission_t emission = {
        .op = NULL,
        .error = LOOM_ERR_XDNA_051,
        .params = params,
        .param_count = IREE_ARRAYSIZE(params),
    };
    return iree_diagnostic_emit(request->diagnostic_emitter, &emission);
  }
  const loom_xdna_array_family_t* family =
      loom_aie2_deployment_array(deployment);
  if (!family) {
    const loom_diagnostic_param_t params[] = {
        loom_param_string(IREE_SV("an admitted AIE2/Phoenix array family"))};
    const loom_diagnostic_emission_t emission = {
        .op = sources->entries[0].function_op,
        .error = LOOM_ERR_XDNA_051,
        .params = params,
        .param_count = IREE_ARRAYSIZE(params),
    };
    return iree_diagnostic_emit(request->diagnostic_emitter, &emission);
  }
  const uint32_t entry_count = (uint32_t)sources->count;
  loom_aie2_array_plan_t* plans = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      request->scratch_arena, entry_count, sizeof(*plans), (void**)&plans));
  memset(plans, 0, entry_count * sizeof(*plans));
  loom_aie2_program_set_t* programs = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(request->scratch_arena,
                                                 entry_count, sizeof(*programs),
                                                 (void**)&programs));
  memset(programs, 0, entry_count * sizeof(*programs));
  loom_aie2_transaction_product_entry_t* product_entries = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      request->scratch_arena, entry_count, sizeof(*product_entries),
      (void**)&product_entries));
  memset(product_entries, 0, entry_count * sizeof(*product_entries));
  const loom_xdna_entry_t* first_entry = &sources->entries[0];
  for (uint32_t i = 0; i < entry_count; ++i) {
    const loom_xdna_entry_t* entry = &sources->entries[i];
    bool plan_valid = false;
    IREE_RETURN_IF_ERROR(loom_aie2_array_plan_build(
        request->module, (loom_op_t*)entry->function_op, family,
        request->scratch_arena, request->diagnostic_emitter, &plans[i],
        &plan_valid));
    if (!plan_valid) {
      return iree_ok_status();
    }
    loom_aie2_leaf_compile_options_t leaf_options = {};
    leaf_options.descriptor_registry = request->low_descriptor_registry;
    leaf_options.diagnostic_emitter = request->diagnostic_emitter;
    const loom_target_profile_t* core_profile = NULL;
    IREE_RETURN_IF_ERROR(
        loom_aie2_select_profile(IREE_SV("core"), &core_profile));
    loom_target_facts_t* core_facts = NULL;
    IREE_RETURN_IF_ERROR(loom_target_profile_project_facts(
        core_profile, request->scratch_arena, &core_facts));
    leaf_options.function_target_facts = core_facts;
    bool assembled = false;
    loom_aie2_product_issue_t issue = {};
    IREE_RETURN_IF_ERROR(loom_aie2_program_assemble(
        request->module, &plans[i], &leaf_options, request->scratch_arena,
        &assembled, &programs[i], &issue));
    if (!assembled) {
      return loom_aie2_emit_product_issue(request, entry->function_op, &issue);
    }
    product_entries[i] = (loom_aie2_transaction_product_entry_t){
        .plan = &plans[i],
        .programs = &programs[i],
        .entry_name = entry->name,
    };
  }
  loom_aie2_transaction_product_options_t product_options = {
      .column_count = family->column_count,
      .header_column_count =
          deployment->device
              ? (uint8_t)deployment->device->transaction_header_column_count
              : 0,
      .max_chain_commands = 0,
  };
  loom_aie2_transaction_product_t product = {};
  bool product_emitted = false;
  loom_aie2_product_issue_t issue = {};
  IREE_RETURN_IF_ERROR(loom_aie2_transaction_product_emit_entries(
      product_entries, entry_count, &product_options, request->scratch_arena,
      &product_emitted, &product, &issue));
  if (!product_emitted) {
    return loom_aie2_emit_product_issue(request, first_entry->function_op,
                                        &issue);
  }
  iree_io_stream_t* stream = NULL;
  IREE_RETURN_IF_ERROR(iree_io_vec_stream_create(
      IREE_IO_STREAM_MODE_READABLE | IREE_IO_STREAM_MODE_WRITABLE |
          IREE_IO_STREAM_MODE_SEEKABLE,
      4096, request->allocator, &stream));
  iree_status_t status = iree_io_stream_write(stream, product.image.data_length,
                                              product.image.data);
  if (iree_status_is_ok(status)) {
    status = iree_io_vec_stream_move_contents(stream, out_contents);
  }
  iree_io_stream_release(stream);
  *out_emitted = iree_status_is_ok(status);
  return status;
}

static const loom_target_bundle_t* const kEntryContracts[] = {
    &loom_aie2_array_target_bundle,
};

const loom_xdna_artifact_backend_t loom_aie2_artifact_backend = {
    .contracts = kEntryContracts,
    .contract_count = IREE_ARRAYSIZE(kEntryContracts),
    .deployment = loom_aie2_entry_deployment,
    .compile = loom_aie2_compile_entries,
    .artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_XDNA_TRANSACTION,
};
