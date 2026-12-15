// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/api.h"
#include "loom/codegen/low/source_memory_plan.h"
#include "loom/ir/context.h"
#include "loom/ops/op_defs.h"
#include "loom/target/arch/amdgpu/facts.h"
#include "loom/target/arch/amdgpu/lower/legality.h"
#include "loom/target/arch/amdgpu/lower/memory.h"
#include "loom/target/arch/amdgpu/lower/source_alloca_layout.h"
#include "loom/target/arch/amdgpu/lower/source_value_analysis.h"

iree_status_t loom_amdgpu_low_legality_verify_memory(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled) {
  const loom_target_bundle_t* bundle = loom_target_low_legality_bundle(context);

  const loom_module_t* module = loom_target_low_legality_module(context);
  const loom_low_descriptor_set_t* descriptor_set =
      loom_target_low_legality_descriptor_set(context);
  const loom_memory_access_t access = loom_memory_access_cast(module, op);
  if (!loom_memory_access_isa(access)) {
    *out_handled = false;
    return iree_ok_status();
  }

  const loom_memory_access_operation_kind_t operation_kind =
      loom_memory_access_operation_kind(access);
  if (operation_kind == LOOM_MEMORY_ACCESS_OPERATION_PREFETCH) {
    *out_handled = true;
    IREE_RETURN_IF_ERROR(loom_amdgpu_record_view_prefetch_diagnostic(
        context, op, descriptor_set));
    return iree_ok_status();
  }
  if (operation_kind != LOOM_MEMORY_ACCESS_OPERATION_LOAD &&
      operation_kind != LOOM_MEMORY_ACCESS_OPERATION_STORE &&
      operation_kind != LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_LOAD &&
      operation_kind != LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_STORE) {
    *out_handled = false;
    return iree_ok_status();
  }
  *out_handled = true;

  loom_low_source_memory_access_plan_t source = {0};
  loom_amdgpu_memory_access_selection_t selection;
  loom_low_source_memory_access_diagnostic_t source_diagnostic = {0};
  loom_amdgpu_memory_access_diagnostic_t diagnostic = {0};
  const loom_view_region_table_t* view_regions =
      loom_target_low_legality_view_regions(context);
  loom_amdgpu_source_value_analysis_t* analysis = NULL;
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_source_value_analysis_for_target_low_legality(context,
                                                                &analysis));
  const loom_amdgpu_source_alloca_layout_t* alloca_layout = NULL;
  IREE_RETURN_IF_ERROR(loom_amdgpu_source_alloca_layout_for_low_legality(
      context, &alloca_layout));
  const loom_amdgpu_target_facts_t* target_facts =
      loom_amdgpu_target_facts_cast(
          loom_target_low_legality_target_facts(context));
  IREE_ASSERT(target_facts != NULL);
  if (!loom_low_source_memory_access_plan_build(view_regions, op,
                                                /*axis_byte_strides=*/NULL,
                                                &source, &source_diagnostic) ||
      !loom_amdgpu_memory_access_plan_select(
          module, loom_target_low_legality_fact_table(context), descriptor_set,
          view_regions, analysis, loom_target_low_legality_function(context),
          bundle, target_facts->properties.instruction_constraints,
          alloca_layout, LOOM_ATOMIC_SCOPE_THREAD, op, &source,
          loom_memory_access_mask(loom_memory_access_cast(module, op)) !=
                  LOOM_VALUE_ID_INVALID
              ? LOOM_AMDGPU_MEMORY_ACCESS_SELECTION_FLAG_PRESERVE_INACTIVE
              : 0,
          &selection, &diagnostic)) {
    if (!iree_string_view_is_empty(diagnostic.atomic_constraint)) {
      return loom_amdgpu_low_legality_reject(context, op,
                                             diagnostic.atomic_constraint);
    }
    bool handled = false;
    if (diagnostic.rejection_bits != 0) {
      IREE_RETURN_IF_ERROR(loom_amdgpu_emit_memory_access_rejection_diagnostic(
          context, op, &source, &diagnostic, &handled));
      if (handled) {
        return iree_ok_status();
      }
    }
    const iree_string_view_t constraint_key =
        source_diagnostic.rejection_bits != 0
            ? loom_low_source_memory_access_rejection_key(
                  source_diagnostic.rejection_bits)
            : loom_amdgpu_memory_access_rejection_key(
                  diagnostic.rejection_bits);
    return loom_amdgpu_low_legality_reject(context, op, constraint_key);
  }
  for (uint32_t i = 0; i < selection.packet_count; ++i) {
    const loom_amdgpu_memory_access_t* access = &selection.packets[i].access;
    IREE_RETURN_IF_ERROR(loom_amdgpu_record_memory_access_diagnostic(
        context, op, descriptor_set, access, access->source->operation_kind));
  }
  return iree_ok_status();
}
