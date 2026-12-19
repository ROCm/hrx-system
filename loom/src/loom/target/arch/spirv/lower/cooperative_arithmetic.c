// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/spirv/lower/cooperative_arithmetic.h"

#include "loom/codegen/low/lower/participation.h"
#include "loom/error/error_catalog.h"
#include "loom/ir/context.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/vector/scalarization.h"
#include "loom/target/arch/spirv/descriptors/descriptors.h"
#include "loom/target/arch/spirv/lower/matrix.h"
#include "loom/target/arch/spirv/ops/types.h"

typedef struct loom_spirv_cooperative_arithmetic_row_t {
  // Native matrix type, independent of the source vector's opaque lane count.
  loom_spirv_value_type_t type;
  // Calls to one scalar computation, indexed by operand count minus one.
  uint32_t calls[3];
  // Descriptor ordinals plus one for native arithmetic and component math;
  // zero denotes an operation incompatible with this component type.
  uint32_t descriptors[25];
} loom_spirv_cooperative_arithmetic_row_t;

typedef struct loom_spirv_cooperative_arithmetic_match_t {
  // Native descriptor row when every value has one compatible matrix type.
  const loom_spirv_cooperative_arithmetic_row_t* row;
  // Whether at least one operand or result is a native matrix fragment.
  bool has_native_value;
  // First value incompatible with the other native matrix values, if any.
  loom_value_id_t incompatible_value;
  // Position of incompatible_value among operands followed by the result.
  uint16_t incompatible_value_index;
  // Stable explanation of why incompatible_value cannot participate.
  iree_string_view_t incompatible_reason;
} loom_spirv_cooperative_arithmetic_match_t;

#include "loom/target/arch/spirv/lower/cooperative_arithmetic_rows.inl"

enum {
  LOOM_SPIRV_COOPERATIVE_ARITHMETIC_PLAN = 0x434d,
  LOOM_SPIRV_COOPERATIVE_CALL_PLAN = 0x434e,
};

typedef struct loom_spirv_cooperative_call_t {
  // Descriptor fixing the native matrix type and scalar call arity.
  const loom_low_descriptor_t* descriptor;
  // Specialization published before any selected instruction is emitted.
  const loom_symbol_ref_t* callee;
} loom_spirv_cooperative_call_t;

static uint8_t loom_spirv_cooperative_arithmetic_slot(const loom_op_t* op) {
  const uint32_t index = (uint32_t)op->kind - LOOM_OP_VECTOR_ADDF;
  return index < IREE_ARRAYSIZE(kCooperativeArithmeticSlots)
             ? kCooperativeArithmeticSlots[index]
             : 0;
}

static bool loom_spirv_cooperative_arithmetic_candidate(const loom_op_t* op) {
  const loom_vector_scalarization_t* lane =
      loom_vector_scalarization_lookup(op->kind);
  // Bitfield extraction also permits changing width. Only equal native
  // matrix types survive the representation match below.
  return lane && (lane->same_type_result_count == 1 ||
                  loom_vector_bitfield_extracts_isa(op) ||
                  loom_vector_bitfield_extractu_isa(op));
}

// Native arithmetic and authorized scalar primitives need no generated
// definition. A positive zero-sign requirement needs the complete recipe.
static uint32_t loom_spirv_cooperative_native_descriptor(
    const loom_spirv_cooperative_arithmetic_row_t* row, const loom_op_t* op) {
  const uint8_t slot = loom_spirv_cooperative_arithmetic_slot(op);
  return slot &&
                 iree_all_bits_set(
                     op->instance_flags,
                     kCooperativeArithmeticRequiredFlags[slot - 1]) &&
                 !(op->instance_flags &
                   LOOM_VECTOR_TRIGONOMETRYMATHFLAGS_PRESERVE)
             ? row->descriptors[slot - 1]
             : 0;
}

static void loom_spirv_cooperative_arithmetic_record_incompatible_value(
    loom_value_id_t value, uint16_t value_index, iree_string_view_t reason,
    loom_spirv_cooperative_arithmetic_match_t* match) {
  if (match->incompatible_value != LOOM_VALUE_ID_INVALID) {
    return;
  }
  match->incompatible_value = value;
  match->incompatible_value_index = value_index;
  match->incompatible_reason = reason;
}

static loom_spirv_cooperative_arithmetic_match_t
loom_spirv_cooperative_arithmetic_match(const loom_module_t* module,
                                        const loom_value_fact_table_t* facts,
                                        const loom_op_t* op) {
  loom_spirv_cooperative_arithmetic_match_t match = {
      .incompatible_value = LOOM_VALUE_ID_INVALID,
  };
  loom_spirv_value_type_t type = {0};
  bool has_type = false;
  bool compatible = true;
  for (uint16_t i = 0; i <= op->operand_count; ++i) {
    const loom_value_id_t value = i == op->operand_count
                                      ? loom_op_const_results(op)[0]
                                      : loom_op_const_operands(op)[i];
    loom_vector_fragment_fact_t fragment;
    loom_spirv_value_type_t operand_type;
    const bool native = loom_spirv_matrix_fragment(facts, value, &fragment);
    match.has_native_value |= native;
    if (!native) {
      compatible = false;
      loom_spirv_cooperative_arithmetic_record_incompatible_value(
          value, i,
          IREE_SV("is an ordinary per-thread vector rather than an opaque "
                  "cooperative matrix"),
          &match);
    } else if (!loom_spirv_matrix_fragment_type(module, facts, value, fragment,
                                                &operand_type)) {
      compatible = false;
      loom_spirv_cooperative_arithmetic_record_incompatible_value(
          value, i,
          IREE_SV("has no native Vulkan cooperative matrix representation"),
          &match);
    } else if (!has_type) {
      type = operand_type;
      has_type = true;
    } else if (!loom_spirv_value_type_equal(type, operand_type)) {
      compatible = false;
      loom_spirv_cooperative_arithmetic_record_incompatible_value(
          value, i,
          IREE_SV("uses a different cooperative matrix role, shape, or "
                  "numeric type"),
          &match);
    }
  }
  if (!compatible) {
    return match;
  }
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(kCooperativeArithmeticRows);
       ++i) {
    if (loom_spirv_value_type_equal(type, kCooperativeArithmeticRows[i].type)) {
      match.row = &kCooperativeArithmeticRows[i];
      return match;
    }
  }
  return match;
}

static iree_string_view_t loom_spirv_cooperative_arithmetic_value_role(
    uint16_t value_index, uint16_t operand_count) {
  if (value_index == operand_count) {
    return IREE_SV("result");
  }
  if (operand_count == 1) {
    return IREE_SV("operand");
  }
  if (value_index == 0) {
    return IREE_SV("left operand");
  }
  if (value_index == 1) {
    return IREE_SV("right operand");
  }
  return IREE_SV("operand");
}

iree_status_t loom_spirv_query_cooperative_arithmetic(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_op_t* source_op,
    loom_target_contract_query_result_t* out_result) {
  (void)user_data;
  *out_result = loom_target_contract_query_result_empty();
  if (!loom_spirv_cooperative_arithmetic_candidate(source_op)) {
    return iree_ok_status();
  }
  const loom_spirv_cooperative_arithmetic_match_t match =
      loom_spirv_cooperative_arithmetic_match(
          environment->module, environment->fact_table, source_op);
  if (!match.has_native_value) {
    return iree_ok_status();
  }
  if (environment->vector_lane_projection.source_lane_count != 0) {
    out_result->outcome = LOOM_TARGET_CONTRACT_QUERY_UNSUPPORTED;
    out_result->projection_flags =
        LOOM_TARGET_CONTRACT_PROJECTION_FLAG_WHOLE_VALUE;
    return iree_ok_status();
  }
  if (match.incompatible_value != LOOM_VALUE_ID_INVALID) {
    return loom_spirv_matrix_contract_query_reject_incompatible_value(
        environment, source_op,
        loom_spirv_cooperative_arithmetic_value_role(
            match.incompatible_value_index, source_op->operand_count),
        match.incompatible_value, match.incompatible_reason, out_result);
  }
  const loom_low_descriptor_t* descriptor = NULL;
  if (match.row) {
    const uint32_t native =
        loom_spirv_cooperative_native_descriptor(match.row, source_op);
    descriptor = loom_low_descriptor_set_descriptor_at(
        environment->descriptor_set,
        native ? native - 1 : match.row->calls[source_op->operand_count - 1]);
  }
  uint64_t missing_features = 0;
  if (descriptor != NULL) {
    const loom_low_descriptor_layout_t* layout =
        loom_low_descriptor_layout(environment->descriptor_set, descriptor);
    const uint64_t required_features =
        environment->descriptor_set
            ->feature_mask_words[layout->feature_mask_word_start];
    missing_features =
        required_features &
        ~loom_target_contract_query_environment_bundle(environment)
             ->config->contract_feature_bits;
  }
  if (descriptor == NULL || missing_features != 0) {
    IREE_RETURN_IF_ERROR(loom_spirv_matrix_contract_query_reject(
        environment, source_op,
        missing_features ? IREE_SV("cooperative_matrix.arithmetic_features")
                         : IREE_SV("cooperative_matrix.arithmetic_types"),
        0, 0, missing_features, out_result));
    out_result->outcome = LOOM_TARGET_CONTRACT_QUERY_TERMINAL_REJECTION;
    return iree_ok_status();
  }
  out_result->outcome = LOOM_TARGET_CONTRACT_QUERY_LEGAL;
  out_result->selected_descriptor = descriptor;
  return iree_ok_status();
}

bool loom_spirv_cooperative_arithmetic_plan_isa(loom_low_lower_plan_t plan) {
  return plan.id == LOOM_SPIRV_COOPERATIVE_ARITHMETIC_PLAN ||
         plan.id == LOOM_SPIRV_COOPERATIVE_CALL_PLAN;
}

iree_status_t loom_spirv_select_cooperative_arithmetic(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t* out_plan) {
  *out_plan = loom_low_lower_plan_empty();
  if (!loom_spirv_cooperative_arithmetic_candidate(source_op)) {
    return iree_ok_status();
  }
  const loom_spirv_cooperative_arithmetic_match_t match =
      loom_spirv_cooperative_arithmetic_match(
          loom_low_lower_context_module(context),
          loom_low_lower_context_fact_table(context), source_op);
  const loom_spirv_cooperative_arithmetic_row_t* row = match.row;
  if (row == NULL) {
    return iree_ok_status();
  }

  const uint32_t native =
      loom_spirv_cooperative_native_descriptor(row, source_op);
  const loom_low_descriptor_t* descriptor =
      loom_low_descriptor_set_descriptor_at(
          loom_low_lower_context_descriptor_set(context),
          native ? native - 1 : row->calls[source_op->operand_count - 1]);
  *out_plan = loom_low_lower_plan_make(LOOM_SPIRV_COOPERATIVE_ARITHMETIC_PLAN,
                                       descriptor);
  loom_low_lower_participation_t participation;
  IREE_RETURN_IF_ERROR(loom_low_lower_source_subgroup_participation(
      context, source_op, &participation));
  if (participation.kind != LOOM_LOW_LOWER_PARTICIPATION_FULL) {
    const loom_diagnostic_param_t params[] = {
        loom_param_string(loom_low_lower_context_target_key(context)),
        loom_param_string(loom_low_lower_context_export_name(context)),
        loom_param_string(loom_low_lower_context_config_key(context)),
        loom_param_string(loom_low_lower_context_function_name(context)),
        loom_param_string(
            loom_op_name(loom_low_lower_context_module(context), source_op)),
        loom_param_string(IREE_SV("spirv.cooperative_matrix")),
        loom_param_string(IREE_SV("full_subgroup_participation")),
    };
    return loom_low_lower_emit_error_ref(context, source_op,
                                         LOOM_ERR_TARGET_039_REF, params,
                                         IREE_ARRAYSIZE(params));
  }
  if (!native) {
    const loom_low_lower_component_functions_t* functions =
        loom_low_lower_context_component_functions(context);
    // Standalone function lowering cannot publish a new module definition.
    if (!functions) {
      *out_plan = loom_low_lower_plan_empty();
      return iree_ok_status();
    }
    loom_spirv_cooperative_call_t* call = NULL;
    IREE_RETURN_IF_ERROR(loom_low_lower_allocate_function_array(
        context, 1, sizeof(*call), (void**)&call));
    call->descriptor = descriptor;
    IREE_RETURN_IF_ERROR(functions->request(functions->user_data, context,
                                            source_op, &call->callee));
    *out_plan =
        loom_low_lower_plan_make(LOOM_SPIRV_COOPERATIVE_CALL_PLAN, call);
  }
  loom_type_t matrix_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_spirv_cooperative_matrix_type_make(
      loom_low_lower_context_module(context), row->type.cooperative_matrix.rows,
      row->type.cooperative_matrix.columns, row->type.scalar_type,
      row->type.cooperative_matrix.scope, row->type.cooperative_matrix.use,
      &matrix_type));
  loom_type_t result_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_low_lower_make_typed_register_type(
      context, SPIRV_LOGICAL_CORE_REG_CLASS_ID_ID, 1, matrix_type,
      &result_type));
  return loom_low_lower_plan_value_type(
      context, loom_op_const_results(source_op)[0], result_type);
}

iree_status_t loom_spirv_emit_cooperative_arithmetic(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t plan) {
  const loom_spirv_cooperative_call_t* call =
      plan.id == LOOM_SPIRV_COOPERATIVE_CALL_PLAN ? plan.target_data : NULL;
  const loom_low_lower_resolved_descriptor_t descriptor = {
      .descriptor = call ? call->descriptor : plan.target_data};
  loom_value_id_t operands[3];
  for (uint16_t i = 0; i < source_op->operand_count; ++i) {
    operands[i] = loom_low_lower_lookup_value(
        context, loom_op_const_operands(source_op)[i]);
  }
  loom_named_attr_t immediate;
  loom_named_attr_slice_t attributes = loom_named_attr_slice_empty();
  if (loom_low_descriptor_layout(loom_low_lower_context_descriptor_set(context),
                                 descriptor.descriptor)
          ->immediate_count != 0) {
    IREE_RETURN_IF_ERROR(loom_module_intern_string(
        loom_low_lower_context_module(context),
        call ? IREE_SV("callee") : IREE_SV("fastmath"), &immediate.name_id));
    immediate.value = call ? loom_attr_symbol(*call->callee)
                           : loom_attr_i64(source_op->instance_flags &
                                           LOOM_VECTOR_FASTMATHFLAGS_CONTRACT);
    attributes = loom_make_named_attr_slice(&immediate, 1);
  }
  const loom_value_id_t result = loom_op_const_results(source_op)[0];
  const loom_type_t type = loom_low_lower_value_binding_type(context, result);
  loom_op_t* emitted = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
      context, &descriptor, operands, source_op->operand_count, attributes,
      &type, 1, NULL, 0, source_op->location, &emitted));
  return loom_low_lower_bind_value(context, result,
                                   loom_op_const_results(emitted)[0]);
}
