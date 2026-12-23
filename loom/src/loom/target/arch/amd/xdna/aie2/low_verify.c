// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/low_verify.h"

#include "loom/codegen/low/diagnostics.h"
#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/ir/module.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/target/arch/amd/xdna/aie2/core_structure.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"
#include "loom/target/registers.h"

typedef struct loom_aie2_low_verify_state_t {
  // Module containing the current function.
  const loom_module_t* module;
  // Target resolved for the current core program.
  const loom_low_resolved_target_t* target;
  // Borrowed function name used in diagnostics.
  iree_string_view_t function_name;
} loom_aie2_low_verify_state_t;

#define LOOM_AIE2_LOW_TARGET_CONTEXT_PARAM_COUNT 5

static void loom_aie2_low_make_target_context_params(
    const loom_aie2_low_verify_state_t* state, const loom_op_t* op,
    loom_diagnostic_param_t* params) {
  params[0] = loom_param_string(loom_low_diagnostic_target_key(state->target));
  params[1] = loom_param_string(loom_low_diagnostic_export_name(state->target));
  params[2] = loom_param_string(loom_low_diagnostic_config_key(state->target));
  params[3] = loom_param_string(state->function_name);
  params[4] =
      loom_param_string(loom_low_diagnostic_operation_name(state->module, op));
}

static iree_status_t loom_aie2_low_emit_target_context_error(
    loom_low_verify_context_t* context,
    const loom_aie2_low_verify_state_t* state, const loom_op_t* op,
    const loom_error_def_t* error, const loom_diagnostic_param_t* extra_params,
    iree_host_size_t extra_param_count) {
  IREE_ASSERT_LE(extra_param_count, 4);
  loom_diagnostic_param_t params[LOOM_AIE2_LOW_TARGET_CONTEXT_PARAM_COUNT + 4];
  loom_aie2_low_make_target_context_params(state, op, params);
  for (iree_host_size_t i = 0; i < extra_param_count; ++i) {
    params[LOOM_AIE2_LOW_TARGET_CONTEXT_PARAM_COUNT + i] = extra_params[i];
  }
  return loom_low_verify_context_emit(
      context, op, error, params,
      LOOM_AIE2_LOW_TARGET_CONTEXT_PARAM_COUNT + extra_param_count);
}

static iree_status_t loom_aie2_low_verify_begin_function(
    const loom_low_verify_provider_t* provider,
    loom_low_verify_context_t* context, void** out_provider_state) {
  (void)provider;
  *out_provider_state = NULL;
  const loom_low_resolved_target_t* target =
      loom_low_verify_context_target(context);
  if (target->descriptor_set == NULL ||
      target->descriptor_set->stable_id != AIE2_CORE_DESCRIPTOR_SET_ID) {
    return iree_ok_status();
  }
  loom_aie2_low_verify_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      loom_low_verify_context_arena(context), sizeof(*state), (void**)&state));
  *state = (loom_aie2_low_verify_state_t){
      .module = loom_low_verify_context_module(context),
      .target = target,
      .function_name = loom_low_diagnostic_function_name(
          loom_low_verify_context_module(context),
          loom_low_verify_context_function_op(context)),
  };
  *out_provider_state = state;
  return iree_ok_status();
}

static iree_status_t loom_aie2_low_verify_pointer_result(
    loom_low_verify_context_t* context,
    const loom_aie2_low_verify_state_t* state, const loom_op_t* op,
    loom_value_id_t result) {
  const loom_type_t result_type = loom_module_value_type(state->module, result);
  // Shared Low verification diagnoses non-register and foreign-descriptor
  // results. This provider owns the narrower AIE2 local-address contract.
  if (!loom_low_type_is_register(result_type) ||
      loom_low_register_type_descriptor_set_stable_id(result_type) !=
          AIE2_CORE_DESCRIPTOR_SET_ID) {
    return iree_ok_status();
  }
  if (loom_low_register_type_class_id(result_type) ==
          AIE2_CORE_REG_CLASS_ID_EP &&
      loom_low_register_type_unit_count(result_type) == 1) {
    return iree_ok_status();
  }
  const loom_diagnostic_param_t params[] = {
      loom_param_with_field_ref(
          loom_param_string(IREE_SV("result")),
          loom_diagnostic_field_ref(LOOM_DIAGNOSTIC_FIELD_RESULT, 0)),
      loom_param_type(result_type),
      loom_param_string(
          IREE_SV("register class in [amd.xdna.aie2.ep] with 1 unit(s)")),
  };
  return loom_low_verify_context_emit(context, op, LOOM_ERR_TYPE_004, params,
                                      IREE_ARRAYSIZE(params));
}

static iree_status_t loom_aie2_low_verify_branch_condition(
    loom_low_verify_context_t* context,
    const loom_aie2_low_verify_state_t* state, const loom_op_t* op) {
  const loom_type_t condition_type =
      loom_module_value_type(state->module, loom_low_cond_br_condition(op));
  if (loom_low_type_is_register(condition_type) &&
      loom_low_register_type_descriptor_set_stable_id(condition_type) !=
          AIE2_CORE_DESCRIPTOR_SET_ID) {
    return iree_ok_status();
  }
  if (loom_low_type_is_register(condition_type) &&
      loom_low_register_type_class_id(condition_type) ==
          AIE2_CORE_REG_CLASS_ID_ER &&
      loom_low_register_type_unit_count(condition_type) == 1) {
    return iree_ok_status();
  }
  const loom_diagnostic_param_t extra_params[] = {
      loom_param_type(condition_type),
      loom_param_string(IREE_SV("reg<amd.xdna.aie2.er>")),
  };
  return loom_aie2_low_emit_target_context_error(
      context, state, op, LOOM_ERR_TARGET_035, extra_params,
      IREE_ARRAYSIZE(extra_params));
}

static bool loom_aie2_low_core_descriptor_is_physical_control(
    const loom_low_descriptor_packet_t* packet) {
  if (packet->kind == LOOM_LOW_DESCRIPTOR_PACKET_COND_BR) {
    return true;
  }
  switch (packet->descriptor_ordinal) {
    case AIE2_CORE_DESCRIPTOR_REF_JL:
    case AIE2_CORE_DESCRIPTOR_REF_JL_IND:
    case AIE2_CORE_DESCRIPTOR_REF_JNZ:
    case AIE2_CORE_DESCRIPTOR_REF_JNZD:
    case AIE2_CORE_DESCRIPTOR_REF_JZ:
    case AIE2_CORE_DESCRIPTOR_REF_J_JUMP_IMM:
    case AIE2_CORE_DESCRIPTOR_REF_J_JUMP_IND:
    case AIE2_CORE_DESCRIPTOR_REF_RET:
      return true;
    default:
      return false;
  }
}

static bool loom_aie2_low_verify_is_core_body_op(
    const loom_low_verify_context_t* context, const loom_op_t* op) {
  const loom_region_t* function_body =
      loom_low_verify_context_function_body(context);
  return op->parent_block != NULL &&
         op->parent_block->parent_region == function_body;
}

static iree_status_t loom_aie2_low_verify_emit_unsupported_core_op(
    loom_low_verify_context_t* context,
    const loom_aie2_low_verify_state_t* state, const loom_op_t* op) {
  return loom_aie2_low_emit_target_context_error(context, state, op,
                                                 LOOM_ERR_TARGET_001, NULL, 0);
}

static iree_status_t loom_aie2_low_verify_op(
    const loom_low_verify_provider_t* provider,
    loom_low_verify_context_t* context, void* provider_state,
    const loom_low_descriptor_packet_t* packet) {
  (void)provider;
  const loom_aie2_low_verify_state_t* state = provider_state;
  if (state == NULL || loom_low_verify_context_should_stop(context) ||
      !loom_aie2_low_verify_is_core_body_op(context, packet->op)) {
    return iree_ok_status();
  }
  if (loom_low_resource_isa(packet->op) &&
      loom_low_resource_import_kind(packet->op) ==
          LOOM_LOW_RESOURCE_IMPORT_KIND_NATIVE_POINTER) {
    IREE_RETURN_IF_ERROR(loom_aie2_low_verify_pointer_result(
        context, state, packet->op, loom_low_resource_result(packet->op)));
  } else if (loom_low_storage_address_isa(packet->op)) {
    IREE_RETURN_IF_ERROR(loom_aie2_low_verify_pointer_result(
        context, state, packet->op,
        loom_low_storage_address_result(packet->op)));
  } else if (loom_low_cond_br_isa(packet->op)) {
    IREE_RETURN_IF_ERROR(
        loom_aie2_low_verify_branch_condition(context, state, packet->op));
  }
  if (loom_low_verify_context_should_stop(context)) {
    return iree_ok_status();
  }
  if (packet->kind != LOOM_LOW_DESCRIPTOR_PACKET_NONE) {
    if (!loom_aie2_low_core_descriptor_is_physical_control(packet)) {
      return iree_ok_status();
    }
    const loom_diagnostic_param_t extra_params[] = {
        loom_param_string(IREE_SV("structural Low control flow")),
    };
    return loom_aie2_low_emit_target_context_error(
        context, state, packet->op, LOOM_ERR_TARGET_032, extra_params,
        IREE_ARRAYSIZE(extra_params));
  }
  if (loom_aie2_core_structure_classify(packet->op) !=
      LOOM_AIE2_CORE_STRUCTURE_UNSUPPORTED) {
    return iree_ok_status();
  }
  return loom_aie2_low_verify_emit_unsupported_core_op(context, state,
                                                       packet->op);
}

const loom_low_verify_provider_t loom_aie2_low_verify_provider = {
    .name = IREE_SVL("amd-xdna-aie2"),
    .scope = {.target_stable_id = AIE2_CORE_TARGET_ID},
    .begin_function = loom_aie2_low_verify_begin_function,
    .verify_op = loom_aie2_low_verify_op,
};
