// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie/matrix.h"

#include <stdint.h>

#include "iree/base/api.h"
#include "loom/ir/module.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/vector/ops.h"

typedef enum loom_aie_matrix_rejection_bit_e {
  LOOM_AIE_MATRIX_REJECTION_SHAPE = 1u << 0,
  LOOM_AIE_MATRIX_REJECTION_PAYLOAD = 1u << 1,
  LOOM_AIE_MATRIX_REJECTION_FRAGMENT = 1u << 2,
  LOOM_AIE_MATRIX_REJECTION_CLAMP = 1u << 3,
} loom_aie_matrix_rejection_bit_t;

typedef enum loom_aie_matrix_add_e {
  LOOM_AIE_MATRIX_ADD_NONE,
  LOOM_AIE_MATRIX_ADD_FUSED,
  LOOM_AIE_MATRIX_ADD_SATURATING,
} loom_aie_matrix_add_t;

typedef struct loom_aie_matrix_mma_plan_t {
  // Static class and RHS state rules selected with this plan.
  const loom_aie_matrix_rules_t* rules;
  // Native 8x8x8 matrix operation packet.
  loom_low_lower_resolved_descriptor_t operation_descriptor;
  // Where the addend participates in the reduction.
  loom_aie_matrix_add_t add;
  // Exact AIE matrix control word.
  uint16_t control;
} loom_aie_matrix_mma_plan_t;

static loom_low_lower_resolved_descriptor_t loom_aie_matrix_descriptor(
    const loom_low_descriptor_set_t* descriptor_set, uint32_t ordinal) {
  return (loom_low_lower_resolved_descriptor_t){
      .descriptor = &descriptor_set->descriptors[ordinal],
  };
}

static bool loom_aie_matrix_numeric_mode(
    loom_contract_numeric_type_t lhs, loom_contract_numeric_type_t rhs,
    loom_aie_matrix_numeric_mode_t* out_mode) {
  if (lhs == LOOM_CONTRACT_NUMERIC_BFP16EBS8 &&
      rhs == LOOM_CONTRACT_NUMERIC_BFP16EBS8) {
    *out_mode = LOOM_AIE_MATRIX_NUMERIC_BFP;
    return true;
  }
  if ((lhs != LOOM_CONTRACT_NUMERIC_I8 && lhs != LOOM_CONTRACT_NUMERIC_U8) ||
      (rhs != LOOM_CONTRACT_NUMERIC_I8 && rhs != LOOM_CONTRACT_NUMERIC_U8)) {
    return false;
  }
  *out_mode =
      (loom_aie_matrix_numeric_mode_t)((lhs == LOOM_CONTRACT_NUMERIC_U8 ? 1u
                                                                        : 0u) |
                                       (rhs == LOOM_CONTRACT_NUMERIC_U8 ? 2u
                                                                        : 0u));
  return true;
}

static bool loom_aie_matrix_encoded_operand_is_native_unscaled(
    const loom_contract_encoded_operand_t* encoded) {
  if (encoded->available_auxiliary_operands != 0 ||
      encoded->required_auxiliary_operands != 0) {
    return false;
  }
  const loom_value_fact_encoded_operand_schema_t source_schema =
      encoded->source_schema.encoded_operand;
  const loom_value_fact_encoded_operand_schema_t target_schema =
      encoded->target_schema.encoded_operand;
  if (loom_value_fact_encoded_operand_schema_is_unknown(source_schema) &&
      loom_value_fact_encoded_operand_schema_is_unknown(target_schema)) {
    return encoded->source_schema.static_spec_encoding_id == 0 &&
           encoded->target_schema.static_spec_encoding_id == 0;
  }
  if (!loom_value_fact_encoded_operand_schema_equal(source_schema,
                                                    target_schema)) {
    return false;
  }

  loom_value_fact_encoded_operand_schema_t interpretation = source_schema;
  interpretation.element_format = 0;
  interpretation.payload_packing = 0;
  interpretation.payload_register_count = 0;
  interpretation.payload_element_count = 0;
  if (source_schema.element_format ==
          LOOM_VALUE_FACT_NUMERIC_FORMAT_BFP16EBS8 &&
      interpretation.rounding_policy ==
          LOOM_VALUE_FACT_ROUNDING_POLICY_FLUSH_SUBNORMAL) {
    interpretation.rounding_policy = 0;
  }
  return source_schema.element_format != 0 &&
         source_schema.payload_packing ==
             LOOM_VALUE_FACT_PAYLOAD_PACKING_TARGET_FRAGMENT &&
         source_schema.payload_register_count != 0 &&
         source_schema.payload_element_count != 0 &&
         loom_value_fact_encoded_operand_schema_is_unknown(interpretation);
}

static loom_aie_matrix_rejection_bit_t loom_aie_matrix_select(
    const loom_aie_matrix_rules_t* rules,
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_contract_request_t* request,
    loom_aie_matrix_mma_plan_t* out_plan) {
  loom_aie_matrix_numeric_mode_t numeric_mode;
  if (request->shape.m != 8 || request->shape.n != 8 || request->shape.k != 8 ||
      request->shape.block_count != 1 || request->k_group_size != 8) {
    return LOOM_AIE_MATRIX_REJECTION_SHAPE;
  }
  const bool is_bfp =
      request->lhs.numeric_type == LOOM_CONTRACT_NUMERIC_BFP16EBS8;
  const loom_contract_numeric_type_t accumulator_type =
      is_bfp ? LOOM_CONTRACT_NUMERIC_F32 : LOOM_CONTRACT_NUMERIC_I32;
  const uint16_t operand_register_count = is_bfp ? 18 : 16;
  if (request->kind != LOOM_CONTRACT_KIND_MATRIX_MULTIPLY ||
      request->arithmetic != (is_bfp ? LOOM_CONTRACT_ARITHMETIC_MIXED_DOT
                                     : LOOM_CONTRACT_ARITHMETIC_INTEGER_DOT) ||
      request->capability_class != LOOM_CONTRACT_CAPABILITY_CLASS_MATRIX ||
      request->lhs.role != LOOM_CONTRACT_OPERAND_ROLE_LHS ||
      request->rhs.role != LOOM_CONTRACT_OPERAND_ROLE_RHS ||
      request->accumulator.role != LOOM_CONTRACT_OPERAND_ROLE_ACCUMULATOR ||
      request->result.role != LOOM_CONTRACT_OPERAND_ROLE_RESULT ||
      !loom_aie_matrix_numeric_mode(request->lhs.numeric_type,
                                    request->rhs.numeric_type, &numeric_mode) ||
      rules->operations[numeric_mode].multiply == UINT32_MAX ||
      request->accumulator.numeric_type != accumulator_type ||
      request->result.numeric_type != accumulator_type ||
      request->lhs.payload_register_count != operand_register_count ||
      request->rhs.payload_register_count != operand_register_count ||
      request->accumulator.payload_register_count != 64 ||
      request->result.payload_register_count != 64 ||
      request->lhs.payload_element_count != 64 ||
      request->rhs.payload_element_count != 64 ||
      request->accumulator.payload_element_count != 64 ||
      request->result.payload_element_count != 64 ||
      !loom_aie_matrix_encoded_operand_is_native_unscaled(
          &request->lhs.encoded) ||
      !loom_aie_matrix_encoded_operand_is_native_unscaled(
          &request->rhs.encoded) ||
      !loom_aie_matrix_encoded_operand_is_native_unscaled(
          &request->accumulator.encoded) ||
      !loom_aie_matrix_encoded_operand_is_native_unscaled(
          &request->result.encoded)) {
    return LOOM_AIE_MATRIX_REJECTION_PAYLOAD;
  }
  if (request->fragment.atom_bits != LOOM_CONTRACT_FRAGMENT_INTERNAL ||
      request->fragment.vector_bit_width != 0 ||
      request->fragment.source_lane_count != 64 ||
      request->fragment.result_lane_count != 64 ||
      request->fragment.subgroup_size != 0) {
    return LOOM_AIE_MATRIX_REJECTION_FRAGMENT;
  }
  // Each byte product has magnitude at most 255^2. The whole eight-term
  // reduction fits in i32, so only its final addition needs to saturate.
  loom_aie_matrix_add_t add = LOOM_AIE_MATRIX_ADD_NONE;
  if (!request->accumulator_payload_is_zero) {
    if (iree_any_bit_set(request->result.encoded.required_capability_flags,
                         LOOM_CONTRACT_CAPABILITY_CLAMP)) {
      if (is_bfp || !rules->emit_saturating_add) {
        return LOOM_AIE_MATRIX_REJECTION_CLAMP;
      }
      add = LOOM_AIE_MATRIX_ADD_SATURATING;
    } else {
      add = LOOM_AIE_MATRIX_ADD_FUSED;
    }
  }
  // B-mode selects the product shape. Bits 9 and 8 select signed left
  // and right inputs independently. On a staged RHS machine the same
  // native packet implements both operations, with bit 0 ignoring the addend.
  static const uint16_t kControls[LOOM_AIE_MATRIX_NUMERIC_COUNT_] = {
      [LOOM_AIE_MATRIX_NUMERIC_S8S8] = 776,
      [LOOM_AIE_MATRIX_NUMERIC_U8S8] = 264,
      [LOOM_AIE_MATRIX_NUMERIC_S8U8] = 520,
      [LOOM_AIE_MATRIX_NUMERIC_U8U8] = 8,
      [LOOM_AIE_MATRIX_NUMERIC_BFP] = 780,
  };
  const bool fused = add == LOOM_AIE_MATRIX_ADD_FUSED;
  const loom_aie_matrix_instructions_t* instructions =
      &rules->operations[numeric_mode];
  *out_plan = (loom_aie_matrix_mma_plan_t){
      .rules = rules,
      .operation_descriptor = loom_aie_matrix_descriptor(
          descriptor_set,
          fused ? instructions->accumulate : instructions->multiply),
      .add = add,
      .control = kControls[numeric_mode] | (rules->assignments && !fused),
  };
  return 0;
}

static iree_string_view_t loom_aie_matrix_rejection_constraint(
    loom_aie_matrix_rejection_bit_t rejection) {
  switch (rejection) {
    case LOOM_AIE_MATRIX_REJECTION_SHAPE:
      return IREE_SV("aie.matrix.tile_shape");
    case LOOM_AIE_MATRIX_REJECTION_PAYLOAD:
      return IREE_SV("aie.matrix.payload");
    case LOOM_AIE_MATRIX_REJECTION_FRAGMENT:
      return IREE_SV("aie.matrix.fragment");
    case LOOM_AIE_MATRIX_REJECTION_CLAMP:
      return IREE_SV("aie.matrix.clamp");
  }
  return IREE_SV("aie.matrix.contract");
}

static loom_contract_vector_mma_options_t loom_aie_matrix_options(void) {
  return (loom_contract_vector_mma_options_t){
      .fragment_projection =
          LOOM_CONTRACT_VECTOR_MMA_FRAGMENT_PROJECTION_EXPLICIT,
      .k_group_size = 8,
      .fragment =
          (loom_contract_fragment_t){
              .atom_bits = LOOM_CONTRACT_FRAGMENT_INTERNAL,
              .source_lane_count = 64,
              .result_lane_count = 64,
          },
      .capability_class = LOOM_CONTRACT_CAPABILITY_CLASS_MATRIX,
      .policy = LOOM_LOWERING_POLICY_TARGET_PRIMITIVE_REQUIRED,
  };
}

iree_status_t loom_aie_descriptor_matrix_options(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_target_contract_descriptor_matrix_rule_t* rule,
    loom_contract_vector_mma_options_t* out_options) {
  (void)user_data;
  (void)environment;
  (void)rule;
  *out_options = loom_aie_matrix_options();
  return iree_ok_status();
}

iree_status_t loom_aie_descriptor_matrix_query(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_target_contract_descriptor_matrix_rule_t* rule,
    const loom_op_t* source_op, const loom_contract_request_t* request,
    loom_target_contract_query_result_t* out_result) {
  const loom_aie_matrix_rules_t* rules =
      (const loom_aie_matrix_rules_t*)user_data;
  *out_result = loom_target_contract_query_result_empty();

  loom_aie_matrix_mma_plan_t selection;
  const loom_aie_matrix_rejection_bit_t rejection = loom_aie_matrix_select(
      rules, environment->descriptor_set, request, &selection);
  if (rejection != 0) {
    return loom_low_lower_descriptor_matrix_reject(
        environment, rule, source_op,
        loom_aie_matrix_rejection_constraint(rejection), 0, rejection, 0,
        out_result);
  }

  out_result->outcome = LOOM_TARGET_CONTRACT_QUERY_LEGAL;
  out_result->selected_descriptor = selection.operation_descriptor.descriptor;
  return iree_ok_status();
}

iree_status_t loom_aie_select_matrix_plan(const loom_aie_matrix_rules_t* rules,
                                          loom_low_lower_plan_id_t id,
                                          loom_low_lower_context_t* context,
                                          const loom_op_t* source_op,
                                          loom_low_lower_plan_t* out_plan) {
  *out_plan = loom_low_lower_plan_empty();
  const loom_contract_vector_mma_options_t options = loom_aie_matrix_options();
  loom_contract_request_t request = {0};
  loom_aie_matrix_mma_plan_t selection;
  if (!loom_contract_request_from_vector_mma_op(
          loom_low_lower_context_module(context),
          loom_low_lower_context_fact_table(context), source_op, &options,
          &request, NULL) ||
      loom_aie_matrix_select(rules,
                             loom_low_lower_context_descriptor_set(context),
                             &request, &selection) != 0) {
    return iree_ok_status();
  }

  loom_aie_matrix_mma_plan_t* plan;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_allocate_plan_data(context, sizeof(*plan), (void**)&plan));
  *plan = selection;
  loom_type_t result_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
      context, rules->accumulator_class, rules->accumulator_units,
      &result_type));
  IREE_RETURN_IF_ERROR(loom_low_lower_plan_value_type(
      context, loom_vector_mma_result(source_op), result_type));
  *out_plan = loom_low_lower_plan_make(id, plan);
  return iree_ok_status();
}

void loom_aie_mark_matrix_plan_demands(loom_low_lower_context_t* context,
                                       const loom_op_t* source_op,
                                       loom_low_lower_plan_t plan) {
  const loom_aie_matrix_mma_plan_t* matrix_plan =
      (const loom_aie_matrix_mma_plan_t*)plan.target_data;
  loom_low_lower_require_source_value_storage(context,
                                              loom_vector_mma_lhs(source_op));
  loom_low_lower_require_source_value_storage(context,
                                              loom_vector_mma_rhs(source_op));
  if (matrix_plan->add != LOOM_AIE_MATRIX_ADD_NONE) {
    loom_low_lower_require_source_value_storage(
        context, loom_vector_mma_init(source_op));
  }
}

void loom_aie_describe_matrix_plan(loom_low_lower_context_t* context,
                                   const loom_op_t* source_op,
                                   loom_low_lower_plan_t plan,
                                   loom_low_lower_plan_report_t* out_report) {
  (void)source_op;
  const loom_aie_matrix_mma_plan_t* matrix_plan =
      (const loom_aie_matrix_mma_plan_t*)plan.target_data;
  *out_report = (loom_low_lower_plan_report_t){
      .plan_key = loom_low_descriptor_set_string(
          loom_low_lower_context_descriptor_set(context),
          matrix_plan->operation_descriptor.descriptor->mnemonic_string_ref),
  };
}

iree_status_t loom_aie_emit_matrix_control(loom_low_lower_context_t* context,
                                           loom_location_id_t location,
                                           uint32_t descriptor,
                                           uint16_t reg_class, uint16_t value,
                                           loom_value_id_t* out_control) {
  const loom_low_descriptor_set_t* set =
      loom_low_lower_context_descriptor_set(context);
  const loom_low_lower_resolved_descriptor_t instruction =
      loom_aie_matrix_descriptor(set, descriptor);
  const loom_low_immediate_t* immediate =
      &set->immediates[loom_low_descriptor_layout(set, instruction.descriptor)
                           ->immediate_start];
  loom_type_t type;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_make_register_type(context, reg_class, 1, &type));
  loom_named_attr_t attr = {.value = loom_attr_i64(value)};
  IREE_RETURN_IF_ERROR(loom_module_intern_string(
      loom_low_lower_context_module(context),
      loom_low_descriptor_set_string(set, immediate->field_name_string_ref),
      &attr.name_id));
  loom_op_t* op;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_const(
      context, &instruction, loom_make_named_attr_slice(&attr, 1), type,
      location, &op));
  *out_control = loom_low_const_result(op);
  return iree_ok_status();
}

static iree_status_t loom_aie_emit_matrix_mma(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_aie_matrix_mma_plan_t* plan) {
  const loom_value_id_t lhs =
      loom_low_lower_lookup_value(context, loom_vector_mma_lhs(source_op));
  loom_value_id_t rhs =
      loom_low_lower_lookup_value(context, loom_vector_mma_rhs(source_op));
  loom_value_id_t init = LOOM_VALUE_ID_INVALID;
  if (plan->add != LOOM_AIE_MATRIX_ADD_NONE) {
    init =
        loom_low_lower_lookup_value(context, loom_vector_mma_init(source_op));
  }

  loom_value_id_t control;
  IREE_RETURN_IF_ERROR(loom_aie_emit_matrix_control(
      context, source_op->location, plan->rules->constant,
      plan->rules->control_class, plan->control, &control));

  const loom_type_t result_type = loom_low_lower_value_binding_type(
      context, loom_vector_mma_result(source_op));
  loom_value_id_t operands[4];
  iree_host_size_t operand_count = 0;
  if (plan->add == LOOM_AIE_MATRIX_ADD_FUSED) {
    operands[operand_count++] = init;
  }
  operands[operand_count++] = lhs;
  if (plan->rules->assignments) {
    // CSE can reuse a live broadcast until either bank is overwritten.
    // Its Low def/use chain orders replacement even across live products.
    for (uint32_t i = 0; i < 2; ++i) {
      const loom_aie_matrix_assignment_t step = plan->rules->assignments[i];
      const loom_low_lower_resolved_descriptor_t descriptor =
          loom_aie_matrix_descriptor(
              loom_low_lower_context_descriptor_set(context), step.descriptor);
      loom_type_t type;
      IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
          context, step.result_class, 1, &type));
      loom_op_t* assignment;
      IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
          context, &descriptor, &rhs, 1, loom_named_attr_slice_empty(), &type,
          1, NULL, 0, source_op->location, &assignment));
      rhs = loom_low_op_results(assignment).values[0];
    }
    operands[operand_count++] = control;
    operands[operand_count++] = rhs;
  } else {
    operands[operand_count++] = rhs;
    operands[operand_count++] = control;
  }
  loom_op_t* operation_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
      context, &plan->operation_descriptor, operands, operand_count,
      loom_named_attr_slice_empty(), &result_type, 1, NULL, 0,
      source_op->location, &operation_op));
  loom_value_id_t result = loom_low_op_results(operation_op).values[0];
  if (plan->add == LOOM_AIE_MATRIX_ADD_SATURATING) {
    IREE_RETURN_IF_ERROR(plan->rules->emit_saturating_add(
        context, source_op->location, result, init, result_type, &result));
  }
  return loom_low_lower_bind_value(context, loom_vector_mma_result(source_op),
                                   result);
}

iree_status_t loom_aie_emit_matrix_plan(loom_low_lower_context_t* context,
                                        const loom_op_t* source_op,
                                        loom_low_lower_plan_t plan) {
  return loom_aie_emit_matrix_mma(
      context, source_op, (const loom_aie_matrix_mma_plan_t*)plan.target_data);
}
