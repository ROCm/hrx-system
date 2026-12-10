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

typedef struct loom_aie_matrix_mma_plan_t {
  // Static class and RHS state rules selected with this plan.
  const loom_aie_matrix_rules_t* rules;
  // Descriptor materializing the AIE matrix control word.
  loom_low_lower_resolved_descriptor_t control_constant;
  // Native 8x8x8 matrix operation packet.
  loom_low_lower_resolved_descriptor_t operation_descriptor;
  // Whether the packet starts or extends an accumulator.
  loom_aie_matrix_operation_t operation;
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

static loom_aie_matrix_rejection_bit_t loom_aie_matrix_request_rejection(
    const loom_aie_matrix_rules_t* rules,
    const loom_contract_request_t* request,
    loom_aie_matrix_numeric_mode_t* out_numeric_mode) {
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
                                    request->rhs.numeric_type,
                                    out_numeric_mode) ||
      rules->operations[*out_numeric_mode][0] == UINT32_MAX ||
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
  // Eight byte products fit in i32 for every admitted signedness pair.
  // A nonzero addend can still overflow a wrapping multiply-accumulate.
  if (!request->accumulator_payload_is_zero &&
      iree_any_bit_set(request->result.encoded.required_capability_flags,
                       LOOM_CONTRACT_CAPABILITY_CLAMP)) {
    return LOOM_AIE_MATRIX_REJECTION_CLAMP;
  }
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

static loom_aie_matrix_operation_t loom_aie_matrix_operation(
    const loom_contract_request_t* request) {
  return request->accumulator_payload_is_zero
             ? LOOM_AIE_MATRIX_OPERATION_MULTIPLY
             : LOOM_AIE_MATRIX_OPERATION_ACCUMULATE;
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

  loom_aie_matrix_numeric_mode_t numeric_mode = 0;
  loom_aie_matrix_rejection_bit_t rejection =
      loom_aie_matrix_request_rejection(rules, request, &numeric_mode);
  if (rejection != 0) {
    return loom_low_lower_descriptor_matrix_reject(
        environment, rule, source_op,
        loom_aie_matrix_rejection_constraint(rejection), 0, rejection, 0,
        out_result);
  }

  const loom_aie_matrix_operation_t operation =
      loom_aie_matrix_operation(request);
  out_result->outcome = LOOM_TARGET_CONTRACT_QUERY_LEGAL;
  out_result->selected_descriptor =
      loom_aie_matrix_descriptor(environment->descriptor_set,
                                 rules->operations[numeric_mode][operation])
          .descriptor;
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
  loom_aie_matrix_numeric_mode_t numeric_mode = 0;
  if (!loom_contract_request_from_vector_mma_op(
          loom_low_lower_context_module(context),
          loom_low_lower_context_fact_table(context), source_op, &options,
          &request, NULL) ||
      loom_aie_matrix_request_rejection(rules, &request, &numeric_mode) != 0) {
    return iree_ok_status();
  }

  const loom_aie_matrix_operation_t operation =
      loom_aie_matrix_operation(&request);
  loom_aie_matrix_mma_plan_t* plan = NULL;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_allocate_plan_data(context, sizeof(*plan), (void**)&plan));
  const loom_low_descriptor_set_t* descriptor_set =
      loom_low_lower_context_descriptor_set(context);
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
  *plan = (loom_aie_matrix_mma_plan_t){
      .rules = rules,
      .control_constant =
          loom_aie_matrix_descriptor(descriptor_set, rules->constant),
      .operation_descriptor = loom_aie_matrix_descriptor(
          descriptor_set, rules->operations[numeric_mode][operation]),
      .operation = operation,
      .control = kControls[numeric_mode] |
                 (rules->assignments &&
                  operation == LOOM_AIE_MATRIX_OPERATION_MULTIPLY),
  };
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
  if (matrix_plan->operation == LOOM_AIE_MATRIX_OPERATION_ACCUMULATE) {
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

static iree_status_t loom_aie_emit_matrix_mma(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_aie_matrix_mma_plan_t* plan) {
  const loom_value_id_t lhs =
      loom_low_lower_lookup_value(context, loom_vector_mma_lhs(source_op));
  loom_value_id_t rhs =
      loom_low_lower_lookup_value(context, loom_vector_mma_rhs(source_op));
  loom_value_id_t init = LOOM_VALUE_ID_INVALID;
  if (plan->operation == LOOM_AIE_MATRIX_OPERATION_ACCUMULATE) {
    init =
        loom_low_lower_lookup_value(context, loom_vector_mma_init(source_op));
  }

  loom_type_t control_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
      context, plan->rules->control_class, 1, &control_type));
  loom_string_id_t immediate_name = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_module_intern_string(
      loom_low_lower_context_module(context), IREE_SV("i"), &immediate_name));
  const loom_named_attr_t control_attr = {
      .name_id = immediate_name,
      .value = loom_attr_i64(plan->control),
  };
  loom_op_t* control_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_const(
      context, &plan->control_constant,
      loom_make_named_attr_slice(&control_attr, 1), control_type,
      source_op->location, &control_op));

  const loom_type_t result_type = loom_low_lower_value_binding_type(
      context, loom_vector_mma_result(source_op));
  loom_value_id_t operands[4];
  iree_host_size_t operand_count = 0;
  if (plan->operation == LOOM_AIE_MATRIX_OPERATION_ACCUMULATE) {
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
    operands[operand_count++] = loom_low_const_result(control_op);
    operands[operand_count++] = rhs;
  } else {
    operands[operand_count++] = rhs;
    operands[operand_count++] = loom_low_const_result(control_op);
  }
  loom_op_t* operation_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
      context, &plan->operation_descriptor, operands, operand_count,
      loom_named_attr_slice_empty(), &result_type, 1, NULL, 0,
      source_op->location, &operation_op));
  return loom_low_lower_bind_value(context, loom_vector_mma_result(source_op),
                                   loom_low_op_results(operation_op).values[0]);
}

iree_status_t loom_aie_emit_matrix_plan(loom_low_lower_context_t* context,
                                        const loom_op_t* source_op,
                                        loom_low_lower_plan_t plan) {
  return loom_aie_emit_matrix_mma(
      context, source_op, (const loom_aie_matrix_mma_plan_t*)plan.target_data);
}
