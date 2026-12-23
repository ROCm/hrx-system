// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/lower/f32_representation.h"

#include <math.h>

#include "loom/ops/vector/ops.h"

typedef enum loom_aie2_f32_representation_action_e {
  LOOM_AIE2_F32_REPRESENTATION_ACTION_BINARY = 1,
  LOOM_AIE2_F32_REPRESENTATION_ACTION_UNARY = 2,
  LOOM_AIE2_F32_REPRESENTATION_ACTION_CONSTANT = 3,
  LOOM_AIE2_F32_REPRESENTATION_ACTION_VECTOR_UNARY = 4,
  LOOM_AIE2_F32_REPRESENTATION_ACTION_MATRIX = 5,
  LOOM_AIE2_F32_REPRESENTATION_ACTION_VECTOR_BINARY = 6,
} loom_aie2_f32_representation_action_t;

bool loom_aie2_f32_packet_type(loom_type_t source_type) {
  return loom_type_is_vector(source_type) && loom_type_rank(source_type) == 1 &&
         loom_type_is_all_static(source_type) &&
         loom_type_element_type(source_type) == LOOM_SCALAR_TYPE_F32 &&
         loom_type_dim_static_size_at(source_type, 0) == 16;
}

static const loom_low_representation_candidate_t
    kAie2F32AccumulatorCandidates[] = {
        {.representation = LOOM_AIE2_F32_REPRESENTATION_ACCUMULATOR},
        {
            .representation = LOOM_AIE2_F32_REPRESENTATION_VECTOR,
            .cost = {.runtime = 1, .code_size = 4},
        },
};

static const loom_low_representation_candidate_t kAie2F32VectorCandidates[] = {
    {.representation = LOOM_AIE2_F32_REPRESENTATION_VECTOR},
};

static void loom_aie2_f32_constrain_vector(
    const loom_module_t* module, loom_value_id_t value_id,
    loom_low_lower_representation_recorder_t* recorder) {
  if (!loom_aie2_f32_packet_type(loom_module_value_type(module, value_id))) {
    return;
  }
  loom_low_lower_representation_record_candidates(
      recorder, value_id, kAie2F32VectorCandidates,
      IREE_ARRAYSIZE(kAie2F32VectorCandidates));
}

static void loom_aie2_f32_prefer_accumulator(
    const loom_module_t* module, loom_value_id_t value_id,
    loom_low_lower_representation_recorder_t* recorder) {
  if (!loom_aie2_f32_packet_type(loom_module_value_type(module, value_id))) {
    return;
  }
  loom_low_lower_representation_record_candidates(
      recorder, value_id, kAie2F32AccumulatorCandidates,
      IREE_ARRAYSIZE(kAie2F32AccumulatorCandidates));
}

static void loom_aie2_f32_constrain_vectors(
    const loom_module_t* module, const loom_value_id_t* value_ids,
    iree_host_size_t value_count,
    loom_low_lower_representation_recorder_t* recorder) {
  for (iree_host_size_t i = 0; i < value_count; ++i) {
    loom_aie2_f32_constrain_vector(module, value_ids[i], recorder);
  }
}

static bool loom_aie2_f32_representation_relation(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, const loom_value_relation_t* relation,
    loom_low_lower_representation_recorder_t* recorder) {
  (void)user_data;
  (void)source_op;
  (void)recorder;
  if (iree_any_bit_set(relation->flags, LOOM_VALUE_RELATION_FLAG_TYPE_CHANGE)) {
    return false;
  }
  switch (relation->kind) {
    case LOOM_VALUE_RELATION_FACT_IDENTITY:
    case LOOM_VALUE_RELATION_VALUE_ALIAS:
    case LOOM_VALUE_RELATION_CFG_ARGUMENT:
    case LOOM_VALUE_RELATION_LOOP_CARRIED:
    case LOOM_VALUE_RELATION_LOOP_BYPASS:
    case LOOM_VALUE_RELATION_REGION_RESULT:
      break;
    default:
      return false;
  }
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_type_t source_type =
      loom_module_value_type(module, relation->source_value_id);
  return loom_aie2_f32_packet_type(source_type) &&
         loom_type_equal(
             source_type,
             loom_module_value_type(module, relation->destination_value_id));
}

static void loom_aie2_f32_observe_binary(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  if (!loom_aie2_f32_packet_type(loom_module_value_type(
          module, loom_op_const_results(source_op)[0]))) {
    return;
  }
  loom_aie2_f32_prefer_accumulator(module, loom_op_const_operands(source_op)[0],
                                   recorder);
  loom_aie2_f32_prefer_accumulator(module, loom_op_const_operands(source_op)[1],
                                   recorder);
  loom_aie2_f32_prefer_accumulator(module, loom_op_const_results(source_op)[0],
                                   recorder);
  loom_low_lower_representation_claim_operand(recorder, 0);
  loom_low_lower_representation_claim_operand(recorder, 1);
}

static void loom_aie2_f32_observe_unary(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  if (!loom_aie2_f32_packet_type(loom_module_value_type(
          module, loom_op_const_results(source_op)[0]))) {
    return;
  }
  loom_aie2_f32_prefer_accumulator(module, loom_op_const_operands(source_op)[0],
                                   recorder);
  loom_aie2_f32_prefer_accumulator(module, loom_op_const_results(source_op)[0],
                                   recorder);
  loom_low_lower_representation_claim_operand(recorder, 0);
}

static void loom_aie2_f32_observe_vector_unary(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  if (!loom_aie2_f32_packet_type(loom_module_value_type(
          module, loom_op_const_results(source_op)[0]))) {
    return;
  }
  loom_aie2_f32_constrain_vector(module, loom_op_const_operands(source_op)[0],
                                 recorder);
  loom_aie2_f32_constrain_vector(module, loom_op_const_results(source_op)[0],
                                 recorder);
  loom_low_lower_representation_claim_operand(recorder, 0);
}

static void loom_aie2_f32_observe_vector_binary(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  if (!loom_aie2_f32_packet_type(loom_module_value_type(
          module, loom_op_const_results(source_op)[0]))) {
    return;
  }
  loom_aie2_f32_constrain_vector(module, loom_op_const_operands(source_op)[0],
                                 recorder);
  loom_aie2_f32_constrain_vector(module, loom_op_const_operands(source_op)[1],
                                 recorder);
  loom_aie2_f32_constrain_vector(module, loom_op_const_results(source_op)[0],
                                 recorder);
  loom_low_lower_representation_claim_operand(recorder, 0);
  loom_low_lower_representation_claim_operand(recorder, 1);
}

static void loom_aie2_f32_observe_matrix(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  if (!loom_aie2_f32_packet_type(loom_module_value_type(
          module, loom_op_const_results(source_op)[0]))) {
    return;
  }
  const loom_value_id_t init = loom_op_const_operands(source_op)[2];
  loom_aie2_f32_prefer_accumulator(module, init, recorder);
  loom_aie2_f32_prefer_accumulator(module, loom_op_const_results(source_op)[0],
                                   recorder);
  loom_low_lower_representation_claim_operand(recorder, 2);
}

static void loom_aie2_f32_observe_constant(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_value_id_t result = loom_vector_splatf_result(source_op);
  if (!loom_aie2_f32_packet_type(loom_module_value_type(module, result))) {
    return;
  }
  const double value = loom_vector_splatf_value(source_op);
  if (value == 0.0 && !signbit(value)) {
    loom_aie2_f32_prefer_accumulator(module, result, recorder);
    return;
  }
  loom_aie2_f32_constrain_vector(module, result, recorder);
}

static void loom_aie2_f32_observe_boundary(
    void* user_data, uint8_t action,
    loom_low_lower_representation_boundary_flags_t flags,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  (void)user_data;
  (void)flags;
  switch ((loom_aie2_f32_representation_action_t)action) {
    case LOOM_AIE2_F32_REPRESENTATION_ACTION_BINARY:
      loom_aie2_f32_observe_binary(context, source_op, recorder);
      return;
    case LOOM_AIE2_F32_REPRESENTATION_ACTION_UNARY:
      loom_aie2_f32_observe_unary(context, source_op, recorder);
      return;
    case LOOM_AIE2_F32_REPRESENTATION_ACTION_CONSTANT:
      loom_aie2_f32_observe_constant(context, source_op, recorder);
      return;
    case LOOM_AIE2_F32_REPRESENTATION_ACTION_VECTOR_UNARY:
      loom_aie2_f32_observe_vector_unary(context, source_op, recorder);
      return;
    case LOOM_AIE2_F32_REPRESENTATION_ACTION_MATRIX:
      loom_aie2_f32_observe_matrix(context, source_op, recorder);
      return;
    case LOOM_AIE2_F32_REPRESENTATION_ACTION_VECTOR_BINARY:
      loom_aie2_f32_observe_vector_binary(context, source_op, recorder);
      return;
  }
  IREE_ASSERT_UNREACHABLE("unknown AIE2 F32 representation action");
}

static void loom_aie2_f32_observe_callable_boundary(
    void* user_data,
    loom_low_lower_representation_callable_boundary_kind_t kind,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  (void)user_data;
  const loom_module_t* module = loom_low_lower_context_module(context);
  switch (kind) {
    case LOOM_LOW_LOWER_REPRESENTATION_CALLABLE_DEFINITION: {
      const loom_func_like_t function =
          loom_func_like_const_cast(module, source_op);
      uint16_t argument_count = 0;
      const loom_value_id_t* argument_ids =
          loom_func_like_arg_ids(function, &argument_count);
      loom_aie2_f32_constrain_vectors(module, argument_ids, argument_count,
                                      recorder);
      return;
    }
    case LOOM_LOW_LOWER_REPRESENTATION_CALLABLE_CALL: {
      const loom_call_like_t call =
          loom_call_like_const_cast(module, source_op);
      const loom_value_slice_t operands = loom_call_like_operands(call);
      const loom_value_slice_t results = loom_call_like_results(call);
      loom_aie2_f32_constrain_vectors(module, operands.values, operands.count,
                                      recorder);
      loom_aie2_f32_constrain_vectors(module, results.values, results.count,
                                      recorder);
      return;
    }
    case LOOM_LOW_LOWER_REPRESENTATION_CALLABLE_EXIT:
      loom_aie2_f32_constrain_vectors(module, loom_op_const_operands(source_op),
                                      source_op->operand_count, recorder);
      return;
  }
  IREE_ASSERT_UNREACHABLE("unknown callable representation boundary kind");
}

static void loom_aie2_f32_observe_unclaimed_operand(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, uint16_t source_operand_index,
    loom_low_lower_representation_recorder_t* recorder) {
  (void)user_data;
  loom_aie2_f32_constrain_vector(
      loom_low_lower_context_module(context),
      loom_op_const_operands(source_op)[source_operand_index], recorder);
}

static const loom_low_lower_representation_boundary_t
    kAie2F32RepresentationBoundaries[] = {
        {LOOM_OP_VECTOR_ADDF, LOOM_AIE2_F32_REPRESENTATION_ACTION_BINARY,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_SUBF, LOOM_AIE2_F32_REPRESENTATION_ACTION_BINARY,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_MULF, LOOM_AIE2_F32_REPRESENTATION_ACTION_BINARY,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_NEGF, LOOM_AIE2_F32_REPRESENTATION_ACTION_VECTOR_UNARY,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_ABSF, LOOM_AIE2_F32_REPRESENTATION_ACTION_VECTOR_UNARY,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_COPYSIGNF,
         LOOM_AIE2_F32_REPRESENTATION_ACTION_VECTOR_BINARY,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_MMA, LOOM_AIE2_F32_REPRESENTATION_ACTION_MATRIX,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_SPLATF, LOOM_AIE2_F32_REPRESENTATION_ACTION_CONSTANT,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_RESULTS},
};

static const loom_low_lower_representation_boundary_span_t
    kAie2F32RepresentationBoundarySpans[] = {
        {0, IREE_ARRAYSIZE(kAie2F32RepresentationBoundaries)},
};
static_assert((loom_op_kind_t)LOOM_OP_VECTOR_ADDF <
                      (loom_op_kind_t)LOOM_OP_VECTOR_SUBF &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_SUBF <
                      (loom_op_kind_t)LOOM_OP_VECTOR_MULF &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_MULF <
                      (loom_op_kind_t)LOOM_OP_VECTOR_NEGF &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_NEGF <
                      (loom_op_kind_t)LOOM_OP_VECTOR_ABSF &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_ABSF <
                      (loom_op_kind_t)LOOM_OP_VECTOR_COPYSIGNF &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_COPYSIGNF <
                      (loom_op_kind_t)LOOM_OP_VECTOR_MMA &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_MMA <
                      (loom_op_kind_t)LOOM_OP_VECTOR_SPLATF,
              "AIE2 f32 representation boundaries must remain ordered");

static const loom_low_lower_representation_provider_t
    kAie2F32RepresentationProvider = {
        .relation = loom_aie2_f32_representation_relation,
        .observe_boundary = loom_aie2_f32_observe_boundary,
        .observe_callable_boundary = loom_aie2_f32_observe_callable_boundary,
        .observe_unclaimed_operand = loom_aie2_f32_observe_unclaimed_operand,
        .boundaries = kAie2F32RepresentationBoundaries,
        .boundary_spans = kAie2F32RepresentationBoundarySpans,
        .boundary_count = IREE_ARRAYSIZE(kAie2F32RepresentationBoundaries),
        .boundary_dialect_base_id = LOOM_DIALECT_VECTOR,
        .boundary_dialect_count =
            IREE_ARRAYSIZE(kAie2F32RepresentationBoundarySpans),
        .relation_mask =
            LOOM_VALUE_RELATION_MASK(LOOM_VALUE_RELATION_FACT_IDENTITY) |
            LOOM_VALUE_RELATION_MASK(LOOM_VALUE_RELATION_VALUE_ALIAS) |
            LOOM_VALUE_RELATION_MASK(LOOM_VALUE_RELATION_CFG_ARGUMENT) |
            LOOM_VALUE_RELATION_MASK(LOOM_VALUE_RELATION_LOOP_CARRIED) |
            LOOM_VALUE_RELATION_MASK(LOOM_VALUE_RELATION_LOOP_BYPASS) |
            LOOM_VALUE_RELATION_MASK(LOOM_VALUE_RELATION_REGION_RESULT),
};

const loom_low_lower_source_plan_observer_t
    loom_aie2_f32_representation_observer = {
        .begin = loom_low_lower_representation_observer_begin,
        .observe = loom_low_lower_representation_observer_observe,
        .end = loom_low_lower_representation_observer_end,
        .user_data = (void*)&kAie2F32RepresentationProvider,
};
