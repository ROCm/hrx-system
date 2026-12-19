// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE_VECTOR_SCALARIZATION_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE_VECTOR_SCALARIZATION_H_

#include "loom/ops/vector/ops.h"
#include "loom/target/legalization.h"
#include "loom/transforms/vector/target_legalization.h"

#ifdef __cplusplus
extern "C" {
#endif

// AIE vector registers are linear carriers: logical multidimensional shapes
// do not survive source-to-low type conversion. Normalize lane access and
// construction only when the aggregate has a carrier. Otherwise flattening
// introduces an unsupported bitcast whose scalarization recreates the access.
iree_status_t loom_aie_legalize_linear_vector_shape(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

// Project a homogeneous unary or binary operation with one or two results
// onto indexable carriers, then scalarize with a target-selected unroll limit.
iree_status_t loom_aie_legalize_indexed_lanes(
    uint32_t max_unrolled_lanes, loom_target_legalization_context_t* context,
    loom_op_t* op, loom_target_legalizer_result_t* out_result);

// Bound both the indexed operand width and the number of unrolled lanes.
// Division uses a tighter unroll limit for doubleword scalar programs.
iree_status_t loom_aie_legalize_lane_division(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);
iree_status_t loom_aie_legalize_lane_arithmetic(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

// Selects scalar conversion when a short result costs less than setting up
// the vector intermediate. Wider results use shared shape-preserving staging.
iree_status_t loom_aie_legalize_lane_integer_to_float(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

#ifdef __cplusplus
}  // extern "C"
#endif

#define LOOM_AIE_LANE_RULE(kind_, types_, legalizer_) \
  {.root_kind = LOOM_OP_VECTOR_##kind_,               \
   .first_operand_element_types = (types_),           \
   .legalize = loom_aie_legalize_lane_##legalizer_}

#define LOOM_AIE_DIVISION_RULE(kind_) \
  LOOM_AIE_LANE_RULE(kind_, LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD, division)

// Prefer scalar conversion for an isolated store. A one-lane packet
// remains legal when it completes a wider vector.
#define LOOM_AIE_INTEGER_LANE_RULES(product_types_)                            \
  LOOM_AIE_DIVISION_RULE(DIVSI), LOOM_AIE_DIVISION_RULE(DIVUI),                \
      LOOM_AIE_DIVISION_RULE(REMSI), LOOM_AIE_DIVISION_RULE(REMUI),            \
      LOOM_AIE_DIVISION_RULE(DIVREMSI), LOOM_AIE_DIVISION_RULE(DIVREMUI),      \
      LOOM_VECTOR_UNROLL_LANES_RULE(SITOFP,                                    \
                                    LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD_LE32, \
                                    loom_vector_match_stored_lane),            \
      LOOM_VECTOR_UNROLL_LANES_RULE(UITOFP,                                    \
                                    LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD_LE32, \
                                    loom_vector_match_stored_lane),            \
      LOOM_AIE_LANE_RULE(SITOFP, LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD_LE32,    \
                         integer_to_float),                                    \
      LOOM_AIE_LANE_RULE(UITOFP, LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD_LE32,    \
                         integer_to_float),                                    \
      LOOM_AIE_LANE_RULE(MULI, product_types_, arithmetic),                    \
      LOOM_AIE_LANE_RULE(SHLI, LOOM_SCALAR_TYPE_SET_I64, arithmetic),          \
      LOOM_AIE_LANE_RULE(SHRSI, LOOM_SCALAR_TYPE_SET_I64, arithmetic),         \
      LOOM_AIE_LANE_RULE(SHRUI, LOOM_SCALAR_TYPE_SET_I64, arithmetic)

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE_VECTOR_SCALARIZATION_H_
