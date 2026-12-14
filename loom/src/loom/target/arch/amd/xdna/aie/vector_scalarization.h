// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE_VECTOR_SCALARIZATION_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE_VECTOR_SCALARIZATION_H_

#include "loom/ops/vector/ops.h"
#include "loom/transforms/vector/target_legalization.h"

// An i64 divide can take several quotient digit estimates and corrections.
// Reuse the divider and its scalar registers across all lanes of the packet.
static inline iree_status_t loom_aie_legalize_lane_division(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  return loom_vector_legalize_bounded_lanes(1, context, op, out_result);
}

// Up to four scalar products or word-pair shifts can overlap in registers.
// Keep larger inputs packed and extract just the current lane in a loop.
static inline iree_status_t loom_aie_legalize_lane_arithmetic(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  return loom_vector_legalize_bounded_lanes(4, context, op, out_result);
}

#define LOOM_AIE_WIDE_LANE_RULE(kind_, legalizer_)          \
  {.root_kind = LOOM_OP_VECTOR_##kind_,                     \
   .first_operand_element_types = LOOM_SCALAR_TYPE_SET_I64, \
   .legalize = loom_aie_legalize_lane_##legalizer_}

// Both core descriptor sets give native packet contracts first claim.
#define LOOM_AIE_INTEGER_LANE_RULES(product_types_)     \
  LOOM_AIE_WIDE_LANE_RULE(DIVSI, division),             \
      LOOM_AIE_WIDE_LANE_RULE(DIVUI, division),         \
      LOOM_AIE_WIDE_LANE_RULE(REMSI, division),         \
      LOOM_AIE_WIDE_LANE_RULE(REMUI, division),         \
      LOOM_AIE_WIDE_LANE_RULE(DIVREMSI, division),      \
      LOOM_AIE_WIDE_LANE_RULE(DIVREMUI, division),      \
      {.root_kind = LOOM_OP_VECTOR_MULI,                \
       .first_operand_element_types = (product_types_), \
       .legalize = loom_aie_legalize_lane_arithmetic},  \
      LOOM_AIE_WIDE_LANE_RULE(SHLI, arithmetic),        \
      LOOM_AIE_WIDE_LANE_RULE(SHRSI, arithmetic),       \
      LOOM_AIE_WIDE_LANE_RULE(SHRUI, arithmetic)

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE_VECTOR_SCALARIZATION_H_
