// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/vector/scalarization.h"

#include "loom/ops/index/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/vector/ops.h"

#define LOOM_VECTOR_SCALARIZATION_OP_INDEX(op_kind) \
  ((uint8_t)((op_kind) & 0xFFu))
#define LOOM_VECTOR_SCALARIZATION_ROW(                                  \
    vector_op, scalar_op, seed_operand_index_, same_type_result_count_) \
  [LOOM_VECTOR_SCALARIZATION_OP_INDEX(vector_op)] = {                   \
      .lane_op_kind = (scalar_op),                                      \
      .seed_operand_index = (seed_operand_index_),                      \
      .same_type_result_count = (same_type_result_count_),              \
  },

const loom_vector_scalarization_t
    loom_vector_scalarization_rows[LOOM_OP_VECTOR_COUNT_] = {
#include "loom/ops/vector/scalarization_rows.inl"
};

#undef LOOM_VECTOR_SCALARIZATION_ROW
#undef LOOM_VECTOR_SCALARIZATION_OP_INDEX

iree_status_t loom_vector_build_scalar_lane(
    loom_builder_t* builder, loom_op_kind_t kind, uint8_t instance_flags,
    const loom_value_id_t* operands, uint16_t operand_count,
    const loom_attribute_t* attrs, uint8_t attr_count,
    const loom_type_t* result_types, uint16_t result_count,
    loom_location_id_t location, loom_value_id_t* out_results) {
  loom_op_t* scalar_op = NULL;
  IREE_RETURN_IF_ERROR(loom_builder_allocate_op(builder, kind, operand_count,
                                                result_count, 0, 0, attr_count,
                                                location, &scalar_op));
  scalar_op->instance_flags = instance_flags;
  loom_value_id_t* op_operands = loom_op_operands(scalar_op);
  for (uint16_t i = 0; i < operand_count; ++i) {
    op_operands[i] = operands[i];
  }
  for (uint16_t i = 0; i < result_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_builder_define_value(
        builder, result_types[i], &loom_op_results(scalar_op)[i]));
  }
  loom_attribute_t* op_attrs = loom_op_attrs(scalar_op);
  for (uint8_t i = 0; i < attr_count; ++i) {
    op_attrs[i] = attrs[i];
  }
  IREE_RETURN_IF_ERROR(loom_builder_finalize_op(builder, scalar_op));
  for (uint16_t i = 0; i < result_count; ++i) {
    out_results[i] = loom_op_results(scalar_op)[i];
  }
  return iree_ok_status();
}
