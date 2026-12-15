// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/to_scalar_lanes.h"

#include "loom/analysis/contract.h"
#include "loom/analysis/motion.h"
#include "loom/ir/intern_table.h"
#include "loom/ir/module.h"
#include "loom/ir/scalar_type.h"
#include "loom/ir/structural_hash.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/construction.h"
#include "loom/ops/vector/ops.h"
#include "loom/transforms/vector/to_scalar_encoding.h"
#include "loom/transforms/vector/to_scalar_memory.h"
#include "loom/transforms/vector/to_scalar_mma.h"
#include "loom/transforms/vector/to_scalar_quantized.h"
#include "loom/transforms/vector/to_scalar_structural.h"
#include "loom/transforms/vector/to_scalar_tables.h"
#include "loom/transforms/vector/to_scalar_transforms.h"
#include "loom/util/fact_cast.h"

typedef enum loom_vector_to_scalar_lane_cache_conversion_e {
  LOOM_VECTOR_TO_SCALAR_LANE_CACHE_IDENTITY = 0,
  LOOM_VECTOR_TO_SCALAR_LANE_CACHE_ZERO_EXTEND = 1,
  LOOM_VECTOR_TO_SCALAR_LANE_CACHE_SIGN_EXTEND = 2,
} loom_vector_to_scalar_lane_cache_conversion_t;

struct loom_vector_to_scalar_lane_cache_entry_t {
  // Vector SSA value whose lane was materialized.
  loom_value_id_t vector_value;
  // Static linear lane ordinal within vector_value.
  int64_t ordinal;
  // Scalar type produced after the recorded conversion.
  loom_type_t result_type;
  // Conversion applied while materializing the cached lane.
  loom_vector_to_scalar_lane_cache_conversion_t conversion;
  // Cached scalar SSA value for the materialized and cast lane.
  loom_value_id_t lane;
  // Next entry in the state-local arena-owned cache.
  struct loom_vector_to_scalar_lane_cache_entry_t* next;
};

typedef struct loom_vector_to_scalar_rematerialization_entry_t {
  // Read producer whose source-position legality was classified.
  const loom_op_t* read_op;
  // True when the read may be rebuilt at the root consumer.
  bool can_rematerialize;
  // Next arena-owned entry in the root-local cache.
  struct loom_vector_to_scalar_rematerialization_entry_t* next;
} loom_vector_to_scalar_rematerialization_entry_t;

typedef struct loom_vector_to_scalar_shared_lane_t {
  // Pure vector SSA result.
  loom_value_id_t source;
  // Scalar result available to later lane expressions in this block.
  loom_value_id_t scalar;
  // Insertion block that owns this materialization of the lane.
  const loom_block_t* block;
  // Static coordinates or dynamic index SSA values, in logical axis order.
  iree_const_byte_span_t coordinates;
} loom_vector_to_scalar_shared_lane_t;

typedef struct loom_vector_to_scalar_shared_lanes_t {
  // Index from source, insertion block, and coordinates to a stable row.
  loom_intern_table_t index;
  // Source keys and their materialized results in insertion order.
  loom_vector_to_scalar_shared_lane_t* rows;
  // Allocated row capacity.
  iree_host_size_t capacity;
} loom_vector_to_scalar_shared_lanes_t;

struct loom_vector_to_scalar_rematerialization_context_t {
  // Allocated on first demand for a multiply used, pure source value.
  loom_vector_to_scalar_shared_lanes_t* shared_lanes;
  // Original source consumer being replaced by scalar lane programs.
  const loom_op_t* consumer_op;
  // Last original source op before consumer_op.
  const loom_op_t* source_predecessor_op;
  // Cached legality results keyed by distinct read producer.
  loom_vector_to_scalar_rematerialization_entry_t* entries;
};

bool loom_vector_to_scalar_indices_are_dynamic(
    loom_vector_to_scalar_index_list_t indices) {
  return indices.dynamic_indices != NULL;
}

loom_type_t loom_vector_to_scalar_lane_type(loom_type_t vector_type) {
  return loom_type_scalar(loom_type_element_type(vector_type));
}

iree_status_t loom_vector_to_scalar_build_scalar_constant(
    loom_builder_t* builder, loom_type_t result_type,
    loom_location_id_t location, int64_t integer_value,
    loom_value_id_t* out_value_id) {
  loom_scalar_type_t scalar_type = loom_type_element_type(result_type);
  loom_attribute_t attr = loom_scalar_type_is_float(scalar_type)
                              ? loom_attr_f64((double)integer_value)
                              : loom_attr_i64(integer_value);
  loom_op_t* constant_op = NULL;
  if (scalar_type == LOOM_SCALAR_TYPE_INDEX ||
      scalar_type == LOOM_SCALAR_TYPE_OFFSET) {
    IREE_RETURN_IF_ERROR(loom_index_constant_build(builder, attr, result_type,
                                                   location, &constant_op));
    *out_value_id = loom_index_constant_result(constant_op);
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_scalar_constant_build(builder, attr, result_type,
                                                  location, &constant_op));
  *out_value_id = loom_scalar_constant_result(constant_op);
  return iree_ok_status();
}

iree_status_t loom_vector_to_scalar_build_scalar_attr_constant(
    loom_builder_t* builder, loom_type_t result_type,
    loom_location_id_t location, loom_attribute_t value,
    loom_value_id_t* out_value_id) {
  loom_scalar_type_t scalar_type = loom_type_element_type(result_type);
  loom_op_t* constant_op = NULL;
  if (scalar_type == LOOM_SCALAR_TYPE_INDEX ||
      scalar_type == LOOM_SCALAR_TYPE_OFFSET) {
    IREE_RETURN_IF_ERROR(loom_index_constant_build(builder, value, result_type,
                                                   location, &constant_op));
    *out_value_id = loom_index_constant_result(constant_op);
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_scalar_constant_build(builder, value, result_type,
                                                  location, &constant_op));
  *out_value_id = loom_scalar_constant_result(constant_op);
  return iree_ok_status();
}

iree_status_t loom_vector_to_scalar_build_vector_zero(
    loom_vector_to_scalar_state_t* state, loom_type_t result_type,
    loom_value_id_t* out_value_id) {
  loom_scalar_type_t scalar_type = loom_type_element_type(result_type);
  loom_op_t* constant_op = NULL;
  if (loom_scalar_type_is_float(scalar_type)) {
    IREE_RETURN_IF_ERROR(
        loom_vector_splatf_build(&state->rewriter->builder, 0.0, result_type,
                                 state->location, &constant_op));
    *out_value_id = loom_vector_splatf_result(constant_op);
  } else {
    IREE_RETURN_IF_ERROR(loom_vector_splati_build(&state->rewriter->builder, 0,
                                                  result_type, state->location,
                                                  &constant_op));
    *out_value_id = loom_vector_splati_result(constant_op);
  }
  return iree_ok_status();
}

iree_status_t loom_vector_to_scalar_build_generic_lane_op(
    loom_vector_to_scalar_state_t* state, loom_op_kind_t kind,
    uint8_t instance_flags, const loom_value_id_t* operands,
    uint16_t operand_count, const loom_attribute_t* attrs, uint8_t attr_count,
    loom_type_t result_type, loom_value_id_t* out_result) {
  return loom_vector_to_scalar_build_generic_lane_op_results(
      state, kind, instance_flags, operands, operand_count, attrs, attr_count,
      &result_type, 1, out_result);
}

iree_status_t loom_vector_to_scalar_build_generic_lane_op_results(
    loom_vector_to_scalar_state_t* state, loom_op_kind_t kind,
    uint8_t instance_flags, const loom_value_id_t* operands,
    uint16_t operand_count, const loom_attribute_t* attrs, uint8_t attr_count,
    const loom_type_t* result_types, uint16_t result_count,
    loom_value_id_t* out_results) {
  loom_builder_t* builder = &state->rewriter->builder;
  loom_op_t* scalar_op = NULL;
  IREE_RETURN_IF_ERROR(loom_builder_allocate_op(builder, kind, operand_count,
                                                result_count, 0, 0, attr_count,
                                                state->location, &scalar_op));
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

iree_status_t loom_vector_to_scalar_build_scalar_binary(
    loom_vector_to_scalar_state_t* state, loom_op_kind_t kind,
    loom_value_id_t lhs, loom_value_id_t rhs, loom_type_t result_type,
    loom_value_id_t* out_result) {
  return loom_vector_to_scalar_build_generic_lane_op(
      state, kind, 0, (loom_value_id_t[]){lhs, rhs}, 2, NULL, 0, result_type,
      out_result);
}

int64_t loom_vector_to_scalar_integer_mask_value(int32_t bit_width,
                                                 int64_t used_bits) {
  if (used_bits <= 0) {
    return 0;
  }
  if (used_bits >= bit_width) {
    return bit_width == 1 ? 1 : -1;
  }
  return (int64_t)((UINT64_C(1) << (uint64_t)used_bits) - 1);
}

int64_t loom_vector_to_scalar_shifted_integer_mask_value(int32_t bit_width,
                                                         int64_t offset,
                                                         int64_t used_bits) {
  if (used_bits <= 0) {
    return 0;
  }
  uint64_t mask =
      used_bits >= 64 ? UINT64_MAX : ((UINT64_C(1) << (uint64_t)used_bits) - 1);
  mask <<= (uint64_t)offset;
  if (bit_width < 64) {
    mask &= (UINT64_C(1) << (uint32_t)bit_width) - 1;
  }
  if (bit_width == 1) {
    return (mask & 1) ? 1 : 0;
  }
  // Constants use signed lane values, including masks reaching the sign bit.
  const uint64_t sign_bit = UINT64_C(1) << (bit_width - 1);
  return (int64_t)((mask ^ sign_bit) - sign_bit);
}

iree_status_t loom_vector_to_scalar_build_integer_mask(
    loom_vector_to_scalar_state_t* state, loom_type_t type, int64_t used_bits,
    loom_value_id_t* out_mask) {
  int32_t bit_width = loom_scalar_type_bitwidth(loom_type_element_type(type));
  return loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, type, state->location,
      loom_vector_to_scalar_integer_mask_value(bit_width, used_bits), out_mask);
}

iree_status_t loom_vector_to_scalar_cast_integer_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t input,
    loom_type_t input_type, loom_type_t result_type, bool signed_extend,
    loom_value_id_t* out_result) {
  if (loom_type_equal(input_type, result_type)) {
    *out_result = input;
    return iree_ok_status();
  }

  int32_t input_width =
      loom_scalar_type_bitwidth(loom_type_element_type(input_type));
  int32_t result_width =
      loom_scalar_type_bitwidth(loom_type_element_type(result_type));

  loom_op_t* cast_op = NULL;
  if (input_width < result_width) {
    if (signed_extend) {
      IREE_RETURN_IF_ERROR(
          loom_scalar_extsi_build(&state->rewriter->builder, input, input_type,
                                  result_type, state->location, &cast_op));
      *out_result = loom_scalar_extsi_result(cast_op);
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_scalar_extui_build(&state->rewriter->builder,
                                                 input, input_type, result_type,
                                                 state->location, &cast_op));
    *out_result = loom_scalar_extui_result(cast_op);
    return iree_ok_status();
  }

  if (input_width > result_width) {
    IREE_RETURN_IF_ERROR(
        loom_scalar_trunci_build(&state->rewriter->builder, input, input_type,
                                 result_type, state->location, &cast_op));
    *out_result = loom_scalar_trunci_result(cast_op);
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(loom_scalar_bitcast_build(&state->rewriter->builder,
                                                 input, input_type, result_type,
                                                 state->location, &cast_op));
  *out_result = loom_scalar_bitcast_result(cast_op);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_cast_float_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t input,
    loom_type_t input_type, loom_type_t result_type,
    loom_value_id_t* out_result) {
  if (loom_type_equal(input_type, result_type)) {
    *out_result = input;
    return iree_ok_status();
  }
  const int32_t input_width =
      loom_scalar_type_bitwidth(loom_type_element_type(input_type));
  const int32_t result_width =
      loom_scalar_type_bitwidth(loom_type_element_type(result_type));
  if (input_width <= 0 || result_width <= 0 || input_width == result_width) {
    IREE_ASSERT_UNREACHABLE("unsupported vector-to-scalar float lane cast");
    IREE_BUILTIN_UNREACHABLE();
  }
  loom_op_t* cast_op = NULL;
  if (input_width < result_width) {
    IREE_RETURN_IF_ERROR(loom_scalar_extf_build(
        &state->rewriter->builder, /*instance_flags=*/0, input, input_type,
        result_type, state->location, &cast_op));
    *out_result = loom_scalar_extf_result(cast_op);
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_scalar_fptrunc_build(
      &state->rewriter->builder, /*instance_flags=*/0, input, input_type,
      result_type, state->location, &cast_op));
  *out_result = loom_scalar_fptrunc_result(cast_op);
  return iree_ok_status();
}

iree_status_t loom_vector_to_scalar_cast_numeric_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t input,
    loom_type_t input_type, loom_type_t result_type, bool unsigned_input,
    loom_value_id_t* out_result) {
  if (loom_type_equal(input_type, result_type)) {
    *out_result = input;
    return iree_ok_status();
  }
  const loom_scalar_type_t input_scalar_type =
      loom_type_element_type(input_type);
  const loom_scalar_type_t result_scalar_type =
      loom_type_element_type(result_type);
  if (loom_scalar_type_is_float(input_scalar_type) &&
      loom_scalar_type_is_float(result_scalar_type)) {
    return loom_vector_to_scalar_cast_float_lane(state, input, input_type,
                                                 result_type, out_result);
  }
  if (loom_scalar_type_is_integer(input_scalar_type) &&
      loom_scalar_type_is_integer(result_scalar_type)) {
    return loom_vector_to_scalar_cast_integer_lane(
        state, input, input_type, result_type, !unsigned_input, out_result);
  }
  if (loom_scalar_type_is_integer(input_scalar_type) &&
      loom_scalar_type_is_float(result_scalar_type)) {
    loom_op_t* cast_op = NULL;
    if (unsigned_input) {
      IREE_RETURN_IF_ERROR(
          loom_scalar_uitofp_build(&state->rewriter->builder, input, input_type,
                                   result_type, state->location, &cast_op));
      *out_result = loom_scalar_uitofp_result(cast_op);
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(
        loom_scalar_sitofp_build(&state->rewriter->builder, input, input_type,
                                 result_type, state->location, &cast_op));
    *out_result = loom_scalar_sitofp_result(cast_op);
    return iree_ok_status();
  }
  IREE_ASSERT_UNREACHABLE("unsupported vector-to-scalar numeric lane cast");
  IREE_BUILTIN_UNREACHABLE();
}

static bool loom_vector_to_scalar_lookup_cached_static_lane(
    const loom_vector_to_scalar_state_t* state, loom_value_id_t vector_value,
    int64_t ordinal, loom_type_t result_type,
    loom_vector_to_scalar_lane_cache_conversion_t conversion,
    loom_value_id_t* out_lane) {
  const loom_vector_to_scalar_lane_cache_entry_t* entry = state->lane_cache;
  while (entry != NULL) {
    if (entry->vector_value == vector_value && entry->ordinal == ordinal &&
        loom_type_equal(entry->result_type, result_type) &&
        entry->conversion == conversion) {
      *out_lane = entry->lane;
      return true;
    }
    entry = entry->next;
  }
  return false;
}

static iree_status_t loom_vector_to_scalar_cache_static_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t vector_value,
    int64_t ordinal, loom_type_t result_type,
    loom_vector_to_scalar_lane_cache_conversion_t conversion,
    loom_value_id_t lane) {
  loom_vector_to_scalar_lane_cache_entry_t* entry = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(state->rewriter->arena,
                                           sizeof(*entry), (void**)&entry));
  *entry = (loom_vector_to_scalar_lane_cache_entry_t){
      .vector_value = vector_value,
      .ordinal = ordinal,
      .result_type = result_type,
      .conversion = conversion,
      .lane = lane,
      .next = state->lane_cache,
  };
  state->lane_cache = entry;
  return iree_ok_status();
}

iree_status_t loom_vector_to_scalar_materialize_cached_static_integer_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t vector_value,
    loom_type_t vector_type, int64_t ordinal, loom_type_t result_type,
    loom_vector_to_scalar_integer_extension_t extension,
    loom_value_id_t* out_lane) {
  const loom_vector_to_scalar_lane_cache_conversion_t conversion =
      extension == LOOM_VECTOR_TO_SCALAR_INTEGER_EXTENSION_SIGN
          ? LOOM_VECTOR_TO_SCALAR_LANE_CACHE_SIGN_EXTEND
          : LOOM_VECTOR_TO_SCALAR_LANE_CACHE_ZERO_EXTEND;
  if (loom_vector_to_scalar_lookup_cached_static_lane(
          state, vector_value, ordinal, result_type, conversion, out_lane)) {
    return iree_ok_status();
  }

  loom_value_id_t source_lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_linear_lane(
      state, vector_value, vector_type,
      loom_vector_to_scalar_static_term(ordinal), &source_lane));
  loom_value_id_t cast_lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_cast_integer_lane(
      state, source_lane, loom_vector_to_scalar_lane_type(vector_type),
      result_type, extension == LOOM_VECTOR_TO_SCALAR_INTEGER_EXTENSION_SIGN,
      &cast_lane));
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_cache_static_lane(
      state, vector_value, ordinal, result_type, conversion, cast_lane));
  *out_lane = cast_lane;
  return iree_ok_status();
}

iree_status_t loom_vector_to_scalar_build_scalar_shift(
    loom_vector_to_scalar_state_t* state, loom_op_kind_t kind,
    loom_value_id_t input, loom_type_t type, int64_t amount,
    loom_value_id_t* out_result) {
  if (amount == 0) {
    *out_result = input;
    return iree_ok_status();
  }
  loom_value_id_t amount_value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, type, state->location, amount, &amount_value));
  if (kind == LOOM_OP_SCALAR_SHLI) {
    loom_op_t* shift_op = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_shli_build(&state->rewriter->builder, 0,
                                                input, amount_value, type,
                                                state->location, &shift_op));
    *out_result = loom_scalar_shli_result(shift_op);
    return iree_ok_status();
  }
  return loom_vector_to_scalar_build_scalar_binary(
      state, kind, input, amount_value, type, out_result);
}

iree_status_t loom_vector_to_scalar_build_index_term_as_scalar(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_term_t term, loom_type_t result_type,
    loom_value_id_t* out_value) {
  if (!term.is_dynamic) {
    return loom_vector_to_scalar_build_scalar_constant(
        &state->rewriter->builder, result_type, state->location,
        term.static_value, out_value);
  }
  if (loom_type_element_type(result_type) == LOOM_SCALAR_TYPE_INDEX) {
    *out_value = term.dynamic_value;
    return iree_ok_status();
  }
  loom_value_id_t index_value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_vector_to_scalar_term_value(state, term, &index_value));
  loom_op_t* cast_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_index_cast_build(&state->rewriter->builder, index_value,
                            loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
                            result_type, state->location, &cast_op));
  *out_value = loom_index_cast_result(cast_op);
  return iree_ok_status();
}

iree_status_t loom_vector_to_scalar_build_scalar_shift_term(
    loom_vector_to_scalar_state_t* state, loom_op_kind_t kind,
    loom_value_id_t input, loom_type_t type,
    loom_vector_to_scalar_index_term_t amount, loom_value_id_t* out_result) {
  if (!amount.is_dynamic) {
    return loom_vector_to_scalar_build_scalar_shift(
        state, kind, input, type, amount.static_value, out_result);
  }
  loom_value_id_t amount_value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_index_term_as_scalar(
      state, amount, type, &amount_value));
  if (kind == LOOM_OP_SCALAR_SHLI) {
    loom_op_t* shift_op = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_shli_build(&state->rewriter->builder, 0,
                                                input, amount_value, type,
                                                state->location, &shift_op));
    *out_result = loom_scalar_shli_result(shift_op);
    return iree_ok_status();
  }
  return loom_vector_to_scalar_build_scalar_binary(
      state, kind, input, amount_value, type, out_result);
}

iree_status_t loom_vector_to_scalar_build_bitstream_base_term(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_term_t lane_ordinal, int64_t lane_bit_width,
    loom_vector_to_scalar_index_term_t* out_position) {
  return loom_vector_to_scalar_build_term_binary(
      state, LOOM_VECTOR_TO_SCALAR_INDEX_BINARY_MUL, lane_ordinal,
      loom_vector_to_scalar_static_term(lane_bit_width), out_position);
}

iree_status_t loom_vector_to_scalar_build_single_bit_extract(
    loom_vector_to_scalar_state_t* state, loom_value_id_t lane,
    loom_type_t lane_type, loom_vector_to_scalar_index_term_t bit_shift,
    loom_value_id_t one_mask, loom_value_id_t* out_bit) {
  loom_value_id_t shifted_lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_scalar_shift_term(
      state, LOOM_OP_SCALAR_SHRUI, lane, lane_type, bit_shift, &shifted_lane));
  return loom_vector_to_scalar_build_scalar_binary(
      state, LOOM_OP_SCALAR_ANDI, shifted_lane, one_mask, lane_type, out_bit);
}

iree_status_t loom_vector_to_scalar_build_terminal_extract(
    loom_vector_to_scalar_state_t* state, loom_value_id_t vector_value,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane) {
  loom_type_t vector_type =
      loom_module_value_type(state->rewriter->module, vector_value);
  if (!loom_type_is_vector(vector_type)) {
    *out_lane = vector_value;
    return iree_ok_status();
  }
  loom_type_t lane_type = loom_vector_to_scalar_lane_type(vector_type);
  int64_t* static_indices = NULL;
  if (loom_vector_to_scalar_indices_are_dynamic(indices)) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(state->rewriter->builder.arena, indices.rank,
                                  sizeof(int64_t), (void**)&static_indices));
    for (uint8_t i = 0; i < indices.rank; ++i) {
      static_indices[i] = INT64_MIN;
    }
  } else {
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_copy_static_indices(
        &state->rewriter->builder, indices.static_indices, indices.rank,
        &static_indices));
  }
  loom_op_t* extract_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_extract_build(
      &state->rewriter->builder, vector_value, indices.dynamic_indices,
      loom_vector_to_scalar_indices_are_dynamic(indices) ? indices.rank : 0,
      static_indices, indices.rank, lane_type, state->location, &extract_op));
  *out_lane = loom_vector_extract_result(extract_op);
  return iree_ok_status();
}

iree_status_t loom_vector_to_scalar_insert_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t lane,
    loom_value_id_t aggregate, loom_type_t aggregate_type,
    loom_vector_to_scalar_index_list_t indices,
    loom_value_id_t* out_aggregate) {
  int64_t* static_indices = NULL;
  if (loom_vector_to_scalar_indices_are_dynamic(indices)) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(state->rewriter->builder.arena, indices.rank,
                                  sizeof(int64_t), (void**)&static_indices));
    for (uint8_t i = 0; i < indices.rank; ++i) {
      static_indices[i] = INT64_MIN;
    }
  } else {
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_copy_static_indices(
        &state->rewriter->builder, indices.static_indices, indices.rank,
        &static_indices));
  }
  loom_op_t* insert_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_insert_build(
      &state->rewriter->builder, lane, aggregate, indices.dynamic_indices,
      loom_vector_to_scalar_indices_are_dynamic(indices) ? indices.rank : 0,
      static_indices, indices.rank, aggregate_type, state->location,
      &insert_op));
  *out_aggregate = loom_vector_insert_result(insert_op);
  return iree_ok_status();
}

iree_status_t loom_vector_to_scalar_dim_bound(
    loom_vector_to_scalar_state_t* state, loom_type_t vector_type, uint8_t axis,
    loom_value_id_t* out_bound) {
  if (loom_type_dim_is_dynamic_at(vector_type, axis)) {
    *out_bound = loom_type_dim_value_id_at(vector_type, axis);
    return iree_ok_status();
  }
  return loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
      state->location, (int64_t)loom_type_dim_static_size_at(vector_type, axis),
      out_bound);
}

iree_status_t loom_vector_to_scalar_build_i1_and(
    loom_vector_to_scalar_state_t* state, loom_value_id_t lhs,
    loom_value_id_t rhs, loom_value_id_t* out_result) {
  loom_op_t* and_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_andi_build(
      &state->rewriter->builder, lhs, rhs,
      loom_type_scalar(LOOM_SCALAR_TYPE_I1), state->location, &and_op));
  *out_result = loom_scalar_andi_result(and_op);
  return iree_ok_status();
}

iree_status_t loom_vector_to_scalar_build_select_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t condition,
    loom_value_id_t true_lane, loom_value_id_t false_lane,
    loom_value_id_t* out_lane) {
  loom_op_t* select_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_select_build(
      &state->rewriter->builder, condition, true_lane, false_lane,
      state->result_scalar_type, state->location, &select_op));
  *out_lane = loom_scf_select_result(select_op);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_build_coordinate_binary(
    loom_vector_to_scalar_state_t* state, loom_op_kind_t integer_kind,
    loom_vector_to_scalar_index_binary_t index_binary, loom_value_id_t lhs,
    loom_value_id_t rhs, loom_type_t type, loom_value_id_t* out_result) {
  if (loom_type_element_type(type) == LOOM_SCALAR_TYPE_INDEX) {
    return loom_vector_to_scalar_build_index_binary(state, index_binary, lhs,
                                                    rhs, out_result);
  }
  return loom_vector_to_scalar_build_generic_lane_op(
      state, integer_kind, 0, (loom_value_id_t[]){lhs, rhs}, 2, NULL, 0, type,
      out_result);
}

static iree_status_t loom_vector_to_scalar_build_iota_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane) {
  loom_value_id_t base = loom_vector_iota_base(state->op);
  loom_value_id_t step = loom_vector_iota_step(state->op);
  loom_type_t lane_type = state->result_scalar_type;
  loom_value_id_t ordinal = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_ordinal_for_lane(
      state, indices, lane_type, &ordinal));
  loom_value_id_t scaled = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_coordinate_binary(
      state, LOOM_OP_SCALAR_MULI, LOOM_VECTOR_TO_SCALAR_INDEX_BINARY_MUL,
      ordinal, step, lane_type, &scaled));
  return loom_vector_to_scalar_build_coordinate_binary(
      state, LOOM_OP_SCALAR_ADDI, LOOM_VECTOR_TO_SCALAR_INDEX_BINARY_ADD, base,
      scaled, lane_type, out_lane);
}

static iree_status_t loom_vector_to_scalar_build_mask_range_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane) {
  loom_value_id_t lower_bound = loom_vector_mask_range_lower_bound(state->op);
  loom_value_id_t upper_bound = loom_vector_mask_range_upper_bound(state->op);
  loom_value_id_t step = loom_vector_mask_range_step(state->op);
  loom_type_t coordinate_type =
      loom_module_value_type(state->rewriter->module, lower_bound);

  loom_value_id_t ordinal = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_ordinal_for_lane(
      state, indices, coordinate_type, &ordinal));
  loom_value_id_t scaled = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_coordinate_binary(
      state, LOOM_OP_SCALAR_MULI, LOOM_VECTOR_TO_SCALAR_INDEX_BINARY_MUL,
      ordinal, step, coordinate_type, &scaled));
  loom_value_id_t coordinate = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_coordinate_binary(
      state, LOOM_OP_SCALAR_ADDI, LOOM_VECTOR_TO_SCALAR_INDEX_BINARY_ADD,
      lower_bound, scaled, coordinate_type, &coordinate));

  if (loom_type_element_type(coordinate_type) == LOOM_SCALAR_TYPE_INDEX) {
    loom_op_t* cmp_op = NULL;
    IREE_RETURN_IF_ERROR(loom_index_cmp_build(
        &state->rewriter->builder, LOOM_INDEX_CMP_PREDICATE_SLT, coordinate,
        upper_bound, state->location, &cmp_op));
    *out_lane = loom_index_cmp_result(cmp_op);
    return iree_ok_status();
  }
  return loom_vector_to_scalar_build_generic_lane_op(
      state, LOOM_OP_SCALAR_CMPI, 0,
      (loom_value_id_t[]){coordinate, upper_bound}, 2,
      (loom_attribute_t[]){loom_attr_enum(LOOM_SCALAR_CMPI_PREDICATE_SLT)}, 1,
      loom_type_scalar(LOOM_SCALAR_TYPE_I1), out_lane);
}

iree_status_t loom_vector_to_scalar_build_literal_splat_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t* out_lane) {
  const loom_attribute_t value =
      loom_vector_splati_isa(state->op)
          ? loom_attr_i64(loom_vector_splati_value(state->op))
          : loom_attr_f64(loom_vector_splatf_value(state->op));
  return loom_vector_to_scalar_build_scalar_attr_constant(
      &state->rewriter->builder, state->result_scalar_type, state->location,
      value, out_lane);
}

iree_status_t loom_vector_to_scalar_build_poison_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t* out_lane) {
  loom_op_t* poison_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_poison_build(&state->rewriter->builder,
                                                state->result_scalar_type,
                                                state->location, &poison_op));
  *out_lane = loom_scalar_poison_result(poison_op);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_build_generic_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane) {
  loom_value_id_t lane_operands[4] = {0};
  const uint16_t operand_count = state->op->operand_count;
  IREE_ASSERT_LE(operand_count, IREE_ARRAYSIZE(lane_operands));
  const loom_value_id_t* operands = loom_op_const_operands(state->op);
  for (uint16_t i = 0; i < operand_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_lane(
        state, operands[i], indices, &lane_operands[i]));
  }

  if (state->descriptor.lane_op_kind == LOOM_OP_SCALAR_TRUNCI) {
    // Lane construction has already published its operand's conversion facts.
    // Reuse a same-typed payload when every requested low bit survived, without
    // building a round trip that later fact propagation must follow and erase.
    const loom_value_fact_table_t* facts = state->rewriter->fact_table;
    loom_value_id_t source =
        loom_value_fact_table_query_numeric_identity(facts, lane_operands[0]);
    const loom_integer_cast_t cast =
        loom_value_fact_table_query_integer_cast(facts, source).composed;
    const uint32_t bit_count = loom_scalar_type_bitwidth(
        loom_type_element_type(state->result_scalar_type));
    if (cast.bit_count >= bit_count) {
      source = cast.source_value_id;
    }
    if (loom_type_equal(loom_module_value_type(state->rewriter->module, source),
                        state->result_scalar_type)) {
      *out_lane = source;
      return iree_ok_status();
    }
  }

  const loom_attribute_t* attrs = loom_op_attrs(state->op);
  return loom_vector_to_scalar_build_generic_lane_op(
      state, state->descriptor.lane_op_kind, state->op->instance_flags,
      lane_operands, operand_count, attrs, state->op->attribute_count,
      state->result_scalar_type, out_lane);
}

iree_status_t loom_vector_to_scalar_build_generic_lanes(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices, uint16_t result_count,
    loom_value_id_t* out_lanes) {
  loom_vector_to_scalar_record_lane_materialized(state);
  loom_value_id_t lane_operands[4] = {0};
  const uint16_t operand_count = state->op->operand_count;
  IREE_ASSERT_LE(operand_count, IREE_ARRAYSIZE(lane_operands));
  const loom_value_id_t* operands = loom_op_const_operands(state->op);
  for (uint16_t i = 0; i < operand_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_lane(
        state, operands[i], indices, &lane_operands[i]));
  }

  loom_type_t* result_types = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(state->rewriter->arena, result_count,
                                sizeof(*result_types), (void**)&result_types));
  const loom_value_id_t* results = loom_op_const_results(state->op);
  for (uint16_t i = 0; i < result_count; ++i) {
    result_types[i] = loom_vector_to_scalar_lane_type(
        loom_module_value_type(state->rewriter->module, results[i]));
  }
  return loom_vector_to_scalar_build_generic_lane_op_results(
      state, state->descriptor.lane_op_kind, state->op->instance_flags,
      lane_operands, operand_count, loom_op_attrs(state->op),
      state->op->attribute_count, result_types, result_count, out_lanes);
}

typedef iree_status_t (*loom_vector_to_scalar_lane_lowerer_t)(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane);

static iree_status_t loom_vector_to_scalar_build_bitunpacku_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane) {
  return loom_vector_to_scalar_build_bitunpack_lane(
      state, indices, /*signed_unpack=*/false, out_lane);
}

static iree_status_t loom_vector_to_scalar_build_bitunpacks_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane) {
  return loom_vector_to_scalar_build_bitunpack_lane(
      state, indices, /*signed_unpack=*/true, out_lane);
}

static const loom_vector_to_scalar_lane_lowerer_t
    kVectorToScalarLaneLowerers[] = {
        loom_vector_to_scalar_build_generic_lane,
        loom_vector_to_scalar_build_iota_lane,
        loom_vector_to_scalar_build_mask_range_lane,
        loom_vector_to_scalar_build_broadcast_lane,
        loom_vector_to_scalar_build_extract_lane,
        loom_vector_to_scalar_build_insert_lane,
        loom_vector_to_scalar_build_slice_lane,
        loom_vector_to_scalar_build_concat_lane,
        loom_vector_to_scalar_build_transpose_lane,
        loom_vector_to_scalar_build_shuffle_lane,
        loom_vector_to_scalar_build_interleave_lane,
        loom_vector_to_scalar_build_deinterleave_lane,
        loom_vector_to_scalar_build_bitcast_lane,
        loom_vector_to_scalar_build_bitfield_insert_lane,
        loom_vector_to_scalar_build_dot2f_lane,
        loom_vector_to_scalar_build_dot4i_lane,
        loom_vector_to_scalar_build_dot8i4_lane,
        loom_vector_to_scalar_build_dot4f8_lane,
        loom_vector_to_scalar_build_bitpack_lane,
        loom_vector_to_scalar_build_bitunpacku_lane,
        loom_vector_to_scalar_build_bitunpacks_lane,
        loom_vector_to_scalar_build_table_lookup_lane,
        loom_vector_to_scalar_build_table_quantize_lane,
        loom_vector_to_scalar_build_decode_lane,
        loom_vector_to_scalar_build_encode_lane,
        loom_vector_to_scalar_build_load_lane,
        loom_vector_to_scalar_build_masked_load_lane,
        loom_vector_to_scalar_build_gather_lane,
        loom_vector_to_scalar_build_masked_gather_lane,
        loom_vector_to_scalar_build_load_expand_lane,
};
static_assert(IREE_ARRAYSIZE(kVectorToScalarLaneLowerers) ==
                  LOOM_VECTOR_TO_SCALAR_LANE_COUNT,
              "vector-to-scalar lane lowerer table must match the lane enum");

iree_status_t loom_vector_to_scalar_build_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane) {
  loom_vector_to_scalar_record_lane_materialized(state);
  return kVectorToScalarLaneLowerers[state->descriptor.lane_kind](
      state, indices, out_lane);
}

// Peels one static vector.insert without constructing index terms. Static
// insert chains are a common aggregate representation produced by reference
// lowering, and walking them iteratively keeps lane lookup stack use
// independent of the chain length.
static bool loom_vector_to_scalar_peel_static_insert(
    const loom_op_t* op, loom_value_id_t* inout_value,
    loom_vector_to_scalar_index_list_t* inout_indices) {
  if (!loom_vector_insert_isa(op) ||
      loom_vector_to_scalar_indices_are_dynamic(*inout_indices)) {
    return false;
  }

  const loom_attribute_t insert_indices = loom_vector_insert_static_indices(op);
  for (uint16_t i = 0; i < insert_indices.count; ++i) {
    const int64_t insert_index = insert_indices.i64_array[i];
    if (insert_index == INT64_MIN) {
      return false;
    }
    if (insert_index != inout_indices->static_indices[i]) {
      *inout_value = loom_vector_insert_dest(op);
      return true;
    }
  }

  *inout_value = loom_vector_insert_value(op);
  if (insert_indices.count != 0) {
    inout_indices->static_indices += insert_indices.count;
    inout_indices->rank -= (uint8_t)insert_indices.count;
  }
  return true;
}

bool loom_vector_to_scalar_can_materialize_def_lane(
    const loom_module_t* module, loom_value_id_t value,
    const loom_matrix_fragment_layout_t* matrix_fragment_layout,
    loom_vector_to_scalar_index_list_t indices) {
  for (;;) {
    if (value == LOOM_VALUE_ID_INVALID) {
      return false;
    }
    loom_type_t vector_type = loom_module_value_type(module, value);
    if (!loom_type_is_vector(vector_type)) {
      return true;
    }
    if (loom_type_rank(vector_type) != indices.rank) {
      return false;
    }

    const loom_value_t* value_record = loom_module_value(module, value);
    if (value_record == NULL || loom_value_is_block_arg(value_record)) {
      return false;
    }
    const loom_op_t* def_op = loom_value_def_op(value_record);
    if (def_op == NULL) {
      return false;
    }

    const loom_trait_flags_t traits = loom_op_effective_traits(module, def_op);
    const loom_value_id_t identity_source =
        loom_vector_to_scalar_identity_source(module, value, def_op, traits);
    if (identity_source != LOOM_VALUE_ID_INVALID) {
      value = identity_source;
      continue;
    }

    if (loom_vector_from_elements_isa(def_op)) {
      const loom_value_slice_t elements =
          loom_vector_from_elements_elements(def_op);
      if (loom_vector_to_scalar_indices_are_dynamic(indices)) {
        return elements.count != 0;
      }
      const int64_t ordinal = loom_vector_to_scalar_linear_ordinal_static(
          vector_type, indices.static_indices);
      if (ordinal < 0) {
        return false;
      }
      if (ordinal >= (int64_t)elements.count) {
        return false;
      }
      return true;
    }

    if (loom_vector_constanti_isa(def_op) ||
        loom_vector_constantf_isa(def_op)) {
      return true;
    }

    if (loom_vector_splat_isa(def_op) ||
        loom_vector_literal_splat_isa(def_op) ||
        loom_vector_poison_isa(def_op)) {
      return true;
    }

    if (loom_vector_fragment_load_isa(def_op)) {
      if (loom_vector_fragment_load_role(def_op) == LOOM_VECTOR_ROLE_RESULT &&
          indices.rank == 1 &&
          loom_vector_to_scalar_result_fragment_layout_is_supported(
              matrix_fragment_layout)) {
        return true;
      }
      const uint8_t logical_rank =
          loom_vector_fragment_load_blocks_is_present(def_op) ? 3 : 2;
      return indices.rank == logical_rank;
    }

    loom_vector_to_scalar_descriptor_t descriptor = {0};
    if (!loom_vector_to_scalar_resolve_descriptor(def_op->kind, &descriptor) ||
        descriptor.lane_kind != LOOM_VECTOR_TO_SCALAR_LANE_GENERIC ||
        !iree_all_bits_set(traits, LOOM_TRAIT_DECOMPOSABLE)) {
      return false;
    }
    return true;
  }
}

static bool loom_vector_to_scalar_read_can_rematerialize_through(
    const loom_module_t* module, const loom_op_t* read_op,
    const loom_op_t* consumer_op, const loom_op_t* source_predecessor_op) {
  // Lane expansion may interleave reads with the consumer's own effects.
  // A writing consumer must use the original input snapshot throughout.
  if (!loom_motion_op_is_ordinary_load(module, read_op) || !consumer_op ||
      !loom_motion_read_can_cross_op(module, consumer_op) ||
      read_op->parent_block != consumer_op->parent_block ||
      !source_predecessor_op ||
      source_predecessor_op->parent_block != consumer_op->parent_block ||
      read_op->block_ordinal > source_predecessor_op->block_ordinal) {
    return false;
  }
  if (read_op == source_predecessor_op) {
    return true;
  }
  const loom_op_t* crossed_op = read_op->next_op;
  while (crossed_op && crossed_op != consumer_op) {
    if (!loom_motion_read_can_cross_op(module, crossed_op)) {
      return false;
    }
    if (crossed_op == source_predecessor_op) {
      return true;
    }
    crossed_op = crossed_op->next_op;
  }
  return false;
}

bool loom_vector_to_scalar_read_can_rematerialize_at(
    const loom_module_t* module, const loom_op_t* read_op,
    const loom_op_t* consumer_op) {
  return loom_vector_to_scalar_read_can_rematerialize_through(
      module, read_op, consumer_op, consumer_op ? consumer_op->prev_op : NULL);
}

static iree_status_t loom_vector_to_scalar_rematerialization_initialize(
    loom_vector_to_scalar_state_t* state) {
  if (state->rematerialization) {
    return iree_ok_status();
  }
  loom_vector_to_scalar_rematerialization_context_t* context = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(state->rewriter->arena,
                                           sizeof(*context), (void**)&context));
  *context = (loom_vector_to_scalar_rematerialization_context_t){
      .consumer_op = state->op,
      .source_predecessor_op = state->source_predecessor_op,
  };
  state->rematerialization = context;
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_can_rematerialize_def_at_use(
    loom_vector_to_scalar_state_t* state, const loom_op_t* def_op,
    bool* out_can_rematerialize) {
  *out_can_rematerialize = false;
  if (loom_motion_op_can_rematerialize_effect_free(state->rewriter->module,
                                                   def_op)) {
    *out_can_rematerialize = true;
    return iree_ok_status();
  }
  // Dense loads own their aggregate memory footprint independently of their
  // consumers. Extract from the captured SSA value so target selection retains
  // the contiguous access; only rewriting the load itself may scalarize it.
  if (loom_vector_load_isa(def_op) ||
      !loom_motion_op_is_ordinary_load(state->rewriter->module, def_op)) {
    return iree_ok_status();
  }

  loom_vector_to_scalar_rematerialization_context_t* context =
      state->rematerialization;
  for (const loom_vector_to_scalar_rematerialization_entry_t* entry =
           context->entries;
       entry; entry = entry->next) {
    if (entry->read_op == def_op) {
      *out_can_rematerialize = entry->can_rematerialize;
      return iree_ok_status();
    }
  }

  loom_vector_to_scalar_rematerialization_entry_t* entry = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(state->rewriter->arena,
                                           sizeof(*entry), (void**)&entry));
  *entry = (loom_vector_to_scalar_rematerialization_entry_t){
      .read_op = def_op,
      .can_rematerialize = loom_vector_to_scalar_read_can_rematerialize_through(
          state->rewriter->module, def_op, context->consumer_op,
          context->source_predecessor_op),
      .next = context->entries,
  };
  context->entries = entry;
  *out_can_rematerialize = entry->can_rematerialize;
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_try_from_elements_lane(
    loom_vector_to_scalar_state_t* state, loom_op_t* def_op,
    loom_type_t vector_type, loom_vector_to_scalar_index_list_t indices,
    bool* out_materialized, loom_value_id_t* out_lane) {
  loom_value_slice_t elements = loom_vector_from_elements_elements(def_op);
  if (!loom_vector_to_scalar_indices_are_dynamic(indices)) {
    int64_t ordinal = loom_vector_to_scalar_linear_ordinal_static(
        vector_type, indices.static_indices);
    if (ordinal < 0 || ordinal >= (int64_t)elements.count) {
      return iree_ok_status();
    }
    *out_lane = loom_value_slice_get(elements, (uint16_t)ordinal);
    *out_materialized = true;
    return iree_ok_status();
  }
  if (elements.count == 0) {
    return iree_ok_status();
  }

  loom_vector_to_scalar_index_term_t ordinal;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_linear_ordinal_term(
      state, vector_type, indices, &ordinal));
  // The first lane needs no comparison: every valid index selects one lane.
  // This matches the splat-first seed used to lower vector construction, so
  // retaining the constructor does not introduce a new zero-index constant.
  // Selecting existing SSA values preserves their bits and memory snapshots.
  loom_value_id_t lane = loom_value_slice_get(elements, 0);
  iree_status_t status = iree_ok_status();
  for (uint16_t i = 1; i < elements.count && iree_status_is_ok(status); ++i) {
    loom_value_id_t condition = LOOM_VALUE_ID_INVALID;
    status = loom_vector_to_scalar_build_index_term_cmp(
        state, LOOM_INDEX_CMP_PREDICATE_EQ, ordinal,
        loom_vector_to_scalar_static_term(i), &condition);
    if (iree_status_is_ok(status)) {
      loom_op_t* select_op = NULL;
      status =
          loom_scf_select_build(&state->rewriter->builder, condition,
                                loom_value_slice_get(elements, i), lane,
                                loom_vector_to_scalar_lane_type(vector_type),
                                state->location, &select_op);
      if (iree_status_is_ok(status)) {
        lane = loom_scf_select_result(select_op);
      }
    }
  }
  if (iree_status_is_ok(status)) {
    *out_lane = lane;
    *out_materialized = true;
  }
  return status;
}

static iree_status_t loom_vector_to_scalar_build_literal_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t vector_value,
    const loom_op_t* def_op, loom_type_t vector_type, uint16_t ordinal,
    loom_value_id_t* out_lane) {
  const loom_type_t lane_type = loom_vector_to_scalar_lane_type(vector_type);
  if (loom_vector_to_scalar_lookup_cached_static_lane(
          state, vector_value, ordinal, lane_type,
          LOOM_VECTOR_TO_SCALAR_LANE_CACHE_IDENTITY, out_lane)) {
    return iree_ok_status();
  }
  loom_attribute_t value = {0};
  if (loom_vector_constanti_isa(def_op)) {
    value =
        loom_attr_i64(loom_vector_constanti_values(def_op).i64_array[ordinal]);
  } else {
    value = loom_attr_f64(loom_vector_constantf_values(def_op).values[ordinal]);
  }
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_scalar_attr_constant(
      &state->rewriter->builder, lane_type, def_op->location, value, out_lane));
  return loom_vector_to_scalar_cache_static_lane(
      state, vector_value, ordinal, lane_type,
      LOOM_VECTOR_TO_SCALAR_LANE_CACHE_IDENTITY, *out_lane);
}

static iree_status_t loom_vector_to_scalar_try_literal_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t vector_value,
    const loom_op_t* def_op, loom_type_t vector_type,
    loom_vector_to_scalar_index_list_t indices, bool* out_materialized,
    loom_value_id_t* out_lane) {
  const uint16_t element_count =
      loom_vector_constanti_isa(def_op)
          ? loom_vector_constanti_values(def_op).count
          : loom_vector_constantf_values(def_op).count;
  if (!loom_vector_to_scalar_indices_are_dynamic(indices)) {
    const int64_t ordinal = loom_vector_to_scalar_linear_ordinal_static(
        vector_type, indices.static_indices);
    if (ordinal < 0 || ordinal >= element_count) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_literal_lane(
        state, vector_value, def_op, vector_type, (uint16_t)ordinal, out_lane));
    *out_materialized = true;
    return iree_ok_status();
  }

  loom_vector_to_scalar_index_term_t ordinal = {0};
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_linear_ordinal_term(
      state, vector_type, indices, &ordinal));
  loom_value_id_t lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_literal_lane(
      state, vector_value, def_op, vector_type, 0, &lane));
  for (uint16_t i = 1; i < element_count; ++i) {
    loom_value_id_t candidate = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_literal_lane(
        state, vector_value, def_op, vector_type, i, &candidate));
    loom_value_id_t condition = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_index_term_cmp(
        state, LOOM_INDEX_CMP_PREDICATE_EQ, ordinal,
        loom_vector_to_scalar_static_term(i), &condition));
    loom_op_t* select_op = NULL;
    IREE_RETURN_IF_ERROR(loom_scf_select_build(
        &state->rewriter->builder, condition, candidate, lane,
        loom_vector_to_scalar_lane_type(vector_type), state->location,
        &select_op));
    lane = loom_scf_select_result(select_op);
  }
  *out_lane = lane;
  *out_materialized = true;
  return iree_ok_status();
}

static iree_status_t
loom_vector_to_scalar_try_physical_result_fragment_load_lane(
    loom_vector_to_scalar_state_t* state, loom_op_t* def_op,
    loom_type_t vector_type, loom_vector_to_scalar_index_list_t indices,
    bool* out_materialized, loom_value_id_t* out_lane) {
  *out_materialized = false;
  if (!loom_vector_fragment_load_isa(def_op) ||
      loom_vector_fragment_load_role(def_op) != LOOM_VECTOR_ROLE_RESULT ||
      indices.rank != 1 ||
      !loom_vector_to_scalar_result_fragment_layout_is_supported(
          state->matrix_fragment_layout)) {
    return iree_ok_status();
  }

  loom_vector_to_scalar_state_t def_state = {
      .pass = state->pass,
      .statistics = state->statistics,
      .rewriter = state->rewriter,
      .op = def_op,
      .value_checkpoint = state->value_checkpoint,
      .vector_type = vector_type,
      .result_scalar_type = loom_vector_to_scalar_lane_type(vector_type),
      .matrix_fragment_layout = state->matrix_fragment_layout,
      .rematerialization = state->rematerialization,
      .location = def_op->location,
  };

  loom_op_t* lane_id_op = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_subgroup_lane_id_build(
      &state->rewriter->builder, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
      state->location, &lane_id_op));
  const loom_vector_to_scalar_index_term_t lane_id =
      loom_vector_to_scalar_dynamic_term(
          loom_kernel_subgroup_lane_id_result(lane_id_op));
  const loom_vector_to_scalar_index_term_t register_index =
      loom_vector_to_scalar_lane_term(&def_state, indices, 0);

  loom_vector_to_scalar_index_term_t terms[3] = {0};
  IREE_RETURN_IF_ERROR(
      loom_vector_to_scalar_build_result_fragment_coordinate_terms(
          &def_state, lane_id, register_index, &terms[0], &terms[1],
          &terms[2]));
  const uint8_t logical_rank =
      loom_vector_fragment_load_blocks_is_present(def_op) ? 3 : 2;
  loom_vector_to_scalar_index_list_t logical_indices = {0};
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_terms_to_index_list(
      &def_state, &terms[3 - logical_rank], logical_rank, &logical_indices));
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_load_lane(
      &def_state, logical_indices, out_lane));
  *out_materialized = true;
  return iree_ok_status();
}

typedef struct loom_vector_to_scalar_shared_lane_query_t {
  // Rows borrowed for this probe.
  const loom_vector_to_scalar_shared_lane_t* rows;
  // Desired source, insertion block, and coordinates.
  loom_vector_to_scalar_shared_lane_t key;
} loom_vector_to_scalar_shared_lane_query_t;

static bool loom_vector_to_scalar_shared_lane_equal(const void* context,
                                                    uint32_t index) {
  const loom_vector_to_scalar_shared_lane_query_t* query = context;
  const loom_vector_to_scalar_shared_lane_t* row = &query->rows[index];
  return row->source == query->key.source && row->block == query->key.block &&
         row->coordinates.data_length == query->key.coordinates.data_length &&
         (row->coordinates.data_length == 0 ||
          memcmp(row->coordinates.data, query->key.coordinates.data,
                 row->coordinates.data_length) == 0);
}

// A shared value is indexed before descending into its operands. SSA orders
// each definition before its users, so another branch reaching the same row
// always observes its completed scalar. Row ordinals survive recursive growth.
static iree_status_t loom_vector_to_scalar_build_shared_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t source,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane) {
  iree_arena_allocator_t* arena = state->rewriter->arena;
  loom_vector_to_scalar_shared_lanes_t* lanes =
      state->rematerialization->shared_lanes;
  if (!lanes) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(arena, sizeof(*lanes), (void**)&lanes));
    *lanes = (loom_vector_to_scalar_shared_lanes_t){0};
    IREE_RETURN_IF_ERROR(loom_intern_table_initialize(arena, 0, &lanes->index));
    state->rematerialization->shared_lanes = lanes;
  }
  // Each source has a fixed rank. Dynamic indices use one SSA ID per axis,
  // static indices one int64_t, so their byte lengths distinguish the forms.
  const iree_const_byte_span_t coordinates =
      loom_vector_to_scalar_indices_are_dynamic(indices)
          ? iree_make_const_byte_span(indices.dynamic_indices,
                                      indices.rank * sizeof(loom_value_id_t))
          : iree_make_const_byte_span(indices.static_indices,
                                      indices.rank * sizeof(int64_t));
  const loom_block_t* block = state->rewriter->builder.ip.block;
  const loom_vector_to_scalar_shared_lane_query_t query = {
      .rows = lanes->rows,
      .key = {.source = source, .block = block, .coordinates = coordinates},
  };
  const uint32_t hash = loom_structural_hash_mix_bytes(
      loom_structural_hash_mix_u64(source, (uintptr_t)block), coordinates.data,
      coordinates.data_length);
  loom_intern_probe_t probe = loom_intern_table_probe(
      &lanes->index, hash, loom_vector_to_scalar_shared_lane_equal, &query);
  if (probe.index != UINT32_MAX) {
    *out_lane = lanes->rows[probe.index].scalar;
    return iree_ok_status();
  }
  const iree_host_size_t count = lanes->index.count;
  IREE_RETURN_IF_ERROR(loom_intern_table_reserve_insert(arena, &lanes->index,
                                                        hash, 1, &probe.slot));
  if (count == lanes->capacity) {
    IREE_RETURN_IF_ERROR(
        iree_arena_grow_array(arena, count, count + 1, sizeof(*lanes->rows),
                              &lanes->capacity, (void**)&lanes->rows));
  }
  uint8_t* stored = NULL;
  if (coordinates.data_length != 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(arena, coordinates.data_length, (void**)&stored));
    memcpy(stored, coordinates.data, coordinates.data_length);
  }
  const uint32_t row = (uint32_t)count;
  lanes->rows[row] = (loom_vector_to_scalar_shared_lane_t){
      .source = source,
      .scalar = LOOM_VALUE_ID_INVALID,
      .block = block,
      .coordinates = iree_make_const_byte_span(stored, coordinates.data_length),
  };
  loom_intern_table_insert(&lanes->index, probe.slot, hash, row);
  IREE_RETURN_IF_ERROR(
      loom_vector_to_scalar_build_lane(state, indices, out_lane));
  lanes->rows[row].scalar = *out_lane;
  return iree_ok_status();
}

iree_status_t loom_vector_to_scalar_try_materialize_def_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t* inout_value,
    loom_vector_to_scalar_index_list_t indices, bool* out_materialized,
    loom_value_id_t* out_lane) {
  *out_materialized = false;
  loom_value_id_t value = *inout_value;
  const loom_module_t* module = state->rewriter->module;
  loom_op_t* def_op = NULL;
  loom_trait_flags_t traits = 0;
  for (;;) {
    def_op = loom_vector_to_scalar_value_def_op(module, value);
    if (!def_op) {
      return iree_ok_status();
    }
    traits = loom_op_effective_traits(module, def_op);
    const loom_value_id_t identity_source =
        loom_vector_to_scalar_identity_source(module, value, def_op, traits);
    if (identity_source != LOOM_VALUE_ID_INVALID) {
      value = *inout_value = identity_source;
      continue;
    }
    if (!loom_vector_to_scalar_peel_static_insert(def_op, &value, &indices)) {
      break;
    }
    *inout_value = value;
    if (!loom_type_is_vector(loom_module_value_type(module, value))) {
      *out_lane = value;
      *out_materialized = true;
      return iree_ok_status();
    }
  }
  // A refinement preserves the lane grid. Use its producer's shape when
  // selecting lanes so a dynamic alias does not discard known static extents.
  const loom_type_t vector_type = loom_module_value_type(module, value);
  IREE_RETURN_IF_ERROR(
      loom_vector_to_scalar_rematerialization_initialize(state));
  bool can_rematerialize = false;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_can_rematerialize_def_at_use(
      state, def_op, &can_rematerialize));
  if (!can_rematerialize) {
    return iree_ok_status();
  }
  if (loom_vector_from_elements_isa(def_op)) {
    return loom_vector_to_scalar_try_from_elements_lane(
        state, def_op, vector_type, indices, out_materialized, out_lane);
  }
  if (loom_vector_constanti_isa(def_op) || loom_vector_constantf_isa(def_op)) {
    return loom_vector_to_scalar_try_literal_lane(
        state, value, def_op, vector_type, indices, out_materialized, out_lane);
  }
  if (loom_vector_splat_isa(def_op)) {
    *out_lane = loom_vector_splat_scalar(def_op);
    *out_materialized = true;
    return iree_ok_status();
  }
  if (loom_vector_literal_splat_isa(def_op)) {
    loom_vector_to_scalar_state_t def_state = {
        .pass = state->pass,
        .statistics = state->statistics,
        .rewriter = state->rewriter,
        .op = def_op,
        .value_checkpoint = state->value_checkpoint,
        .vector_type = vector_type,
        .result_scalar_type = loom_vector_to_scalar_lane_type(vector_type),
        .matrix_fragment_layout = state->matrix_fragment_layout,
        .rematerialization = state->rematerialization,
        .location = def_op->location,
    };
    IREE_RETURN_IF_ERROR(
        loom_vector_to_scalar_build_literal_splat_lane(&def_state, out_lane));
    *out_materialized = true;
    return iree_ok_status();
  }
  if (loom_vector_poison_isa(def_op)) {
    loom_vector_to_scalar_state_t def_state = {
        .pass = state->pass,
        .statistics = state->statistics,
        .rewriter = state->rewriter,
        .op = def_op,
        .value_checkpoint = state->value_checkpoint,
        .vector_type = vector_type,
        .result_scalar_type = loom_vector_to_scalar_lane_type(vector_type),
        .matrix_fragment_layout = state->matrix_fragment_layout,
        .rematerialization = state->rematerialization,
        .location = def_op->location,
    };
    IREE_RETURN_IF_ERROR(
        loom_vector_to_scalar_build_poison_lane(&def_state, out_lane));
    *out_materialized = true;
    return iree_ok_status();
  }
  if (loom_vector_fragment_load_isa(def_op)) {
    IREE_RETURN_IF_ERROR(
        loom_vector_to_scalar_try_physical_result_fragment_load_lane(
            state, def_op, vector_type, indices, out_materialized, out_lane));
    if (*out_materialized) {
      return iree_ok_status();
    }
    const uint8_t logical_rank =
        loom_vector_fragment_load_blocks_is_present(def_op) ? 3 : 2;
    if (indices.rank != logical_rank) {
      return iree_ok_status();
    }
    loom_vector_to_scalar_state_t def_state = {
        .pass = state->pass,
        .statistics = state->statistics,
        .rewriter = state->rewriter,
        .op = def_op,
        .value_checkpoint = state->value_checkpoint,
        .vector_type = vector_type,
        .result_scalar_type = loom_vector_to_scalar_lane_type(vector_type),
        .matrix_fragment_layout = state->matrix_fragment_layout,
        .rematerialization = state->rematerialization,
        .location = def_op->location,
    };
    IREE_RETURN_IF_ERROR(
        loom_vector_to_scalar_build_load_lane(&def_state, indices, out_lane));
    *out_materialized = true;
    return iree_ok_status();
  }
  if (loom_vector_mma_isa(def_op)) {
    return loom_vector_to_scalar_try_materialize_mma_lane(
        state, def_op, indices, out_materialized, out_lane);
  }

  loom_vector_to_scalar_descriptor_t descriptor = {0};
  if (!loom_vector_to_scalar_resolve_descriptor(def_op->kind, &descriptor)) {
    return iree_ok_status();
  }
  // Grouped dots own target-selectable arithmetic across multiple input lanes.
  // Extracting one result must not replace that producer with its reference
  // multiply/add program. Its own legalization chooses native packets or
  // expands the reference at the definition before consumers select lanes.
  if (descriptor.lane_kind == LOOM_VECTOR_TO_SCALAR_LANE_DOT2F ||
      descriptor.lane_kind == LOOM_VECTOR_TO_SCALAR_LANE_DOT4I ||
      descriptor.lane_kind == LOOM_VECTOR_TO_SCALAR_LANE_DOT8I4 ||
      descriptor.lane_kind == LOOM_VECTOR_TO_SCALAR_LANE_DOT4F8) {
    return iree_ok_status();
  }
  // Mechanical lane lowering clones one scalar operation and returns one
  // value. Target legalization owns multi-result mechanical producers so their
  // complete result tuple remains intact. Explicit lane programs such as
  // deinterleave define how to select one result independently.
  if (def_op->result_count != 1 &&
      descriptor.lane_kind == LOOM_VECTOR_TO_SCALAR_LANE_GENERIC) {
    return iree_ok_status();
  }
  loom_value_t* value_record =
      loom_module_value(state->rewriter->module, value);
  uint16_t result_ordinal = loom_value_def_index(value_record);
  loom_vector_to_scalar_state_t def_state = {
      .pass = state->pass,
      .statistics = state->statistics,
      .rewriter = state->rewriter,
      .op = def_op,
      .descriptor = descriptor,
      .value_checkpoint = state->value_checkpoint,
      .result_ordinal = result_ordinal,
      .vector_type = vector_type,
      .result_scalar_type = loom_vector_to_scalar_lane_type(vector_type),
      .matrix_fragment_layout = state->matrix_fragment_layout,
      .rematerialization = state->rematerialization,
      .location = def_op->location,
  };
  if ((descriptor.lane_kind == LOOM_VECTOR_TO_SCALAR_LANE_DECODE ||
       descriptor.lane_kind == LOOM_VECTOR_TO_SCALAR_LANE_ENCODE) &&
      loom_vector_to_scalar_encoding_rejection_bits(&def_state) !=
          LOOM_CONTRACT_REJECTION_NONE) {
    return iree_ok_status();
  }
  // Lane expressions are built in order within each block. A static store
  // moves the insertion point to just before its first write, still after
  // all previously prepared operands. Nested blocks get their own results
  // so a value computed in one branch cannot escape to a sibling.
  if (value_record->use_count > 1 &&
      iree_any_bit_set(traits, LOOM_TRAIT_PURE) &&
      indices.rank == loom_type_rank(vector_type)) {
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_shared_lane(
        &def_state, value, indices, out_lane));
  } else {
    IREE_RETURN_IF_ERROR(
        loom_vector_to_scalar_build_lane(&def_state, indices, out_lane));
  }
  *out_materialized = true;
  return iree_ok_status();
}

iree_status_t loom_vector_to_scalar_materialize_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t value,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane) {
  loom_type_t type = loom_module_value_type(state->rewriter->module, value);
  if (!loom_type_is_vector(type)) {
    *out_lane = value;
    return iree_ok_status();
  }
  if (state->capture_inputs) {
    return loom_vector_to_scalar_build_terminal_extract(state, value, indices,
                                                        out_lane);
  }
  bool materialized = false;
  loom_value_id_t source = value;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_try_materialize_def_lane(
      state, &source, indices, &materialized, out_lane));
  if (materialized) {
    return iree_ok_status();
  }
  return loom_vector_to_scalar_build_terminal_extract(state, value, indices,
                                                      out_lane);
}
