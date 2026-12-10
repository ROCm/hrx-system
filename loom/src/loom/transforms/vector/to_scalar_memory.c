// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/to_scalar_memory.h"

#include "loom/analysis/contract.h"
#include "loom/ir/module.h"
#include "loom/ir/scalar_type.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/construction.h"
#include "loom/ops/vector/fragment.h"
#include "loom/ops/vector/memory.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/transforms/vector/to_scalar_mma.h"

//===----------------------------------------------------------------------===//
// Logical view indices
//===----------------------------------------------------------------------===//

typedef struct loom_vector_to_scalar_view_indices_t {
  // Dynamic logical index operands for INT64_MIN sentinels.
  const loom_value_id_t* dynamic_indices;
  // Number of dynamic logical index operands.
  iree_host_size_t dynamic_index_count;
  // Full-rank static logical indices with INT64_MIN dynamic sentinels.
  const int64_t* static_indices;
  // Number of static logical indices.
  iree_host_size_t static_index_count;
} loom_vector_to_scalar_view_indices_t;

static loom_memory_access_t loom_vector_to_scalar_memory_access(
    loom_vector_to_scalar_state_t* state) {
  return loom_memory_access_cast(state->rewriter->module, state->op);
}

static loom_value_id_t loom_vector_to_scalar_memory_view(
    loom_vector_to_scalar_state_t* state) {
  return loom_memory_access_view(loom_vector_to_scalar_memory_access(state));
}

static loom_attribute_t loom_vector_to_scalar_memory_static_indices(
    loom_vector_to_scalar_state_t* state) {
  return loom_memory_access_static_indices(
      loom_vector_to_scalar_memory_access(state));
}

static loom_value_slice_t loom_vector_to_scalar_memory_dynamic_indices(
    loom_vector_to_scalar_state_t* state) {
  return loom_memory_access_dynamic_indices(
      loom_vector_to_scalar_memory_access(state));
}

static loom_vector_memory_cache_policy_t
loom_vector_to_scalar_memory_cache_policy(
    loom_vector_to_scalar_state_t* state) {
  loom_vector_memory_cache_policy_t policy = {0};
  loom_vector_memory_cache_policy_from_op(state->rewriter->module, state->op,
                                          &policy);
  return policy;
}

static loom_memory_access_flags_t loom_vector_to_scalar_memory_flags(
    loom_vector_to_scalar_state_t* state) {
  return loom_memory_access_flags(loom_vector_to_scalar_memory_access(state));
}

static uint8_t loom_vector_to_scalar_enum_attr_value(loom_attribute_t attr) {
  return loom_attr_as_enum(attr);
}

static iree_status_t loom_vector_to_scalar_index_list_to_view_indices(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t index_list,
    loom_vector_to_scalar_view_indices_t* out_indices) {
  if (loom_vector_to_scalar_indices_are_dynamic(index_list)) {
    int64_t* static_indices = NULL;
    if (index_list.rank > 0) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          state->rewriter->builder.arena, index_list.rank, sizeof(int64_t),
          (void**)&static_indices));
    }
    for (uint8_t i = 0; i < index_list.rank; ++i) {
      static_indices[i] = INT64_MIN;
    }
    *out_indices = (loom_vector_to_scalar_view_indices_t){
        .dynamic_indices = index_list.dynamic_indices,
        .dynamic_index_count = index_list.rank,
        .static_indices = static_indices,
        .static_index_count = index_list.rank,
    };
    return iree_ok_status();
  }

  int64_t* static_indices = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_copy_static_indices(
      &state->rewriter->builder, index_list.static_indices, index_list.rank,
      &static_indices));
  *out_indices = (loom_vector_to_scalar_view_indices_t){
      .static_indices = static_indices,
      .static_index_count = index_list.rank,
  };
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_index_lane_to_index(
    loom_vector_to_scalar_state_t* state, loom_value_id_t value,
    loom_value_id_t* out_index) {
  loom_type_t value_type =
      loom_module_value_type(state->rewriter->module, value);
  loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  if (loom_type_equal(value_type, index_type)) {
    *out_index = value;
    return iree_ok_status();
  }
  loom_op_t* cast_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_cast_build(&state->rewriter->builder, value,
                                             value_type, index_type,
                                             state->location, &cast_op));
  *out_index = loom_index_cast_result(cast_op);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_build_memory_terms(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t lane_indices, bool add_lane_indices,
    loom_value_id_t offset_vector, bool add_last_axis_offset,
    loom_vector_to_scalar_index_term_t last_axis_offset,
    loom_vector_to_scalar_index_term_t** out_terms, uint8_t* out_count) {
  loom_vector_to_scalar_index_term_t* terms = NULL;
  uint8_t term_count = 0;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_terms_from_explicit_indices(
      state, loom_vector_to_scalar_memory_static_indices(state),
      loom_vector_to_scalar_memory_dynamic_indices(state), &terms,
      &term_count));

  if (add_lane_indices) {
    uint8_t first_vector_axis = (uint8_t)(term_count - lane_indices.rank);
    for (uint8_t axis = 0; axis < lane_indices.rank; ++axis) {
      IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_term_binary(
          state, LOOM_VECTOR_TO_SCALAR_INDEX_BINARY_ADD,
          terms[first_vector_axis + axis],
          loom_vector_to_scalar_lane_term(state, lane_indices, axis),
          &terms[first_vector_axis + axis]));
    }
  }

  if (offset_vector != LOOM_VALUE_ID_INVALID) {
    loom_value_id_t offset_lane = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_lane(
        state, offset_vector, lane_indices, &offset_lane));
    loom_value_id_t offset_index = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_index_lane_to_index(
        state, offset_lane, &offset_index));
    uint8_t last_axis = (uint8_t)(term_count - 1);
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_term_binary(
        state, LOOM_VECTOR_TO_SCALAR_INDEX_BINARY_ADD, terms[last_axis],
        loom_vector_to_scalar_value_term(state, offset_index),
        &terms[last_axis]));
  }

  if (add_last_axis_offset) {
    uint8_t last_axis = (uint8_t)(term_count - 1);
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_term_binary(
        state, LOOM_VECTOR_TO_SCALAR_INDEX_BINARY_ADD, terms[last_axis],
        last_axis_offset, &terms[last_axis]));
  }

  *out_terms = terms;
  *out_count = term_count;
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_build_view_indices(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t lane_indices, bool add_lane_indices,
    loom_value_id_t offset_vector, bool add_last_axis_offset,
    loom_vector_to_scalar_index_term_t last_axis_offset,
    loom_vector_to_scalar_view_indices_t* out_indices) {
  loom_vector_to_scalar_index_term_t* terms = NULL;
  uint8_t term_count = 0;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_memory_terms(
      state, lane_indices, add_lane_indices, offset_vector,
      add_last_axis_offset, last_axis_offset, &terms, &term_count));
  loom_vector_to_scalar_index_list_t index_list = {0};
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_terms_to_index_list(
      state, terms, term_count, &index_list));
  return loom_vector_to_scalar_index_list_to_view_indices(state, index_list,
                                                          out_indices);
}

//===----------------------------------------------------------------------===//
// Packed active-lane indices
//===----------------------------------------------------------------------===//

static iree_status_t loom_vector_to_scalar_build_mask_increment(
    loom_vector_to_scalar_state_t* state, loom_value_id_t mask_vector,
    loom_vector_to_scalar_index_list_t mask_indices,
    loom_value_id_t* out_increment) {
  loom_value_id_t condition = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_lane(
      state, mask_vector, mask_indices, &condition));
  loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, index_type, state->location, 0, &zero));
  loom_value_id_t one = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, index_type, state->location, 1, &one));
  loom_op_t* select_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_select_build(&state->rewriter->builder,
                                             condition, one, zero, index_type,
                                             state->location, &select_op));
  *out_increment = loom_scf_select_result(select_op);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_build_static_active_prefix(
    loom_vector_to_scalar_state_t* state, loom_value_id_t mask_vector,
    int64_t lane_ordinal, loom_vector_to_scalar_index_term_t* out_prefix) {
  loom_vector_to_scalar_index_term_t prefix =
      loom_vector_to_scalar_static_term(0);
  for (int64_t i = 0; i < lane_ordinal; ++i) {
    int64_t static_index = i;
    loom_vector_to_scalar_index_list_t mask_indices = {
        .static_indices = &static_index,
        .rank = 1,
    };
    loom_value_id_t increment = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_mask_increment(
        state, mask_vector, mask_indices, &increment));
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_term_binary(
        state, LOOM_VECTOR_TO_SCALAR_INDEX_BINARY_ADD, prefix,
        loom_vector_to_scalar_value_term(state, increment), &prefix));
  }
  *out_prefix = prefix;
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_build_dynamic_active_prefix(
    loom_vector_to_scalar_state_t* state, loom_value_id_t mask_vector,
    loom_value_id_t lane_index,
    loom_vector_to_scalar_index_term_t* out_prefix) {
  loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  loom_value_id_t lower_bound = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, index_type, state->location, 0, &lower_bound));
  loom_value_id_t step = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, index_type, state->location, 1, &step));

  loom_op_t* loop = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_for_build(
      &state->rewriter->builder, /*build_flags=*/0, lower_bound, lane_index,
      step, &lower_bound, 1, /*result_types=*/NULL, NULL, 0,
      /*pipeline_depth=*/LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID,
      /*unroll_policy=*/0, /*unroll_schedule=*/0, state->location, &loop));
  loom_vector_to_scalar_record_loop_created(state);

  loom_builder_ip_t saved = loom_builder_enter_region(
      &state->rewriter->builder, loop, loom_scf_for_body(loop));
  loom_value_id_t prefix_iv =
      loom_region_entry_arg_id(loom_scf_for_body(loop), 0);
  loom_value_id_t accumulator =
      loom_region_entry_arg_id(loom_scf_for_body(loop), 1);
  loom_vector_to_scalar_index_list_t mask_indices = {
      .dynamic_indices = &prefix_iv,
      .rank = 1,
  };
  loom_value_id_t increment = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_mask_increment(
      state, mask_vector, mask_indices, &increment));
  loom_value_id_t next_accumulator = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_index_binary(
      state, LOOM_VECTOR_TO_SCALAR_INDEX_BINARY_ADD, accumulator, increment,
      &next_accumulator));
  loom_op_t* yield_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder,
                                            &next_accumulator, 1,
                                            state->location, &yield_op));
  loom_builder_restore(&state->rewriter->builder, saved);

  *out_prefix = loom_vector_to_scalar_value_term(
      state, loom_scf_for_results(loop).values[0]);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_build_active_prefix(
    loom_vector_to_scalar_state_t* state, loom_value_id_t mask_vector,
    loom_vector_to_scalar_index_list_t lane_indices,
    loom_vector_to_scalar_index_term_t* out_prefix) {
  if (loom_vector_to_scalar_indices_are_dynamic(lane_indices)) {
    return loom_vector_to_scalar_build_dynamic_active_prefix(
        state, mask_vector, lane_indices.dynamic_indices[0], out_prefix);
  }
  return loom_vector_to_scalar_build_static_active_prefix(
      state, mask_vector, lane_indices.static_indices[0], out_prefix);
}

//===----------------------------------------------------------------------===//
// Load lanes
//===----------------------------------------------------------------------===//

static iree_status_t loom_vector_to_scalar_build_view_load_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t lane_indices, bool add_lane_indices,
    loom_value_id_t offset_vector, loom_value_id_t* out_lane) {
  loom_vector_to_scalar_view_indices_t view_indices = {0};
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_view_indices(
      state, lane_indices, add_lane_indices, offset_vector,
      /*add_last_axis_offset=*/false, (loom_vector_to_scalar_index_term_t){0},
      &view_indices));
  loom_op_t* load_op = NULL;
  loom_vector_memory_cache_policy_t cache_policy =
      loom_vector_to_scalar_memory_cache_policy(state);
  IREE_RETURN_IF_ERROR(loom_view_load_build(
      &state->rewriter->builder, cache_policy.build_flags,
      loom_vector_to_scalar_memory_flags(state),
      loom_vector_to_scalar_memory_view(state), view_indices.dynamic_indices,
      view_indices.dynamic_index_count, view_indices.static_indices,
      view_indices.static_index_count, cache_policy.cache_scope,
      cache_policy.cache_temporal, state->result_scalar_type, state->location,
      &load_op));
  *out_lane = loom_view_load_result(load_op);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_build_masked_view_load_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t lane_indices,
    loom_value_id_t mask_vector, loom_value_id_t passthrough_vector,
    bool add_lane_indices, loom_value_id_t offset_vector,
    loom_value_id_t* out_lane) {
  loom_value_id_t condition = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_lane(
      state, mask_vector, lane_indices, &condition));

  loom_op_t* if_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_if_build(&state->rewriter->builder,
                                         LOOM_SCF_IF_BUILD_FLAG_HAS_ELSE_REGION,
                                         condition, &state->result_scalar_type,
                                         1, NULL, 0, state->location, &if_op));

  loom_builder_ip_t saved = loom_builder_enter_region(
      &state->rewriter->builder, if_op, loom_scf_if_then_region(if_op));
  loom_value_id_t loaded_lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_view_load_lane(
      state, lane_indices, add_lane_indices, offset_vector, &loaded_lane));
  loom_op_t* then_yield = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder,
                                            &loaded_lane, 1, state->location,
                                            &then_yield));
  loom_builder_restore(&state->rewriter->builder, saved);

  saved = loom_builder_enter_region(&state->rewriter->builder, if_op,
                                    loom_scf_if_else_region(if_op));
  loom_value_id_t passthrough_lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_lane(
      state, passthrough_vector, lane_indices, &passthrough_lane));
  loom_op_t* else_yield = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder,
                                            &passthrough_lane, 1,
                                            state->location, &else_yield));
  loom_builder_restore(&state->rewriter->builder, saved);

  *out_lane = loom_scf_if_results(if_op).values[0];
  return iree_ok_status();
}

iree_status_t loom_vector_to_scalar_build_load_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane) {
  return loom_vector_to_scalar_build_view_load_lane(
      state, indices, /*add_lane_indices=*/true, LOOM_VALUE_ID_INVALID,
      out_lane);
}

iree_status_t loom_vector_to_scalar_build_masked_load_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane) {
  loom_memory_access_t access = loom_vector_to_scalar_memory_access(state);
  return loom_vector_to_scalar_build_masked_view_load_lane(
      state, indices, loom_memory_access_mask(access),
      loom_memory_access_passthrough(access), /*add_lane_indices=*/true,
      LOOM_VALUE_ID_INVALID, out_lane);
}

iree_status_t loom_vector_to_scalar_build_gather_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane) {
  return loom_vector_to_scalar_build_view_load_lane(
      state, indices, /*add_lane_indices=*/false,
      loom_memory_access_offsets(loom_vector_to_scalar_memory_access(state)),
      out_lane);
}

iree_status_t loom_vector_to_scalar_build_masked_gather_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane) {
  loom_memory_access_t access = loom_vector_to_scalar_memory_access(state);
  return loom_vector_to_scalar_build_masked_view_load_lane(
      state, indices, loom_memory_access_mask(access),
      loom_memory_access_passthrough(access), /*add_lane_indices=*/false,
      loom_memory_access_offsets(access), out_lane);
}

iree_status_t loom_vector_to_scalar_build_load_expand_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane) {
  loom_memory_access_t access = loom_vector_to_scalar_memory_access(state);
  loom_value_id_t mask = loom_memory_access_mask(access);
  loom_vector_to_scalar_index_term_t prefix = {0};
  IREE_RETURN_IF_ERROR(
      loom_vector_to_scalar_build_active_prefix(state, mask, indices, &prefix));
  loom_value_id_t condition = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_vector_to_scalar_materialize_lane(state, mask, indices, &condition));

  loom_op_t* if_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_if_build(&state->rewriter->builder,
                                         LOOM_SCF_IF_BUILD_FLAG_HAS_ELSE_REGION,
                                         condition, &state->result_scalar_type,
                                         1, NULL, 0, state->location, &if_op));

  loom_builder_ip_t saved = loom_builder_enter_region(
      &state->rewriter->builder, if_op, loom_scf_if_then_region(if_op));
  loom_vector_to_scalar_view_indices_t view_indices = {0};
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_view_indices(
      state, indices, /*add_lane_indices=*/false, LOOM_VALUE_ID_INVALID,
      /*add_last_axis_offset=*/true, prefix, &view_indices));
  loom_op_t* load_op = NULL;
  loom_vector_memory_cache_policy_t cache_policy =
      loom_vector_to_scalar_memory_cache_policy(state);
  IREE_RETURN_IF_ERROR(loom_view_load_build(
      &state->rewriter->builder, cache_policy.build_flags,
      loom_vector_to_scalar_memory_flags(state),
      loom_vector_to_scalar_memory_view(state), view_indices.dynamic_indices,
      view_indices.dynamic_index_count, view_indices.static_indices,
      view_indices.static_index_count, cache_policy.cache_scope,
      cache_policy.cache_temporal, state->result_scalar_type, state->location,
      &load_op));
  loom_value_id_t loaded_lane = loom_view_load_result(load_op);
  loom_op_t* then_yield = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder,
                                            &loaded_lane, 1, state->location,
                                            &then_yield));
  loom_builder_restore(&state->rewriter->builder, saved);

  saved = loom_builder_enter_region(&state->rewriter->builder, if_op,
                                    loom_scf_if_else_region(if_op));
  loom_value_id_t passthrough_lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_lane(
      state, loom_memory_access_passthrough(access), indices,
      &passthrough_lane));
  loom_op_t* else_yield = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder,
                                            &passthrough_lane, 1,
                                            state->location, &else_yield));
  loom_builder_restore(&state->rewriter->builder, saved);

  *out_lane = loom_scf_if_results(if_op).values[0];
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Store lanes
//===----------------------------------------------------------------------===//

static bool loom_vector_to_scalar_store_is_masked(
    loom_vector_to_scalar_state_t* state) {
  loom_memory_access_t access = loom_vector_to_scalar_memory_access(state);
  return loom_memory_access_mask(access) != LOOM_VALUE_ID_INVALID;
}

static bool loom_vector_to_scalar_store_is_scatter(
    loom_vector_to_scalar_state_t* state) {
  loom_memory_access_t access = loom_vector_to_scalar_memory_access(state);
  return loom_memory_access_offsets(access) != LOOM_VALUE_ID_INVALID;
}

static loom_value_id_t loom_vector_to_scalar_store_value(
    loom_vector_to_scalar_state_t* state) {
  return loom_memory_access_value(loom_vector_to_scalar_memory_access(state));
}

static loom_value_id_t loom_vector_to_scalar_store_mask(
    loom_vector_to_scalar_state_t* state) {
  return loom_memory_access_mask(loom_vector_to_scalar_memory_access(state));
}

static loom_value_id_t loom_vector_to_scalar_store_offsets(
    loom_vector_to_scalar_state_t* state) {
  return loom_memory_access_offsets(loom_vector_to_scalar_memory_access(state));
}

typedef struct loom_vector_to_scalar_store_lane_t {
  // Scalar payload consumed by this lane's store.
  loom_value_id_t value;
  // Captured mask lane, or invalid for an unconditional store.
  loom_value_id_t condition;
  // Destination coordinates, including captured scatter offsets.
  loom_vector_to_scalar_view_indices_t indices;
} loom_vector_to_scalar_store_lane_t;

static iree_status_t loom_vector_to_scalar_materialize_store_value_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_store_value_mode_t value_mode, loom_value_id_t value,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane) {
  if (value_mode == LOOM_VECTOR_TO_SCALAR_STORE_VALUE_MODE_CAPTURED) {
    return loom_vector_to_scalar_build_terminal_extract(state, value, indices,
                                                        out_lane);
  }
  return loom_vector_to_scalar_materialize_lane(state, value, indices,
                                                out_lane);
}

static iree_status_t loom_vector_to_scalar_prepare_store_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_store_value_mode_t value_mode,
    loom_vector_to_scalar_index_list_t lane_indices,
    loom_vector_to_scalar_store_lane_t* out_lane) {
  out_lane->condition = LOOM_VALUE_ID_INVALID;
  if (loom_vector_to_scalar_store_is_masked(state)) {
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_lane(
        state, loom_vector_to_scalar_store_mask(state), lane_indices,
        &out_lane->condition));
  }
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_store_value_lane(
      state, value_mode, loom_vector_to_scalar_store_value(state), lane_indices,
      &out_lane->value));
  return loom_vector_to_scalar_build_view_indices(
      state, lane_indices, !loom_vector_to_scalar_store_is_scatter(state),
      loom_vector_to_scalar_store_offsets(state),
      /*add_last_axis_offset=*/false, (loom_vector_to_scalar_index_term_t){0},
      &out_lane->indices);
}

// Emits one top-level store or conditional; nested regions contain only the
// scalar write and their yields. Static expansion anchors later reads before
// this top-level operation while appending writes in lane order.
static iree_status_t loom_vector_to_scalar_emit_prepared_store_lane(
    loom_vector_to_scalar_state_t* state,
    const loom_vector_to_scalar_store_lane_t* lane) {
  loom_op_t* if_op = NULL;
  loom_builder_ip_t saved;
  if (lane->condition != LOOM_VALUE_ID_INVALID) {
    IREE_RETURN_IF_ERROR(loom_scf_if_build(
        &state->rewriter->builder, LOOM_SCF_IF_BUILD_FLAG_HAS_ELSE_REGION,
        lane->condition, NULL, 0, NULL, 0, state->location, &if_op));
    saved = loom_builder_enter_region(&state->rewriter->builder, if_op,
                                      loom_scf_if_then_region(if_op));
  }

  loom_op_t* store_op = NULL;
  loom_vector_memory_cache_policy_t cache_policy =
      loom_vector_to_scalar_memory_cache_policy(state);
  IREE_RETURN_IF_ERROR(loom_view_store_build(
      &state->rewriter->builder, cache_policy.build_flags,
      loom_vector_to_scalar_memory_flags(state), lane->value,
      loom_vector_to_scalar_memory_view(state), lane->indices.dynamic_indices,
      lane->indices.dynamic_index_count, lane->indices.static_indices,
      lane->indices.static_index_count, cache_policy.cache_scope,
      cache_policy.cache_temporal, state->location, &store_op));
  if (!if_op) {
    return iree_ok_status();
  }

  loom_op_t* then_yield = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder, NULL, 0,
                                            state->location, &then_yield));
  loom_builder_restore(&state->rewriter->builder, saved);

  saved = loom_builder_enter_region(&state->rewriter->builder, if_op,
                                    loom_scf_if_else_region(if_op));
  loom_op_t* else_yield = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder, NULL, 0,
                                            state->location, &else_yield));
  loom_builder_restore(&state->rewriter->builder, saved);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_emit_store_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_store_value_mode_t value_mode,
    loom_vector_to_scalar_index_list_t indices) {
  loom_vector_to_scalar_store_lane_t lane;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_prepare_store_lane(
      state, value_mode, indices, &lane));
  return loom_vector_to_scalar_emit_prepared_store_lane(state, &lane);
}

static iree_status_t loom_vector_to_scalar_emit_store_compress_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices) {
  loom_memory_access_t access = loom_vector_to_scalar_memory_access(state);
  loom_value_id_t mask = loom_memory_access_mask(access);
  loom_vector_to_scalar_index_term_t prefix = {0};
  IREE_RETURN_IF_ERROR(
      loom_vector_to_scalar_build_active_prefix(state, mask, indices, &prefix));
  loom_value_id_t condition = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_vector_to_scalar_materialize_lane(state, mask, indices, &condition));

  loom_op_t* if_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_if_build(
      &state->rewriter->builder, LOOM_SCF_IF_BUILD_FLAG_HAS_ELSE_REGION,
      condition, NULL, 0, NULL, 0, state->location, &if_op));

  loom_builder_ip_t saved = loom_builder_enter_region(
      &state->rewriter->builder, if_op, loom_scf_if_then_region(if_op));
  loom_value_id_t lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_lane(
      state, loom_memory_access_value(access), indices, &lane));
  loom_vector_to_scalar_view_indices_t view_indices = {0};
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_view_indices(
      state, indices, /*add_lane_indices=*/false, LOOM_VALUE_ID_INVALID,
      /*add_last_axis_offset=*/true, prefix, &view_indices));
  loom_op_t* store_op = NULL;
  loom_vector_memory_cache_policy_t cache_policy =
      loom_vector_to_scalar_memory_cache_policy(state);
  IREE_RETURN_IF_ERROR(loom_view_store_build(
      &state->rewriter->builder, cache_policy.build_flags,
      loom_vector_to_scalar_memory_flags(state), lane,
      loom_vector_to_scalar_memory_view(state), view_indices.dynamic_indices,
      view_indices.dynamic_index_count, view_indices.static_indices,
      view_indices.static_index_count, cache_policy.cache_scope,
      cache_policy.cache_temporal, state->location, &store_op));
  loom_op_t* then_yield = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder, NULL, 0,
                                            state->location, &then_yield));
  loom_builder_restore(&state->rewriter->builder, saved);

  saved = loom_builder_enter_region(&state->rewriter->builder, if_op,
                                    loom_scf_if_else_region(if_op));
  loom_op_t* else_yield = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder, NULL, 0,
                                            state->location, &else_yield));
  loom_builder_restore(&state->rewriter->builder, saved);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_lower_static_memory_store(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_store_value_mode_t value_mode) {
  uint16_t element_count = 0;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_static_element_count(
      state, state->vector_type, &element_count));
  if (loom_pass_has_error_diagnostics(state->pass)) {
    return iree_ok_status();
  }
  uint8_t rank = loom_type_rank(state->vector_type);
  int64_t* indices = NULL;
  if (rank > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->rewriter->arena, rank, sizeof(int64_t), (void**)&indices));
  }
  // A vector store consumes SSA snapshots, including its mask and offsets.
  // Insert operand materializations before the first emitted write, and append
  // writes before the original op. The two positions keep every read ahead of
  // every write without retaining a separate array of prepared lanes.
  loom_op_t* first_store = state->op;
  for (uint16_t ordinal = 0; ordinal < element_count; ++ordinal) {
    loom_vector_to_scalar_indices_from_ordinal(state->vector_type,
                                               (int64_t)ordinal, indices);
    loom_vector_to_scalar_index_list_t index_list = {
        .static_indices = indices,
        .rank = rank,
    };
    loom_builder_set_before(&state->rewriter->builder, first_store);
    loom_vector_to_scalar_store_lane_t lane;
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_prepare_store_lane(
        state, value_mode, index_list, &lane));
    loom_builder_set_before(&state->rewriter->builder, state->op);
    IREE_RETURN_IF_ERROR(
        loom_vector_to_scalar_emit_prepared_store_lane(state, &lane));
    if (ordinal == 0) {
      first_store = state->op->prev_op;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_lower_memory_store_loop_axis(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_store_value_mode_t value_mode, uint8_t axis,
    loom_value_id_t* dynamic_indices) {
  loom_value_id_t lower_bound = LOOM_VALUE_ID_INVALID;
  loom_value_id_t step = LOOM_VALUE_ID_INVALID;
  loom_value_id_t upper_bound = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
      state->location, 0, &lower_bound));
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
      state->location, 1, &step));
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_dim_bound(
      state, state->vector_type, axis, &upper_bound));

  loom_op_t* loop = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_for_build(
      &state->rewriter->builder, /*build_flags=*/0, lower_bound, upper_bound,
      step, NULL, 0, /*result_types=*/NULL, NULL, 0,
      /*pipeline_depth=*/LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID,
      /*unroll_policy=*/0, /*unroll_schedule=*/0, state->location, &loop));
  loom_vector_to_scalar_record_loop_created(state);

  loom_builder_ip_t saved = loom_builder_enter_region(
      &state->rewriter->builder, loop, loom_scf_for_body(loop));
  dynamic_indices[axis] = loom_region_entry_arg_id(loom_scf_for_body(loop), 0);
  if (axis + 1 == loom_type_rank(state->vector_type)) {
    loom_vector_to_scalar_index_list_t index_list = {
        .dynamic_indices = dynamic_indices,
        .rank = loom_type_rank(state->vector_type),
    };
    IREE_RETURN_IF_ERROR(
        loom_vector_to_scalar_emit_store_lane(state, value_mode, index_list));
  } else {
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_lower_memory_store_loop_axis(
        state, value_mode, (uint8_t)(axis + 1), dynamic_indices));
  }
  loom_op_t* yield_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder, NULL, 0,
                                            state->location, &yield_op));
  loom_builder_restore(&state->rewriter->builder, saved);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_lower_dynamic_memory_store(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_store_value_mode_t value_mode) {
  uint8_t rank = loom_type_rank(state->vector_type);
  loom_value_id_t* dynamic_indices = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(state->rewriter->arena, rank,
                                                 sizeof(loom_value_id_t),
                                                 (void**)&dynamic_indices));
  return loom_vector_to_scalar_lower_memory_store_loop_axis(state, value_mode,
                                                            0, dynamic_indices);
}

iree_status_t loom_vector_to_scalar_lower_memory_store(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_store_value_mode_t value_mode) {
  if (loom_type_is_all_static(state->vector_type)) {
    return loom_vector_to_scalar_lower_static_memory_store(state, value_mode);
  }
  return loom_vector_to_scalar_lower_dynamic_memory_store(state, value_mode);
}

//===----------------------------------------------------------------------===//
// Fragment store lanes
//===----------------------------------------------------------------------===//

static bool loom_vector_to_scalar_fragment_store_is_clipped(
    const loom_vector_to_scalar_state_t* state) {
  return loom_vector_fragment_store_clip_isa(state->op);
}

static loom_value_id_t loom_vector_to_scalar_fragment_store_value(
    loom_vector_to_scalar_state_t* state) {
  return loom_memory_access_value(loom_vector_to_scalar_memory_access(state));
}

static bool loom_vector_to_scalar_fragment_store_has_blocks(
    const loom_vector_to_scalar_state_t* state) {
  return loom_vector_fragment_store_isa(state->op)
             ? loom_vector_fragment_store_blocks_is_present(state->op)
             : loom_vector_fragment_store_clip_blocks_is_present(state->op);
}

static loom_value_id_t loom_vector_to_scalar_fragment_store_blocks(
    const loom_vector_to_scalar_state_t* state) {
  return loom_vector_fragment_store_isa(state->op)
             ? loom_vector_fragment_store_blocks(state->op)
             : loom_vector_fragment_store_clip_blocks(state->op);
}

static loom_value_id_t loom_vector_to_scalar_fragment_store_rows(
    const loom_vector_to_scalar_state_t* state) {
  return loom_vector_fragment_store_isa(state->op)
             ? loom_vector_fragment_store_rows(state->op)
             : loom_vector_fragment_store_clip_rows(state->op);
}

static loom_value_id_t loom_vector_to_scalar_fragment_store_columns(
    const loom_vector_to_scalar_state_t* state) {
  return loom_vector_fragment_store_isa(state->op)
             ? loom_vector_fragment_store_columns(state->op)
             : loom_vector_fragment_store_clip_columns(state->op);
}

static loom_vector_role_t loom_vector_to_scalar_fragment_store_role(
    const loom_vector_to_scalar_state_t* state) {
  return loom_vector_fragment_store_isa(state->op)
             ? loom_vector_fragment_store_role(state->op)
             : loom_vector_fragment_store_clip_role(state->op);
}

static loom_type_t loom_vector_to_scalar_fragment_store_element_type(
    loom_vector_to_scalar_state_t* state) {
  const loom_type_t view_type = loom_module_value_type(
      state->rewriter->module, loom_vector_to_scalar_memory_view(state));
  return loom_type_scalar(loom_type_element_type(view_type));
}

static bool loom_vector_to_scalar_fragment_store_conversion_is_supported(
    loom_vector_to_scalar_state_t* state) {
  const loom_type_t source_type = state->result_scalar_type;
  const loom_type_t destination_type =
      loom_vector_to_scalar_fragment_store_element_type(state);
  if (loom_type_equal(source_type, destination_type)) {
    return true;
  }
  const loom_scalar_type_t source_scalar_type =
      loom_type_element_type(source_type);
  const loom_scalar_type_t destination_scalar_type =
      loom_type_element_type(destination_type);
  return loom_scalar_type_is_float(source_scalar_type) &&
         loom_scalar_type_is_float(destination_scalar_type) &&
         loom_scalar_type_bitwidth(source_scalar_type) !=
             loom_scalar_type_bitwidth(destination_scalar_type);
}

static bool loom_vector_to_scalar_fragment_store_fact_extent_matches(
    const loom_vector_to_scalar_state_t* state, loom_value_id_t value,
    uint16_t expected_extent) {
  int64_t exact_extent = 0;
  return value != LOOM_VALUE_ID_INVALID &&
         loom_value_facts_as_exact_i64(
             loom_value_fact_table_lookup(state->rewriter->fact_table, value),
             &exact_extent) &&
         exact_extent == expected_extent;
}

bool loom_vector_to_scalar_fragment_store_distributed_is_supported(
    loom_vector_to_scalar_state_t* state, bool require_selected_storage) {
  const loom_matrix_fragment_layout_t* layout = state->matrix_fragment_layout;
  if (layout == NULL || layout->distributed_facts == NULL ||
      layout->lhs != NULL || layout->rhs != NULL ||
      layout->accumulator != NULL || state->rewriter->fact_table == NULL ||
      !iree_any_bit_set(
          state->flags,
          LOOM_VECTOR_TO_SCALAR_FLAG_ALLOW_SUBGROUP_COMMUNICATION) ||
      loom_vector_to_scalar_fragment_store_role(state) !=
          LOOM_VECTOR_ROLE_RESULT ||
      !loom_vector_to_scalar_fragment_store_conversion_is_supported(state) ||
      !loom_vector_to_scalar_fragment_role_layout_is_supported(
          layout, LOOM_VECTOR_ROLE_RESULT)) {
    return false;
  }

  const loom_value_id_t value =
      loom_vector_to_scalar_fragment_store_value(state);
  const loom_type_t value_type =
      loom_module_value_type(state->rewriter->module, value);
  uint64_t payload_element_count = 0;
  const loom_matrix_fragment_role_layout_t* result_layout = layout->result;
  if (!loom_type_is_vector(value_type) || loom_type_rank(value_type) != 1 ||
      !loom_type_static_element_count(value_type, &payload_element_count) ||
      payload_element_count != result_layout->payload_element_count ||
      loom_scalar_type_bitwidth(loom_type_element_type(value_type)) !=
          (int32_t)result_layout->element_bit_count) {
    return false;
  }

  loom_vector_fragment_fact_t fact = {0};
  if (!loom_vector_fragment_fact_query_value_facts(
          &state->rewriter->fact_table->context,
          loom_rewriter_value_facts(state->rewriter, value), &fact) ||
      !iree_any_bit_set(fact.role_flags,
                        LOOM_VECTOR_FRAGMENT_ROLE_FLAG_RESULT) ||
      iree_any_bit_set(fact.flags, LOOM_VECTOR_FRAGMENT_FACT_FLAG_HAS_SCHEMA) ||
      fact.auxiliary.present_keys != 0 ||
      fact.shape_rank !=
          (loom_vector_to_scalar_fragment_store_has_blocks(state) ? 3u : 2u)) {
    return false;
  }
  const bool has_native_storage = iree_any_bit_set(
      fact.flags, LOOM_VECTOR_FRAGMENT_FACT_FLAG_HAS_NATIVE_STORAGE);
  const bool has_distributed_storage = iree_any_bit_set(
      fact.flags, LOOM_VECTOR_FRAGMENT_FACT_FLAG_HAS_DISTRIBUTED_STORAGE);
  if ((require_selected_storage &&
       (!has_distributed_storage || has_native_storage)) ||
      (!require_selected_storage && has_native_storage &&
       has_distributed_storage)) {
    return false;
  }
  if (fact.shape_rank == 3 &&
      !loom_vector_to_scalar_fragment_store_fact_extent_matches(
          state, loom_vector_fragment_fact_block_value(fact),
          layout->tile_shape.block_count)) {
    return false;
  }
  const bool rows_match =
      loom_vector_to_scalar_fragment_store_fact_extent_matches(
          state, loom_vector_fragment_fact_row_value(fact),
          layout->tile_shape.result_row_count);
  const bool columns_match =
      loom_vector_to_scalar_fragment_store_fact_extent_matches(
          state, loom_vector_fragment_fact_column_value(fact),
          layout->tile_shape.result_column_count);
  return rows_match && columns_match;
}

static iree_status_t loom_vector_to_scalar_fragment_store_loop_bounds(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_term_t upper_bound_term,
    loom_value_id_t* out_lower_bound, loom_value_id_t* out_upper_bound,
    loom_value_id_t* out_step) {
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
      state->location, 0, out_lower_bound));
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_term_value(state, upper_bound_term,
                                                        out_upper_bound));
  return loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
      state->location, 1, out_step);
}

static bool loom_vector_to_scalar_fragment_store_source_is_supported(
    loom_vector_to_scalar_state_t* state, loom_value_id_t value) {
  loom_type_t type = loom_module_value_type(state->rewriter->module, value);
  if (!loom_type_is_vector(type)) {
    return true;
  }

  loom_op_t* def_op =
      loom_vector_to_scalar_value_def_op(state->rewriter->module, value);
  if (def_op == NULL) {
    return false;
  }
  const loom_trait_flags_t traits =
      loom_op_effective_traits(state->rewriter->module, def_op);
  const loom_value_id_t identity_source = loom_vector_to_scalar_identity_source(
      state->rewriter->module, value, def_op, traits);
  if (identity_source != LOOM_VALUE_ID_INVALID) {
    return loom_vector_to_scalar_fragment_store_source_is_supported(
        state, identity_source);
  }
  if (loom_vector_fragment_load_isa(def_op)) {
    return loom_vector_to_scalar_read_can_rematerialize_at(
        state->rewriter->module, def_op, state->op);
  }
  if (loom_vector_splat_isa(def_op) || loom_vector_literal_splat_isa(def_op) ||
      loom_vector_poison_isa(def_op)) {
    return true;
  }
  if (loom_vector_mma_isa(def_op)) {
    return loom_vector_to_scalar_mma_supports_logical_result_lanes(state,
                                                                   def_op);
  }
  loom_vector_to_scalar_descriptor_t descriptor = {0};
  if (!loom_vector_to_scalar_resolve_descriptor(def_op->kind, &descriptor) ||
      descriptor.lane_kind != LOOM_VECTOR_TO_SCALAR_LANE_GENERIC) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(def_op);
  for (uint16_t i = 0; i < def_op->operand_count; ++i) {
    if (!loom_vector_to_scalar_fragment_store_source_is_supported(
            state, operands[i])) {
      return false;
    }
  }
  return true;
}

static bool loom_vector_to_scalar_fragment_store_source_is_supported_root(
    loom_vector_to_scalar_state_t* state) {
  return loom_vector_to_scalar_fragment_store_conversion_is_supported(state) &&
         loom_vector_to_scalar_fragment_store_source_is_supported(
             state, loom_vector_to_scalar_fragment_store_value(state));
}

static uint32_t loom_vector_to_scalar_fragment_store_source_rejection_bits(
    loom_vector_to_scalar_state_t* state, loom_value_id_t value) {
  loom_type_t type = loom_module_value_type(state->rewriter->module, value);
  if (!loom_type_is_vector(type)) {
    return LOOM_CONTRACT_REJECTION_NONE;
  }

  loom_op_t* def_op =
      loom_vector_to_scalar_value_def_op(state->rewriter->module, value);
  if (def_op == NULL) {
    return LOOM_CONTRACT_REJECTION_FRAGMENT;
  }
  const loom_trait_flags_t traits =
      loom_op_effective_traits(state->rewriter->module, def_op);
  const loom_value_id_t identity_source = loom_vector_to_scalar_identity_source(
      state->rewriter->module, value, def_op, traits);
  if (identity_source != LOOM_VALUE_ID_INVALID) {
    return loom_vector_to_scalar_fragment_store_source_rejection_bits(
        state, identity_source);
  }
  if (loom_vector_fragment_load_isa(def_op)) {
    return loom_vector_to_scalar_read_can_rematerialize_at(
               state->rewriter->module, def_op, state->op)
               ? LOOM_CONTRACT_REJECTION_NONE
               : LOOM_CONTRACT_REJECTION_POLICY;
  }
  if (loom_vector_splat_isa(def_op) || loom_vector_literal_splat_isa(def_op) ||
      loom_vector_poison_isa(def_op)) {
    return LOOM_CONTRACT_REJECTION_NONE;
  }
  if (loom_vector_mma_isa(def_op)) {
    loom_vector_to_scalar_state_t mma_state = *state;
    mma_state.op = def_op;
    mma_state.vector_type = loom_module_value_type(
        state->rewriter->module, loom_vector_mma_result(def_op));
    mma_state.result_scalar_type =
        loom_vector_to_scalar_lane_type(mma_state.vector_type);
    return loom_vector_to_scalar_mma_reference_rejection_bits(&mma_state);
  }
  loom_vector_to_scalar_descriptor_t descriptor = {0};
  if (loom_vector_to_scalar_resolve_descriptor(def_op->kind, &descriptor) &&
      descriptor.lane_kind == LOOM_VECTOR_TO_SCALAR_LANE_GENERIC) {
    const loom_value_id_t* operands = loom_op_const_operands(def_op);
    for (uint16_t i = 0; i < def_op->operand_count; ++i) {
      uint32_t bits =
          loom_vector_to_scalar_fragment_store_source_rejection_bits(
              state, operands[i]);
      if (bits != LOOM_CONTRACT_REJECTION_NONE) {
        return bits;
      }
    }
    return LOOM_CONTRACT_REJECTION_NONE;
  }
  return LOOM_CONTRACT_REJECTION_CAPABILITY;
}

uint32_t loom_vector_to_scalar_fragment_store_reference_rejection_bits(
    loom_vector_to_scalar_state_t* state) {
  if (!loom_vector_fragment_store_isa(state->op) &&
      !loom_vector_fragment_store_clip_isa(state->op)) {
    return LOOM_CONTRACT_REJECTION_INVALID_REQUEST;
  }
  if (!loom_vector_to_scalar_fragment_store_conversion_is_supported(state)) {
    return LOOM_CONTRACT_REJECTION_CAPABILITY;
  }
  if (loom_vector_to_scalar_fragment_store_distributed_is_supported(
          state, /*require_selected_storage=*/true)) {
    return LOOM_CONTRACT_REJECTION_NONE;
  }
  return loom_vector_to_scalar_fragment_store_source_rejection_bits(
      state, loom_vector_to_scalar_fragment_store_value(state));
}

static iree_status_t loom_vector_to_scalar_materialize_fragment_store_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices, bool terminal_extract,
    loom_value_id_t* out_lane) {
  loom_value_id_t source = loom_vector_to_scalar_fragment_store_value(state);
  if (terminal_extract) {
    loom_op_t* def_op =
        loom_vector_to_scalar_value_def_op(state->rewriter->module, source);
    if (def_op != NULL && loom_vector_fragment_isa(def_op)) {
      source = loom_vector_fragment_data(def_op);
    } else if (def_op != NULL && loom_vector_fragment_distributed_isa(def_op)) {
      source = loom_vector_fragment_distributed_data(def_op);
    }
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_terminal_extract(
        state, source, indices, out_lane));
  } else {
    bool materialized = false;
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_try_materialize_def_lane(
        state, &source, indices, &materialized, out_lane));
    IREE_ASSERT(materialized,
                "fragment store reference support must match lane "
                "materialization");
  }
  const loom_type_t destination_type =
      loom_vector_to_scalar_fragment_store_element_type(state);
  if (!loom_type_equal(state->result_scalar_type, destination_type)) {
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_cast_numeric_lane(
        state, *out_lane, state->result_scalar_type, destination_type,
        /*unsigned_input=*/false, out_lane));
  }
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_build_fragment_store_condition(
    loom_vector_to_scalar_state_t* state,
    const loom_vector_to_scalar_index_term_t* terms, uint8_t term_count,
    loom_value_id_t* out_condition) {
  *out_condition = LOOM_VALUE_ID_INVALID;
  if (!loom_vector_to_scalar_fragment_store_is_clipped(state)) {
    return iree_ok_status();
  }

  const loom_type_t view_type = loom_module_value_type(
      state->rewriter->module, loom_vector_to_scalar_memory_view(state));
  IREE_ASSERT(term_count == loom_type_rank(view_type));
  for (uint8_t axis = 0; axis < term_count; ++axis) {
    loom_value_id_t axis_condition = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_index_term_cmp(
        state, LOOM_INDEX_CMP_PREDICATE_ULT, terms[axis],
        loom_vector_to_scalar_dim_bound_term(state, view_type, axis),
        &axis_condition));
    if (*out_condition == LOOM_VALUE_ID_INVALID) {
      *out_condition = axis_condition;
      continue;
    }
    loom_op_t* and_op = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_andi_build(
        &state->rewriter->builder, *out_condition, axis_condition,
        loom_type_scalar(LOOM_SCALAR_TYPE_I1), state->location, &and_op));
    *out_condition = loom_scalar_andi_result(and_op);
  }
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_emit_fragment_store_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t source_indices,
    loom_vector_to_scalar_index_list_t logical_indices,
    bool terminal_source_extract) {
  loom_vector_to_scalar_index_term_t* terms = NULL;
  uint8_t term_count = 0;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_memory_terms(
      state, logical_indices, /*add_lane_indices=*/true, LOOM_VALUE_ID_INVALID,
      /*add_last_axis_offset=*/false, (loom_vector_to_scalar_index_term_t){0},
      &terms, &term_count));
  loom_value_id_t condition = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_fragment_store_condition(
      state, terms, term_count, &condition));
  loom_vector_to_scalar_index_list_t view_index_list = {0};
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_terms_to_index_list(
      state, terms, term_count, &view_index_list));
  loom_vector_to_scalar_view_indices_t view_indices = {0};
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_index_list_to_view_indices(
      state, view_index_list, &view_indices));

  loom_op_t* if_op = NULL;
  loom_builder_ip_t saved;
  if (condition != LOOM_VALUE_ID_INVALID) {
    IREE_RETURN_IF_ERROR(loom_scf_if_build(
        &state->rewriter->builder, LOOM_SCF_IF_BUILD_FLAG_HAS_ELSE_REGION,
        condition, NULL, 0, NULL, 0, state->location, &if_op));
    saved = loom_builder_enter_region(&state->rewriter->builder, if_op,
                                      loom_scf_if_then_region(if_op));
  }

  loom_value_id_t lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_fragment_store_lane(
      state, source_indices, terminal_source_extract, &lane));
  loom_op_t* store_op = NULL;
  loom_vector_memory_cache_policy_t cache_policy =
      loom_vector_to_scalar_memory_cache_policy(state);
  IREE_RETURN_IF_ERROR(loom_view_store_build(
      &state->rewriter->builder, cache_policy.build_flags,
      loom_vector_to_scalar_memory_flags(state), lane,
      loom_vector_to_scalar_memory_view(state), view_indices.dynamic_indices,
      view_indices.dynamic_index_count, view_indices.static_indices,
      view_indices.static_index_count, cache_policy.cache_scope,
      cache_policy.cache_temporal, state->location, &store_op));
  if (!if_op) {
    return iree_ok_status();
  }

  loom_op_t* then_yield = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder, NULL, 0,
                                            state->location, &then_yield));
  loom_builder_restore(&state->rewriter->builder, saved);
  saved = loom_builder_enter_region(&state->rewriter->builder, if_op,
                                    loom_scf_if_else_region(if_op));
  loom_op_t* else_yield = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder, NULL, 0,
                                            state->location, &else_yield));
  loom_builder_restore(&state->rewriter->builder, saved);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_lower_fragment_store_columns(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_term_t block,
    loom_vector_to_scalar_index_term_t row) {
  loom_value_id_t lower_bound = LOOM_VALUE_ID_INVALID;
  loom_value_id_t upper_bound = LOOM_VALUE_ID_INVALID;
  loom_value_id_t step = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_fragment_store_loop_bounds(
      state,
      loom_vector_to_scalar_value_term(
          state, loom_vector_to_scalar_fragment_store_columns(state)),
      &lower_bound, &upper_bound, &step));

  loom_op_t* loop = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_for_build(
      &state->rewriter->builder, /*build_flags=*/0, lower_bound, upper_bound,
      step, NULL, 0, /*result_types=*/NULL, NULL, 0,
      /*pipeline_depth=*/LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID,
      /*unroll_policy=*/0, /*unroll_schedule=*/0, state->location, &loop));
  loom_vector_to_scalar_record_loop_created(state);

  loom_builder_ip_t saved = loom_builder_enter_region(
      &state->rewriter->builder, loop, loom_scf_for_body(loop));
  loom_vector_to_scalar_index_term_t column =
      loom_vector_to_scalar_dynamic_term(
          loom_region_entry_arg_id(loom_scf_for_body(loop), 0));
  loom_vector_to_scalar_index_term_t terms[3] = {block, row, column};
  const uint8_t logical_rank =
      loom_vector_to_scalar_fragment_store_has_blocks(state) ? 3 : 2;
  loom_vector_to_scalar_index_list_t indices = {0};
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_terms_to_index_list(
      state, &terms[3 - logical_rank], logical_rank, &indices));
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_emit_fragment_store_lane(
      state, indices, indices, /*terminal_source_extract=*/false));
  loom_op_t* yield_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder, NULL, 0,
                                            state->location, &yield_op));
  loom_builder_restore(&state->rewriter->builder, saved);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_lower_fragment_store_rows(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_term_t block) {
  loom_value_id_t lower_bound = LOOM_VALUE_ID_INVALID;
  loom_value_id_t upper_bound = LOOM_VALUE_ID_INVALID;
  loom_value_id_t step = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_fragment_store_loop_bounds(
      state,
      loom_vector_to_scalar_value_term(
          state, loom_vector_to_scalar_fragment_store_rows(state)),
      &lower_bound, &upper_bound, &step));

  loom_op_t* loop = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_for_build(
      &state->rewriter->builder, /*build_flags=*/0, lower_bound, upper_bound,
      step, NULL, 0, /*result_types=*/NULL, NULL, 0,
      /*pipeline_depth=*/LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID,
      /*unroll_policy=*/0, /*unroll_schedule=*/0, state->location, &loop));
  loom_vector_to_scalar_record_loop_created(state);

  loom_builder_ip_t saved = loom_builder_enter_region(
      &state->rewriter->builder, loop, loom_scf_for_body(loop));
  loom_vector_to_scalar_index_term_t row = loom_vector_to_scalar_dynamic_term(
      loom_region_entry_arg_id(loom_scf_for_body(loop), 0));
  IREE_RETURN_IF_ERROR(
      loom_vector_to_scalar_lower_fragment_store_columns(state, block, row));
  loom_op_t* yield_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder, NULL, 0,
                                            state->location, &yield_op));
  loom_builder_restore(&state->rewriter->builder, saved);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_lower_distributed_fragment_store(
    loom_vector_to_scalar_state_t* state) {
  loom_op_t* lane_id_op = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_subgroup_lane_id_build(
      &state->rewriter->builder, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
      state->location, &lane_id_op));
  const loom_vector_to_scalar_index_term_t lane_id =
      loom_vector_to_scalar_dynamic_term(
          loom_kernel_subgroup_lane_id_result(lane_id_op));
  const uint16_t payload_element_count =
      state->matrix_fragment_layout->result->payload_element_count;
  for (uint16_t payload_element = 0; payload_element < payload_element_count;
       ++payload_element) {
    loom_vector_to_scalar_index_term_t
        matrix_terms[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT] = {0};
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_fragment_coordinate_terms(
        state, LOOM_VECTOR_ROLE_RESULT, lane_id,
        loom_vector_to_scalar_static_term(payload_element), matrix_terms));
    loom_vector_to_scalar_index_term_t logical_terms[3] = {
        matrix_terms[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK],
        matrix_terms[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW],
        matrix_terms[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN],
    };
    const uint8_t logical_rank =
        loom_vector_to_scalar_fragment_store_has_blocks(state) ? 3 : 2;
    loom_vector_to_scalar_index_list_t logical_indices = {0};
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_terms_to_index_list(
        state, &logical_terms[3 - logical_rank], logical_rank,
        &logical_indices));
    const int64_t source_index = payload_element;
    const loom_vector_to_scalar_index_list_t source_indices = {
        .static_indices = &source_index,
        .rank = 1,
    };
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_emit_fragment_store_lane(
        state, source_indices, logical_indices,
        /*terminal_source_extract=*/true));
  }
  return iree_ok_status();
}

iree_status_t loom_vector_to_scalar_lower_fragment_store(
    loom_vector_to_scalar_state_t* state, bool* out_handled) {
  *out_handled = false;
  if (loom_vector_to_scalar_fragment_store_distributed_is_supported(
          state, /*require_selected_storage=*/true)) {
    IREE_RETURN_IF_ERROR(
        loom_vector_to_scalar_lower_distributed_fragment_store(state));
    *out_handled = true;
    return iree_ok_status();
  }
  if (!loom_vector_to_scalar_fragment_store_source_is_supported_root(state)) {
    return iree_ok_status();
  }

  if (!loom_vector_to_scalar_fragment_store_has_blocks(state)) {
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_lower_fragment_store_rows(
        state, loom_vector_to_scalar_static_term(0)));
    *out_handled = true;
    return iree_ok_status();
  }

  loom_value_id_t lower_bound = LOOM_VALUE_ID_INVALID;
  loom_value_id_t upper_bound = LOOM_VALUE_ID_INVALID;
  loom_value_id_t step = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_fragment_store_loop_bounds(
      state,
      loom_vector_to_scalar_value_term(
          state, loom_vector_to_scalar_fragment_store_blocks(state)),
      &lower_bound, &upper_bound, &step));

  loom_op_t* loop = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_for_build(
      &state->rewriter->builder, /*build_flags=*/0, lower_bound, upper_bound,
      step, NULL, 0, /*result_types=*/NULL, NULL, 0,
      /*pipeline_depth=*/LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID,
      /*unroll_policy=*/0, /*unroll_schedule=*/0, state->location, &loop));
  loom_vector_to_scalar_record_loop_created(state);

  loom_builder_ip_t saved = loom_builder_enter_region(
      &state->rewriter->builder, loop, loom_scf_for_body(loop));
  const loom_vector_to_scalar_index_term_t block =
      loom_vector_to_scalar_dynamic_term(
          loom_region_entry_arg_id(loom_scf_for_body(loop), 0));
  IREE_RETURN_IF_ERROR(
      loom_vector_to_scalar_lower_fragment_store_rows(state, block));
  loom_op_t* yield_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder, NULL, 0,
                                            state->location, &yield_op));
  loom_builder_restore(&state->rewriter->builder, saved);
  *out_handled = true;
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_lower_static_store_compress(
    loom_vector_to_scalar_state_t* state) {
  uint16_t element_count = 0;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_static_element_count(
      state, state->vector_type, &element_count));
  if (loom_pass_has_error_diagnostics(state->pass)) {
    return iree_ok_status();
  }
  for (uint16_t ordinal = 0; ordinal < element_count; ++ordinal) {
    int64_t index = (int64_t)ordinal;
    loom_vector_to_scalar_index_list_t index_list = {
        .static_indices = &index,
        .rank = 1,
    };
    IREE_RETURN_IF_ERROR(
        loom_vector_to_scalar_emit_store_compress_lane(state, index_list));
  }
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_lower_dynamic_store_compress(
    loom_vector_to_scalar_state_t* state) {
  loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  loom_value_id_t lower_bound = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, index_type, state->location, 0, &lower_bound));
  loom_value_id_t step = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, index_type, state->location, 1, &step));
  loom_value_id_t upper_bound = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_dim_bound(
      state, state->vector_type, 0, &upper_bound));

  loom_op_t* loop = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_for_build(
      &state->rewriter->builder, /*build_flags=*/0, lower_bound, upper_bound,
      step, NULL, 0, /*result_types=*/NULL, NULL, 0,
      /*pipeline_depth=*/LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID,
      /*unroll_policy=*/0, /*unroll_schedule=*/0, state->location, &loop));
  loom_vector_to_scalar_record_loop_created(state);

  loom_builder_ip_t saved = loom_builder_enter_region(
      &state->rewriter->builder, loop, loom_scf_for_body(loop));
  loom_value_id_t lane_index =
      loom_region_entry_arg_id(loom_scf_for_body(loop), 0);
  loom_vector_to_scalar_index_list_t index_list = {
      .dynamic_indices = &lane_index,
      .rank = 1,
  };
  IREE_RETURN_IF_ERROR(
      loom_vector_to_scalar_emit_store_compress_lane(state, index_list));
  loom_op_t* yield_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder, NULL, 0,
                                            state->location, &yield_op));
  loom_builder_restore(&state->rewriter->builder, saved);
  return iree_ok_status();
}

iree_status_t loom_vector_to_scalar_lower_memory_store_compress(
    loom_vector_to_scalar_state_t* state) {
  if (loom_type_is_all_static(state->vector_type)) {
    return loom_vector_to_scalar_lower_static_store_compress(state);
  }
  return loom_vector_to_scalar_lower_dynamic_store_compress(state);
}

//===----------------------------------------------------------------------===//
// Atomic reduction lanes
//===----------------------------------------------------------------------===//

static bool loom_vector_to_scalar_atomic_reduce_is_masked(
    loom_vector_to_scalar_state_t* state) {
  loom_memory_access_t access = loom_vector_to_scalar_memory_access(state);
  return loom_memory_access_mask(access) != LOOM_VALUE_ID_INVALID;
}

static loom_value_id_t loom_vector_to_scalar_atomic_reduce_value(
    loom_vector_to_scalar_state_t* state) {
  return loom_memory_access_value(loom_vector_to_scalar_memory_access(state));
}

static loom_value_id_t loom_vector_to_scalar_atomic_reduce_offsets(
    loom_vector_to_scalar_state_t* state) {
  return loom_memory_access_offsets(loom_vector_to_scalar_memory_access(state));
}

static loom_value_id_t loom_vector_to_scalar_atomic_reduce_mask(
    loom_vector_to_scalar_state_t* state) {
  return loom_memory_access_mask(loom_vector_to_scalar_memory_access(state));
}

static uint8_t loom_vector_to_scalar_atomic_reduce_kind(
    loom_vector_to_scalar_state_t* state) {
  return loom_vector_to_scalar_enum_attr_value(loom_memory_access_atomic_kind(
      loom_vector_to_scalar_memory_access(state)));
}

static uint8_t loom_vector_to_scalar_atomic_reduce_ordering(
    loom_vector_to_scalar_state_t* state) {
  return loom_vector_to_scalar_enum_attr_value(
      loom_memory_access_atomic_ordering(
          loom_vector_to_scalar_memory_access(state)));
}

static uint8_t loom_vector_to_scalar_atomic_reduce_scope(
    loom_vector_to_scalar_state_t* state) {
  return loom_vector_to_scalar_enum_attr_value(loom_memory_access_atomic_scope(
      loom_vector_to_scalar_memory_access(state)));
}

static iree_status_t loom_vector_to_scalar_emit_view_atomic_reduce_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t lane_indices) {
  loom_value_id_t lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_lane(
      state, loom_vector_to_scalar_atomic_reduce_value(state), lane_indices,
      &lane));
  loom_vector_to_scalar_view_indices_t view_indices = {0};
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_view_indices(
      state, lane_indices, /*add_lane_indices=*/false,
      loom_vector_to_scalar_atomic_reduce_offsets(state),
      /*add_last_axis_offset=*/false, (loom_vector_to_scalar_index_term_t){0},
      &view_indices));
  loom_op_t* atomic_op = NULL;
  loom_vector_memory_cache_policy_t cache_policy =
      loom_vector_to_scalar_memory_cache_policy(state);
  return loom_view_atomic_reduce_build(
      &state->rewriter->builder, cache_policy.build_flags,
      loom_vector_to_scalar_atomic_reduce_kind(state),
      loom_vector_to_scalar_memory_flags(state), lane,
      loom_vector_to_scalar_memory_view(state), view_indices.dynamic_indices,
      view_indices.dynamic_index_count, view_indices.static_indices,
      view_indices.static_index_count,
      loom_vector_to_scalar_atomic_reduce_ordering(state),
      loom_vector_to_scalar_atomic_reduce_scope(state),
      cache_policy.cache_scope, cache_policy.cache_temporal, state->location,
      &atomic_op);
}

static iree_status_t loom_vector_to_scalar_emit_masked_view_atomic_reduce_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t lane_indices) {
  loom_value_id_t condition = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_lane(
      state, loom_vector_to_scalar_atomic_reduce_mask(state), lane_indices,
      &condition));

  loom_op_t* if_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_if_build(
      &state->rewriter->builder, LOOM_SCF_IF_BUILD_FLAG_HAS_ELSE_REGION,
      condition, NULL, 0, NULL, 0, state->location, &if_op));

  loom_builder_ip_t saved = loom_builder_enter_region(
      &state->rewriter->builder, if_op, loom_scf_if_then_region(if_op));
  IREE_RETURN_IF_ERROR(
      loom_vector_to_scalar_emit_view_atomic_reduce_lane(state, lane_indices));
  loom_op_t* then_yield = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder, NULL, 0,
                                            state->location, &then_yield));
  loom_builder_restore(&state->rewriter->builder, saved);

  saved = loom_builder_enter_region(&state->rewriter->builder, if_op,
                                    loom_scf_if_else_region(if_op));
  loom_op_t* else_yield = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder, NULL, 0,
                                            state->location, &else_yield));
  loom_builder_restore(&state->rewriter->builder, saved);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_emit_atomic_reduce_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices) {
  if (loom_vector_to_scalar_atomic_reduce_is_masked(state)) {
    return loom_vector_to_scalar_emit_masked_view_atomic_reduce_lane(state,
                                                                     indices);
  }
  return loom_vector_to_scalar_emit_view_atomic_reduce_lane(state, indices);
}

static iree_status_t loom_vector_to_scalar_lower_static_atomic_reduce(
    loom_vector_to_scalar_state_t* state) {
  uint16_t element_count = 0;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_static_element_count(
      state, state->vector_type, &element_count));
  if (loom_pass_has_error_diagnostics(state->pass)) {
    return iree_ok_status();
  }
  uint8_t rank = loom_type_rank(state->vector_type);
  int64_t* indices = NULL;
  if (rank > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->rewriter->arena, rank, sizeof(int64_t), (void**)&indices));
  }
  for (uint16_t ordinal = 0; ordinal < element_count; ++ordinal) {
    loom_vector_to_scalar_indices_from_ordinal(state->vector_type,
                                               (int64_t)ordinal, indices);
    loom_vector_to_scalar_index_list_t index_list = {
        .static_indices = indices,
        .rank = rank,
    };
    IREE_RETURN_IF_ERROR(
        loom_vector_to_scalar_emit_atomic_reduce_lane(state, index_list));
  }
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_lower_atomic_reduce_loop_axis(
    loom_vector_to_scalar_state_t* state, uint8_t axis,
    loom_value_id_t* dynamic_indices) {
  loom_value_id_t lower_bound = LOOM_VALUE_ID_INVALID;
  loom_value_id_t step = LOOM_VALUE_ID_INVALID;
  loom_value_id_t upper_bound = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
      state->location, 0, &lower_bound));
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
      state->location, 1, &step));
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_dim_bound(
      state, state->vector_type, axis, &upper_bound));

  loom_op_t* loop = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_for_build(
      &state->rewriter->builder, /*build_flags=*/0, lower_bound, upper_bound,
      step, NULL, 0, /*result_types=*/NULL, NULL, 0,
      /*pipeline_depth=*/LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID,
      /*unroll_policy=*/0, /*unroll_schedule=*/0, state->location, &loop));
  loom_vector_to_scalar_record_loop_created(state);

  loom_builder_ip_t saved = loom_builder_enter_region(
      &state->rewriter->builder, loop, loom_scf_for_body(loop));
  dynamic_indices[axis] = loom_region_entry_arg_id(loom_scf_for_body(loop), 0);
  if (axis + 1 == loom_type_rank(state->vector_type)) {
    loom_vector_to_scalar_index_list_t index_list = {
        .dynamic_indices = dynamic_indices,
        .rank = loom_type_rank(state->vector_type),
    };
    IREE_RETURN_IF_ERROR(
        loom_vector_to_scalar_emit_atomic_reduce_lane(state, index_list));
  } else {
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_lower_atomic_reduce_loop_axis(
        state, (uint8_t)(axis + 1), dynamic_indices));
  }
  loom_op_t* yield_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder, NULL, 0,
                                            state->location, &yield_op));
  loom_builder_restore(&state->rewriter->builder, saved);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_lower_dynamic_atomic_reduce(
    loom_vector_to_scalar_state_t* state) {
  uint8_t rank = loom_type_rank(state->vector_type);
  loom_value_id_t* dynamic_indices = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(state->rewriter->arena, rank,
                                                 sizeof(loom_value_id_t),
                                                 (void**)&dynamic_indices));
  return loom_vector_to_scalar_lower_atomic_reduce_loop_axis(state, 0,
                                                             dynamic_indices);
}

iree_status_t loom_vector_to_scalar_lower_memory_atomic_reduce(
    loom_vector_to_scalar_state_t* state) {
  if (loom_type_is_all_static(state->vector_type)) {
    return loom_vector_to_scalar_lower_static_atomic_reduce(state);
  }
  return loom_vector_to_scalar_lower_dynamic_atomic_reduce(state);
}

//===----------------------------------------------------------------------===//
// Atomic RMW lanes
//===----------------------------------------------------------------------===//

static bool loom_vector_to_scalar_atomic_rmw_is_masked(
    loom_vector_to_scalar_state_t* state) {
  loom_memory_access_t access = loom_vector_to_scalar_memory_access(state);
  return loom_memory_access_mask(access) != LOOM_VALUE_ID_INVALID;
}

static loom_value_id_t loom_vector_to_scalar_atomic_rmw_value(
    loom_vector_to_scalar_state_t* state) {
  return loom_memory_access_value(loom_vector_to_scalar_memory_access(state));
}

static loom_value_id_t loom_vector_to_scalar_atomic_rmw_offsets(
    loom_vector_to_scalar_state_t* state) {
  return loom_memory_access_offsets(loom_vector_to_scalar_memory_access(state));
}

static loom_value_id_t loom_vector_to_scalar_atomic_rmw_mask(
    loom_vector_to_scalar_state_t* state) {
  return loom_memory_access_mask(loom_vector_to_scalar_memory_access(state));
}

static loom_value_id_t loom_vector_to_scalar_atomic_rmw_passthrough(
    loom_vector_to_scalar_state_t* state) {
  return loom_memory_access_passthrough(
      loom_vector_to_scalar_memory_access(state));
}

static uint8_t loom_vector_to_scalar_atomic_rmw_kind(
    loom_vector_to_scalar_state_t* state) {
  return loom_vector_to_scalar_enum_attr_value(loom_memory_access_atomic_kind(
      loom_vector_to_scalar_memory_access(state)));
}

static uint8_t loom_vector_to_scalar_atomic_rmw_ordering(
    loom_vector_to_scalar_state_t* state) {
  return loom_vector_to_scalar_enum_attr_value(
      loom_memory_access_atomic_ordering(
          loom_vector_to_scalar_memory_access(state)));
}

static uint8_t loom_vector_to_scalar_atomic_rmw_scope(
    loom_vector_to_scalar_state_t* state) {
  return loom_vector_to_scalar_enum_attr_value(loom_memory_access_atomic_scope(
      loom_vector_to_scalar_memory_access(state)));
}

static iree_status_t loom_vector_to_scalar_build_view_atomic_rmw_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t lane_indices,
    loom_value_id_t* out_lane) {
  loom_value_id_t lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_lane(
      state, loom_vector_to_scalar_atomic_rmw_value(state), lane_indices,
      &lane));
  loom_vector_to_scalar_view_indices_t view_indices = {0};
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_view_indices(
      state, lane_indices, /*add_lane_indices=*/false,
      loom_vector_to_scalar_atomic_rmw_offsets(state),
      /*add_last_axis_offset=*/false, (loom_vector_to_scalar_index_term_t){0},
      &view_indices));
  loom_op_t* atomic_op = NULL;
  loom_vector_memory_cache_policy_t cache_policy =
      loom_vector_to_scalar_memory_cache_policy(state);
  IREE_RETURN_IF_ERROR(loom_view_atomic_rmw_build(
      &state->rewriter->builder, cache_policy.build_flags,
      loom_vector_to_scalar_atomic_rmw_kind(state),
      loom_vector_to_scalar_memory_flags(state), lane,
      loom_vector_to_scalar_memory_view(state), view_indices.dynamic_indices,
      view_indices.dynamic_index_count, view_indices.static_indices,
      view_indices.static_index_count,
      loom_vector_to_scalar_atomic_rmw_ordering(state),
      loom_vector_to_scalar_atomic_rmw_scope(state), cache_policy.cache_scope,
      cache_policy.cache_temporal, state->result_scalar_type, state->location,
      &atomic_op));
  *out_lane = loom_view_atomic_rmw_result(atomic_op);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_build_masked_view_atomic_rmw_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t lane_indices,
    loom_value_id_t* out_lane) {
  loom_value_id_t condition = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_lane(
      state, loom_vector_to_scalar_atomic_rmw_mask(state), lane_indices,
      &condition));

  loom_op_t* if_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_if_build(&state->rewriter->builder,
                                         LOOM_SCF_IF_BUILD_FLAG_HAS_ELSE_REGION,
                                         condition, &state->result_scalar_type,
                                         1, NULL, 0, state->location, &if_op));

  loom_builder_ip_t saved = loom_builder_enter_region(
      &state->rewriter->builder, if_op, loom_scf_if_then_region(if_op));
  loom_value_id_t old_lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_view_atomic_rmw_lane(
      state, lane_indices, &old_lane));
  loom_op_t* then_yield = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(
      &state->rewriter->builder, &old_lane, 1, state->location, &then_yield));
  loom_builder_restore(&state->rewriter->builder, saved);

  saved = loom_builder_enter_region(&state->rewriter->builder, if_op,
                                    loom_scf_if_else_region(if_op));
  loom_value_id_t passthrough_lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_lane(
      state, loom_vector_to_scalar_atomic_rmw_passthrough(state), lane_indices,
      &passthrough_lane));
  loom_op_t* else_yield = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder,
                                            &passthrough_lane, 1,
                                            state->location, &else_yield));
  loom_builder_restore(&state->rewriter->builder, saved);

  *out_lane = loom_scf_if_results(if_op).values[0];
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_build_atomic_rmw_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane) {
  if (loom_vector_to_scalar_atomic_rmw_is_masked(state)) {
    return loom_vector_to_scalar_build_masked_view_atomic_rmw_lane(
        state, indices, out_lane);
  }
  return loom_vector_to_scalar_build_view_atomic_rmw_lane(state, indices,
                                                          out_lane);
}

static iree_status_t loom_vector_to_scalar_lower_static_atomic_rmw(
    loom_vector_to_scalar_state_t* state, loom_value_id_t* out_replacement) {
  uint16_t element_count = 0;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_static_element_count(
      state, state->vector_type, &element_count));
  if (loom_pass_has_error_diagnostics(state->pass)) {
    return iree_ok_status();
  }
  loom_value_id_t* elements = NULL;
  if (element_count > 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(state->rewriter->arena, element_count,
                                  sizeof(loom_value_id_t), (void**)&elements));
  }
  uint8_t rank = loom_type_rank(state->vector_type);
  int64_t* indices = NULL;
  if (rank > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->rewriter->arena, rank, sizeof(int64_t), (void**)&indices));
  }
  for (uint16_t ordinal = 0; ordinal < element_count; ++ordinal) {
    loom_vector_to_scalar_indices_from_ordinal(state->vector_type,
                                               (int64_t)ordinal, indices);
    loom_vector_to_scalar_index_list_t index_list = {
        .static_indices = indices,
        .rank = rank,
    };
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_atomic_rmw_lane(
        state, index_list, &elements[ordinal]));
  }

  loom_op_t* from_elements_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_from_elements_build(
      &state->rewriter->builder, elements, element_count, state->vector_type,
      state->location, &from_elements_op));
  *out_replacement = loom_vector_from_elements_result(from_elements_op);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_atomic_rmw_dynamic_seed(
    loom_vector_to_scalar_state_t* state, loom_value_id_t* out_seed) {
  if (loom_vector_to_scalar_atomic_rmw_is_masked(state)) {
    *out_seed = loom_vector_to_scalar_atomic_rmw_passthrough(state);
    return iree_ok_status();
  }
  return loom_vector_to_scalar_build_vector_zero(state, state->vector_type,
                                                 out_seed);
}

static iree_status_t loom_vector_to_scalar_atomic_rmw_loop_axis(
    loom_vector_to_scalar_state_t* state, uint8_t axis,
    loom_value_id_t current_aggregate, loom_value_id_t* dynamic_indices,
    loom_value_id_t* out_aggregate) {
  loom_value_id_t lower_bound = LOOM_VALUE_ID_INVALID;
  loom_value_id_t step = LOOM_VALUE_ID_INVALID;
  loom_value_id_t upper_bound = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
      state->location, 0, &lower_bound));
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
      state->location, 1, &step));
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_dim_bound(
      state, state->vector_type, axis, &upper_bound));

  loom_op_t* loop = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_for_build(
      &state->rewriter->builder, /*build_flags=*/0, lower_bound, upper_bound,
      step, &current_aggregate, 1, /*result_types=*/NULL, NULL, 0,
      /*pipeline_depth=*/LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID,
      /*unroll_policy=*/0, /*unroll_schedule=*/0, state->location, &loop));
  loom_vector_to_scalar_record_loop_created(state);

  loom_builder_ip_t saved = loom_builder_enter_region(
      &state->rewriter->builder, loop, loom_scf_for_body(loop));
  dynamic_indices[axis] = loom_region_entry_arg_id(loom_scf_for_body(loop), 0);
  loom_value_id_t aggregate_arg =
      loom_region_entry_arg_id(loom_scf_for_body(loop), 1);
  loom_value_id_t yielded_aggregate = LOOM_VALUE_ID_INVALID;
  if (axis + 1 == loom_type_rank(state->vector_type)) {
    loom_vector_to_scalar_index_list_t index_list = {
        .dynamic_indices = dynamic_indices,
        .rank = loom_type_rank(state->vector_type),
    };
    loom_value_id_t lane = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(
        loom_vector_to_scalar_build_atomic_rmw_lane(state, index_list, &lane));
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_insert_lane(
        state, lane, aggregate_arg, state->vector_type, index_list,
        &yielded_aggregate));
  } else {
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_atomic_rmw_loop_axis(
        state, (uint8_t)(axis + 1), aggregate_arg, dynamic_indices,
        &yielded_aggregate));
  }
  loom_op_t* yield_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder,
                                            &yielded_aggregate, 1,
                                            state->location, &yield_op));
  loom_builder_restore(&state->rewriter->builder, saved);

  *out_aggregate = loom_scf_for_results(loop).values[0];
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_lower_dynamic_atomic_rmw(
    loom_vector_to_scalar_state_t* state, loom_value_id_t* out_replacement) {
  loom_value_id_t seed = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_vector_to_scalar_atomic_rmw_dynamic_seed(state, &seed));

  uint8_t rank = loom_type_rank(state->vector_type);
  loom_value_id_t* dynamic_indices = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(state->rewriter->arena, rank,
                                                 sizeof(loom_value_id_t),
                                                 (void**)&dynamic_indices));
  return loom_vector_to_scalar_atomic_rmw_loop_axis(
      state, 0, seed, dynamic_indices, out_replacement);
}

iree_status_t loom_vector_to_scalar_lower_memory_atomic_rmw(
    loom_vector_to_scalar_state_t* state, loom_value_id_t* out_replacement) {
  if (loom_type_is_all_static(state->vector_type)) {
    return loom_vector_to_scalar_lower_static_atomic_rmw(state,
                                                         out_replacement);
  }
  return loom_vector_to_scalar_lower_dynamic_atomic_rmw(state, out_replacement);
}

//===----------------------------------------------------------------------===//
// Atomic compare-exchange lanes
//===----------------------------------------------------------------------===//

static iree_status_t loom_vector_to_scalar_build_view_atomic_cmpxchg_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t lane_indices,
    loom_value_id_t* out_lane) {
  loom_memory_access_t access = loom_vector_to_scalar_memory_access(state);
  loom_value_id_t expected_lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_lane(
      state, loom_memory_access_expected(access), lane_indices,
      &expected_lane));
  loom_value_id_t replacement_lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_materialize_lane(
      state, loom_memory_access_replacement(access), lane_indices,
      &replacement_lane));
  loom_vector_to_scalar_view_indices_t view_indices = {0};
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_view_indices(
      state, lane_indices, /*add_lane_indices=*/false,
      loom_memory_access_offsets(access),
      /*add_last_axis_offset=*/false, (loom_vector_to_scalar_index_term_t){0},
      &view_indices));
  loom_op_t* atomic_op = NULL;
  loom_vector_memory_cache_policy_t cache_policy =
      loom_vector_to_scalar_memory_cache_policy(state);
  IREE_RETURN_IF_ERROR(loom_view_atomic_cmpxchg_build(
      &state->rewriter->builder, cache_policy.build_flags,
      loom_memory_access_flags(access), expected_lane, replacement_lane,
      loom_vector_to_scalar_memory_view(state), view_indices.dynamic_indices,
      view_indices.dynamic_index_count, view_indices.static_indices,
      view_indices.static_index_count,
      loom_vector_to_scalar_enum_attr_value(
          loom_memory_access_atomic_success_ordering(access)),
      loom_vector_to_scalar_enum_attr_value(
          loom_memory_access_atomic_failure_ordering(access)),
      loom_vector_to_scalar_enum_attr_value(
          loom_memory_access_atomic_scope(access)),
      cache_policy.cache_scope, cache_policy.cache_temporal,
      state->result_scalar_type, state->location, &atomic_op));
  *out_lane = loom_view_atomic_cmpxchg_old(atomic_op);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_lower_static_atomic_cmpxchg(
    loom_vector_to_scalar_state_t* state, loom_value_id_t* out_replacement) {
  uint16_t element_count = 0;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_static_element_count(
      state, state->vector_type, &element_count));
  if (loom_pass_has_error_diagnostics(state->pass)) {
    return iree_ok_status();
  }
  loom_value_id_t* elements = NULL;
  if (element_count > 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(state->rewriter->arena, element_count,
                                  sizeof(loom_value_id_t), (void**)&elements));
  }
  uint8_t rank = loom_type_rank(state->vector_type);
  int64_t* indices = NULL;
  if (rank > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->rewriter->arena, rank, sizeof(int64_t), (void**)&indices));
  }
  for (uint16_t ordinal = 0; ordinal < element_count; ++ordinal) {
    loom_vector_to_scalar_indices_from_ordinal(state->vector_type,
                                               (int64_t)ordinal, indices);
    loom_vector_to_scalar_index_list_t index_list = {
        .static_indices = indices,
        .rank = rank,
    };
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_view_atomic_cmpxchg_lane(
        state, index_list, &elements[ordinal]));
  }

  loom_op_t* from_elements_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_from_elements_build(
      &state->rewriter->builder, elements, element_count, state->vector_type,
      state->location, &from_elements_op));
  *out_replacement = loom_vector_from_elements_result(from_elements_op);
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_atomic_cmpxchg_loop_axis(
    loom_vector_to_scalar_state_t* state, uint8_t axis,
    loom_value_id_t current_aggregate, loom_value_id_t* dynamic_indices,
    loom_value_id_t* out_aggregate) {
  loom_value_id_t lower_bound = LOOM_VALUE_ID_INVALID;
  loom_value_id_t step = LOOM_VALUE_ID_INVALID;
  loom_value_id_t upper_bound = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
      state->location, 0, &lower_bound));
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_scalar_constant(
      &state->rewriter->builder, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
      state->location, 1, &step));
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_dim_bound(
      state, state->vector_type, axis, &upper_bound));

  loom_op_t* loop = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_for_build(
      &state->rewriter->builder, /*build_flags=*/0, lower_bound, upper_bound,
      step, &current_aggregate, 1, /*result_types=*/NULL, NULL, 0,
      /*pipeline_depth=*/LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID,
      /*unroll_policy=*/0, /*unroll_schedule=*/0, state->location, &loop));
  loom_vector_to_scalar_record_loop_created(state);

  loom_builder_ip_t saved = loom_builder_enter_region(
      &state->rewriter->builder, loop, loom_scf_for_body(loop));
  dynamic_indices[axis] = loom_region_entry_arg_id(loom_scf_for_body(loop), 0);
  loom_value_id_t aggregate_arg =
      loom_region_entry_arg_id(loom_scf_for_body(loop), 1);
  loom_value_id_t yielded_aggregate = LOOM_VALUE_ID_INVALID;
  if (axis + 1 == loom_type_rank(state->vector_type)) {
    loom_vector_to_scalar_index_list_t index_list = {
        .dynamic_indices = dynamic_indices,
        .rank = loom_type_rank(state->vector_type),
    };
    loom_value_id_t lane = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_view_atomic_cmpxchg_lane(
        state, index_list, &lane));
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_insert_lane(
        state, lane, aggregate_arg, state->vector_type, index_list,
        &yielded_aggregate));
  } else {
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_atomic_cmpxchg_loop_axis(
        state, (uint8_t)(axis + 1), aggregate_arg, dynamic_indices,
        &yielded_aggregate));
  }
  loom_op_t* yield_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&state->rewriter->builder,
                                            &yielded_aggregate, 1,
                                            state->location, &yield_op));
  loom_builder_restore(&state->rewriter->builder, saved);

  *out_aggregate = loom_scf_for_results(loop).values[0];
  return iree_ok_status();
}

static iree_status_t loom_vector_to_scalar_lower_dynamic_atomic_cmpxchg(
    loom_vector_to_scalar_state_t* state, loom_value_id_t* out_replacement) {
  loom_value_id_t seed = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_to_scalar_build_vector_zero(
      state, state->vector_type, &seed));

  uint8_t rank = loom_type_rank(state->vector_type);
  loom_value_id_t* dynamic_indices = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(state->rewriter->arena, rank,
                                                 sizeof(loom_value_id_t),
                                                 (void**)&dynamic_indices));
  return loom_vector_to_scalar_atomic_cmpxchg_loop_axis(
      state, 0, seed, dynamic_indices, out_replacement);
}

iree_status_t loom_vector_to_scalar_lower_memory_atomic_cmpxchg(
    loom_vector_to_scalar_state_t* state, loom_value_id_t* out_replacement) {
  if (loom_type_is_all_static(state->vector_type)) {
    return loom_vector_to_scalar_lower_static_atomic_cmpxchg(state,
                                                             out_replacement);
  }
  return loom_vector_to_scalar_lower_dynamic_atomic_cmpxchg(state,
                                                            out_replacement);
}
