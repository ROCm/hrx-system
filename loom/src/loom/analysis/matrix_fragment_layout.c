// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/matrix_fragment_layout.h"

#include <stdint.h>
#include <string.h>

#define LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_COUNT 3u
#define LOOM_MATRIX_FRAGMENT_DISTRIBUTED_AXIS_COUNT 3u
#define LOOM_MATRIX_FRAGMENT_DISTRIBUTED_TERM_COUNT 12u

typedef struct loom_matrix_fragment_distributed_axis_t {
  loom_matrix_fragment_coordinate_dimension_t dimension;
  uint16_t extent;
} loom_matrix_fragment_distributed_axis_t;

typedef struct loom_matrix_fragment_distributed_layout_storage_t {
  loom_matrix_fragment_layout_t layout;
  loom_matrix_fragment_role_layout_t
      roles[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_COUNT];
  loom_matrix_fragment_coordinate_projection_plan_t
      plans[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_COUNT];
  loom_matrix_fragment_coordinate_projection_term_t
      terms[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_COUNT]
           [LOOM_MATRIX_FRAGMENT_DISTRIBUTED_TERM_COUNT];
} loom_matrix_fragment_distributed_layout_storage_t;

enum {
  LOOM_MATRIX_FRAGMENT_DISTRIBUTED_LHS_ROLE = 0,
  LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RHS_ROLE = 1,
  LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RESULT_ROLE = 2,
};

static uint16_t loom_matrix_fragment_greatest_common_divisor(uint16_t left,
                                                             uint16_t right) {
  while (right != 0) {
    const uint16_t remainder = left % right;
    left = right;
    right = remainder;
  }
  return left;
}

static bool loom_matrix_fragment_distributed_role_equal(
    loom_matrix_fragment_distributed_role_t left,
    loom_matrix_fragment_distributed_role_t right) {
  return left.element_bit_count == right.element_bit_count &&
         left.payload_element_count == right.payload_element_count;
}

static bool loom_matrix_fragment_distributed_role_build(
    uint16_t subgroup_size,
    const loom_matrix_fragment_distributed_axis_t
        axes[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_AXIS_COUNT],
    loom_matrix_fragment_distributed_role_t request,
    loom_matrix_fragment_role_layout_t* out_role,
    loom_matrix_fragment_coordinate_projection_plan_t* out_plan,
    loom_matrix_fragment_coordinate_projection_term_t
        out_terms[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_TERM_COUNT]) {
  if (subgroup_size == 0 || request.element_bit_count == 0 ||
      request.payload_element_count == 0) {
    return false;
  }

  uint64_t logical_element_count = 1;
  for (uint8_t i = 0; i < LOOM_MATRIX_FRAGMENT_DISTRIBUTED_AXIS_COUNT; ++i) {
    if (axes[i].extent == 0) {
      return false;
    }
    logical_element_count *= axes[i].extent;
  }
  if (logical_element_count !=
      (uint64_t)subgroup_size * request.payload_element_count) {
    return false;
  }

  uint16_t value_factors[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_AXIS_COUNT] = {0};
  uint16_t participant_factors[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_AXIS_COUNT] = {
      0};
  uint16_t remaining_value_factor = request.payload_element_count;
  for (int i = LOOM_MATRIX_FRAGMENT_DISTRIBUTED_AXIS_COUNT - 1; i >= 0; --i) {
    value_factors[i] = loom_matrix_fragment_greatest_common_divisor(
        remaining_value_factor, axes[i].extent);
    participant_factors[i] = axes[i].extent / value_factors[i];
    remaining_value_factor /= value_factors[i];
  }
  if (remaining_value_factor != 1) {
    return false;
  }

  uint16_t value_places[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_AXIS_COUNT] = {0};
  uint16_t participant_places[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_AXIS_COUNT] = {
      0};
  uint32_t value_place = 1;
  uint32_t participant_place = 1;
  for (int i = LOOM_MATRIX_FRAGMENT_DISTRIBUTED_AXIS_COUNT - 1; i >= 0; --i) {
    value_places[i] = (uint16_t)value_place;
    participant_places[i] = (uint16_t)participant_place;
    value_place *= value_factors[i];
    participant_place *= participant_factors[i];
  }
  if (value_place != request.payload_element_count ||
      participant_place != subgroup_size) {
    return false;
  }

  uint8_t term_count = 0;
  loom_matrix_fragment_axis_t packed_axis = LOOM_MATRIX_FRAGMENT_AXIS_COUNT;
  uint8_t packed_axis_count = 0;
  for (uint8_t i = 0; i < LOOM_MATRIX_FRAGMENT_DISTRIBUTED_AXIS_COUNT; ++i) {
    if (value_factors[i] > 1) {
      out_terms[term_count++] =
          (loom_matrix_fragment_coordinate_projection_term_t){
              .source_dimension =
                  LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_VALUE,
              .destination_dimension = axes[i].dimension,
              .source_divisor = value_places[i],
              .source_modulus = value_factors[i],
              .destination_multiplier = 1,
          };
      packed_axis =
          loom_matrix_fragment_coordinate_dimension_axis(axes[i].dimension);
      ++packed_axis_count;
    }
    if (participant_factors[i] > 1) {
      out_terms[term_count++] =
          (loom_matrix_fragment_coordinate_projection_term_t){
              .source_dimension =
                  LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_PARTICIPANT,
              .destination_dimension = axes[i].dimension,
              .source_divisor = participant_places[i],
              .source_modulus = participant_factors[i],
              .destination_multiplier = value_factors[i],
          };
    }
  }
  const uint8_t forward_term_count = term_count;
  for (uint8_t i = 0; i < LOOM_MATRIX_FRAGMENT_DISTRIBUTED_AXIS_COUNT; ++i) {
    if (value_factors[i] > 1) {
      out_terms[term_count++] =
          (loom_matrix_fragment_coordinate_projection_term_t){
              .source_dimension = axes[i].dimension,
              .destination_dimension =
                  LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_VALUE,
              .source_divisor = 1,
              .source_modulus = value_factors[i],
              .destination_multiplier = value_places[i],
          };
    }
    if (participant_factors[i] > 1) {
      out_terms[term_count++] =
          (loom_matrix_fragment_coordinate_projection_term_t){
              .source_dimension = axes[i].dimension,
              .destination_dimension =
                  LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_PARTICIPANT,
              .source_divisor = value_factors[i],
              .source_modulus = participant_factors[i],
              .destination_multiplier = participant_places[i],
          };
    }
  }
  const uint64_t payload_bit_count =
      (uint64_t)request.element_bit_count * request.payload_element_count;
  const uint64_t register_count = (payload_bit_count + 31u) / 32u;
  if (register_count == 0 || register_count > UINT16_MAX) {
    return false;
  }
  *out_role = (loom_matrix_fragment_role_layout_t){
      .register_count = (uint16_t)register_count,
      .element_bit_count = request.element_bit_count,
      .payload_element_count = request.payload_element_count,
      .coordinate_element_count = request.payload_element_count,
      .reserved = 0,
      .coordinate_element_stride = 1,
      .packed_b16_publications = {0},
      .packed_element_axis = packed_axis_count == 1
                                 ? packed_axis
                                 : LOOM_MATRIX_FRAGMENT_AXIS_COUNT,
      .reduction_group = {0},
      .coordinate_projection_plan = out_plan,
  };
  *out_plan = (loom_matrix_fragment_coordinate_projection_plan_t){
      .terms = out_terms,
      .forward_term_count = forward_term_count,
      .inverse_term_count = (uint8_t)(term_count - forward_term_count),
  };
  return true;
}

static void loom_matrix_fragment_distributed_storage_fix_pointers(
    loom_matrix_fragment_distributed_layout_storage_t* storage,
    bool has_reduction_roles) {
  for (uint8_t i = 0; i < LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_COUNT; ++i) {
    storage->plans[i].terms = storage->terms[i];
    storage->roles[i].coordinate_projection_plan = &storage->plans[i];
  }
  storage->layout.lhs =
      has_reduction_roles
          ? &storage->roles[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_LHS_ROLE]
          : NULL;
  storage->layout.rhs =
      has_reduction_roles
          ? &storage->roles[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RHS_ROLE]
          : NULL;
  storage->layout.accumulator =
      has_reduction_roles
          ? &storage->roles[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RESULT_ROLE]
          : NULL;
  storage->layout.result =
      &storage->roles[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RESULT_ROLE];
}

static iree_status_t loom_matrix_fragment_distributed_storage_clone(
    iree_arena_allocator_t* arena,
    const loom_matrix_fragment_distributed_layout_storage_t* candidate,
    bool has_reduction_roles,
    const loom_matrix_fragment_layout_t** out_layout) {
  loom_matrix_fragment_distributed_layout_storage_t* storage = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, sizeof(*storage), (void**)&storage));
  memcpy(storage, candidate, sizeof(*storage));
  loom_matrix_fragment_distributed_storage_fix_pointers(storage,
                                                        has_reduction_roles);
  *out_layout = &storage->layout;
  return iree_ok_status();
}

void loom_matrix_fragment_apply_coordinate_projection(
    const loom_matrix_fragment_coordinate_projection_term_t* terms,
    uint8_t term_count,
    const uint32_t
        source_terms[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT],
    uint32_t out_terms[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT]) {
  memset(
      out_terms, 0,
      LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT * sizeof(out_terms[0]));
  for (uint8_t i = 0; i < term_count; ++i) {
    const loom_matrix_fragment_coordinate_projection_term_t* term = &terms[i];
    uint32_t digit =
        source_terms[term->source_dimension] / (uint32_t)term->source_divisor;
    if (term->source_modulus != 0) {
      digit %= term->source_modulus;
    }
    out_terms[term->destination_dimension] +=
        digit * (uint32_t)term->destination_multiplier;
  }
}

loom_matrix_fragment_coordinate_dimension_t
loom_matrix_fragment_axis_coordinate_dimension(
    loom_matrix_fragment_axis_t axis) {
  switch (axis) {
    case LOOM_MATRIX_FRAGMENT_AXIS_BLOCK:
      return LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK;
    case LOOM_MATRIX_FRAGMENT_AXIS_ROW:
      return LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW;
    case LOOM_MATRIX_FRAGMENT_AXIS_COLUMN:
      return LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN;
    case LOOM_MATRIX_FRAGMENT_AXIS_REDUCTION:
      return LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION;
    case LOOM_MATRIX_FRAGMENT_AXIS_COUNT:
    default:
      IREE_ASSERT_UNREACHABLE("invalid matrix fragment semantic axis");
      IREE_BUILTIN_UNREACHABLE();
  }
}

loom_matrix_fragment_axis_t loom_matrix_fragment_coordinate_dimension_axis(
    loom_matrix_fragment_coordinate_dimension_t dimension) {
  switch (dimension) {
    case LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK:
      return LOOM_MATRIX_FRAGMENT_AXIS_BLOCK;
    case LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW:
      return LOOM_MATRIX_FRAGMENT_AXIS_ROW;
    case LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN:
      return LOOM_MATRIX_FRAGMENT_AXIS_COLUMN;
    case LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION:
      return LOOM_MATRIX_FRAGMENT_AXIS_REDUCTION;
    case LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_PARTICIPANT:
    case LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_VALUE:
    case LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT:
    default:
      return LOOM_MATRIX_FRAGMENT_AXIS_COUNT;
  }
}

const loom_matrix_fragment_role_layout_t* loom_matrix_fragment_role_layout(
    const loom_matrix_fragment_layout_t* layout,
    loom_contract_operand_role_t role) {
  if (layout == NULL) {
    return NULL;
  }
  switch (role) {
    case LOOM_CONTRACT_OPERAND_ROLE_LHS:
      return layout->lhs;
    case LOOM_CONTRACT_OPERAND_ROLE_RHS:
      return layout->rhs;
    case LOOM_CONTRACT_OPERAND_ROLE_ACCUMULATOR:
      return layout->accumulator;
    case LOOM_CONTRACT_OPERAND_ROLE_RESULT:
      return layout->result;
    case LOOM_CONTRACT_OPERAND_ROLE_UNKNOWN:
    default:
      return NULL;
  }
}

iree_status_t loom_matrix_fragment_distributed_layout_allocate(
    iree_arena_allocator_t* arena,
    const loom_matrix_fragment_distributed_request_t* request,
    const loom_matrix_fragment_layout_t** out_layout) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(request);
  IREE_ASSERT_ARGUMENT(out_layout);
  *out_layout = NULL;
  if (request->subgroup_size == 0 || request->tile_shape.block_count == 0 ||
      request->tile_shape.result_row_count == 0 ||
      request->tile_shape.result_column_count == 0 ||
      request->tile_shape.reduction_count == 0 ||
      !loom_matrix_fragment_distributed_role_equal(request->accumulator,
                                                   request->result)) {
    return iree_ok_status();
  }

  loom_matrix_fragment_distributed_layout_storage_t candidate;
  memset(&candidate, 0, sizeof(candidate));
  candidate.layout.wave_size = request->subgroup_size;
  candidate.layout.tile_shape = request->tile_shape;

  const loom_matrix_fragment_distributed_axis_t lhs_axes[] = {
      {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK,
       request->tile_shape.block_count},
      {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW,
       request->tile_shape.result_row_count},
      {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION,
       request->tile_shape.reduction_count},
  };
  const loom_matrix_fragment_distributed_axis_t rhs_axes[] = {
      {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK,
       request->tile_shape.block_count},
      {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION,
       request->tile_shape.reduction_count},
      {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN,
       request->tile_shape.result_column_count},
  };
  const loom_matrix_fragment_distributed_axis_t result_axes[] = {
      {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK,
       request->tile_shape.block_count},
      {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW,
       request->tile_shape.result_row_count},
      {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN,
       request->tile_shape.result_column_count},
  };
  if (!loom_matrix_fragment_distributed_role_build(
          request->subgroup_size, lhs_axes, request->lhs,
          &candidate.roles[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_LHS_ROLE],
          &candidate.plans[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_LHS_ROLE],
          candidate.terms[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_LHS_ROLE]) ||
      !loom_matrix_fragment_distributed_role_build(
          request->subgroup_size, rhs_axes, request->rhs,
          &candidate.roles[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RHS_ROLE],
          &candidate.plans[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RHS_ROLE],
          candidate.terms[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RHS_ROLE]) ||
      !loom_matrix_fragment_distributed_role_build(
          request->subgroup_size, result_axes, request->result,
          &candidate.roles[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RESULT_ROLE],
          &candidate.plans[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RESULT_ROLE],
          candidate.terms[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RESULT_ROLE])) {
    return iree_ok_status();
  }
  return loom_matrix_fragment_distributed_storage_clone(
      arena, &candidate, /*has_reduction_roles=*/true, out_layout);
}

iree_status_t loom_matrix_fragment_distributed_result_layout_allocate(
    iree_arena_allocator_t* arena, uint16_t subgroup_size, uint16_t block_count,
    uint16_t row_count, uint16_t column_count,
    loom_matrix_fragment_distributed_role_t result,
    const loom_matrix_fragment_layout_t** out_layout) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_layout);
  *out_layout = NULL;
  if (subgroup_size == 0 || block_count == 0 || row_count == 0 ||
      column_count == 0) {
    return iree_ok_status();
  }

  loom_matrix_fragment_distributed_layout_storage_t candidate;
  memset(&candidate, 0, sizeof(candidate));
  candidate.layout.wave_size = subgroup_size;
  candidate.layout.tile_shape = (loom_matrix_fragment_tile_shape_t){
      .block_count = block_count,
      .result_row_count = row_count,
      .result_column_count = column_count,
      .reduction_count = 0,
  };
  const loom_matrix_fragment_distributed_axis_t result_axes[] = {
      {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK, block_count},
      {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW, row_count},
      {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN, column_count},
  };
  if (!loom_matrix_fragment_distributed_role_build(
          subgroup_size, result_axes, result,
          &candidate.roles[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RESULT_ROLE],
          &candidate.plans[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RESULT_ROLE],
          candidate.terms[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RESULT_ROLE])) {
    return iree_ok_status();
  }
  return loom_matrix_fragment_distributed_storage_clone(
      arena, &candidate, /*has_reduction_roles=*/false, out_layout);
}
