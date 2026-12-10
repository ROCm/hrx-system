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
// Bound the compile-time proof for the scalar exchange optimization. Larger
// layouts retain correct whole-payload transport without making target
// legalization scale with the logical contraction volume.
#define LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ELEMENT_PROOF_LIMIT 65536u

typedef struct loom_matrix_fragment_distributed_axis_t {
  loom_matrix_fragment_coordinate_dimension_t dimension;
  uint16_t extent;
} loom_matrix_fragment_distributed_axis_t;

typedef struct loom_matrix_fragment_distributed_layout_storage_t {
  loom_matrix_fragment_layout_t layout;
  loom_matrix_fragment_distributed_facts_t distributed_facts;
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

enum {
  LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_LHS = 1u << 0,
  LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_RHS = 1u << 1,
  LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_ACCUMULATOR = 1u << 2,
  LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_RESULT = 1u << 3,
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

bool loom_matrix_fragment_distributed_role_is_supported(
    uint16_t subgroup_size, loom_contract_operand_role_t role,
    uint16_t block_count, uint16_t row_count, uint16_t column_count,
    loom_matrix_fragment_distributed_role_t carrier) {
  loom_matrix_fragment_distributed_axis_t
      axes[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_AXIS_COUNT] = {
          {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK, block_count},
      };
  switch (role) {
    case LOOM_CONTRACT_OPERAND_ROLE_LHS:
      axes[1] = (loom_matrix_fragment_distributed_axis_t){
          LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW, row_count};
      axes[2] = (loom_matrix_fragment_distributed_axis_t){
          LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION, column_count};
      break;
    case LOOM_CONTRACT_OPERAND_ROLE_RHS:
      axes[1] = (loom_matrix_fragment_distributed_axis_t){
          LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION, row_count};
      axes[2] = (loom_matrix_fragment_distributed_axis_t){
          LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN, column_count};
      break;
    case LOOM_CONTRACT_OPERAND_ROLE_ACCUMULATOR:
    case LOOM_CONTRACT_OPERAND_ROLE_RESULT:
      axes[1] = (loom_matrix_fragment_distributed_axis_t){
          LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW, row_count};
      axes[2] = (loom_matrix_fragment_distributed_axis_t){
          LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN, column_count};
      break;
    case LOOM_CONTRACT_OPERAND_ROLE_UNKNOWN:
    default:
      return false;
  }

  loom_matrix_fragment_role_layout_t role_layout = {0};
  loom_matrix_fragment_coordinate_projection_plan_t plan = {0};
  loom_matrix_fragment_coordinate_projection_term_t
      terms[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_TERM_COUNT] = {0};
  return loom_matrix_fragment_distributed_role_build(
      subgroup_size, axes, carrier, &role_layout, &plan, terms);
}

static void loom_matrix_fragment_distributed_storage_fix_pointers(
    loom_matrix_fragment_distributed_layout_storage_t* storage,
    uint8_t role_mask) {
  for (uint8_t i = 0; i < LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_COUNT; ++i) {
    storage->plans[i].terms = storage->terms[i];
    storage->roles[i].coordinate_projection_plan = &storage->plans[i];
  }
  storage->layout.lhs =
      iree_any_bit_set(role_mask,
                       LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_LHS)
          ? &storage->roles[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_LHS_ROLE]
          : NULL;
  storage->layout.rhs =
      iree_any_bit_set(role_mask,
                       LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_RHS)
          ? &storage->roles[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RHS_ROLE]
          : NULL;
  storage->layout.accumulator =
      iree_any_bit_set(role_mask,
                       LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_ACCUMULATOR)
          ? &storage->roles[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RESULT_ROLE]
          : NULL;
  storage->layout.result =
      iree_any_bit_set(role_mask,
                       LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_RESULT)
          ? &storage->roles[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RESULT_ROLE]
          : NULL;
  storage->layout.distributed_facts = &storage->distributed_facts;
}

static void loom_matrix_fragment_distributed_forward(
    const loom_matrix_fragment_role_layout_t* role, uint32_t participant,
    uint32_t value,
    uint32_t out_coordinates[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT]) {
  const uint32_t source[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT] = {
      [LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_PARTICIPANT] = participant,
      [LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_VALUE] = value,
  };
  const loom_matrix_fragment_coordinate_projection_plan_t* plan =
      role->coordinate_projection_plan;
  loom_matrix_fragment_apply_coordinate_projection(
      plan->terms, plan->forward_term_count, source, out_coordinates);
}

static void loom_matrix_fragment_distributed_inverse(
    const loom_matrix_fragment_role_layout_t* role,
    const uint32_t coordinates[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT],
    uint32_t* out_participant, uint32_t* out_value) {
  uint32_t physical[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT];
  const loom_matrix_fragment_coordinate_projection_plan_t* plan =
      role->coordinate_projection_plan;
  loom_matrix_fragment_apply_coordinate_projection(
      plan->terms + plan->forward_term_count, plan->inverse_term_count,
      coordinates, physical);
  *out_participant =
      physical[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_PARTICIPANT];
  *out_value = physical[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_VALUE];
}

// Returns whether selecting a source payload element before its subgroup
// exchange is equivalent to selecting it at the destination. This is a
// relational property of the source and result coordinate plans: every source
// participant must compute the same payload index as the destination that
// names it for each result element and reduction position.
static bool loom_matrix_fragment_distributed_element_transport_is_supported(
    const loom_matrix_fragment_layout_t* layout,
    const loom_matrix_fragment_role_layout_t* source_role) {
  const loom_matrix_fragment_role_layout_t* result_role = layout->result;
  const uint64_t proof_work_count = (uint64_t)layout->wave_size *
                                    result_role->payload_element_count *
                                    layout->tile_shape.reduction_count;
  if (proof_work_count > LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ELEMENT_PROOF_LIMIT) {
    return false;
  }

  for (uint32_t participant = 0; participant < layout->wave_size;
       ++participant) {
    for (uint32_t value = 0; value < result_role->payload_element_count;
         ++value) {
      uint32_t destination_coordinates
          [LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT];
      loom_matrix_fragment_distributed_forward(result_role, participant, value,
                                               destination_coordinates);
      for (uint32_t reduction = 0;
           reduction < layout->tile_shape.reduction_count; ++reduction) {
        destination_coordinates
            [LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION] = reduction;
        uint32_t source_participant = 0;
        uint32_t destination_value = 0;
        loom_matrix_fragment_distributed_inverse(
            source_role, destination_coordinates, &source_participant,
            &destination_value);

        uint32_t
            source_coordinates[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT];
        loom_matrix_fragment_distributed_forward(
            result_role, source_participant, value, source_coordinates);
        source_coordinates
            [LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION] = reduction;
        uint32_t unused_source_participant = 0;
        uint32_t source_value = 0;
        loom_matrix_fragment_distributed_inverse(
            source_role, source_coordinates, &unused_source_participant,
            &source_value);
        if (source_value != destination_value) {
          return false;
        }
      }
    }
  }
  return true;
}

static iree_status_t loom_matrix_fragment_distributed_storage_clone(
    iree_arena_allocator_t* arena,
    const loom_matrix_fragment_distributed_layout_storage_t* candidate,
    uint8_t role_mask, const loom_matrix_fragment_layout_t** out_layout) {
  loom_matrix_fragment_distributed_layout_storage_t* storage = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, sizeof(*storage), (void**)&storage));
  memcpy(storage, candidate, sizeof(*storage));
  loom_matrix_fragment_distributed_storage_fix_pointers(storage, role_mask);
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
  loom_matrix_fragment_distributed_storage_fix_pointers(
      &candidate, LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_LHS |
                      LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_RHS |
                      LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_ACCUMULATOR |
                      LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_RESULT);
  candidate.distributed_facts.lhs_source_transport =
      loom_matrix_fragment_distributed_element_transport_is_supported(
          &candidate.layout, candidate.layout.lhs)
          ? LOOM_MATRIX_FRAGMENT_DISTRIBUTED_SOURCE_TRANSPORT_ELEMENT
          : LOOM_MATRIX_FRAGMENT_DISTRIBUTED_SOURCE_TRANSPORT_PAYLOAD;
  candidate.distributed_facts.rhs_source_transport =
      loom_matrix_fragment_distributed_element_transport_is_supported(
          &candidate.layout, candidate.layout.rhs)
          ? LOOM_MATRIX_FRAGMENT_DISTRIBUTED_SOURCE_TRANSPORT_ELEMENT
          : LOOM_MATRIX_FRAGMENT_DISTRIBUTED_SOURCE_TRANSPORT_PAYLOAD;
  return loom_matrix_fragment_distributed_storage_clone(
      arena, &candidate,
      LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_LHS |
          LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_RHS |
          LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_ACCUMULATOR |
          LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_RESULT,
      out_layout);
}

iree_status_t loom_matrix_fragment_distributed_role_layout_allocate(
    iree_arena_allocator_t* arena, uint16_t subgroup_size,
    loom_contract_operand_role_t role, uint16_t block_count, uint16_t row_count,
    uint16_t column_count, loom_matrix_fragment_distributed_role_t carrier,
    const loom_matrix_fragment_layout_t** out_layout) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_layout);
  *out_layout = NULL;
  if (subgroup_size == 0 || block_count == 0 || row_count == 0 ||
      column_count == 0) {
    return iree_ok_status();
  }

  loom_matrix_fragment_distributed_axis_t
      axes[LOOM_MATRIX_FRAGMENT_DISTRIBUTED_AXIS_COUNT] = {
          {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK, block_count},
      };
  uint8_t storage_role = 0;
  uint8_t role_mask = 0;
  loom_matrix_fragment_tile_shape_t tile_shape = {
      .block_count = block_count,
  };
  switch (role) {
    case LOOM_CONTRACT_OPERAND_ROLE_LHS:
      axes[1] = (loom_matrix_fragment_distributed_axis_t){
          LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW, row_count};
      axes[2] = (loom_matrix_fragment_distributed_axis_t){
          LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION, column_count};
      storage_role = LOOM_MATRIX_FRAGMENT_DISTRIBUTED_LHS_ROLE;
      role_mask = LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_LHS;
      tile_shape.result_row_count = row_count;
      tile_shape.reduction_count = column_count;
      break;
    case LOOM_CONTRACT_OPERAND_ROLE_RHS:
      axes[1] = (loom_matrix_fragment_distributed_axis_t){
          LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION, row_count};
      axes[2] = (loom_matrix_fragment_distributed_axis_t){
          LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN, column_count};
      storage_role = LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RHS_ROLE;
      role_mask = LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_RHS;
      tile_shape.reduction_count = row_count;
      tile_shape.result_column_count = column_count;
      break;
    case LOOM_CONTRACT_OPERAND_ROLE_ACCUMULATOR:
    case LOOM_CONTRACT_OPERAND_ROLE_RESULT:
      axes[1] = (loom_matrix_fragment_distributed_axis_t){
          LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW, row_count};
      axes[2] = (loom_matrix_fragment_distributed_axis_t){
          LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN, column_count};
      storage_role = LOOM_MATRIX_FRAGMENT_DISTRIBUTED_RESULT_ROLE;
      role_mask = role == LOOM_CONTRACT_OPERAND_ROLE_ACCUMULATOR
                      ? LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_ACCUMULATOR
                      : LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_RESULT;
      tile_shape.result_row_count = row_count;
      tile_shape.result_column_count = column_count;
      break;
    case LOOM_CONTRACT_OPERAND_ROLE_UNKNOWN:
    default:
      return iree_ok_status();
  }

  loom_matrix_fragment_distributed_layout_storage_t candidate;
  memset(&candidate, 0, sizeof(candidate));
  candidate.layout.wave_size = subgroup_size;
  candidate.layout.tile_shape = tile_shape;
  if (!loom_matrix_fragment_distributed_role_build(
          subgroup_size, axes, carrier, &candidate.roles[storage_role],
          &candidate.plans[storage_role], candidate.terms[storage_role])) {
    return iree_ok_status();
  }
  return loom_matrix_fragment_distributed_storage_clone(arena, &candidate,
                                                        role_mask, out_layout);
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
      arena, &candidate, LOOM_MATRIX_FRAGMENT_DISTRIBUTED_ROLE_MASK_RESULT,
      out_layout);
}
