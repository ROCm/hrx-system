// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/testing/allocation_checker.h"

#include <string.h>

#include "loom/codegen/low/allocation/assignment.h"
#include "loom/codegen/low/allocation/live_range.h"
#include "loom/codegen/low/allocation/storage.h"
#include "loom/codegen/low/allocation/unit_location.h"
#include "loom/codegen/low/placement.h"
#include "loom/codegen/low/storage_lease.h"
#include "loom/ops/low/ops.h"
#include "loom/target/registers.h"

typedef struct loom_low_allocation_check_storage_t {
  // Representative of a mandatory physical-storage identity.
  iree_host_size_t root;
  // First destructive successor write, or UINT32_MAX if none exists.
  uint32_t clobber_point;
} loom_low_allocation_check_storage_t;

typedef struct loom_low_allocation_checker_t {
  // Emission frame being checked.
  const loom_low_emission_frame_t* frame;
  // Schedule sidecar being checked.
  const loom_low_schedule_table_t* schedule;
  // Allocation sidecar being checked.
  const loom_low_allocation_table_t* allocation;
  // Descriptor set defining physical storage aliases.
  const loom_low_descriptor_set_t* descriptor_set;
  // Scratch arena used only by this checker run.
  iree_arena_allocator_t* arena;
  // Per-unit representatives of mandatory storage identities, not copy hints.
  loom_low_allocation_check_storage_t* storage;
  // Program point indexed by schedule node index.
  uint32_t* node_program_points;
  // Independent copy-content equivalence, indexed by assignment unit point.
  uint32_t* content_roots;
  // Mutable aggregate result.
  loom_low_allocation_check_result_t* result;
} loom_low_allocation_checker_t;

static void loom_low_allocation_checker_record(
    loom_low_allocation_checker_t* checker,
    loom_low_allocation_check_violation_kind_t kind, uint32_t primary_index,
    uint32_t secondary_index, loom_value_id_t value_id,
    loom_value_id_t related_value_id, uint32_t program_point) {
  loom_low_allocation_check_result_t* result = checker->result;
  if (result->violation_count == 0) {
    result->first_violation = (loom_low_allocation_check_violation_t){
        .kind = kind,
        .primary_index = primary_index,
        .secondary_index = secondary_index,
        .value_id = value_id,
        .related_value_id = related_value_id,
        .program_point = program_point,
    };
  }
  if (result->violation_count != UINT32_MAX) {
    ++result->violation_count;
  }
}

static bool loom_low_allocation_checker_assignment_shape_is_valid(
    const loom_low_allocation_table_t* allocation,
    const loom_low_allocation_assignment_t* assignment,
    const loom_liveness_interval_t* interval) {
  const loom_low_allocation_assignment_flags_t unknown_flags =
      assignment->flags &
      (loom_low_allocation_assignment_flags_t)~LOOM_LOW_ALLOCATION_ASSIGNMENT_FLAG_ALL;
  if (unknown_flags != 0) {
    return false;
  }
  if (iree_any_bit_set(
          assignment->flags,
          LOOM_LOW_ALLOCATION_ASSIGNMENT_FLAG_EXPANDED_EXECUTION_DEFINITION) &&
      assignment->start_point != interval->definition_point) {
    return false;
  }
  if (iree_any_bit_set(assignment->flags,
                       LOOM_LOW_ALLOCATION_ASSIGNMENT_FLAG_REQUIRES_REGISTER) &&
      !loom_low_allocation_assignment_is_register_like(assignment)) {
    return false;
  }
  const loom_low_placement_operand_constraints_t* constraints =
      allocation->placement.operand_constraints_by_interval;
  if (constraints &&
      loom_low_allocation_assignment_is_register_like(assignment)) {
    const uint16_t limit =
        constraints[interval - allocation->liveness.intervals]
            .addressable_unit_count;
    if (limit &&
        (uint64_t)assignment->location_base + assignment->location_count >
            limit) {
      return false;
    }
  }
  if (!iree_any_bit_set(
          assignment->flags,
          LOOM_LOW_ALLOCATION_ASSIGNMENT_FLAG_REFINED_UNIT_STARTS)) {
    // Mandatory descendants can need storage before their source's semantic
    // start in region order. Check coverage, not the allocator's chosen order.
    return assignment->start_point <= interval->start_point;
  }
  return assignment->unit_count != 0 &&
         assignment->start_point <= interval->start_point;
}

iree_string_view_t loom_low_allocation_check_violation_kind_name(
    loom_low_allocation_check_violation_kind_t kind) {
  switch (kind) {
    case LOOM_LOW_ALLOCATION_CHECK_VIOLATION_NONE:
      return IREE_SV("none");
    case LOOM_LOW_ALLOCATION_CHECK_VIOLATION_FRAME_IDENTITY:
      return IREE_SV("frame-identity");
    case LOOM_LOW_ALLOCATION_CHECK_VIOLATION_SCHEDULE_STRUCTURE:
      return IREE_SV("schedule-structure");
    case LOOM_LOW_ALLOCATION_CHECK_VIOLATION_VALUE_DOMAIN:
      return IREE_SV("value-domain");
    case LOOM_LOW_ALLOCATION_CHECK_VIOLATION_ASSIGNMENT_INDEX:
      return IREE_SV("assignment-index");
    case LOOM_LOW_ALLOCATION_CHECK_VIOLATION_ASSIGNMENT_SHAPE:
      return IREE_SV("assignment-shape");
    case LOOM_LOW_ALLOCATION_CHECK_VIOLATION_FIXED_LOCATION:
      return IREE_SV("fixed-location");
    case LOOM_LOW_ALLOCATION_CHECK_VIOLATION_RESERVED_LOCATION:
      return IREE_SV("reserved-location");
    case LOOM_LOW_ALLOCATION_CHECK_VIOLATION_PLACEMENT_RELATION:
      return IREE_SV("placement-relation");
    case LOOM_LOW_ALLOCATION_CHECK_VIOLATION_STORAGE_CONFLICT:
      return IREE_SV("storage-conflict");
    case LOOM_LOW_ALLOCATION_CHECK_VIOLATION_EARLY_CLOBBER:
      return IREE_SV("early-clobber");
    case LOOM_LOW_ALLOCATION_CHECK_VIOLATION_STORAGE_LEASE:
      return IREE_SV("storage-lease");
    case LOOM_LOW_ALLOCATION_CHECK_VIOLATION_BRANCH_STORAGE:
      return IREE_SV("branch-storage");
    default:
      return IREE_SV("unknown");
  }
}

static bool loom_low_allocation_checker_frame_identity(
    loom_low_allocation_checker_t* checker) {
  const loom_low_emission_frame_t* frame = checker->frame;
  const loom_low_schedule_table_t* schedule = checker->schedule;
  const loom_low_allocation_table_t* allocation = checker->allocation;
  const bool matches =
      frame->module == schedule->module &&
      frame->module == allocation->module &&
      frame->function_op == schedule->function_op &&
      frame->function_op == allocation->function_op &&
      frame->target.descriptor_set == schedule->target.descriptor_set &&
      frame->target.descriptor_set == allocation->target.descriptor_set;
  if (!matches) {
    loom_low_allocation_checker_record(
        checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_FRAME_IDENTITY, UINT32_MAX,
        UINT32_MAX, LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID, UINT32_MAX);
  }
  return matches;
}

static iree_status_t loom_low_allocation_checker_schedule(
    loom_low_allocation_checker_t* checker) {
  const loom_low_schedule_table_t* schedule = checker->schedule;
  const loom_liveness_analysis_t* liveness = &checker->allocation->liveness;
  if (schedule->block_count != liveness->block_count ||
      schedule->scheduled_node_count != schedule->node_count) {
    loom_low_allocation_checker_record(
        checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_SCHEDULE_STRUCTURE,
        UINT32_MAX, UINT32_MAX, LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID,
        UINT32_MAX);
  }
  if (schedule->node_count == 0) {
    return iree_ok_status();
  }

  uint8_t* seen = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      checker->arena, schedule->node_count, sizeof(*seen), (void**)&seen));
  memset(seen, 0, schedule->node_count * sizeof(*seen));
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(checker->arena, schedule->node_count,
                                sizeof(*checker->node_program_points),
                                (void**)&checker->node_program_points));
  for (iree_host_size_t i = 0; i < schedule->node_count; ++i) {
    checker->node_program_points[i] = UINT32_MAX;
  }

  const iree_host_size_t block_count =
      iree_min(schedule->block_count, liveness->block_count);
  for (iree_host_size_t block_index = 0; block_index < block_count;
       ++block_index) {
    const loom_low_schedule_block_t* schedule_block =
        &schedule->blocks[block_index];
    const loom_liveness_block_info_t* liveness_block =
        &liveness->blocks[block_index];
    if (schedule_block->block != liveness_block->block ||
        schedule_block->scheduled_node_count != schedule_block->node_count ||
        schedule_block->scheduled_node_start > schedule->scheduled_node_count ||
        schedule_block->scheduled_node_count >
            schedule->scheduled_node_count -
                schedule_block->scheduled_node_start) {
      loom_low_allocation_checker_record(
          checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_SCHEDULE_STRUCTURE,
          (uint32_t)block_index, UINT32_MAX, LOOM_VALUE_ID_INVALID,
          LOOM_VALUE_ID_INVALID, UINT32_MAX);
      continue;
    }

    uint32_t operation_index = liveness_block->operation_start;
    const uint32_t operation_end =
        operation_index + liveness_block->operation_count;
    for (uint32_t ordinal = 0; ordinal < schedule_block->scheduled_node_count;
         ++ordinal) {
      while (operation_index < operation_end &&
             loom_liveness_operation_at(liveness, operation_index)
                     ->parent_operation_index != UINT32_MAX) {
        ++operation_index;
      }
      const loom_liveness_operation_point_t* operation_point =
          operation_index < operation_end
              ? loom_liveness_operation_at(liveness, operation_index++)
              : NULL;
      const uint32_t program_point =
          operation_point != NULL ? operation_point->start_point : UINT32_MAX;
      const iree_host_size_t scheduled_index =
          schedule_block->scheduled_node_start + ordinal;
      const uint32_t node_index =
          schedule->scheduled_node_indices[scheduled_index];
      if (node_index >= schedule->node_count) {
        loom_low_allocation_checker_record(
            checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_SCHEDULE_STRUCTURE,
            (uint32_t)scheduled_index, node_index, LOOM_VALUE_ID_INVALID,
            LOOM_VALUE_ID_INVALID, program_point);
        continue;
      }
      const loom_low_schedule_node_t* node = &schedule->nodes[node_index];
      if (seen[node_index] || node->block_index != block_index ||
          node->scheduled_ordinal != ordinal || operation_point == NULL ||
          operation_point->op != node->op) {
        loom_low_allocation_checker_record(
            checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_SCHEDULE_STRUCTURE,
            node_index, (uint32_t)scheduled_index, LOOM_VALUE_ID_INVALID,
            LOOM_VALUE_ID_INVALID, program_point);
      }
      seen[node_index] = 1;
      checker->node_program_points[node_index] = program_point;
    }
    while (operation_index < operation_end &&
           loom_liveness_operation_at(liveness, operation_index)
                   ->parent_operation_index != UINT32_MAX) {
      ++operation_index;
    }
    if (operation_index != operation_end) {
      loom_low_allocation_checker_record(
          checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_SCHEDULE_STRUCTURE,
          (uint32_t)block_index, UINT32_MAX, LOOM_VALUE_ID_INVALID,
          LOOM_VALUE_ID_INVALID, liveness_block->end_point);
    }
  }
  for (iree_host_size_t i = 0; i < schedule->node_count; ++i) {
    if (!seen[i]) {
      loom_low_allocation_checker_record(
          checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_SCHEDULE_STRUCTURE,
          (uint32_t)i, UINT32_MAX, LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID,
          UINT32_MAX);
    }
  }
  return iree_ok_status();
}

static bool loom_low_allocation_checker_interval_is_allocatable(
    const loom_liveness_interval_t* interval) {
  return interval->value_class.type_kind == LOOM_TYPE_REGISTER &&
         interval->unit_count != 0;
}

static uint32_t loom_low_allocation_checker_storage_end_point(
    const loom_liveness_interval_t* interval) {
  if (interval->end_point > interval->start_point) {
    return interval->end_point;
  }
  return interval->start_point == UINT32_MAX ? UINT32_MAX
                                             : interval->start_point + 1u;
}

static iree_status_t loom_low_allocation_checker_assignments(
    loom_low_allocation_checker_t* checker) {
  const loom_low_allocation_table_t* allocation = checker->allocation;
  const loom_liveness_analysis_t* liveness = &allocation->liveness;
  if (liveness->value_count != checker->schedule->value_count ||
      liveness->value_count != allocation->placement.value_count ||
      (liveness->value_count != 0 &&
       (liveness->value_ids == NULL || checker->schedule->value_ids == NULL ||
        allocation->placement.value_ids == NULL ||
        allocation->assignment_indices_by_value_ordinal == NULL))) {
    loom_low_allocation_checker_record(
        checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_VALUE_DOMAIN, UINT32_MAX,
        UINT32_MAX, LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID, UINT32_MAX);
    return iree_ok_status();
  }
  for (loom_value_ordinal_t ordinal = 0; ordinal < liveness->value_count;
       ++ordinal) {
    if (checker->schedule->value_ids[ordinal] != liveness->value_ids[ordinal] ||
        allocation->placement.value_ids[ordinal] !=
            liveness->value_ids[ordinal]) {
      loom_low_allocation_checker_record(
          checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_VALUE_DOMAIN, ordinal,
          UINT32_MAX, liveness->value_ids[ordinal],
          checker->schedule->value_ids[ordinal], UINT32_MAX);
    }
  }
  if (allocation->assignment_count == 0) {
    for (iree_host_size_t i = 0; i < liveness->interval_count; ++i) {
      if (loom_low_allocation_checker_interval_is_allocatable(
              &liveness->intervals[i])) {
        loom_low_allocation_checker_record(
            checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_ASSIGNMENT_INDEX,
            UINT32_MAX, (uint32_t)i, liveness->intervals[i].value_id,
            LOOM_VALUE_ID_INVALID, liveness->intervals[i].start_point);
      }
    }
    return iree_ok_status();
  }

  uint8_t* seen = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(checker->arena,
                                                 allocation->assignment_count,
                                                 sizeof(*seen), (void**)&seen));
  memset(seen, 0, allocation->assignment_count * sizeof(*seen));
  for (loom_value_ordinal_t ordinal = 0; ordinal < liveness->value_count;
       ++ordinal) {
    const uint32_t assignment_index =
        allocation->assignment_indices_by_value_ordinal[ordinal];
    const loom_liveness_interval_t* interval =
        loom_liveness_interval_for_value_ordinal(liveness, ordinal);
    if (assignment_index == UINT32_MAX) {
      if (interval &&
          loom_low_allocation_checker_interval_is_allocatable(interval)) {
        loom_low_allocation_checker_record(
            checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_ASSIGNMENT_INDEX,
            ordinal, UINT32_MAX, interval->value_id, LOOM_VALUE_ID_INVALID,
            interval->start_point);
      }
      continue;
    }
    if (assignment_index >= allocation->assignment_count) {
      loom_low_allocation_checker_record(
          checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_ASSIGNMENT_INDEX,
          ordinal, assignment_index, liveness->value_ids[ordinal],
          LOOM_VALUE_ID_INVALID, UINT32_MAX);
      continue;
    }
    const loom_low_allocation_assignment_t* assignment =
        &allocation->assignments[assignment_index];
    if (seen[assignment_index] ||
        assignment->value_id != liveness->value_ids[ordinal]) {
      loom_low_allocation_checker_record(
          checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_ASSIGNMENT_INDEX,
          assignment_index, ordinal, assignment->value_id,
          liveness->value_ids[ordinal], assignment->start_point);
    }
    seen[assignment_index] = 1;
    if (interval == NULL ||
        !loom_low_allocation_checker_assignment_shape_is_valid(
            allocation, assignment, interval) ||
        assignment->end_point <
            loom_low_allocation_checker_storage_end_point(interval) ||
        assignment->unit_count != interval->unit_count ||
        assignment->location_count != assignment->unit_count ||
        interval->value_class.type_kind != LOOM_TYPE_REGISTER ||
        interval->value_class.register_descriptor_set_stable_id !=
            allocation->target.descriptor_set->stable_id ||
        assignment->descriptor_reg_class_id !=
            interval->value_class.register_class_id ||
        !loom_low_allocation_location_kind_is_known(
            assignment->location_kind) ||
        assignment->location_kind == LOOM_LOW_ALLOCATION_LOCATION_UNASSIGNED) {
      loom_low_allocation_checker_record(
          checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_ASSIGNMENT_SHAPE,
          assignment_index, ordinal, assignment->value_id,
          LOOM_VALUE_ID_INVALID, assignment->start_point);
    }
    const uint64_t unit_end =
        (uint64_t)assignment->unit_point_start + assignment->unit_count;
    if (unit_end > allocation->unit_point_count) {
      loom_low_allocation_checker_record(
          checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_ASSIGNMENT_SHAPE,
          assignment_index, ordinal, assignment->value_id,
          LOOM_VALUE_ID_INVALID, assignment->start_point);
    } else {
      uint32_t minimum_start_point = UINT32_MAX;
      for (uint32_t unit = 0; unit < assignment->unit_count; ++unit) {
        const uint32_t start_point =
            loom_low_allocation_live_range_assignment_unit_start_point(
                allocation->unit_start_points, allocation->unit_point_count,
                assignment, unit);
        minimum_start_point = iree_min(minimum_start_point, start_point);
        const uint32_t end_point =
            allocation->unit_end_points[assignment->unit_point_start + unit];
        if (start_point < assignment->start_point ||
            start_point > interval->start_point || end_point < start_point ||
            end_point > assignment->end_point) {
          loom_low_allocation_checker_record(
              checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_ASSIGNMENT_SHAPE,
              assignment_index, unit, assignment->value_id,
              LOOM_VALUE_ID_INVALID, end_point);
        }
      }
      if (iree_any_bit_set(
              assignment->flags,
              LOOM_LOW_ALLOCATION_ASSIGNMENT_FLAG_REFINED_UNIT_STARTS) &&
          assignment->start_point != minimum_start_point) {
        loom_low_allocation_checker_record(
            checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_ASSIGNMENT_SHAPE,
            assignment_index, ordinal, assignment->value_id,
            LOOM_VALUE_ID_INVALID, assignment->start_point);
      }
    }
  }
  for (iree_host_size_t i = 0; i < allocation->assignment_count; ++i) {
    if (!seen[i]) {
      loom_low_allocation_checker_record(
          checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_ASSIGNMENT_INDEX,
          (uint32_t)i, UINT32_MAX, allocation->assignments[i].value_id,
          LOOM_VALUE_ID_INVALID, allocation->assignments[i].start_point);
    }
  }
  return iree_ok_status();
}

static const loom_low_allocation_assignment_t*
loom_low_allocation_checker_assignment_for_ordinal(
    const loom_low_allocation_checker_t* checker, loom_value_ordinal_t ordinal,
    uint32_t* out_assignment_index) {
  *out_assignment_index = UINT32_MAX;
  if (ordinal >= checker->allocation->liveness.value_count) {
    return NULL;
  }
  const uint32_t assignment_index =
      checker->allocation->assignment_indices_by_value_ordinal[ordinal];
  if (assignment_index >= checker->allocation->assignment_count) {
    return NULL;
  }
  *out_assignment_index = assignment_index;
  return &checker->allocation->assignments[assignment_index];
}

// Emitted moves already refer to physical register IDs. Resolve assignment
// units before comparing them, including overlapping views from other classes.
static bool loom_low_allocation_checker_branch_write_overlaps(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* argument,
    const loom_low_move_location_t* write) {
  if (argument->location_kind != write->location_kind ||
      loom_low_reg_class_storage_key(descriptor_set,
                                     argument->descriptor_reg_class_id) !=
          loom_low_reg_class_storage_key(descriptor_set,
                                         write->descriptor_reg_class_id)) {
    return false;
  }
  if (!loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          descriptor_set, argument)) {
    return write->location >= argument->location_base &&
           write->location - argument->location_base < argument->location_count;
  }
  for (uint32_t i = 0; i < argument->location_count; ++i) {
    const loom_low_move_location_t unit =
        loom_low_allocation_assignment_unit_location(descriptor_set, argument,
                                                     i);
    if (loom_low_physical_registers_overlap(descriptor_set, unit.location,
                                            write->location)) {
      return true;
    }
  }
  return false;
}

static bool loom_low_allocation_checker_branch_payload_preserved(
    const loom_low_allocation_checker_t* checker,
    const loom_low_allocation_edge_copy_group_t* group, uint16_t payload_index,
    loom_value_id_t source_id, loom_value_id_t destination_id) {
  const loom_low_allocation_table_t* allocation = checker->allocation;
  const loom_low_allocation_edge_copy_t* copy = NULL;
  for (iree_host_size_t i = 0; i < group->copy_count; ++i) {
    const loom_low_allocation_edge_copy_t* candidate =
        &allocation->edge_copies[group->copy_start + i];
    if (candidate->payload_index == payload_index) {
      if (copy) {
        return false;
      }
      copy = candidate;
    }
  }
  if (!copy) {
    // Only an unassigned argument can omit its edge observation.
    for (iree_host_size_t i = 0; i < allocation->assignment_count; ++i) {
      if (allocation->assignments[i].value_id == destination_id) {
        return false;
      }
    }
    return true;
  }
  uint32_t assignment_index = UINT32_MAX;
  const loom_low_allocation_assignment_t* source =
      loom_low_allocation_checker_assignment_for_ordinal(
          checker, copy->source_ordinal, &assignment_index);
  const loom_low_allocation_assignment_t* argument =
      loom_low_allocation_checker_assignment_for_ordinal(
          checker, copy->destination_ordinal, &assignment_index);
  if (!source || !argument || source->value_id != source_id ||
      argument->value_id != destination_id ||
      assignment_index != copy->destination_assignment_index ||
      copy->kind != LOOM_LOW_ALLOCATION_COPY_COALESCED ||
      copy->source_unit_offset != 0 || copy->destination_unit_offset != 0 ||
      copy->unit_count != argument->unit_count ||
      copy->unit_count != source->unit_count ||
      !loom_low_allocation_storage_assignment_locations_correspond(
          checker->descriptor_set, source, argument)) {
    return false;
  }

  const loom_low_move_range_t moves = group->move_group.moves;
  for (iree_host_size_t i = 0; i < moves.count; ++i) {
    const loom_low_move_t* move = &allocation->moves[moves.start + i];
    for (uint32_t j = 0; j < loom_low_move_access_count(move); ++j) {
      if (loom_low_allocation_checker_branch_write_overlaps(
              checker->descriptor_set, argument,
              loom_low_move_write(move, j))) {
        return false;
      }
    }
  }
  return true;
}

void loom_low_allocation_check_branch_storage(
    const loom_low_emission_frame_t* frame,
    loom_low_allocation_check_result_t* result) {
  const loom_low_allocation_table_t* allocation = &frame->allocation;
  if (allocation->spill_plan_count != 0) {
    return;
  }
  loom_low_allocation_checker_t checker = {
      .allocation = allocation,
      .descriptor_set = frame->target.descriptor_set,
      .result = result,
  };
  // Read the required range directly from each terminator. A placement
  // relation omitted or weakened during allocation cannot hide the obligation.
  iree_host_size_t group_index = 0;
  for (uint32_t i = 0; i < frame->schedule.node_count; ++i) {
    const loom_op_t* op = frame->schedule.nodes[i].op;
    if (!loom_low_br_identity_isa(op)) {
      continue;
    }
    while (group_index < allocation->edge_copy_group_count &&
           allocation->edge_copy_groups[group_index].source_ordinal < i) {
      ++group_index;
    }
    const loom_low_allocation_edge_copy_group_t* group =
        group_index < allocation->edge_copy_group_count
            ? &allocation->edge_copy_groups[group_index]
            : NULL;
    const bool valid_group =
        group && group->terminator_op == op && group->source_ordinal == i &&
        (group_index + 1 == allocation->edge_copy_group_count ||
         group[1].source_ordinal > i) &&
        group->copy_start <= allocation->edge_copy_count &&
        group->copy_count <= allocation->edge_copy_count - group->copy_start &&
        group->move_group.moves.start <= allocation->move_count &&
        group->move_group.moves.count <=
            allocation->move_count - group->move_group.moves.start;
    const loom_value_slice_t args = loom_low_br_identity_args(op);
    const loom_block_t* destination = loom_low_br_identity_dest(op);
    const uint16_t start = (uint16_t)loom_low_br_identity_start(op);
    const uint16_t end = start + (uint16_t)loom_low_br_identity_count(op);
    for (uint16_t j = start; j < end; ++j) {
      if (!valid_group ||
          !loom_low_allocation_checker_branch_payload_preserved(
              &checker, group, j, args.values[j], destination->arg_ids[j])) {
        loom_low_allocation_checker_record(
            &checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_BRANCH_STORAGE, i, j,
            args.values[j], destination->arg_ids[j], UINT32_MAX);
      }
    }
  }
}

static bool loom_low_allocation_checker_relation_range_fits(
    const loom_low_allocation_assignment_t* assignment, uint32_t offset,
    uint32_t count) {
  return offset <= assignment->unit_count &&
         count <= assignment->unit_count - offset;
}

static bool loom_low_allocation_checker_relation_satisfied(
    const loom_low_allocation_checker_t* checker,
    const loom_low_placement_relation_t* relation,
    const loom_low_allocation_assignment_t* result,
    const loom_low_allocation_assignment_t* source) {
  if (!loom_low_allocation_checker_relation_range_fits(
          result, relation->result_unit_offset, relation->unit_count) ||
      !loom_low_allocation_checker_relation_range_fits(
          source, relation->source_unit_offset, relation->unit_count)) {
    return false;
  }
  return loom_low_allocation_storage_placement_relation_satisfied(
      checker->descriptor_set, relation, result, source);
}

// Hard aliases name one storage unit even when its SSA owner changes. Keep
// this equivalence separate from preferred aliases: a chain of optional copies
// does not by itself justify overlapping storage through destructive writes.
static iree_host_size_t loom_low_allocation_checker_storage_root(
    const loom_low_allocation_checker_t* checker,
    const loom_low_allocation_assignment_t* assignment, uint32_t unit) {
  iree_host_size_t index =
      (iree_host_size_t)assignment->unit_point_start + unit;
  while (checker->storage[index].root != index) {
    checker->storage[index].root =
        checker->storage[checker->storage[index].root].root;
    index = checker->storage[index].root;
  }
  return index;
}

static void loom_low_allocation_checker_constraints(
    loom_low_allocation_checker_t* checker) {
  const loom_low_allocation_table_t* allocation = checker->allocation;
  for (iree_host_size_t i = 0; i < allocation->fixed_value_count; ++i) {
    const loom_low_allocation_resolved_fixed_value_t* fixed =
        &allocation->fixed_values[i];
    uint32_t assignment_index = UINT32_MAX;
    const loom_low_allocation_assignment_t* assignment =
        loom_low_allocation_checker_assignment_for_ordinal(
            checker, fixed->value_ordinal, &assignment_index);
    const loom_low_allocation_assignment_t* required = &fixed->assignment;
    if (assignment == NULL || assignment->value_id != required->value_id ||
        assignment->descriptor_reg_class_id !=
            required->descriptor_reg_class_id ||
        assignment->location_kind != required->location_kind ||
        assignment->location_base != required->location_base ||
        assignment->location_count != required->location_count) {
      loom_low_allocation_checker_record(
          checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_FIXED_LOCATION,
          (uint32_t)i, assignment_index, required->value_id,
          LOOM_VALUE_ID_INVALID, required->start_point);
    }
  }

  for (iree_host_size_t i = 0; i < allocation->reserved_range_count; ++i) {
    const loom_low_allocation_resolved_reserved_range_t* reserved =
        &allocation->reserved_ranges[i];
    const loom_low_allocation_assignment_t reserved_assignment = {
        .descriptor_reg_class_id = reserved->descriptor_reg_class_id,
        .location_kind = reserved->location_kind,
        .location_base = reserved->location_base,
        .location_count = reserved->location_count,
    };
    for (iree_host_size_t j = 0; j < allocation->assignment_count; ++j) {
      const loom_low_allocation_assignment_t* assignment =
          &allocation->assignments[j];
      if (loom_low_allocation_storage_assignment_ranges_overlap(
              checker->descriptor_set, assignment, &reserved_assignment)) {
        loom_low_allocation_checker_record(
            checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_RESERVED_LOCATION,
            (uint32_t)i, (uint32_t)j, assignment->value_id,
            LOOM_VALUE_ID_INVALID, assignment->start_point);
      }
    }
  }

  for (iree_host_size_t i = 0; i < allocation->placement.relation_count; ++i) {
    const loom_low_placement_relation_t* relation =
        &allocation->placement.relations[i];
    if (!iree_any_bit_set(relation->flags,
                          LOOM_LOW_PLACEMENT_RELATION_FLAG_HARD)) {
      continue;
    }
    uint32_t result_assignment_index = UINT32_MAX;
    uint32_t source_assignment_index = UINT32_MAX;
    const loom_low_allocation_assignment_t* result =
        loom_low_allocation_checker_assignment_for_ordinal(
            checker, relation->result_ordinal, &result_assignment_index);
    const loom_low_allocation_assignment_t* source =
        loom_low_allocation_checker_assignment_for_ordinal(
            checker, relation->source_ordinal, &source_assignment_index);
    if (result == NULL || source == NULL ||
        !loom_low_allocation_checker_relation_satisfied(checker, relation,
                                                        result, source)) {
      loom_low_allocation_checker_record(
          checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_PLACEMENT_RELATION,
          (uint32_t)i, result_assignment_index,
          result ? result->value_id : LOOM_VALUE_ID_INVALID,
          source ? source->value_id : LOOM_VALUE_ID_INVALID, UINT32_MAX);
    } else if (loom_low_placement_relation_can_alias(relation)) {
      for (uint32_t unit = 0; unit < relation->unit_count; ++unit) {
        const iree_host_size_t result_root =
            loom_low_allocation_checker_storage_root(
                checker, result, relation->result_unit_offset + unit);
        const iree_host_size_t source_root =
            loom_low_allocation_checker_storage_root(
                checker, source, relation->source_unit_offset + unit);
        checker->storage[result_root].root = source_root;
        if (relation->cause == LOOM_LOW_PLACEMENT_CAUSE_TIED_RESULT) {
          const loom_liveness_interval_t* result_interval =
              loom_liveness_interval_for_value_ordinal(
                  &allocation->liveness, relation->result_ordinal);
          loom_low_allocation_check_storage_t* storage =
              &checker->storage[(iree_host_size_t)source->unit_point_start +
                                relation->source_unit_offset + unit];
          storage->clobber_point =
              iree_min(storage->clobber_point, result_interval->start_point);
        }
      }
    }
  }
}

static bool loom_low_allocation_checker_segments_overlap(
    const loom_liveness_segment_t* segments,
    loom_liveness_segment_range_t lhs_range,
    loom_liveness_segment_range_t rhs_range, uint32_t overlap_begin,
    uint32_t overlap_end) {
  // Missing storage segments make that unit contiguous, not its peer. Both
  // sparse lists are clipped to the actual overlapping per-unit storage span.
  const loom_liveness_segment_t contiguous = {overlap_begin, overlap_end};
  const loom_liveness_segment_t* lhs_segments =
      lhs_range.count ? &segments[lhs_range.start] : &contiguous;
  const loom_liveness_segment_t* rhs_segments =
      rhs_range.count ? &segments[rhs_range.start] : &contiguous;
  const uint32_t lhs_count = iree_max(lhs_range.count, 1u);
  const uint32_t rhs_count = iree_max(rhs_range.count, 1u);
  uint32_t lhs_index = 0;
  uint32_t rhs_index = 0;
  while (lhs_index < lhs_count && rhs_index < rhs_count) {
    const loom_liveness_segment_t* lhs = &lhs_segments[lhs_index];
    const loom_liveness_segment_t* rhs = &rhs_segments[rhs_index];
    const uint32_t begin =
        iree_max(iree_max(lhs->start_point, rhs->start_point), overlap_begin);
    const uint32_t end =
        iree_min(iree_min(lhs->end_point, rhs->end_point), overlap_end);
    if (begin < end) {
      return true;
    }
    if (lhs->end_point < rhs->end_point) {
      ++lhs_index;
    } else {
      ++rhs_index;
    }
  }
  return false;
}

static uint32_t loom_low_allocation_checker_unit_end_point(
    const loom_low_allocation_table_t* allocation,
    const loom_low_allocation_assignment_t* assignment, uint32_t unit_offset) {
  const uint64_t index = (uint64_t)assignment->unit_point_start + unit_offset;
  if (unit_offset >= assignment->unit_count ||
      index >= allocation->unit_point_count) {
    return assignment->end_point;
  }
  return allocation->unit_end_points[index];
}

static bool loom_low_allocation_checker_unit_lifetimes_overlap(
    const loom_low_allocation_table_t* allocation,
    const loom_low_allocation_assignment_t* lhs, uint32_t lhs_unit,
    const loom_low_allocation_assignment_t* rhs, uint32_t rhs_unit,
    loom_liveness_segment_t* out_overlap) {
  const uint32_t lhs_end =
      loom_low_allocation_checker_unit_end_point(allocation, lhs, lhs_unit);
  const uint32_t rhs_end =
      loom_low_allocation_checker_unit_end_point(allocation, rhs, rhs_unit);
  const uint32_t lhs_start =
      loom_low_allocation_live_range_assignment_unit_start_point(
          allocation->unit_start_points, allocation->unit_point_count, lhs,
          lhs_unit);
  const uint32_t rhs_start =
      loom_low_allocation_live_range_assignment_unit_start_point(
          allocation->unit_start_points, allocation->unit_point_count, rhs,
          rhs_unit);
  if (lhs_start >= rhs_end || rhs_start >= lhs_end) {
    return false;
  }
  *out_overlap = (loom_liveness_segment_t){
      .start_point = iree_max(lhs_start, rhs_start),
      .end_point = iree_min(lhs_end, rhs_end),
  };
  return loom_low_allocation_checker_segments_overlap(
      allocation->storage_segments, lhs->liveness_segments,
      rhs->liveness_segments, iree_max(lhs_start, rhs_start),
      iree_min(lhs_end, rhs_end));
}

static uint32_t loom_low_allocation_checker_content_root(uint32_t* parents,
                                                         uint32_t index) {
  uint32_t root = index;
  while (parents[root] != root) {
    root = parents[root];
  }
  while (parents[index] != index) {
    const uint32_t next = parents[index];
    parents[index] = root;
    index = next;
  }
  return root;
}

// Copy equivalence is independent of the allocator's placement algorithm.
// Storage ties alone do not prove equal contents: a tied result may overwrite
// its source. Only explicit content-preserving transports join these sets.
static iree_status_t loom_low_allocation_checker_contents(
    loom_low_allocation_checker_t* checker) {
  const loom_low_allocation_table_t* allocation = checker->allocation;
  const iree_host_size_t count = allocation->unit_point_count;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      checker->arena, count, sizeof(*checker->content_roots),
      (void**)&checker->content_roots));
  uint8_t* ranks = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      checker->arena, count, sizeof(*ranks), (void**)&ranks));
  memset(ranks, 0, count * sizeof(*ranks));
  uint32_t* parents = checker->content_roots;
  for (iree_host_size_t i = 0; i < count; ++i) {
    parents[i] = (uint32_t)i;
  }
  for (iree_host_size_t i = 0; i < allocation->placement.relation_count; ++i) {
    const loom_low_placement_relation_t* relation =
        &allocation->placement.relations[i];
    switch (relation->cause) {
      case LOOM_LOW_PLACEMENT_CAUSE_LOW_COPY:
      case LOOM_LOW_PLACEMENT_CAUSE_LOW_MOVE:
      case LOOM_LOW_PLACEMENT_CAUSE_LOW_SLICE:
      case LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT:
        break;
      default:
        continue;
    }
    uint32_t result_index = UINT32_MAX;
    uint32_t source_index = UINT32_MAX;
    const loom_low_allocation_assignment_t* result =
        loom_low_allocation_checker_assignment_for_ordinal(
            checker, relation->result_ordinal, &result_index);
    const loom_low_allocation_assignment_t* source =
        loom_low_allocation_checker_assignment_for_ordinal(
            checker, relation->source_ordinal, &source_index);
    if (result == NULL || source == NULL ||
        !loom_low_allocation_checker_relation_range_fits(
            result, relation->result_unit_offset, relation->unit_count) ||
        !loom_low_allocation_checker_relation_range_fits(
            source, relation->source_unit_offset, relation->unit_count)) {
      continue;
    }
    for (uint32_t unit = 0; unit < relation->unit_count; ++unit) {
      uint32_t lhs = loom_low_allocation_checker_content_root(
          parents,
          result->unit_point_start + relation->result_unit_offset + unit);
      uint32_t rhs = loom_low_allocation_checker_content_root(
          parents,
          source->unit_point_start + relation->source_unit_offset + unit);
      if (lhs == rhs) {
        continue;
      }
      if (ranks[lhs] < ranks[rhs]) {
        parents[lhs] = rhs;
      } else {
        parents[rhs] = lhs;
        if (ranks[lhs] == ranks[rhs]) {
          ++ranks[lhs];
        }
      }
    }
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    parents[i] = loom_low_allocation_checker_content_root(parents, (uint32_t)i);
  }
  return iree_ok_status();
}

static bool loom_low_allocation_checker_unit_alias_is_authorized(
    const loom_low_allocation_checker_t* checker,
    const loom_low_allocation_assignment_t* lhs, uint32_t lhs_unit,
    const loom_low_allocation_assignment_t* rhs, uint32_t rhs_unit,
    loom_liveness_segment_t overlap) {
  uint32_t assignment_index = UINT32_MAX;
  const iree_host_size_t lhs_root =
      loom_low_allocation_checker_storage_root(checker, lhs, lhs_unit);
  const iree_host_size_t rhs_root =
      loom_low_allocation_checker_storage_root(checker, rhs, rhs_unit);
  if (lhs_root == rhs_root) {
    return true;
  }
  const iree_host_size_t lhs_index =
      (iree_host_size_t)lhs->unit_point_start + lhs_unit;
  const iree_host_size_t rhs_index =
      (iree_host_size_t)rhs->unit_point_start + rhs_unit;
  // Equal SSA contents justify sharing only before either storage reservation
  // carries a destructive successor's different contents.
  if (checker->content_roots[lhs_index] == checker->content_roots[rhs_index] &&
      overlap.end_point <= checker->storage[lhs_index].clobber_point &&
      overlap.end_point <= checker->storage[rhs_index].clobber_point) {
    return true;
  }
  const loom_low_placement_table_t* placement = &checker->allocation->placement;
  for (iree_host_size_t i = 0; i < placement->relation_count; ++i) {
    const loom_low_placement_relation_t* relation = &placement->relations[i];
    if (!loom_low_placement_relation_can_alias(relation)) {
      continue;
    }
    const loom_low_allocation_assignment_t* result =
        loom_low_allocation_checker_assignment_for_ordinal(
            checker, relation->result_ordinal, &assignment_index);
    const loom_low_allocation_assignment_t* source =
        loom_low_allocation_checker_assignment_for_ordinal(
            checker, relation->source_ordinal, &assignment_index);
    if (!result || !source ||
        !loom_low_allocation_checker_relation_satisfied(checker, relation,
                                                        result, source)) {
      continue;
    }
    // A coalesced structural destination can reserve its source storage before
    // its semantic definition. The retained relation authorizes that physical
    // reservation; destructive successor writes below still bound how long the
    // original contents remain observable.
    for (uint32_t unit = 0; unit < relation->unit_count; ++unit) {
      // A copy's bit identity ends when either value is overwritten. Mandatory
      // storage identity continues, but cannot authorize aliases of old bits.
      const iree_host_size_t result_index =
          (iree_host_size_t)result->unit_point_start +
          relation->result_unit_offset + unit;
      const iree_host_size_t source_index =
          (iree_host_size_t)source->unit_point_start +
          relation->source_unit_offset + unit;
      if (overlap.end_point > checker->storage[result_index].clobber_point ||
          overlap.end_point > checker->storage[source_index].clobber_point) {
        continue;
      }
      const iree_host_size_t result_root =
          loom_low_allocation_checker_storage_root(
              checker, result, relation->result_unit_offset + unit);
      const iree_host_size_t source_root =
          loom_low_allocation_checker_storage_root(
              checker, source, relation->source_unit_offset + unit);
      if ((result_root == lhs_root && source_root == rhs_root) ||
          (result_root == rhs_root && source_root == lhs_root)) {
        return true;
      }
    }
  }
  return false;
}

static uint32_t loom_low_allocation_checker_storage_key(
    const loom_low_allocation_checker_t* checker,
    const loom_low_allocation_assignment_t* assignment) {
  if (assignment->location_kind == LOOM_LOW_ALLOCATION_LOCATION_SPILL_SLOT &&
      assignment->descriptor_reg_class_id <
          checker->descriptor_set->reg_class_count) {
    return checker->descriptor_set
        ->reg_classes[assignment->descriptor_reg_class_id]
        .spill_slot_space;
  }
  return loom_low_reg_class_storage_key(checker->descriptor_set,
                                        assignment->descriptor_reg_class_id);
}

static void loom_low_allocation_checker_storage_conflicts(
    loom_low_allocation_checker_t* checker) {
  const loom_low_allocation_table_t* allocation = checker->allocation;
  for (iree_host_size_t i = 0; i < allocation->assignment_count; ++i) {
    const loom_low_allocation_assignment_t* lhs = &allocation->assignments[i];
    if (lhs->location_count == 0) {
      continue;
    }
    const bool lhs_is_explicit =
        loom_low_allocation_storage_assignment_uses_explicit_physical_register(
            checker->descriptor_set, lhs);
    const uint64_t lhs_end = (uint64_t)lhs->location_base + lhs->location_count;
    for (iree_host_size_t j = i + 1; j < allocation->assignment_count; ++j) {
      const loom_low_allocation_assignment_t* rhs = &allocation->assignments[j];
      const bool rhs_is_explicit =
          loom_low_allocation_storage_assignment_uses_explicit_physical_register(
              checker->descriptor_set, rhs);
      if (lhs_is_explicit || rhs_is_explicit) {
        if (!lhs_is_explicit || !rhs_is_explicit ||
            !loom_low_allocation_storage_assignment_ranges_overlap(
                checker->descriptor_set, lhs, rhs)) {
          continue;
        }
        bool conflict = false;
        for (uint32_t lhs_unit = 0; lhs_unit < lhs->location_count && !conflict;
             ++lhs_unit) {
          for (uint32_t rhs_unit = 0; rhs_unit < rhs->location_count;
               ++rhs_unit) {
            loom_liveness_segment_t overlap;
            if (!loom_low_allocation_storage_assignment_subranges_overlap(
                    checker->descriptor_set, lhs, lhs_unit, rhs, rhs_unit,
                    /*unit_count=*/1) ||
                !loom_low_allocation_checker_unit_lifetimes_overlap(
                    allocation, lhs, lhs_unit, rhs, rhs_unit, &overlap) ||
                loom_low_allocation_checker_unit_alias_is_authorized(
                    checker, lhs, lhs_unit, rhs, rhs_unit, overlap)) {
              continue;
            }
            conflict = true;
            break;
          }
        }
        if (conflict) {
          loom_low_allocation_checker_record(
              checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_STORAGE_CONFLICT,
              (uint32_t)i, (uint32_t)j, lhs->value_id, rhs->value_id,
              iree_max(lhs->start_point, rhs->start_point));
        }
        continue;
      }
      if (lhs->location_kind != rhs->location_kind ||
          loom_low_allocation_checker_storage_key(checker, lhs) !=
              loom_low_allocation_checker_storage_key(checker, rhs) ||
          rhs->location_count == 0) {
        continue;
      }
      const uint64_t rhs_end =
          (uint64_t)rhs->location_base + rhs->location_count;
      const uint64_t overlap_begin =
          iree_max((uint64_t)lhs->location_base, (uint64_t)rhs->location_base);
      const uint64_t overlap_end = iree_min(lhs_end, rhs_end);
      for (uint64_t location = overlap_begin; location < overlap_end;
           ++location) {
        const uint32_t lhs_unit = (uint32_t)(location - lhs->location_base);
        const uint32_t rhs_unit = (uint32_t)(location - rhs->location_base);
        loom_liveness_segment_t overlap;
        if (!loom_low_allocation_checker_unit_lifetimes_overlap(
                allocation, lhs, lhs_unit, rhs, rhs_unit, &overlap) ||
            loom_low_allocation_checker_unit_alias_is_authorized(
                checker, lhs, lhs_unit, rhs, rhs_unit, overlap)) {
          continue;
        }
        loom_low_allocation_checker_record(
            checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_STORAGE_CONFLICT,
            (uint32_t)i, (uint32_t)j, lhs->value_id, rhs->value_id,
            iree_max(lhs->start_point, rhs->start_point));
        break;
      }
    }
  }
}

static bool loom_low_allocation_checker_units_overlap(
    const loom_low_allocation_checker_t* checker,
    const loom_low_allocation_assignment_t* lhs,
    const loom_low_allocation_assignment_t* rhs) {
  return loom_low_allocation_storage_assignment_ranges_overlap(
      checker->descriptor_set, lhs, rhs);
}

static void loom_low_allocation_checker_early_clobbers(
    loom_low_allocation_checker_t* checker) {
  const loom_low_schedule_table_t* schedule = checker->schedule;
  for (iree_host_size_t node_index = 0; node_index < schedule->node_count;
       ++node_index) {
    const loom_low_schedule_node_t* node = &schedule->nodes[node_index];
    if (!iree_any_bit_set(node->flags,
                          LOOM_LOW_SCHEDULE_NODE_FLAG_EARLY_CLOBBER)) {
      continue;
    }
    const loom_value_ordinal_t* operands =
        loom_low_schedule_node_const_operand_ordinals(node);
    const loom_value_ordinal_t* results =
        loom_low_schedule_node_const_result_ordinals(node);
    for (uint16_t result_index = 0; result_index < node->result_count;
         ++result_index) {
      uint32_t result_assignment_index = UINT32_MAX;
      const loom_low_allocation_assignment_t* result =
          loom_low_allocation_checker_assignment_for_ordinal(
              checker, results[result_index], &result_assignment_index);
      if (result == NULL) {
        continue;
      }
      for (uint16_t operand_index = 0; operand_index < node->operand_count;
           ++operand_index) {
        uint32_t operand_assignment_index = UINT32_MAX;
        const loom_low_allocation_assignment_t* operand =
            loom_low_allocation_checker_assignment_for_ordinal(
                checker, operands[operand_index], &operand_assignment_index);
        if (operand == NULL || !loom_low_allocation_checker_units_overlap(
                                   checker, result, operand)) {
          continue;
        }
        bool tied = false;
        for (iree_host_size_t i = 0;
             i < checker->allocation->placement.relation_count; ++i) {
          const loom_low_placement_relation_t* relation =
              &checker->allocation->placement.relations[i];
          if (relation->op == node->op &&
              relation->cause == LOOM_LOW_PLACEMENT_CAUSE_TIED_RESULT &&
              iree_any_bit_set(relation->flags,
                               LOOM_LOW_PLACEMENT_RELATION_FLAG_HARD) &&
              relation->result_ordinal == results[result_index] &&
              relation->source_ordinal == operands[operand_index] &&
              loom_low_allocation_checker_relation_satisfied(checker, relation,
                                                             result, operand)) {
            tied = true;
            break;
          }
        }
        if (!tied) {
          loom_low_allocation_checker_record(
              checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_EARLY_CLOBBER,
              (uint32_t)node_index, result_assignment_index, result->value_id,
              operand->value_id,
              checker->node_program_points
                  ? checker->node_program_points[node_index]
                  : UINT32_MAX);
        }
      }
    }
  }
}

static uint32_t loom_low_allocation_checker_release_program_point(
    const loom_low_allocation_checker_t* checker,
    const loom_low_storage_release_action_t* action) {
  if (action->insertion_node_index >= checker->schedule->node_count ||
      checker->node_program_points == NULL) {
    return UINT32_MAX;
  }
  return checker->node_program_points[action->insertion_node_index];
}

// Returns true when a candidate unit carries incompatible contents in the
// record's leased assignment storage. The allocation frame proves placement
// compatibility; final target completion remains the packet plan's
// responsibility.
static bool loom_low_allocation_checker_lease_units_conflict(
    const loom_low_allocation_checker_t* checker,
    const loom_low_storage_lease_record_t* record,
    const loom_low_allocation_assignment_t* owner,
    const loom_low_allocation_assignment_t* candidate, uint32_t storage_start,
    uint32_t storage_end) {
  for (uint32_t lease_unit = 0; lease_unit < record->unit_count; ++lease_unit) {
    const uint32_t owner_unit = record->unit_offset + lease_unit;
    for (uint32_t candidate_unit = 0; candidate_unit < candidate->unit_count;
         ++candidate_unit) {
      if (!loom_low_allocation_storage_assignment_subranges_overlap(
              checker->descriptor_set, owner, owner_unit, candidate,
              candidate_unit, 1)) {
        continue;
      }
      const uint32_t candidate_start =
          loom_low_allocation_live_range_assignment_unit_start_point(
              checker->allocation->unit_start_points,
              checker->allocation->unit_point_count, candidate, candidate_unit);
      const uint32_t candidate_end = loom_low_allocation_checker_unit_end_point(
          checker->allocation, candidate, candidate_unit);
      const loom_liveness_segment_t overlap = {
          .start_point = iree_max(storage_start, candidate_start),
          .end_point = iree_min(storage_end, candidate_end),
      };
      if (overlap.start_point >= overlap.end_point ||
          !loom_low_allocation_checker_segments_overlap(
              checker->allocation->storage_segments,
              candidate->liveness_segments, (loom_liveness_segment_range_t){0},
              overlap.start_point, overlap.end_point)) {
        continue;
      }
      // Partial physical-register aliases do not prove atomic unit identity.
      if (!loom_low_allocation_storage_assignment_subranges_correspond(
              checker->descriptor_set, owner, owner_unit, candidate,
              candidate_unit, 1) ||
          !loom_low_allocation_checker_unit_alias_is_authorized(
              checker, owner, owner_unit, candidate, candidate_unit, overlap)) {
        return true;
      }
    }
  }
  return false;
}

static void loom_low_allocation_checker_storage_leases(
    loom_low_allocation_checker_t* checker) {
  const loom_low_allocation_table_t* allocation = checker->allocation;
  if (allocation->storage_lease_instance_count !=
      allocation->storage_leases.record_count) {
    loom_low_allocation_checker_record(
        checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_STORAGE_LEASE, UINT32_MAX,
        UINT32_MAX, LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID, UINT32_MAX);
  }
  for (iree_host_size_t i = 0; i < allocation->storage_lease_instance_count;
       ++i) {
    const loom_low_allocation_storage_lease_t* lease =
        &allocation->storage_lease_instances[i];
    if (lease->lease_record_index != i ||
        lease->assignment_index >= allocation->assignment_count ||
        lease->lease_record_index >= allocation->storage_leases.record_count) {
      loom_low_allocation_checker_record(
          checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_STORAGE_LEASE,
          (uint32_t)i, lease->assignment_index, lease->value_id,
          LOOM_VALUE_ID_INVALID, lease->start_point);
      continue;
    }
    const loom_low_allocation_assignment_t* owner =
        &allocation->assignments[lease->assignment_index];
    const loom_low_storage_lease_record_t* record =
        &allocation->storage_leases.records[lease->lease_record_index];
    const uint64_t lease_end =
        (uint64_t)lease->location_base + lease->location_count;
    const uint64_t owner_end =
        (uint64_t)owner->location_base + owner->location_count;
    const uint64_t expected_lease_base =
        (uint64_t)owner->location_base + record->unit_offset;
    if (lease->descriptor_reg_class_id >=
            checker->descriptor_set->reg_class_count ||
        owner->value_id != lease->value_id ||
        owner->descriptor_reg_class_id != lease->descriptor_reg_class_id ||
        owner->location_kind != lease->location_kind ||
        record->unit_count == 0 || record->unit_offset > owner->unit_count ||
        record->unit_count > owner->unit_count - record->unit_offset ||
        lease->location_base != expected_lease_base ||
        lease->location_count != record->unit_count ||
        lease->location_base < owner->location_base || lease_end > owner_end ||
        lease->start_point == UINT32_MAX ||
        lease->start_point > lease->end_point) {
      loom_low_allocation_checker_record(
          checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_STORAGE_LEASE,
          (uint32_t)i, lease->assignment_index, lease->value_id,
          LOOM_VALUE_ID_INVALID, lease->start_point);
      continue;
    }

    // Operands consumed at issue die before an asynchronous result write can
    // become visible. Source-read leases begin at issue.
    const uint32_t storage_start =
        lease->start_point +
        (record->kind == LOOM_LOW_STORAGE_LEASE_RESULT_WRITE ? 1u : 0u);
    uint32_t effective_end = lease->end_point;
    if (lease->release_action_index !=
        LOOM_LOW_STORAGE_RELEASE_ACTION_INDEX_NONE) {
      if (lease->release_action_index >=
          allocation->storage_release_action_count) {
        loom_low_allocation_checker_record(
            checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_STORAGE_LEASE,
            (uint32_t)i, lease->release_action_index, lease->value_id,
            LOOM_VALUE_ID_INVALID, lease->start_point);
        continue;
      }
      const loom_low_storage_release_action_t* action =
          &allocation->storage_release_actions[lease->release_action_index];
      effective_end =
          loom_low_allocation_checker_release_program_point(checker, action);
      if (action->lease_record_index != lease->lease_record_index ||
          effective_end == UINT32_MAX || effective_end < lease->start_point ||
          effective_end > lease->end_point) {
        loom_low_allocation_checker_record(
            checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_STORAGE_LEASE,
            (uint32_t)i, lease->release_action_index, lease->value_id,
            LOOM_VALUE_ID_INVALID, effective_end);
        continue;
      }
    }

    for (iree_host_size_t j = 0; j < allocation->assignment_count; ++j) {
      if (j == lease->assignment_index) {
        continue;
      }
      const loom_low_allocation_assignment_t* candidate =
          &allocation->assignments[j];
      if (candidate->start_point >= effective_end ||
          candidate->end_point <= storage_start ||
          candidate->location_kind != lease->location_kind ||
          loom_low_allocation_checker_storage_key(checker, candidate) !=
              loom_low_reg_class_storage_key(checker->descriptor_set,
                                             lease->descriptor_reg_class_id)) {
        continue;
      }
      if (loom_low_allocation_checker_lease_units_conflict(
              checker, record, owner, candidate, storage_start,
              effective_end)) {
        loom_low_allocation_checker_record(
            checker, LOOM_LOW_ALLOCATION_CHECK_VIOLATION_STORAGE_LEASE,
            (uint32_t)i, (uint32_t)j, lease->value_id, candidate->value_id,
            iree_max(storage_start, candidate->start_point));
      }
    }
  }
}

iree_status_t loom_low_allocation_check_frame(
    const loom_low_emission_frame_t* frame, iree_arena_allocator_t* arena,
    loom_low_allocation_check_result_t* out_result) {
  IREE_ASSERT_ARGUMENT(frame);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_result);
  *out_result = (loom_low_allocation_check_result_t){
      .first_violation =
          {
              .kind = LOOM_LOW_ALLOCATION_CHECK_VIOLATION_NONE,
              .primary_index = UINT32_MAX,
              .secondary_index = UINT32_MAX,
              .value_id = LOOM_VALUE_ID_INVALID,
              .related_value_id = LOOM_VALUE_ID_INVALID,
              .program_point = UINT32_MAX,
          },
  };
  loom_low_allocation_checker_t checker = {
      .frame = frame,
      .schedule = &frame->schedule,
      .allocation = &frame->allocation,
      .descriptor_set = frame->target.descriptor_set,
      .arena = arena,
      .result = out_result,
  };
  if (!loom_low_allocation_checker_frame_identity(&checker) ||
      checker.descriptor_set == NULL || frame->schedule.error_count != 0 ||
      frame->allocation.error_count != 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_low_allocation_checker_schedule(&checker));
  IREE_RETURN_IF_ERROR(loom_low_allocation_checker_assignments(&checker));
  if (out_result->violation_count != 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, frame->allocation.unit_point_count, sizeof(*checker.storage),
      (void**)&checker.storage));
  for (iree_host_size_t i = 0; i < frame->allocation.unit_point_count; ++i) {
    checker.storage[i] = (loom_low_allocation_check_storage_t){
        .root = i, .clobber_point = UINT32_MAX};
  }
  loom_low_allocation_checker_constraints(&checker);
  loom_low_allocation_check_branch_storage(frame, out_result);
  if (out_result->violation_count != 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_low_allocation_checker_contents(&checker));
  loom_low_allocation_checker_storage_conflicts(&checker);
  loom_low_allocation_checker_early_clobbers(&checker);
  loom_low_allocation_checker_storage_leases(&checker);
  return iree_ok_status();
}
