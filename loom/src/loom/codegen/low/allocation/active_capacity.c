// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation/active_capacity.h"

#include <string.h>

#include "loom/codegen/low/allocation/live_range.h"

typedef struct loom_low_allocation_active_components_t {
  // Placement component root by local value ordinal, or NULL without edges.
  const loom_value_ordinal_t* roots;
  // Earliest possible reservation point indexed by component root.
  const uint32_t* starts;
} loom_low_allocation_active_components_t;

static iree_status_t loom_low_allocation_active_capacity_build_components(
    const loom_low_placement_table_t* placement,
    const loom_low_allocation_unit_liveness_t* unit_liveness,
    const loom_low_allocation_concat_affinity_t* concat_affinity,
    iree_arena_allocator_t* arena,
    loom_low_allocation_active_components_t* out_components) {
  *out_components = (loom_low_allocation_active_components_t){0};
  if (!placement || placement->relation_count == 0) {
    return iree_ok_status();
  }
  const loom_value_ordinal_t value_count = placement->value_count;
  loom_value_ordinal_t* roots = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, value_count, sizeof(*roots), (void**)&roots));
  memset(roots, 0xFF, value_count * sizeof(*roots));
  loom_value_ordinal_t* members = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, value_count, sizeof(*members), (void**)&members));
  for (loom_value_ordinal_t root = 0; root < value_count; ++root) {
    if (roots[root] != LOOM_VALUE_ORDINAL_INVALID) {
      continue;
    }
    roots[root] = root;
    members[0] = root;
    iree_host_size_t member_count = 1;
    for (iree_host_size_t i = 0; i < member_count; ++i) {
      const loom_value_ordinal_t ordinal = members[i];
      const loom_low_placement_relation_range_t result_range =
          loom_low_placement_relation_range_for_value_ordinal(placement,
                                                              ordinal);
      for (uint32_t j = 0; j < result_range.count; ++j) {
        const loom_value_ordinal_t source =
            placement->relations[result_range.start + j].source_ordinal;
        if (roots[source] == LOOM_VALUE_ORDINAL_INVALID) {
          roots[source] = root;
          members[member_count++] = source;
        }
      }
      const loom_low_placement_relation_range_t source_range =
          loom_low_placement_relation_range_for_source_value_ordinal(placement,
                                                                     ordinal);
      for (uint32_t j = 0; j < source_range.count; ++j) {
        const loom_value_ordinal_t result =
            placement
                ->relations[placement->relation_indices_by_source_ordinal
                                [source_range.start + j]]
                .result_ordinal;
        if (roots[result] == LOOM_VALUE_ORDINAL_INVALID) {
          roots[result] = root;
          members[member_count++] = result;
        }
      }
    }
  }

  // Reuse the traversal queue for component minima. A propagated affinity
  // lets the current producer reserve a later concat or its edge destination.
  // It never lets the concat reserve the producer, so the two components
  // remain distinct. Nonallocatable values contribute UINT32_MAX.
  uint32_t* starts = members;
  memset(starts, 0xFF, value_count * sizeof(*starts));
  for (loom_value_ordinal_t ordinal = 0; ordinal < value_count; ++ordinal) {
    const uint32_t start =
        unit_liveness->values[ordinal].acquisition_start_point;
    const loom_value_ordinal_t root = roots[ordinal];
    starts[root] = iree_min(starts[root], start);
    loom_low_placement_relation_t relation;
    if (concat_affinity &&
        loom_low_allocation_concat_affinity_relation_for_source(
            concat_affinity, ordinal, &relation)) {
      const loom_value_ordinal_t destination = roots[relation.result_ordinal];
      starts[destination] = iree_min(starts[destination], start);
    }
  }
  *out_components = (loom_low_allocation_active_components_t){
      .roots = roots,
      .starts = starts,
  };
  return iree_ok_status();
}

static uint32_t loom_low_allocation_active_capacity_storage_end(
    const loom_liveness_analysis_t* liveness,
    const loom_low_allocation_unit_liveness_t* unit_liveness,
    loom_value_ordinal_t ordinal, const loom_liveness_interval_t* interval) {
  const loom_low_allocation_assignment_t assignment = {
      .end_point =
          loom_low_allocation_live_range_interval_storage_end_point(interval),
      .unit_count = interval->unit_count,
      .unit_point_start =
          loom_low_allocation_unit_liveness_point_start_for_value_ordinal(
              unit_liveness, liveness, ordinal),
  };
  return loom_low_allocation_live_range_assignment_max_unit_end_point(
      unit_liveness->end_points, unit_liveness->point_count, &assignment);
}

static uint64_t loom_low_allocation_active_capacity_peak(
    const int64_t* deltas, iree_host_size_t point_count) {
  int64_t live = 0;
  int64_t peak = 0;
  for (iree_host_size_t i = 0; i < point_count; ++i) {
    live += deltas[i];
    peak = iree_max(peak, live);
  }
  return (uint64_t)peak;
}

iree_status_t loom_low_allocation_active_capacity_prefix_units(
    const loom_low_allocation_active_capacity_t* capacity,
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_liveness_analysis_t* liveness,
    const loom_low_allocation_unit_liveness_t* unit_liveness,
    const loom_low_placement_table_t* placement,
    uint16_t descriptor_reg_class_id, uint16_t addressable_unit_count,
    iree_arena_allocator_t* scratch_arena, uint16_t* out_units) {
  const iree_host_size_t point_count = capacity->program_point_count;
  const iree_arena_checkpoint_t checkpoint =
      iree_arena_checkpoint_save(scratch_arena);
  int64_t* deltas = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      scratch_arena, point_count, sizeof(*deltas), (void**)&deltas));
  memset(deltas, 0, point_count * sizeof(*deltas));
  const uint32_t storage_key =
      loom_low_reg_class_storage_key(descriptor_set, descriptor_reg_class_id);
  bool has_flexible_interval = false;
  for (loom_value_ordinal_t ordinal = 0; ordinal < liveness->value_count;
       ++ordinal) {
    const loom_liveness_interval_t* interval =
        loom_liveness_interval_for_value_ordinal(liveness, ordinal);
    if (!interval ||
        !loom_low_allocation_live_range_interval_is_allocatable(interval) ||
        loom_low_reg_class_storage_key(
            descriptor_set, interval->value_class.register_class_id) !=
            storage_key) {
      continue;
    }
    const uint16_t limit =
        placement
            ->operand_constraints_by_interval[interval - liveness->intervals]
            .addressable_unit_count;
    if (limit == 0 || limit > addressable_unit_count) {
      has_flexible_interval = true;
      continue;
    }
    const uint32_t start =
        unit_liveness->values[ordinal].acquisition_start_point;
    const uint32_t end = loom_low_allocation_active_capacity_storage_end(
        liveness, unit_liveness, ordinal, interval);
    deltas[start] += interval->unit_count;
    deltas[end] -= interval->unit_count;
  }
  const uint64_t peak =
      has_flexible_interval
          ? loom_low_allocation_active_capacity_peak(deltas, point_count)
          : 0;
  iree_arena_checkpoint_restore(&checkpoint);
  *out_units = (uint16_t)iree_min(peak, addressable_unit_count);
  return iree_ok_status();
}

static iree_status_t loom_low_allocation_active_capacity_build(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_liveness_analysis_t* liveness,
    const loom_low_allocation_unit_liveness_t* unit_liveness,
    const loom_low_placement_table_t* placement,
    const loom_low_allocation_concat_affinity_t* concat_affinity,
    iree_arena_allocator_t* arena,
    loom_low_allocation_active_capacity_t* out_capacity) {
  uint32_t last_point = 0;
  for (iree_host_size_t i = 0; i < liveness->interval_count; ++i) {
    const loom_liveness_interval_t* interval = &liveness->intervals[i];
    if (loom_low_allocation_live_range_interval_is_allocatable(interval)) {
      last_point = iree_max(
          last_point,
          loom_low_allocation_live_range_interval_storage_end_point(interval));
    }
  }
  for (iree_host_size_t i = 0; i < unit_liveness->point_count; ++i) {
    last_point = iree_max(last_point, unit_liveness->end_points[i]);
  }
  if ((uint64_t)last_point + 1 > IREE_HOST_SIZE_MAX) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "active assignment calendar exceeds host size");
  }
  const iree_host_size_t point_count = (iree_host_size_t)last_point + 1;
  loom_low_allocation_active_components_t components;
  IREE_RETURN_IF_ERROR(loom_low_allocation_active_capacity_build_components(
      placement, unit_liveness, concat_affinity, arena, &components));
  int64_t* deltas = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, point_count, sizeof(*deltas), (void**)&deltas));
  memset(deltas, 0, point_count * sizeof(*deltas));
  uint64_t total_units = 0;
  for (loom_value_ordinal_t ordinal = 0; ordinal < liveness->value_count;
       ++ordinal) {
    const loom_liveness_interval_t* interval =
        loom_liveness_interval_for_value_ordinal(liveness, ordinal);
    if (!interval ||
        !loom_low_allocation_live_range_interval_is_allocatable(interval)) {
      continue;
    }
    const loom_low_reg_class_t* reg_class =
        &descriptor_set->reg_classes[interval->value_class.register_class_id];
    const uint32_t width =
        loom_low_reg_class_uses_explicit_physical_registers(reg_class)
            ? reg_class->storage.explicit_registers.atomic_unit_count
            : 1;
    const uint64_t units = (uint64_t)interval->unit_count * width;
    if (units > INT64_MAX - total_units) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "active assignment unit bound exceeds 64 bits");
    }
    total_units += units;
    const uint32_t start =
        components.roots
            ? components.starts[components.roots[ordinal]]
            : unit_liveness->values[ordinal].acquisition_start_point;
    const uint32_t end = loom_low_allocation_active_capacity_storage_end(
        liveness, unit_liveness, ordinal, interval);
    deltas[start] += (int64_t)units;
    deltas[end] -= (int64_t)units;
  }
  const uint64_t peak_units =
      loom_low_allocation_active_capacity_peak(deltas, point_count);
  if (peak_units > IREE_HOST_SIZE_MAX) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "active assignment unit bound exceeds host size");
  }
  *out_capacity = (loom_low_allocation_active_capacity_t){
      .program_point_count = point_count,
      .unit_count = (iree_host_size_t)peak_units,
  };
  return iree_ok_status();
}

iree_status_t loom_low_allocation_active_capacity_calculate(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_liveness_analysis_t* liveness,
    const loom_low_allocation_unit_liveness_t* unit_liveness,
    const loom_low_placement_table_t* placement,
    const loom_low_allocation_concat_affinity_t* concat_affinity,
    iree_arena_block_pool_t* block_pool,
    loom_low_allocation_active_capacity_t* out_capacity) {
  *out_capacity = (loom_low_allocation_active_capacity_t){0};
  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(block_pool, &scratch_arena);
  iree_status_t status = loom_low_allocation_active_capacity_build(
      descriptor_set, liveness, unit_liveness, placement, concat_affinity,
      &scratch_arena, out_capacity);
  iree_arena_deinitialize(&scratch_arena);
  return status;
}
