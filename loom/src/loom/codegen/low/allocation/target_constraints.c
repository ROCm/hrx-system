// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation/target_constraints.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#include "loom/codegen/low/allocation/live_range.h"
#include "loom/codegen/low/allocation/storage.h"
#include "loom/codegen/low/diagnostics.h"
#include "loom/codegen/low/function.h"
#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/ir/module.h"
#include "loom/ops/low/ops.h"

struct loom_low_allocation_reserved_range_index_entry_t {
  // Location kind and target storage identity, ordered lexicographically.
  uint64_t storage_space;
  // First reserved linear location.
  uint32_t location_base;
  // Number of consecutive reserved linear locations.
  uint32_t location_count;
};

static uint64_t loom_low_allocation_reserved_range_storage_space(
    const loom_low_descriptor_set_t* descriptor_set, uint16_t reg_class_id,
    loom_low_allocation_location_kind_t location_kind) {
  return ((uint64_t)location_kind << 32) |
         loom_low_reg_class_storage_key(descriptor_set, reg_class_id);
}

static int loom_low_allocation_reserved_range_index_compare(const void* lhs,
                                                            const void* rhs) {
  const loom_low_allocation_reserved_range_index_entry_t* lhs_entry =
      (const loom_low_allocation_reserved_range_index_entry_t*)lhs;
  const loom_low_allocation_reserved_range_index_entry_t* rhs_entry =
      (const loom_low_allocation_reserved_range_index_entry_t*)rhs;
  if (lhs_entry->storage_space != rhs_entry->storage_space) {
    return lhs_entry->storage_space < rhs_entry->storage_space ? -1 : 1;
  }
  if (lhs_entry->location_base != rhs_entry->location_base) {
    return lhs_entry->location_base < rhs_entry->location_base ? -1 : 1;
  }
  return 0;
}

// Returns the first entry lexicographically greater than or equal to
// (storage_space, location_base), or strictly greater when |upper| is true.
static uint32_t loom_low_allocation_reserved_range_index_bound(
    const loom_low_allocation_target_constraints_t* constraints,
    uint64_t storage_space, uint32_t location_base, bool upper) {
  uint32_t begin = 0;
  uint32_t end = (uint32_t)constraints->reserved_range_count;
  while (begin < end) {
    const uint32_t middle = begin + (end - begin) / 2u;
    const loom_low_allocation_reserved_range_index_entry_t* entry =
        &constraints->reserved_range_index[middle];
    const bool entry_is_before =
        entry->storage_space < storage_space ||
        (entry->storage_space == storage_space &&
         (entry->location_base < location_base ||
          (upper && entry->location_base == location_base)));
    if (entry_is_before) {
      begin = middle + 1u;
    } else {
      end = middle;
    }
  }
  return begin;
}

static const loom_low_reg_class_t*
loom_low_allocation_target_constraints_reg_class_at(
    const loom_low_descriptor_set_t* descriptor_set, uint16_t reg_class_id) {
  IREE_ASSERT(descriptor_set != NULL);
  IREE_ASSERT(reg_class_id != LOOM_LOW_REG_CLASS_NONE &&
              reg_class_id < descriptor_set->reg_class_count);
  return &descriptor_set->reg_classes[reg_class_id];
}

// Returns true when two register classes consume one allocation-budget bank.
// Linear aliases identify their shared bank through the storage key. Explicit
// classes share a descriptor-wide atomic-unit namespace for overlap checks but
// retain authored target-bank identities for independent allocation budgets.
static bool loom_low_allocation_target_constraints_budget_classes_share(
    const loom_low_descriptor_set_t* descriptor_set, uint16_t lhs_reg_class_id,
    uint16_t rhs_reg_class_id) {
  const loom_low_reg_class_t* lhs =
      loom_low_allocation_target_constraints_reg_class_at(descriptor_set,
                                                          lhs_reg_class_id);
  const loom_low_reg_class_t* rhs =
      loom_low_allocation_target_constraints_reg_class_at(descriptor_set,
                                                          rhs_reg_class_id);
  const bool lhs_is_explicit =
      loom_low_reg_class_uses_explicit_physical_registers(lhs);
  const bool rhs_is_explicit =
      loom_low_reg_class_uses_explicit_physical_registers(rhs);
  if (lhs_is_explicit || rhs_is_explicit) {
    return lhs_is_explicit && rhs_is_explicit &&
           lhs->target_bank_id == rhs->target_bank_id;
  }
  return loom_low_allocation_storage_reg_classes_share(
      descriptor_set, lhs_reg_class_id, rhs_reg_class_id);
}

static bool loom_low_allocation_target_constraints_lookup_budget(
    const loom_low_allocation_target_constraints_t* constraints,
    uint16_t reg_class_id, uint32_t* out_max_units) {
  const loom_low_descriptor_set_t* descriptor_set =
      constraints->target->descriptor_set;
  for (iree_host_size_t i = 0; i < constraints->budget_count; ++i) {
    const loom_low_allocation_resolved_budget_t* budget =
        &constraints->budgets[i];
    if (!loom_low_allocation_target_constraints_budget_classes_share(
            descriptor_set, budget->descriptor_reg_class_id, reg_class_id)) {
      continue;
    }
    *out_max_units = budget->max_units;
    return true;
  }
  return false;
}

static iree_string_view_t loom_low_allocation_target_constraints_reg_class_name(
    const loom_low_allocation_target_constraints_t* constraints,
    uint16_t reg_class_id) {
  const loom_low_descriptor_set_t* descriptor_set =
      constraints->target->descriptor_set;
  if (reg_class_id == LOOM_LOW_REG_CLASS_NONE ||
      reg_class_id >= descriptor_set->reg_class_count) {
    return IREE_SV("<unknown>");
  }
  const loom_low_reg_class_t* reg_class =
      loom_low_allocation_target_constraints_reg_class_at(descriptor_set,
                                                          reg_class_id);
  return loom_low_descriptor_set_string(descriptor_set,
                                        reg_class->name_string_ref);
}

static iree_status_t loom_low_allocation_target_constraints_emit(
    loom_low_allocation_target_constraints_t* constraints, const loom_op_t* op,
    const loom_error_def_t* error, const loom_diagnostic_param_t* params,
    iree_host_size_t param_count) {
  const loom_diagnostic_emission_t emission = {
      .op = op ? op : constraints->function_op,
      .error = error,
      .params = params,
      .param_count = param_count,
  };
  IREE_RETURN_IF_ERROR(iree_diagnostic_emit(constraints->emitter, &emission));
  ++constraints->error_count;
  return iree_ok_status();
}

static iree_status_t loom_low_allocation_target_constraints_emit_unknown_budget(
    loom_low_allocation_target_constraints_t* constraints,
    iree_string_view_t register_class) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_export_name(constraints->target)),
      loom_param_string(loom_low_diagnostic_config_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_function_name(
          constraints->module, constraints->function_op)),
      loom_param_string(register_class),
      loom_param_string(constraints->target->descriptor_set_key),
  };
  return loom_low_allocation_target_constraints_emit(
      constraints, constraints->function_op, LOOM_ERR_BACKEND_023, params,
      IREE_ARRAYSIZE(params));
}

static iree_status_t
loom_low_allocation_target_constraints_emit_duplicate_budget(
    loom_low_allocation_target_constraints_t* constraints,
    iree_string_view_t register_class, uint16_t existing_reg_class_id) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_export_name(constraints->target)),
      loom_param_string(loom_low_diagnostic_config_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_function_name(
          constraints->module, constraints->function_op)),
      loom_param_string(register_class),
      loom_param_string(loom_low_allocation_target_constraints_reg_class_name(
          constraints, existing_reg_class_id)),
  };
  return loom_low_allocation_target_constraints_emit(
      constraints, constraints->function_op, LOOM_ERR_BACKEND_024, params,
      IREE_ARRAYSIZE(params));
}

iree_status_t loom_low_allocation_target_constraints_resolve_reg_class(
    const loom_low_allocation_target_constraints_t* constraints,
    loom_liveness_value_class_t value_class, uint16_t* out_reg_class_id,
    const loom_low_reg_class_t** out_reg_class) {
  IREE_ASSERT_ARGUMENT(constraints);
  if (out_reg_class_id) {
    *out_reg_class_id = LOOM_LOW_REG_CLASS_NONE;
  }
  if (out_reg_class) {
    *out_reg_class = NULL;
  }
  const loom_low_resolved_target_t* target = constraints->target;
  if (value_class.type_kind != LOOM_TYPE_REGISTER ||
      value_class.register_descriptor_set_stable_id !=
          target->descriptor_set->stable_id ||
      value_class.register_class_id >=
          target->descriptor_set->reg_class_count) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "low allocation value class is not defined by descriptor set '%.*s'",
        (int)target->descriptor_set_key.size, target->descriptor_set_key.data);
  }
  uint16_t reg_class_id = value_class.register_class_id;
  const loom_low_reg_class_t* reg_class =
      &target->descriptor_set->reg_classes[reg_class_id];
  if (out_reg_class_id) {
    *out_reg_class_id = reg_class_id;
  }
  if (out_reg_class) {
    *out_reg_class = reg_class;
  }
  return iree_ok_status();
}

static loom_low_allocation_class_capacity_t
loom_low_allocation_target_constraints_valid_reg_class_capacity(
    const loom_low_allocation_target_constraints_t* constraints,
    uint16_t reg_class_id) {
  const loom_low_descriptor_set_t* descriptor_set =
      constraints->target->descriptor_set;
  IREE_ASSERT_NE(reg_class_id, LOOM_LOW_REG_CLASS_NONE);
  IREE_ASSERT_LT(reg_class_id, descriptor_set->reg_class_count);
  const loom_low_reg_class_t* reg_class =
      loom_low_allocation_target_constraints_reg_class_at(descriptor_set,
                                                          reg_class_id);

  uint32_t budget_units = 0;
  const bool has_budget = loom_low_allocation_target_constraints_lookup_budget(
      constraints, reg_class_id, &budget_units);
  const bool has_allocatable_count = reg_class->allocatable_count != 0;
  uint32_t max_units = UINT32_MAX;
  bool is_bounded = false;
  if (has_budget && has_allocatable_count) {
    max_units = budget_units < reg_class->allocatable_count
                    ? budget_units
                    : reg_class->allocatable_count;
    is_bounded = true;
  } else if (has_budget) {
    max_units = budget_units;
    is_bounded = true;
  } else if (has_allocatable_count) {
    max_units = reg_class->allocatable_count;
    is_bounded = true;
  }

  const bool is_spillable =
      !loom_low_allocation_requires_register_class(constraints, reg_class);
  return (loom_low_allocation_class_capacity_t){
      .descriptor_reg_class_id = reg_class_id,
      .location_kind =
          loom_low_allocation_storage_reg_class_location_kind(reg_class),
      .max_units = max_units,
      .spill_unit_bits = reg_class->spill_unit_bits,
      .spill_slot_space =
          (loom_low_spill_slot_space_t)reg_class->spill_slot_space,
      .is_spillable = is_spillable,
      .is_bounded = is_bounded,
  };
}

iree_status_t loom_low_allocation_target_constraints_reg_class_capacity(
    const loom_low_allocation_target_constraints_t* constraints,
    uint16_t reg_class_id, loom_low_allocation_class_capacity_t* out_capacity) {
  IREE_ASSERT_ARGUMENT(constraints);
  IREE_ASSERT_ARGUMENT(out_capacity);
  const loom_low_descriptor_set_t* descriptor_set =
      constraints->target->descriptor_set;
  if (reg_class_id == LOOM_LOW_REG_CLASS_NONE ||
      reg_class_id >= descriptor_set->reg_class_count) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "low allocation cannot resolve invalid register class %" PRIu16,
        reg_class_id);
  }
  *out_capacity =
      loom_low_allocation_target_constraints_valid_reg_class_capacity(
          constraints, reg_class_id);
  return iree_ok_status();
}

typedef struct loom_low_allocation_unavailable_range_query_t {
  // Static reservations in assignment coordinates.
  const loom_low_allocation_target_constraints_t* constraints;
  // Common transport and callee-specific physical writes.
  loom_low_call_clobber_list_t clobber_lists[2];
} loom_low_allocation_unavailable_range_query_t;

static bool loom_low_allocation_call_clobbers_register(
    const loom_low_allocation_unavailable_range_query_t* query,
    uint16_t register_id) {
  const loom_low_descriptor_set_t* descriptor_set =
      query->constraints->target->descriptor_set;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(query->clobber_lists); ++i) {
    const loom_low_call_clobber_list_t clobbers = query->clobber_lists[i];
    for (iree_host_size_t j = 0; j < clobbers.count; ++j) {
      const loom_low_call_clobber_t* clobber = &clobbers.values[j];
      if (clobber->count != 0 &&
          loom_low_reg_class_uses_explicit_physical_registers(
              &descriptor_set->reg_classes[clobber->register_class]) &&
          loom_low_physical_registers_overlap(descriptor_set, register_id,
                                              clobber->location)) {
        return true;
      }
    }
  }
  return false;
}

typedef struct loom_low_allocation_linear_range_stream_t {
  // Next row in this ordered source.
  iree_host_size_t index;
  // Exclusive source bound.
  iree_host_size_t end;
  // Current clipped interval.
  uint64_t start;
  uint64_t range_end;
  // Whether the current interval is populated.
  bool has_range;
} loom_low_allocation_linear_range_stream_t;

static void loom_low_allocation_linear_reserved_range_advance(
    const loom_low_allocation_target_constraints_t* constraints, uint32_t limit,
    loom_low_allocation_linear_range_stream_t* stream) {
  stream->has_range = false;
  if (stream->index >= stream->end) {
    return;
  }
  const loom_low_allocation_reserved_range_index_entry_t* range =
      &constraints->reserved_range_index[stream->index++];
  if (range->location_base >= limit) {
    stream->index = stream->end;
    return;
  }
  stream->start = range->location_base;
  stream->range_end = iree_min(
      (uint64_t)range->location_base + range->location_count, (uint64_t)limit);
  stream->has_range = stream->start < stream->range_end;
}

static void loom_low_allocation_linear_clobber_range_advance(
    const loom_low_descriptor_set_t* descriptor_set,
    loom_low_call_clobber_list_t clobbers, uint64_t storage_space,
    uint32_t limit, loom_low_allocation_linear_range_stream_t* stream) {
  stream->has_range = false;
  while (stream->index < stream->end) {
    const loom_low_call_clobber_t* clobber = &clobbers.values[stream->index++];
    IREE_ASSERT_LT(clobber->register_class, descriptor_set->reg_class_count);
    const loom_low_reg_class_t* reg_class =
        &descriptor_set->reg_classes[clobber->register_class];
    const uint64_t clobber_storage_space =
        loom_low_allocation_reserved_range_storage_space(
            descriptor_set, clobber->register_class,
            loom_low_allocation_storage_reg_class_location_kind(reg_class));
    if (clobber_storage_space < storage_space || clobber->count == 0) {
      continue;
    }
    if (clobber_storage_space > storage_space || clobber->location >= limit) {
      stream->index = stream->end;
      return;
    }
    stream->start = clobber->location;
    stream->range_end =
        iree_min((uint64_t)clobber->location + clobber->count, (uint64_t)limit);
    stream->has_range = stream->start < stream->range_end;
    if (stream->has_range) {
      return;
    }
  }
}

static uint32_t loom_low_allocation_unavailable_linear_unit_count(
    const loom_low_allocation_unavailable_range_query_t* query,
    uint16_t reg_class_id, loom_low_allocation_location_kind_t location_kind,
    uint32_t limit) {
  const loom_low_allocation_target_constraints_t* constraints =
      query->constraints;
  const loom_low_descriptor_set_t* descriptor_set =
      constraints->target->descriptor_set;
  const uint64_t storage_space =
      loom_low_allocation_reserved_range_storage_space(
          descriptor_set, reg_class_id, location_kind);
  const uint32_t reserved_begin =
      loom_low_allocation_reserved_range_index_bound(
          constraints, storage_space, /*location_base=*/0, /*upper=*/false);
  const uint32_t reserved_end = loom_low_allocation_reserved_range_index_bound(
      constraints, storage_space, UINT32_MAX, /*upper=*/true);
  loom_low_allocation_linear_range_stream_t streams[] = {
      {.index = reserved_begin, .end = reserved_end},
      {.end = query->clobber_lists[0].count},
      {.end = query->clobber_lists[1].count},
  };
  loom_low_allocation_linear_reserved_range_advance(constraints, limit,
                                                    &streams[0]);
  for (iree_host_size_t i = 1; i < IREE_ARRAYSIZE(streams); ++i) {
    loom_low_allocation_linear_clobber_range_advance(
        descriptor_set, query->clobber_lists[i - 1], storage_space, limit,
        &streams[i]);
  }

  uint64_t union_start = 0;
  uint64_t union_end = 0;
  uint64_t unavailable_unit_count = 0;
  while (true) {
    iree_host_size_t selected = IREE_ARRAYSIZE(streams);
    for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(streams); ++i) {
      if (streams[i].has_range &&
          (selected == IREE_ARRAYSIZE(streams) ||
           streams[i].start < streams[selected].start)) {
        selected = i;
      }
    }
    if (selected == IREE_ARRAYSIZE(streams)) {
      break;
    }

    const uint64_t range_start = streams[selected].start;
    const uint64_t range_end = streams[selected].range_end;
    if (range_start > union_end) {
      unavailable_unit_count += union_end - union_start;
      union_start = range_start;
      union_end = range_end;
    } else {
      union_end = iree_max(union_end, range_end);
    }
    if (selected == 0) {
      loom_low_allocation_linear_reserved_range_advance(constraints, limit,
                                                        &streams[0]);
    } else {
      loom_low_allocation_linear_clobber_range_advance(
          descriptor_set, query->clobber_lists[selected - 1], storage_space,
          limit, &streams[selected]);
    }
  }
  unavailable_unit_count += union_end - union_start;
  IREE_ASSERT_LE(unavailable_unit_count, limit);
  return (uint32_t)unavailable_unit_count;
}

static uint32_t
loom_low_allocation_target_constraints_reg_class_available_unit_capacity(
    const loom_low_allocation_target_constraints_t* constraints,
    uint16_t reg_class_id, loom_low_call_clobber_list_t common_clobbers,
    loom_low_call_clobber_list_t callee_clobbers) {
  IREE_ASSERT_ARGUMENT(constraints);
  const loom_low_descriptor_set_t* descriptor_set =
      constraints->target->descriptor_set;
  IREE_ASSERT_NE(reg_class_id, LOOM_LOW_REG_CLASS_NONE);
  IREE_ASSERT_LT(reg_class_id, descriptor_set->reg_class_count);
  const loom_low_allocation_class_capacity_t capacity =
      loom_low_allocation_target_constraints_valid_reg_class_capacity(
          constraints, reg_class_id);
  if (!capacity.is_bounded || capacity.max_units == 0) {
    return capacity.is_bounded ? capacity.max_units : UINT32_MAX;
  }

  if (constraints->reserved_range_count == 0 && common_clobbers.count == 0 &&
      callee_clobbers.count == 0) {
    return capacity.max_units;
  }
  const loom_low_allocation_unavailable_range_query_t unavailable_ranges = {
      .constraints = constraints,
      .clobber_lists = {common_clobbers, callee_clobbers},
  };

  const loom_low_reg_class_t* reg_class =
      &descriptor_set->reg_classes[reg_class_id];
  if (loom_low_reg_class_uses_explicit_physical_registers(reg_class)) {
    uint32_t available_unit_count = 0;
    // A unit budget admits a prefix of class ordinals. Reservations use
    // assignment bases while explicit call clobbers name register views.
    for (uint16_t i = 0; i < capacity.max_units; ++i) {
      const loom_low_physical_candidate_t candidate =
          loom_low_physical_candidate(descriptor_set, reg_class_id, i);
      if (loom_low_allocation_target_constraints_reserved_range_conflicts(
              constraints, reg_class_id, capacity.location_kind,
              candidate.location_base, 1) ||
          loom_low_allocation_call_clobbers_register(&unavailable_ranges,
                                                     candidate.register_id)) {
        continue;
      }
      ++available_unit_count;
    }
    return available_unit_count;
  }

  // Linear storage ranges can overlap across aliases and between static and
  // call constraints. Count their union without walking the capacity itself;
  // test budgets may deliberately use very large linear namespaces.
  const uint32_t unavailable_unit_count =
      loom_low_allocation_unavailable_linear_unit_count(
          &unavailable_ranges, reg_class_id, capacity.location_kind,
          capacity.max_units);
  return capacity.max_units - unavailable_unit_count;
}

uint32_t
loom_low_allocation_target_constraints_reg_class_schedulable_unit_capacity(
    const loom_low_allocation_target_constraints_t* constraints,
    uint16_t reg_class_id) {
  return loom_low_allocation_target_constraints_reg_class_available_unit_capacity(
      constraints, reg_class_id, (loom_low_call_clobber_list_t){0},
      (loom_low_call_clobber_list_t){0});
}

uint32_t
loom_low_allocation_target_constraints_reg_class_call_preserved_unit_capacity(
    const loom_low_allocation_target_constraints_t* constraints,
    uint16_t reg_class_id, loom_low_call_clobber_list_t common_clobbers,
    loom_low_call_clobber_list_t callee_clobbers) {
  return loom_low_allocation_target_constraints_reg_class_available_unit_capacity(
      constraints, reg_class_id, common_clobbers, callee_clobbers);
}

iree_status_t loom_low_allocation_target_constraints_class_capacity(
    const loom_low_allocation_target_constraints_t* constraints,
    loom_liveness_value_class_t value_class,
    loom_low_allocation_class_capacity_t* out_capacity) {
  uint16_t reg_class_id = LOOM_LOW_REG_CLASS_NONE;
  IREE_RETURN_IF_ERROR(loom_low_allocation_target_constraints_resolve_reg_class(
      constraints, value_class, &reg_class_id, NULL));
  return loom_low_allocation_target_constraints_reg_class_capacity(
      constraints, reg_class_id, out_capacity);
}

iree_status_t loom_low_allocation_target_constraints_interval_capacity(
    const loom_low_allocation_target_constraints_t* constraints,
    const loom_liveness_analysis_t* liveness,
    const loom_low_placement_table_t* placement,
    const loom_liveness_interval_t* interval,
    loom_low_allocation_class_capacity_t* out_capacity) {
  IREE_RETURN_IF_ERROR(loom_low_allocation_target_constraints_class_capacity(
      constraints, interval->value_class, out_capacity));
  if (placement->operand_constraints_by_interval != NULL) {
    const uint16_t addressable_unit_count =
        placement
            ->operand_constraints_by_interval[interval - liveness->intervals]
            .addressable_unit_count;
    if (addressable_unit_count != 0 &&
        (!out_capacity->is_bounded ||
         out_capacity->max_units > addressable_unit_count)) {
      out_capacity->max_units = addressable_unit_count;
      out_capacity->is_bounded = true;
      out_capacity->is_operand_limited = true;
    }
  }
  return iree_ok_status();
}

void loom_low_allocation_register_prefix_record_miss(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_class_capacity_t* capacity,
    loom_low_allocation_register_prefix_t* prefix) {
  if (prefix->descriptor_reg_class_id == LOOM_LOW_REG_CLASS_NONE) {
    return;
  }
  const uint16_t class_id = capacity->descriptor_reg_class_id;
  const loom_low_reg_class_t* reg_class =
      &descriptor_set->reg_classes[class_id];
  if (!capacity->is_operand_limited ||
      capacity->location_kind !=
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER ||
      loom_low_reg_class_uses_explicit_physical_registers(reg_class) ||
      (prefix->unit_count &&
       (prefix->unit_count != capacity->max_units ||
        !loom_low_allocation_storage_reg_classes_share(
            descriptor_set, prefix->descriptor_reg_class_id, class_id)))) {
    *prefix = (loom_low_allocation_register_prefix_t){
        .descriptor_reg_class_id = LOOM_LOW_REG_CLASS_NONE};
    return;
  }
  if (!prefix->unit_count) {
    prefix->descriptor_reg_class_id = class_id;
    prefix->unit_count = (uint16_t)capacity->max_units;
  }
}

static iree_status_t loom_low_allocation_target_constraints_resolve_budgets(
    loom_low_allocation_target_constraints_t* constraints,
    const loom_low_allocation_budget_t* budgets, iree_host_size_t budget_count,
    iree_arena_allocator_t* arena) {
  if (budget_count == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, budget_count, sizeof(*constraints->budgets),
      (void**)&constraints->budgets));
  const loom_low_descriptor_set_t* descriptor_set =
      constraints->target->descriptor_set;
  for (iree_host_size_t i = 0; i < budget_count; ++i) {
    const loom_low_allocation_budget_t* budget = &budgets[i];
    uint16_t reg_class_id = LOOM_LOW_REG_CLASS_NONE;
    bool found_reg_class = loom_low_descriptor_set_lookup_register_class(
        descriptor_set, budget->register_class, &reg_class_id, NULL);
    if (!found_reg_class) {
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_target_constraints_emit_unknown_budget(
              constraints, budget->register_class));
      continue;
    }
    for (iree_host_size_t j = 0; j < constraints->budget_count; ++j) {
      if (!loom_low_allocation_target_constraints_budget_classes_share(
              descriptor_set, constraints->budgets[j].descriptor_reg_class_id,
              reg_class_id)) {
        continue;
      }
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_target_constraints_emit_duplicate_budget(
              constraints, budget->register_class,
              constraints->budgets[j].descriptor_reg_class_id));
      reg_class_id = LOOM_LOW_REG_CLASS_NONE;
      break;
    }
    if (reg_class_id == LOOM_LOW_REG_CLASS_NONE) {
      continue;
    }
    constraints->budgets[constraints->budget_count++] =
        (loom_low_allocation_resolved_budget_t){
            .descriptor_reg_class_id = reg_class_id,
            .max_units = budget->max_units,
        };
  }
  return iree_ok_status();
}

static iree_status_t
loom_low_allocation_target_constraints_emit_unsupported_location_kind(
    loom_low_allocation_target_constraints_t* constraints,
    loom_low_allocation_location_kind_t location_kind,
    iree_string_view_t request_kind, const loom_op_t* diagnostic_op) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_export_name(constraints->target)),
      loom_param_string(loom_low_diagnostic_config_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_function_name(
          constraints->module, constraints->function_op)),
      loom_param_string(request_kind),
      loom_param_string(loom_low_allocation_location_kind_name(location_kind)),
  };
  return loom_low_allocation_target_constraints_emit(
      constraints, diagnostic_op, LOOM_ERR_BACKEND_027, params,
      IREE_ARRAYSIZE(params));
}

static iree_status_t
loom_low_allocation_target_constraints_emit_empty_location_range(
    loom_low_allocation_target_constraints_t* constraints,
    loom_low_allocation_location_kind_t location_kind, uint32_t location_base,
    iree_string_view_t request_kind, const loom_op_t* diagnostic_op) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_export_name(constraints->target)),
      loom_param_string(loom_low_diagnostic_config_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_function_name(
          constraints->module, constraints->function_op)),
      loom_param_string(request_kind),
      loom_param_string(loom_low_allocation_location_kind_name(location_kind)),
      loom_param_u32(location_base),
  };
  return loom_low_allocation_target_constraints_emit(
      constraints, diagnostic_op, LOOM_ERR_BACKEND_028, params,
      IREE_ARRAYSIZE(params));
}

static iree_status_t
loom_low_allocation_target_constraints_emit_location_range_overflow(
    loom_low_allocation_target_constraints_t* constraints,
    loom_low_allocation_location_kind_t location_kind, uint32_t location_base,
    uint32_t location_count, uint64_t location_end,
    iree_string_view_t request_kind, const loom_op_t* diagnostic_op) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_export_name(constraints->target)),
      loom_param_string(loom_low_diagnostic_config_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_function_name(
          constraints->module, constraints->function_op)),
      loom_param_string(request_kind),
      loom_param_string(loom_low_allocation_location_kind_name(location_kind)),
      loom_param_u32(location_base),
      loom_param_u32(location_count),
      loom_param_u64(location_end),
  };
  return loom_low_allocation_target_constraints_emit(
      constraints, diagnostic_op, LOOM_ERR_BACKEND_029, params,
      IREE_ARRAYSIZE(params));
}

static iree_status_t loom_low_allocation_target_constraints_validate_range(
    loom_low_allocation_target_constraints_t* constraints,
    loom_low_allocation_location_kind_t location_kind, uint32_t location_base,
    uint32_t location_count, iree_string_view_t request_kind,
    const loom_op_t* diagnostic_op, bool* out_valid) {
  *out_valid = false;
  if (!loom_low_allocation_location_kind_is_register_like(location_kind)) {
    return loom_low_allocation_target_constraints_emit_unsupported_location_kind(
        constraints, location_kind, request_kind, diagnostic_op);
  }
  if (location_count == 0) {
    return loom_low_allocation_target_constraints_emit_empty_location_range(
        constraints, location_kind, location_base, request_kind, diagnostic_op);
  }
  const uint64_t location_end = (uint64_t)location_base + location_count;
  if (location_end > UINT32_MAX) {
    return loom_low_allocation_target_constraints_emit_location_range_overflow(
        constraints, location_kind, location_base, location_count, location_end,
        request_kind, diagnostic_op);
  }
  *out_valid = true;
  return iree_ok_status();
}

bool loom_low_allocation_target_constraints_location_range_fits_capacity(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_class_capacity_t* capacity,
    loom_low_allocation_location_kind_t location_kind, uint32_t location_base,
    uint32_t location_count) {
  IREE_ASSERT_ARGUMENT(descriptor_set);
  IREE_ASSERT_ARGUMENT(capacity);
  if (location_kind != capacity->location_kind || location_count == 0 ||
      (uint64_t)location_base + location_count > UINT32_MAX) {
    return false;
  }
  const loom_low_reg_class_t* reg_class =
      &descriptor_set->reg_classes[capacity->descriptor_reg_class_id];
  if (loom_low_reg_class_uses_explicit_physical_registers(reg_class)) {
    uint32_t pressure_extent = 0;
    return loom_low_allocation_storage_explicit_physical_location(
               descriptor_set, capacity->descriptor_reg_class_id, location_base,
               location_count, /*out_first_candidate_ordinal=*/NULL,
               &pressure_extent) &&
           (!capacity->is_bounded || pressure_extent <= capacity->max_units);
  }
  return !capacity->is_bounded ||
         (uint64_t)location_base + location_count <= capacity->max_units;
}

static iree_status_t
loom_low_allocation_target_constraints_emit_capacity_failure(
    loom_low_allocation_target_constraints_t* constraints, const loom_op_t* op,
    uint16_t reg_class_id, iree_string_view_t request_kind,
    uint32_t location_base, uint32_t location_count, uint64_t location_end,
    uint32_t max_units) {
  const loom_low_descriptor_set_t* descriptor_set =
      constraints->target->descriptor_set;
  const loom_low_reg_class_t* reg_class =
      loom_low_allocation_target_constraints_reg_class_at(descriptor_set,
                                                          reg_class_id);
  const iree_string_view_t register_class = loom_low_descriptor_set_string(
      descriptor_set, reg_class->name_string_ref);
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_export_name(constraints->target)),
      loom_param_string(loom_low_diagnostic_config_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_function_name(
          constraints->module, constraints->function_op)),
      loom_param_string(request_kind),
      loom_param_string(register_class),
      loom_param_u32(location_base),
      loom_param_u32(location_count),
      loom_param_u64(location_end),
      loom_param_u32(max_units),
  };
  const loom_diagnostic_emission_t emission = {
      .op = op ? op : constraints->function_op,
      .error = LOOM_ERR_BACKEND_022,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params),
  };
  IREE_RETURN_IF_ERROR(iree_diagnostic_emit(constraints->emitter, &emission));
  ++constraints->error_count;
  return iree_ok_status();
}

static iree_status_t
loom_low_allocation_target_constraints_emit_location_kind_mismatch(
    loom_low_allocation_target_constraints_t* constraints, const loom_op_t* op,
    uint16_t reg_class_id, iree_string_view_t request_kind,
    loom_low_allocation_location_kind_t location_kind,
    loom_low_allocation_location_kind_t expected_location_kind) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_export_name(constraints->target)),
      loom_param_string(loom_low_diagnostic_config_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_function_name(
          constraints->module, constraints->function_op)),
      loom_param_string(request_kind),
      loom_param_string(loom_low_allocation_target_constraints_reg_class_name(
          constraints, reg_class_id)),
      loom_param_string(loom_low_allocation_location_kind_name(location_kind)),
      loom_param_string(
          loom_low_allocation_location_kind_name(expected_location_kind)),
  };
  return loom_low_allocation_target_constraints_emit(
      constraints, op, LOOM_ERR_BACKEND_030, params, IREE_ARRAYSIZE(params));
}

iree_status_t
loom_low_allocation_target_constraints_validate_register_location_capacity(
    loom_low_allocation_target_constraints_t* constraints,
    uint16_t reg_class_id, loom_low_allocation_location_kind_t location_kind,
    uint32_t location_base, uint32_t location_count, iree_string_view_t subject,
    const loom_op_t* diagnostic_op, bool* out_valid) {
  IREE_ASSERT_ARGUMENT(constraints);
  IREE_ASSERT_ARGUMENT(out_valid);
  *out_valid = false;
  bool valid_range = false;
  IREE_RETURN_IF_ERROR(loom_low_allocation_target_constraints_validate_range(
      constraints, location_kind, location_base, location_count, subject,
      diagnostic_op, &valid_range));
  if (!valid_range) {
    return iree_ok_status();
  }

  loom_low_allocation_class_capacity_t capacity = {0};
  IREE_RETURN_IF_ERROR(
      loom_low_allocation_target_constraints_reg_class_capacity(
          constraints, reg_class_id, &capacity));
  if (location_kind != capacity.location_kind) {
    return loom_low_allocation_target_constraints_emit_location_kind_mismatch(
        constraints, diagnostic_op, reg_class_id, subject, location_kind,
        capacity.location_kind);
  }
  const uint64_t location_end = (uint64_t)location_base + location_count;
  const loom_low_reg_class_t* reg_class =
      loom_low_allocation_target_constraints_reg_class_at(
          constraints->target->descriptor_set, reg_class_id);
  if (loom_low_reg_class_uses_explicit_physical_registers(reg_class)) {
    uint32_t pressure_extent = 0;
    if (!loom_low_allocation_storage_explicit_physical_location(
            constraints->target->descriptor_set, reg_class_id, location_base,
            location_count, /*out_first_candidate_ordinal=*/NULL,
            &pressure_extent) ||
        (capacity.is_bounded && pressure_extent > capacity.max_units)) {
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_target_constraints_emit_capacity_failure(
              constraints, diagnostic_op, reg_class_id, subject, location_base,
              location_count, location_end, capacity.max_units));
      return iree_ok_status();
    }
    *out_valid = true;
    return iree_ok_status();
  }
  const bool fits_fixed_location_window =
      loom_low_reg_class_fixed_location_range_contains(reg_class, location_base,
                                                       location_count);
  if (capacity.is_bounded && location_end > capacity.max_units &&
      !fits_fixed_location_window) {
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_target_constraints_emit_capacity_failure(
            constraints, diagnostic_op, reg_class_id, subject, location_base,
            location_count, location_end, capacity.max_units));
    return iree_ok_status();
  }
  *out_valid = true;
  return iree_ok_status();
}

static iree_status_t
loom_low_allocation_target_constraints_emit_missing_reserved_range_class(
    loom_low_allocation_target_constraints_t* constraints,
    iree_host_size_t reserved_range_index) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_export_name(constraints->target)),
      loom_param_string(loom_low_diagnostic_config_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_function_name(
          constraints->module, constraints->function_op)),
      loom_param_u64(reserved_range_index),
  };
  return loom_low_allocation_target_constraints_emit(
      constraints, constraints->function_op, LOOM_ERR_BACKEND_025, params,
      IREE_ARRAYSIZE(params));
}

static iree_status_t
loom_low_allocation_target_constraints_emit_unknown_reserved_range_class(
    loom_low_allocation_target_constraints_t* constraints,
    iree_host_size_t reserved_range_index, iree_string_view_t register_class) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_export_name(constraints->target)),
      loom_param_string(loom_low_diagnostic_config_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_function_name(
          constraints->module, constraints->function_op)),
      loom_param_u64(reserved_range_index),
      loom_param_string(register_class),
      loom_param_string(constraints->target->descriptor_set_key),
  };
  return loom_low_allocation_target_constraints_emit(
      constraints, constraints->function_op, LOOM_ERR_BACKEND_026, params,
      IREE_ARRAYSIZE(params));
}

static iree_status_t
loom_low_allocation_target_constraints_emit_reserved_range_overlap(
    loom_low_allocation_target_constraints_t* constraints,
    iree_host_size_t reserved_range_index,
    const loom_low_allocation_reserved_range_t* reserved_range,
    iree_host_size_t existing_reserved_range_index,
    const loom_low_allocation_resolved_reserved_range_t* existing,
    uint16_t reg_class_id) {
  const uint64_t location_end =
      (uint64_t)reserved_range->location_base + reserved_range->location_count;
  const uint64_t existing_location_end =
      (uint64_t)existing->location_base + existing->location_count;
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_export_name(constraints->target)),
      loom_param_string(loom_low_diagnostic_config_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_function_name(
          constraints->module, constraints->function_op)),
      loom_param_u64(reserved_range_index),
      loom_param_u64(existing_reserved_range_index),
      loom_param_string(loom_low_allocation_target_constraints_reg_class_name(
          constraints, reg_class_id)),
      loom_param_u32(reserved_range->location_base),
      loom_param_u32(reserved_range->location_count),
      loom_param_u64(location_end),
      loom_param_u32(existing->location_base),
      loom_param_u32(existing->location_count),
      loom_param_u64(existing_location_end),
  };
  return loom_low_allocation_target_constraints_emit(
      constraints, constraints->function_op, LOOM_ERR_BACKEND_031, params,
      IREE_ARRAYSIZE(params));
}

static void
loom_low_allocation_target_constraints_record_constrained_location_extent(
    loom_low_allocation_target_constraints_t* constraints,
    uint16_t descriptor_reg_class_id, uint32_t location_base,
    uint32_t location_count) {
  const uint64_t location_end = (uint64_t)location_base + location_count;
  uint32_t* current_end =
      &constraints
           ->max_constrained_location_end_by_reg_class[descriptor_reg_class_id];
  if (location_end > *current_end) {
    *current_end =
        location_end > UINT32_MAX ? UINT32_MAX : (uint32_t)location_end;
  }
}

static iree_status_t
loom_low_allocation_target_constraints_resolve_reserved_ranges(
    loom_low_allocation_target_constraints_t* constraints,
    const loom_low_allocation_reserved_range_t* reserved_ranges,
    iree_host_size_t reserved_range_count, iree_arena_allocator_t* arena) {
  if (reserved_range_count == 0) {
    return iree_ok_status();
  }
  if (reserved_range_count > UINT32_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "reserved range count exceeds uint32_t");
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, reserved_range_count, sizeof(*constraints->reserved_ranges),
      (void**)&constraints->reserved_ranges));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, reserved_range_count, sizeof(*constraints->reserved_range_index),
      (void**)&constraints->reserved_range_index));
  const loom_low_descriptor_set_t* descriptor_set =
      constraints->target->descriptor_set;
  for (iree_host_size_t i = 0; i < reserved_range_count; ++i) {
    const loom_low_allocation_reserved_range_t* reserved_range =
        &reserved_ranges[i];
    if (iree_string_view_is_empty(reserved_range->register_class)) {
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_target_constraints_emit_missing_reserved_range_class(
              constraints, i));
      continue;
    }
    uint16_t reg_class_id = LOOM_LOW_REG_CLASS_NONE;
    bool found_reg_class = loom_low_descriptor_set_lookup_register_class(
        descriptor_set, reserved_range->register_class, &reg_class_id, NULL);
    if (!found_reg_class) {
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_target_constraints_emit_unknown_reserved_range_class(
              constraints, i, reserved_range->register_class));
      continue;
    }
    bool valid_range = false;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_target_constraints_validate_register_location_capacity(
            constraints, reg_class_id, reserved_range->location_kind,
            reserved_range->location_base, reserved_range->location_count,
            IREE_SV("reserved_range"), constraints->function_op, &valid_range));
    if (!valid_range) {
      continue;
    }
    for (iree_host_size_t j = 0; j < constraints->reserved_range_count; ++j) {
      const loom_low_allocation_resolved_reserved_range_t* existing =
          &constraints->reserved_ranges[j];
      if (reserved_range->location_kind != existing->location_kind ||
          !loom_low_allocation_storage_reg_classes_share(
              descriptor_set, reg_class_id,
              existing->descriptor_reg_class_id)) {
        continue;
      }
      const loom_low_allocation_assignment_t candidate_assignment = {
          .descriptor_reg_class_id = reg_class_id,
          .location_kind = reserved_range->location_kind,
          .location_base = reserved_range->location_base,
          .location_count = reserved_range->location_count,
      };
      const loom_low_allocation_assignment_t existing_assignment = {
          .descriptor_reg_class_id = existing->descriptor_reg_class_id,
          .location_kind = existing->location_kind,
          .location_base = existing->location_base,
          .location_count = existing->location_count,
      };
      if (loom_low_allocation_storage_assignment_ranges_overlap(
              descriptor_set, &candidate_assignment, &existing_assignment)) {
        IREE_RETURN_IF_ERROR(
            loom_low_allocation_target_constraints_emit_reserved_range_overlap(
                constraints, i, reserved_range, j, existing, reg_class_id));
        reg_class_id = LOOM_LOW_REG_CLASS_NONE;
        break;
      }
    }
    if (reg_class_id == LOOM_LOW_REG_CLASS_NONE) {
      continue;
    }
    const uint32_t resolved_range_index =
        (uint32_t)constraints->reserved_range_count++;
    constraints->reserved_ranges[resolved_range_index] =
        (loom_low_allocation_resolved_reserved_range_t){
            .descriptor_reg_class_id = reg_class_id,
            .location_kind = reserved_range->location_kind,
            .location_base = reserved_range->location_base,
            .location_count = reserved_range->location_count,
        };
    constraints->reserved_range_index[resolved_range_index] =
        (loom_low_allocation_reserved_range_index_entry_t){
            .storage_space = loom_low_allocation_reserved_range_storage_space(
                descriptor_set, reg_class_id, reserved_range->location_kind),
            .location_base = reserved_range->location_base,
            .location_count = reserved_range->location_count,
        };
    loom_low_allocation_target_constraints_record_constrained_location_extent(
        constraints, reg_class_id, reserved_range->location_base,
        reserved_range->location_count);
  }
  qsort(constraints->reserved_range_index, constraints->reserved_range_count,
        sizeof(*constraints->reserved_range_index),
        loom_low_allocation_reserved_range_index_compare);
  return iree_ok_status();
}

iree_status_t loom_low_allocation_target_constraints_initialize(
    const loom_module_t* module, const loom_op_t* function_op,
    const loom_low_resolved_target_t* target,
    const loom_low_allocation_budget_t* budgets, iree_host_size_t budget_count,
    const loom_low_allocation_reserved_range_t* reserved_ranges,
    iree_host_size_t reserved_range_count, iree_diagnostic_emitter_t emitter,
    iree_arena_allocator_t* arena,
    loom_low_allocation_target_constraints_t* out_constraints) {
  IREE_ASSERT_ARGUMENT(module);
  IREE_ASSERT_ARGUMENT(function_op);
  IREE_ASSERT_ARGUMENT(target);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_constraints);
  *out_constraints = (loom_low_allocation_target_constraints_t){
      .module = module,
      .function_op = function_op,
      .target = target,
      .emitter = emitter,
  };
  if (target->descriptor_set->reg_class_count != 0) {
    const iree_host_size_t reg_class_count =
        target->descriptor_set->reg_class_count;
    iree_host_size_t location_end_count = 0;
    if (!iree_host_size_checked_mul(reg_class_count, 3, &location_end_count)) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "register-class extent table exceeds host size");
    }
    uint32_t* location_ends = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, location_end_count,
                                                   sizeof(*location_ends),
                                                   (void**)&location_ends));
    memset(location_ends, 0, location_end_count * sizeof(*location_ends));
    out_constraints->max_assigned_location_end_by_reg_class = location_ends;
    out_constraints->max_fixed_location_end_by_reg_class =
        location_ends + reg_class_count;
    out_constraints->max_constrained_location_end_by_reg_class =
        location_ends + reg_class_count * 2;
  }
  // Architectural reservations must be valid target locations, even when a
  // tuning budget excludes them from the ordinary allocation candidates.
  IREE_RETURN_IF_ERROR(
      loom_low_allocation_target_constraints_resolve_reserved_ranges(
          out_constraints, reserved_ranges, reserved_range_count, arena));
  return loom_low_allocation_target_constraints_resolve_budgets(
      out_constraints, budgets, budget_count, arena);
}

static iree_status_t
loom_low_allocation_target_constraints_emit_invalid_fixed_value_id(
    loom_low_allocation_target_constraints_t* constraints,
    iree_host_size_t fixed_value_index, loom_value_id_t value_id) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_export_name(constraints->target)),
      loom_param_string(loom_low_diagnostic_config_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_function_name(
          constraints->module, constraints->function_op)),
      loom_param_u64(fixed_value_index),
      loom_param_u32(value_id),
      loom_param_u64(constraints->module->values.count),
  };
  return loom_low_allocation_target_constraints_emit(
      constraints, constraints->function_op, LOOM_ERR_BACKEND_032, params,
      IREE_ARRAYSIZE(params));
}

static iree_status_t
loom_low_allocation_target_constraints_emit_unallocatable_fixed_value(
    loom_low_allocation_target_constraints_t* constraints,
    loom_value_id_t value_id) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_export_name(constraints->target)),
      loom_param_string(loom_low_diagnostic_config_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_function_name(
          constraints->module, constraints->function_op)),
      loom_param_string(
          loom_low_diagnostic_value_name(constraints->module, value_id)),
      loom_param_u32(value_id),
  };
  return loom_low_allocation_target_constraints_emit(
      constraints,
      loom_low_diagnostic_value_origin_op(constraints->module, value_id,
                                          constraints->function_op),
      LOOM_ERR_BACKEND_033, params, IREE_ARRAYSIZE(params));
}

static iree_status_t
loom_low_allocation_target_constraints_emit_fixed_value_unit_mismatch(
    loom_low_allocation_target_constraints_t* constraints,
    loom_value_id_t value_id, uint32_t required_unit_count,
    uint32_t location_count) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_export_name(constraints->target)),
      loom_param_string(loom_low_diagnostic_config_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_function_name(
          constraints->module, constraints->function_op)),
      loom_param_string(
          loom_low_diagnostic_value_name(constraints->module, value_id)),
      loom_param_u32(value_id),
      loom_param_u32(required_unit_count),
      loom_param_u32(location_count),
  };
  return loom_low_allocation_target_constraints_emit(
      constraints,
      loom_low_diagnostic_value_origin_op(constraints->module, value_id,
                                          constraints->function_op),
      LOOM_ERR_BACKEND_034, params, IREE_ARRAYSIZE(params));
}

static iree_status_t
loom_low_allocation_target_constraints_emit_fixed_value_misalignment(
    loom_low_allocation_target_constraints_t* constraints,
    loom_value_id_t value_id, uint32_t location_base,
    uint32_t required_alignment) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_export_name(constraints->target)),
      loom_param_string(loom_low_diagnostic_config_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_function_name(
          constraints->module, constraints->function_op)),
      loom_param_string(
          loom_low_diagnostic_value_name(constraints->module, value_id)),
      loom_param_u32(value_id),
      loom_param_u32(location_base),
      loom_param_u32(required_alignment),
  };
  return loom_low_allocation_target_constraints_emit(
      constraints,
      loom_low_diagnostic_value_origin_op(constraints->module, value_id,
                                          constraints->function_op),
      LOOM_ERR_BACKEND_035, params, IREE_ARRAYSIZE(params));
}

static iree_status_t
loom_low_allocation_target_constraints_emit_duplicate_fixed_value(
    loom_low_allocation_target_constraints_t* constraints,
    iree_host_size_t fixed_value_index,
    iree_host_size_t existing_fixed_value_index, loom_value_id_t value_id) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_export_name(constraints->target)),
      loom_param_string(loom_low_diagnostic_config_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_function_name(
          constraints->module, constraints->function_op)),
      loom_param_u64(fixed_value_index),
      loom_param_u64(existing_fixed_value_index),
      loom_param_string(
          loom_low_diagnostic_value_name(constraints->module, value_id)),
      loom_param_u32(value_id),
  };
  return loom_low_allocation_target_constraints_emit(
      constraints,
      loom_low_diagnostic_value_origin_op(constraints->module, value_id,
                                          constraints->function_op),
      LOOM_ERR_BACKEND_036, params, IREE_ARRAYSIZE(params));
}

iree_status_t loom_low_allocation_target_constraints_emit_fixed_value_conflict(
    loom_low_allocation_target_constraints_t* constraints,
    const loom_low_allocation_assignment_t* assignment) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_export_name(constraints->target)),
      loom_param_string(loom_low_diagnostic_config_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_function_name(
          constraints->module, constraints->function_op)),
      loom_param_string(loom_low_diagnostic_value_name(constraints->module,
                                                       assignment->value_id)),
      loom_param_string(
          loom_low_allocation_location_kind_name(assignment->location_kind)),
      loom_param_u32(assignment->location_base),
      loom_param_u32(assignment->location_count),
  };
  return loom_low_allocation_target_constraints_emit(
      constraints,
      loom_low_diagnostic_value_origin_op(
          constraints->module, assignment->value_id, constraints->function_op),
      LOOM_ERR_BACKEND_050, params, IREE_ARRAYSIZE(params));
}

static loom_low_allocation_resolved_fixed_value_t
loom_low_allocation_target_constraints_make_resolved_fixed_value(
    const loom_liveness_interval_t* interval,
    loom_value_ordinal_t value_ordinal, uint16_t reg_class_id,
    loom_low_allocation_location_kind_t location_kind, uint32_t location_base,
    uint32_t location_count) {
  return (loom_low_allocation_resolved_fixed_value_t){
      .assignment =
          {
              .value_id = interval->value_id,
              .descriptor_reg_class_id = reg_class_id,
              .unit_count = interval->unit_count,
              .location_kind = location_kind,
              .location_base = location_base,
              .location_count = location_count,
          },
      .value_ordinal = value_ordinal,
      .tied_root_ordinal = value_ordinal,
      .semantic_end_point = interval->end_point,
  };
}

static iree_status_t
loom_low_allocation_target_constraints_emit_conflicting_tied_fixed_values(
    loom_low_allocation_target_constraints_t* constraints,
    const loom_low_allocation_assignment_t* first,
    const loom_low_allocation_assignment_t* second) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_export_name(constraints->target)),
      loom_param_string(loom_low_diagnostic_config_key(constraints->target)),
      loom_param_string(loom_low_diagnostic_function_name(
          constraints->module, constraints->function_op)),
      loom_param_string(
          loom_low_diagnostic_value_name(constraints->module, first->value_id)),
      loom_param_u32(first->location_base),
      loom_param_string(loom_low_diagnostic_value_name(constraints->module,
                                                       second->value_id)),
      loom_param_u32(second->location_base),
  };
  return loom_low_allocation_target_constraints_emit(
      constraints,
      loom_low_diagnostic_value_origin_op(constraints->module, second->value_id,
                                          constraints->function_op),
      LOOM_ERR_BACKEND_049, params, IREE_ARRAYSIZE(params));
}

iree_status_t loom_low_allocation_target_constraints_emit_input_conflict(
    loom_low_allocation_target_constraints_t* constraints,
    const loom_op_t* branch, loom_value_id_t first, loom_value_id_t second) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_function_name(
          constraints->module, constraints->function_op)),
      loom_param_string(
          loom_low_diagnostic_value_name(constraints->module, first)),
      loom_param_u32(first),
      loom_param_string(
          loom_low_diagnostic_value_name(constraints->module, second)),
      loom_param_u32(second),
  };
  const loom_op_t* op =
      branch ? branch
             : loom_low_diagnostic_value_origin_op(constraints->module, second,
                                                   constraints->function_op);
  return loom_low_allocation_target_constraints_emit(
      constraints, op, LOOM_ERR_BACKEND_064, params, IREE_ARRAYSIZE(params));
}

// Fixed bindings constrain every member of the required storage component
// retained by placement. Optional transfers remain independent assignments.
static iree_status_t
loom_low_allocation_target_constraints_resolve_tied_fixed_values(
    loom_low_allocation_target_constraints_t* constraints,
    const loom_liveness_analysis_t* liveness, const loom_value_ordinal_t* roots,
    iree_arena_allocator_t* arena) {
  if (roots == NULL) {
    return iree_ok_status();
  }
  // Construction exclusively owns the value index. Root slots first select
  // component bindings in input order; immutable fixed rows restore direct
  // entries before inferred members are counted and published.
  uint32_t* fixed_indices = constraints->fixed_value_indices_by_ordinal;
  for (uint32_t i = 0; i < constraints->fixed_value_count; ++i) {
    fixed_indices[roots[constraints->fixed_values[i].value_ordinal]] = 0;
  }
  for (uint32_t i = 0; i < constraints->fixed_value_count; ++i) {
    loom_low_allocation_resolved_fixed_value_t* fixed =
        &constraints->fixed_values[i];
    fixed->tied_root_ordinal = roots[fixed->value_ordinal];
    uint32_t* binding = &fixed_indices[fixed->tied_root_ordinal];
    if (*binding == 0) {
      *binding = i + 1;
    } else if (!loom_low_allocation_storage_assignment_locations_correspond(
                   constraints->target->descriptor_set,
                   &constraints->fixed_values[*binding - 1].assignment,
                   &fixed->assignment)) {
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_target_constraints_emit_conflicting_tied_fixed_values(
              constraints, &constraints->fixed_values[*binding - 1].assignment,
              &fixed->assignment));
    }
  }
  for (uint32_t i = 0; i < constraints->fixed_value_count; ++i) {
    fixed_indices[constraints->fixed_values[i].value_ordinal] = i + 1;
  }
  if (constraints->error_count != 0) {
    return iree_ok_status();
  }

  // Unbound origins still name another member's binding. Comparing the
  // indexed row's ordinal distinguishes those entries from direct requests.
  iree_host_size_t inferred_count = 0;
  for (loom_value_ordinal_t i = 0; i < liveness->value_count; ++i) {
    const uint32_t index = fixed_indices[i];
    if (fixed_indices[roots[i]] != 0 &&
        (index == 0 ||
         constraints->fixed_values[index - 1].value_ordinal != i)) {
      ++inferred_count;
    }
  }
  if (inferred_count == 0) {
    return iree_ok_status();
  }
  const iree_host_size_t preassigned_count =
      constraints->preassigned_fixed_value_count;
  const iree_host_size_t expanded_count =
      constraints->fixed_value_count + inferred_count;
  loom_low_allocation_resolved_fixed_value_t* expanded = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, expanded_count, sizeof(*expanded), (void**)&expanded));
  memcpy(expanded, constraints->fixed_values,
         preassigned_count * sizeof(*expanded));
  iree_host_size_t next_index = preassigned_count;
  for (loom_value_ordinal_t i = 0; i < liveness->value_count; ++i) {
    const uint32_t binding = fixed_indices[roots[i]];
    const uint32_t index = fixed_indices[i];
    if (binding == 0 ||
        (index != 0 &&
         constraints->fixed_values[index - 1].value_ordinal == i)) {
      continue;
    }
    const loom_low_allocation_assignment_t* reference =
        &constraints->fixed_values[binding - 1].assignment;
    const loom_liveness_interval_t* interval =
        loom_liveness_interval_for_value_ordinal(liveness, i);
    expanded[next_index] =
        loom_low_allocation_target_constraints_make_resolved_fixed_value(
            interval, i, reference->descriptor_reg_class_id,
            reference->location_kind, reference->location_base,
            reference->location_count);
    expanded[next_index++].tied_root_ordinal = roots[i];
  }
  // Singleton-class bindings already cover every member of their component.
  // Inferred entries therefore extend explicit requests and precede the
  // target-implied suffix, preserving the preassignment boundary.
  memcpy(
      expanded + next_index, constraints->fixed_values + preassigned_count,
      (constraints->fixed_value_count - preassigned_count) * sizeof(*expanded));
  constraints->fixed_values = expanded;
  constraints->fixed_value_count = expanded_count;
  constraints->preassigned_fixed_value_count += inferred_count;
  for (uint32_t i = 0; i < constraints->fixed_value_count; ++i) {
    fixed_indices[expanded[i].value_ordinal] = i + 1;
  }
  return iree_ok_status();
}

// A tuple covering an entire contiguous candidate range can only start at
// ordinal zero. Classes with declared aggregate views may offer several
// layouts of the same width.
static bool loom_low_allocation_target_constraints_has_unique_physical_location(
    const loom_low_allocation_target_constraints_t* constraints,
    const loom_liveness_interval_t* interval,
    const loom_low_reg_class_t* reg_class) {
  return loom_low_allocation_live_range_interval_is_allocatable(interval) &&
         loom_low_reg_class_uses_explicit_physical_registers(reg_class) &&
         reg_class->allocatable_count == interval->unit_count &&
         loom_low_allocation_requires_register_class(constraints, reg_class) &&
         (interval->unit_count == 1 ||
          loom_low_reg_class_uses_contiguous_physical_register_candidates(
              reg_class));
}

iree_status_t loom_low_allocation_target_constraints_resolve_fixed_locations(
    loom_low_allocation_target_constraints_t* constraints,
    const loom_liveness_analysis_t* liveness,
    const loom_local_value_domain_t* value_domain,
    const loom_low_placement_operand_constraints_t*
        operand_constraints_by_interval,
    const loom_value_ordinal_t* tied_storage_origins_by_value_ordinal,
    const loom_low_allocation_fixed_value_t* fixed_values,
    iree_host_size_t fixed_value_count, iree_arena_allocator_t* arena) {
  IREE_ASSERT_ARGUMENT(constraints);
  IREE_ASSERT_ARGUMENT(liveness);
  IREE_ASSERT_ARGUMENT(value_domain);
  IREE_ASSERT_ARGUMENT(arena);

  iree_host_size_t implied_fixed_value_count = 0;
  for (iree_host_size_t i = 0; i < liveness->interval_count; ++i) {
    const loom_liveness_interval_t* interval = &liveness->intervals[i];
    if (!loom_low_allocation_live_range_interval_is_allocatable(interval)) {
      continue;
    }
    const loom_low_reg_class_t* reg_class = NULL;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_target_constraints_resolve_reg_class(
            constraints, interval->value_class, NULL, &reg_class));
    if (loom_low_allocation_target_constraints_has_unique_physical_location(
            constraints, interval, reg_class)) {
      ++implied_fixed_value_count;
    }
  }
  if (fixed_value_count > IREE_HOST_SIZE_MAX - implied_fixed_value_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "low allocation fixed value capacity exceeds "
                            "host size");
  }
  const iree_host_size_t fixed_value_capacity =
      fixed_value_count + implied_fixed_value_count;
  if (fixed_value_capacity == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, fixed_value_capacity, sizeof(*constraints->fixed_values),
      (void**)&constraints->fixed_values));
  constraints->fixed_value_domain = value_domain;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, value_domain->value_count,
      sizeof(*constraints->fixed_value_indices_by_ordinal),
      (void**)&constraints->fixed_value_indices_by_ordinal));
  uint32_t* fixed_indices = constraints->fixed_value_indices_by_ordinal;
  memset(fixed_indices, 0, value_domain->value_count * sizeof(*fixed_indices));
  for (iree_host_size_t i = 0; i < fixed_value_count; ++i) {
    const loom_low_allocation_fixed_value_t* fixed_value = &fixed_values[i];
    if (fixed_value->value_id >= constraints->module->values.count) {
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_target_constraints_emit_invalid_fixed_value_id(
              constraints, i, fixed_value->value_id));
      continue;
    }
    const loom_value_ordinal_t value_ordinal =
        loom_local_value_domain_try_ordinal(value_domain,
                                            fixed_value->value_id);
    // During explicit-input validation this map records every encountered
    // local value, including invalid requests, so duplicate diagnostics retain
    // their original input indices without an all-pairs scan on valid input.
    bool duplicate_fixed_value = false;
    if (value_ordinal != LOOM_VALUE_ORDINAL_INVALID) {
      duplicate_fixed_value = fixed_indices[value_ordinal] != 0;
      fixed_indices[value_ordinal] = 1;
    }
    const loom_liveness_interval_t* interval =
        value_ordinal == LOOM_VALUE_ORDINAL_INVALID
            ? NULL
            : loom_liveness_interval_for_value_ordinal(liveness, value_ordinal);
    if (interval == NULL ||
        !loom_low_allocation_live_range_interval_is_allocatable(interval)) {
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_target_constraints_emit_unallocatable_fixed_value(
              constraints, fixed_value->value_id));
      continue;
    }
    if (fixed_value->location_count != interval->unit_count) {
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_target_constraints_emit_fixed_value_unit_mismatch(
              constraints, fixed_value->value_id, interval->unit_count,
              fixed_value->location_count));
      continue;
    }
    uint16_t reg_class_id = LOOM_LOW_REG_CLASS_NONE;
    const loom_low_reg_class_t* reg_class = NULL;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_target_constraints_resolve_reg_class(
            constraints, interval->value_class, &reg_class_id, &reg_class));
    const uint32_t alignment =
        loom_low_allocation_live_range_interval_alignment(
            constraints->target->descriptor_set, liveness,
            operand_constraints_by_interval, interval);
    // Declared aggregate views encode their own unit layout. Candidate-range
    // locations use ordinal bases and retain ordinary tuple alignment.
    if ((!loom_low_reg_class_uses_explicit_physical_registers(reg_class) ||
         loom_low_reg_class_uses_contiguous_physical_register_candidates(
             reg_class)) &&
        fixed_value->location_base % alignment != 0) {
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_target_constraints_emit_fixed_value_misalignment(
              constraints, fixed_value->value_id, fixed_value->location_base,
              alignment));
      continue;
    }

    bool valid_range = false;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_target_constraints_validate_register_location_capacity(
            constraints, reg_class_id, fixed_value->location_kind,
            fixed_value->location_base, fixed_value->location_count,
            IREE_SV("fixed_value"),
            loom_low_diagnostic_value_origin_op(constraints->module,
                                                fixed_value->value_id,
                                                constraints->function_op),
            &valid_range));
    if (!valid_range) {
      continue;
    }
    const uint16_t addressable_unit_count =
        operand_constraints_by_interval != NULL
            ? operand_constraints_by_interval[interval - liveness->intervals]
                  .addressable_unit_count
            : 0;
    const uint64_t location_end =
        (uint64_t)fixed_value->location_base + fixed_value->location_count;
    if (addressable_unit_count != 0 && location_end > addressable_unit_count) {
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_target_constraints_emit_capacity_failure(
              constraints,
              loom_low_diagnostic_value_origin_op(constraints->module,
                                                  fixed_value->value_id,
                                                  constraints->function_op),
              reg_class_id, IREE_SV("fixed_value"), fixed_value->location_base,
              fixed_value->location_count, location_end,
              addressable_unit_count));
      continue;
    }
    if (duplicate_fixed_value) {
      for (iree_host_size_t j = 0; j < i; ++j) {
        if (fixed_values[j].value_id == fixed_value->value_id) {
          IREE_RETURN_IF_ERROR(
              loom_low_allocation_target_constraints_emit_duplicate_fixed_value(
                  constraints, i, j, fixed_value->value_id));
          break;
        }
      }
      continue;
    }
    constraints->fixed_values[constraints->fixed_value_count++] =
        loom_low_allocation_target_constraints_make_resolved_fixed_value(
            interval, value_ordinal, reg_class_id, fixed_value->location_kind,
            fixed_value->location_base, fixed_value->location_count);
  }

  constraints->preassigned_fixed_value_count = constraints->fixed_value_count;
  memset(fixed_indices, 0, value_domain->value_count * sizeof(*fixed_indices));
  for (uint32_t i = 0; i < constraints->fixed_value_count; ++i) {
    fixed_indices[constraints->fixed_values[i].value_ordinal] = i + 1;
  }

  const loom_low_descriptor_set_t* descriptor_set =
      constraints->target->descriptor_set;
  for (iree_host_size_t i = 0; i < liveness->interval_count; ++i) {
    const loom_liveness_interval_t* interval = &liveness->intervals[i];
    if (!loom_low_allocation_live_range_interval_is_allocatable(interval)) {
      continue;
    }
    uint16_t reg_class_id = LOOM_LOW_REG_CLASS_NONE;
    const loom_low_reg_class_t* reg_class = NULL;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_target_constraints_resolve_reg_class(
            constraints, interval->value_class, &reg_class_id, &reg_class));
    if (!loom_low_allocation_target_constraints_has_unique_physical_location(
            constraints, interval, reg_class)) {
      continue;
    }
    const loom_value_ordinal_t value_ordinal =
        loom_local_value_domain_try_ordinal(value_domain, interval->value_id);
    if (value_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "low allocation singleton physical value is "
                              "outside the local value domain");
    }
    if (fixed_indices[value_ordinal] != 0) {
      continue;
    }
    // An implied binding uses the same location domain as an ordinary
    // assignment. Candidate zero can name any physical register.
    const uint32_t location_base =
        loom_low_physical_candidate(descriptor_set, reg_class_id, 0)
            .location_base;
    constraints->fixed_values[constraints->fixed_value_count++] =
        loom_low_allocation_target_constraints_make_resolved_fixed_value(
            interval, value_ordinal, reg_class_id,
            loom_low_allocation_storage_reg_class_location_kind(reg_class),
            location_base, interval->unit_count);
    fixed_indices[value_ordinal] = (uint32_t)constraints->fixed_value_count;
  }
  if (constraints->error_count == 0 && constraints->fixed_value_count != 0) {
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_target_constraints_resolve_tied_fixed_values(
            constraints, liveness, tied_storage_origins_by_value_ordinal,
            arena));
  }
  for (iree_host_size_t i = 0; i < constraints->fixed_value_count; ++i) {
    const loom_low_allocation_assignment_t* assignment =
        &constraints->fixed_values[i].assignment;
    loom_low_allocation_target_constraints_record_constrained_location_extent(
        constraints, assignment->descriptor_reg_class_id,
        assignment->location_base, assignment->location_count);
  }
  return iree_ok_status();
}

iree_status_t loom_low_allocation_target_constraints_finalize_fixed_values(
    loom_low_allocation_target_constraints_t* constraints,
    const loom_liveness_analysis_t* liveness,
    const loom_low_allocation_unit_liveness_t* unit_liveness,
    iree_arena_allocator_t* arena) {
  for (iree_host_size_t i = 0; i < constraints->fixed_value_count; ++i) {
    loom_low_allocation_resolved_fixed_value_t* fixed =
        &constraints->fixed_values[i];
    const loom_liveness_interval_t* interval =
        loom_liveness_interval_for_value_ordinal(liveness,
                                                 fixed->value_ordinal);
    loom_low_allocation_assignment_t* assignment = &fixed->assignment;
    assignment->flags |= loom_low_allocation_unit_liveness_assignment_flags(
        unit_liveness, interval, fixed->value_ordinal, (iree_bitmap_t){0});
    assignment->start_point =
        unit_liveness->values[fixed->value_ordinal].acquisition_start_point;
    assignment->end_point =
        loom_low_allocation_live_range_interval_storage_end_point(interval);
    assignment->unit_point_start =
        loom_low_allocation_unit_liveness_point_start_for_value_ordinal(
            unit_liveness, liveness, fixed->value_ordinal);
    assignment->liveness_segments =
        loom_low_allocation_unit_liveness_storage_segment_range_for_value_ordinal(
            unit_liveness, liveness, fixed->value_ordinal);
    assignment->end_point =
        loom_low_allocation_live_range_assignment_max_unit_end_point(
            unit_liveness->end_points, unit_liveness->point_count, assignment);
  }
  return loom_low_allocation_fixed_storage_index_initialize(
      constraints, unit_liveness, arena);
}

void loom_low_allocation_target_constraints_record_move_failure(
    loom_low_allocation_target_constraints_t* constraints, const loom_op_t* op,
    uint16_t reg_class_id, uint32_t budget_units, uint32_t peak_units,
    iree_string_view_t failure_code) {
  constraints->failure = (loom_low_allocation_failure_t){
      .failure_code = failure_code,
      .op = op,
      .value_id = LOOM_VALUE_ID_INVALID,
      .value_class =
          {
              .type_kind = LOOM_TYPE_REGISTER,
              .register_class_id = reg_class_id,
              .register_descriptor_set_stable_id =
                  constraints->target->descriptor_set->stable_id,
          },
      .descriptor_reg_class_id = reg_class_id,
      .start_point = UINT32_MAX,
      .end_point = UINT32_MAX,
      .required_unit_count = peak_units,
      .budget_units = budget_units,
      .peak_live_units = peak_units,
      .location_base = UINT32_MAX,
      .conflict_assignment_index = UINT32_MAX,
      .conflict_value_id = LOOM_VALUE_ID_INVALID,
      .conflict_start_point = UINT32_MAX,
      .conflict_end_point = UINT32_MAX,
      .conflict_location_base = UINT32_MAX,
  };
  ++constraints->error_count;
}

const loom_low_allocation_resolved_fixed_value_t*
loom_low_allocation_target_constraints_fixed_value_for_value_ordinal(
    const loom_low_allocation_target_constraints_t* constraints,
    loom_value_ordinal_t value_ordinal) {
  IREE_ASSERT_ARGUMENT(constraints);
  if (constraints->fixed_value_count == 0) {
    return NULL;
  }
  IREE_ASSERT_ARGUMENT(constraints->fixed_value_domain);
  IREE_ASSERT_LT(value_ordinal, constraints->fixed_value_domain->value_count);
  const uint32_t index =
      constraints->fixed_value_indices_by_ordinal[value_ordinal];
  return index != 0 ? &constraints->fixed_values[index - 1] : NULL;
}

const loom_low_allocation_resolved_fixed_value_t*
loom_low_allocation_target_constraints_fixed_value_for_value(
    const loom_low_allocation_target_constraints_t* constraints,
    loom_value_id_t value_id) {
  IREE_ASSERT_ARGUMENT(constraints);
  if (constraints->fixed_value_count == 0) {
    return NULL;
  }
  const loom_value_ordinal_t ordinal = loom_local_value_domain_try_ordinal(
      constraints->fixed_value_domain, value_id);
  if (ordinal == LOOM_VALUE_ORDINAL_INVALID) {
    return NULL;
  }
  return loom_low_allocation_target_constraints_fixed_value_for_value_ordinal(
      constraints, ordinal);
}

const loom_low_allocation_resolved_fixed_value_t*
loom_low_allocation_target_constraints_preassigned_fixed_value_for_value(
    const loom_low_allocation_target_constraints_t* constraints,
    loom_value_id_t value_id) {
  const loom_low_allocation_resolved_fixed_value_t* fixed_value =
      loom_low_allocation_target_constraints_fixed_value_for_value(constraints,
                                                                   value_id);
  return fixed_value != NULL &&
                 fixed_value < constraints->fixed_values +
                                   constraints->preassigned_fixed_value_count
             ? fixed_value
             : NULL;
}

void loom_low_allocation_target_constraints_record_location_extent(
    loom_low_allocation_target_constraints_t* constraints,
    uint16_t descriptor_reg_class_id,
    loom_low_allocation_location_kind_t location_kind, uint32_t location_base,
    uint32_t location_count) {
  IREE_ASSERT_ARGUMENT(constraints);
  IREE_ASSERT(descriptor_reg_class_id != LOOM_LOW_REG_CLASS_NONE &&
              descriptor_reg_class_id <
                  constraints->target->descriptor_set->reg_class_count);
  const loom_low_reg_class_t* reg_class =
      loom_low_allocation_target_constraints_reg_class_at(
          constraints->target->descriptor_set, descriptor_reg_class_id);
  if (location_kind !=
      loom_low_allocation_storage_reg_class_location_kind(reg_class)) {
    return;
  }
  if (loom_low_reg_class_fixed_location_range_contains(reg_class, location_base,
                                                       location_count)) {
    const uint32_t location_end = location_base + location_count;
    uint32_t* current_end =
        &constraints
             ->max_fixed_location_end_by_reg_class[descriptor_reg_class_id];
    if (*current_end < location_end) {
      *current_end = location_end;
    }
    return;
  }
  const loom_low_allocation_assignment_t assignment = {
      .descriptor_reg_class_id = descriptor_reg_class_id,
      .location_kind = location_kind,
      .location_base = location_base,
      .location_count = location_count,
  };
  const uint32_t location_end =
      loom_low_allocation_storage_assignment_pressure_extent(
          constraints->target->descriptor_set, &assignment);
  uint32_t* current_end =
      &constraints
           ->max_assigned_location_end_by_reg_class[descriptor_reg_class_id];
  if (*current_end < location_end) {
    *current_end = location_end;
  }
}

void loom_low_allocation_target_constraints_rebuild_assignment_location_ends(
    loom_low_allocation_target_constraints_t* constraints,
    const loom_low_allocation_assignment_t* assignments,
    iree_host_size_t assignment_count) {
  const iree_host_size_t reg_class_count =
      constraints->target->descriptor_set->reg_class_count;
  if (reg_class_count != 0) {
    memset(constraints->max_assigned_location_end_by_reg_class, 0,
           reg_class_count *
               sizeof(*constraints->max_assigned_location_end_by_reg_class));
    memset(constraints->max_fixed_location_end_by_reg_class, 0,
           reg_class_count *
               sizeof(*constraints->max_fixed_location_end_by_reg_class));
  }
  for (iree_host_size_t i = 0; i < assignment_count; ++i) {
    const loom_low_allocation_assignment_t* assignment = &assignments[i];
    loom_low_allocation_target_constraints_record_location_extent(
        constraints, assignment->descriptor_reg_class_id,
        assignment->location_kind, assignment->location_base,
        assignment->location_count);
  }
}

uint32_t loom_low_allocation_target_constraints_assigned_location_search_limit(
    const loom_low_allocation_target_constraints_t* constraints,
    uint16_t reg_class_id, loom_low_allocation_location_kind_t location_kind) {
  IREE_ASSERT_ARGUMENT(constraints);
  const loom_low_descriptor_set_t* descriptor_set =
      constraints->target->descriptor_set;
  uint32_t max_end = 0;
  for (uint16_t i = 0; i < descriptor_set->reg_class_count; ++i) {
    if (!loom_low_allocation_storage_reg_classes_share(descriptor_set, i,
                                                       reg_class_id)) {
      continue;
    }
    const loom_low_reg_class_t* reg_class =
        loom_low_allocation_target_constraints_reg_class_at(descriptor_set, i);
    if (loom_low_allocation_storage_reg_class_location_kind(reg_class) !=
        location_kind) {
      continue;
    }
    const uint32_t assignment_end =
        constraints->max_assigned_location_end_by_reg_class[i];
    if (assignment_end > max_end) {
      max_end = assignment_end;
    }
    const uint32_t constrained_end =
        constraints->max_constrained_location_end_by_reg_class[i];
    if (constrained_end > max_end) {
      max_end = constrained_end;
    }
  }
  return max_end;
}

bool loom_low_allocation_target_constraints_reserved_range_conflicts(
    const loom_low_allocation_target_constraints_t* constraints,
    uint16_t reg_class_id, loom_low_allocation_location_kind_t location_kind,
    uint32_t location_base, uint32_t location_count) {
  IREE_ASSERT_ARGUMENT(constraints);
  const loom_low_descriptor_set_t* descriptor_set =
      constraints->target->descriptor_set;
  if (location_count == 0 || constraints->reserved_range_count == 0) {
    return false;
  }
  const loom_low_allocation_assignment_t candidate_assignment = {
      .descriptor_reg_class_id = reg_class_id,
      .location_kind = location_kind,
      .location_base = location_base,
      .location_count = location_count,
  };
  if (constraints->reserved_range_index != NULL &&
      !loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          descriptor_set, &candidate_assignment)) {
    const uint64_t storage_space =
        loom_low_allocation_reserved_range_storage_space(
            descriptor_set, reg_class_id, location_kind);
    const uint32_t begin = loom_low_allocation_reserved_range_index_bound(
        constraints, storage_space, /*location_base=*/0, /*upper=*/false);
    const uint32_t end = loom_low_allocation_reserved_range_index_bound(
        constraints, storage_space, UINT32_MAX, /*upper=*/true);
    const uint32_t candidate_index =
        loom_low_allocation_reserved_range_index_bound(
            constraints, storage_space, location_base, /*upper=*/false);
    const uint64_t location_end = (uint64_t)location_base + location_count;
    if (candidate_index < end &&
        constraints->reserved_range_index[candidate_index].location_base <
            location_end) {
      return true;
    }
    if (candidate_index > begin) {
      const loom_low_allocation_reserved_range_index_entry_t* previous =
          &constraints->reserved_range_index[candidate_index - 1u];
      if ((uint64_t)previous->location_base + previous->location_count >
          location_base) {
        return true;
      }
    }
    return false;
  }
  for (iree_host_size_t i = 0; i < constraints->reserved_range_count; ++i) {
    const loom_low_allocation_resolved_reserved_range_t* reserved_range =
        &constraints->reserved_ranges[i];
    if (reserved_range->location_kind != location_kind) {
      continue;
    }
    if (!loom_low_allocation_storage_reg_classes_share(
            descriptor_set, reserved_range->descriptor_reg_class_id,
            reg_class_id)) {
      continue;
    }
    const loom_low_allocation_assignment_t reserved_assignment = {
        .descriptor_reg_class_id = reserved_range->descriptor_reg_class_id,
        .location_kind = reserved_range->location_kind,
        .location_base = reserved_range->location_base,
        .location_count = reserved_range->location_count,
    };
    if (loom_low_allocation_storage_assignment_ranges_overlap(
            descriptor_set, &reserved_assignment, &candidate_assignment)) {
      return true;
    }
  }
  return false;
}

bool loom_low_allocation_target_constraints_can_order_reserved_candidate(
    const loom_low_allocation_target_constraints_t* constraints,
    const loom_low_allocation_assignment_t* candidate) {
  IREE_ASSERT_ARGUMENT(constraints);
  IREE_ASSERT_ARGUMENT(candidate);
  const loom_low_descriptor_set_t* descriptor_set =
      constraints->target->descriptor_set;
  if (constraints->reserved_range_count == 0 ||
      constraints->reserved_range_index == NULL ||
      candidate->descriptor_reg_class_id >= descriptor_set->reg_class_count ||
      !loom_low_allocation_assignment_is_register_like(candidate) ||
      candidate->unit_count != 1 || candidate->location_count != 1 ||
      loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          descriptor_set, candidate)) {
    return false;
  }
  const uint64_t storage_space =
      loom_low_allocation_reserved_range_storage_space(
          descriptor_set, candidate->descriptor_reg_class_id,
          candidate->location_kind);
  const uint32_t index = loom_low_allocation_reserved_range_index_bound(
      constraints, storage_space, /*location_base=*/0, /*upper=*/false);
  return index < constraints->reserved_range_count &&
         constraints->reserved_range_index[index].storage_space ==
             storage_space;
}

bool loom_low_allocation_target_constraints_find_next_unreserved_location(
    const loom_low_allocation_target_constraints_t* constraints,
    const loom_low_allocation_assignment_t* candidate, uint32_t minimum_base,
    uint32_t maximum_base, uint32_t* out_base) {
  IREE_ASSERT_ARGUMENT(constraints);
  IREE_ASSERT_ARGUMENT(candidate);
  IREE_ASSERT_ARGUMENT(out_base);
  IREE_ASSERT_TRUE(
      loom_low_allocation_target_constraints_can_order_reserved_candidate(
          constraints, candidate));
  if (minimum_base > maximum_base) {
    return false;
  }
  const uint64_t storage_space =
      loom_low_allocation_reserved_range_storage_space(
          constraints->target->descriptor_set,
          candidate->descriptor_reg_class_id, candidate->location_kind);
  const uint32_t begin = loom_low_allocation_reserved_range_index_bound(
      constraints, storage_space, /*location_base=*/0, /*upper=*/false);
  const uint32_t end = loom_low_allocation_reserved_range_index_bound(
      constraints, storage_space, UINT32_MAX, /*upper=*/true);
  uint64_t cursor = minimum_base;
  uint32_t index = loom_low_allocation_reserved_range_index_bound(
      constraints, storage_space, minimum_base, /*upper=*/true);
  if (index > begin) {
    --index;
  }
  while (index < end) {
    const loom_low_allocation_reserved_range_index_entry_t* entry =
        &constraints->reserved_range_index[index];
    const uint64_t entry_end =
        (uint64_t)entry->location_base + entry->location_count;
    if (entry_end <= cursor) {
      ++index;
      continue;
    }
    if (entry->location_base > cursor) {
      break;
    }
    cursor = entry_end;
    if (cursor > maximum_base) {
      return false;
    }
    ++index;
  }
  *out_base = (uint32_t)cursor;
  return true;
}

bool loom_low_allocation_target_constraints_find_previous_unreserved_location(
    const loom_low_allocation_target_constraints_t* constraints,
    const loom_low_allocation_assignment_t* candidate, uint32_t minimum_base,
    uint32_t maximum_base, uint32_t* out_base) {
  IREE_ASSERT_ARGUMENT(constraints);
  IREE_ASSERT_ARGUMENT(candidate);
  IREE_ASSERT_ARGUMENT(out_base);
  IREE_ASSERT_TRUE(
      loom_low_allocation_target_constraints_can_order_reserved_candidate(
          constraints, candidate));
  if (minimum_base > maximum_base) {
    return false;
  }
  const uint64_t storage_space =
      loom_low_allocation_reserved_range_storage_space(
          constraints->target->descriptor_set,
          candidate->descriptor_reg_class_id, candidate->location_kind);
  const uint32_t begin = loom_low_allocation_reserved_range_index_bound(
      constraints, storage_space, /*location_base=*/0, /*upper=*/false);
  uint32_t index = loom_low_allocation_reserved_range_index_bound(
      constraints, storage_space, maximum_base, /*upper=*/true);
  uint64_t cursor = maximum_base;
  while (index > begin) {
    const loom_low_allocation_reserved_range_index_entry_t* entry =
        &constraints->reserved_range_index[--index];
    const uint64_t entry_end =
        (uint64_t)entry->location_base + entry->location_count;
    if (entry_end <= cursor) {
      break;
    }
    if (entry->location_base <= minimum_base) {
      return false;
    }
    cursor = entry->location_base - 1u;
  }
  *out_base = (uint32_t)cursor;
  return true;
}
