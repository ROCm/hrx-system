// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation/storage.h"

#include <string.h>

loom_storage_space_t loom_low_allocation_storage_space_for_spill_slot(
    loom_low_spill_slot_space_t slot_space) {
  switch (slot_space) {
    case LOOM_LOW_SPILL_SLOT_SPACE_STACK:
      return LOOM_STORAGE_SPACE_STACK;
    case LOOM_LOW_SPILL_SLOT_SPACE_SCRATCH:
      return LOOM_STORAGE_SPACE_SCRATCH;
    case LOOM_LOW_SPILL_SLOT_SPACE_PRIVATE:
      return LOOM_STORAGE_SPACE_PRIVATE;
    case LOOM_LOW_SPILL_SLOT_SPACE_LDS:
      return LOOM_STORAGE_SPACE_WORKGROUP;
    default:
      IREE_CHECK_UNREACHABLE("unknown generated spill slot space");
      return LOOM_STORAGE_SPACE_COUNT_;
  }
}

typedef struct loom_low_allocation_explicit_register_location_t {
  // Borrowed global atomic-unit IDs for a physical register. NULL for a
  // candidate-ordinal location whose units are resolved independently.
  const uint16_t* atomic_units;
  // Borrowed candidate ordinals for an aggregate view, or NULL otherwise.
  const uint16_t* unit_candidate_ordinals;
  // Number of global atomic units covered by the location.
  uint32_t atomic_unit_count;
  // Number of allocation units in the selected location.
  uint16_t unit_count;
  // Candidate ordinal for a direct register or the start of a candidate range.
  uint16_t first_candidate_ordinal;
  // Whether the location is expressed in contiguous candidate ordinals.
  bool uses_candidate_ordinals;
  // Exclusive candidate extent used for register-pressure accounting.
  uint16_t pressure_extent;
  // Physical register ID for the requested allocation unit.
  uint16_t requested_unit_physical_register_id;
} loom_low_allocation_explicit_register_location_t;

typedef struct loom_low_allocation_explicit_register_subrange_t {
  // Resolved explicit physical location containing the subrange.
  loom_low_allocation_explicit_register_location_t location;
  // First allocation unit of the subrange within the location.
  uint32_t unit_start;
  // Number of allocation units in the subrange.
  uint32_t unit_count;
} loom_low_allocation_explicit_register_subrange_t;

static uint16_t loom_low_allocation_storage_location_unit_candidate_ordinal(
    const loom_low_allocation_explicit_register_location_t* location,
    uint32_t unit_index) {
  IREE_ASSERT_LT(unit_index, location->unit_count);
  return location->unit_candidate_ordinals
             ? location->unit_candidate_ordinals[unit_index]
             : (uint16_t)(location->first_candidate_ordinal +
                          (location->uses_candidate_ordinals ? unit_index : 0));
}

static bool loom_low_allocation_storage_resolve_explicit_register_location(
    const loom_low_descriptor_set_t* descriptor_set,
    uint16_t descriptor_reg_class_id, uint32_t location_base,
    uint32_t unit_count, uint32_t requested_unit_index,
    loom_low_allocation_explicit_register_location_t* out_location) {
  *out_location = (loom_low_allocation_explicit_register_location_t){0};
  if (descriptor_set == NULL ||
      descriptor_reg_class_id >= descriptor_set->reg_class_count ||
      unit_count == 0 || unit_count > UINT16_MAX) {
    return false;
  }
  const loom_low_reg_class_t* reg_class =
      &descriptor_set->reg_classes[descriptor_reg_class_id];
  if (!loom_low_reg_class_uses_explicit_physical_registers(reg_class) ||
      unit_count > reg_class->allocatable_count) {
    return false;
  }
  const bool uses_candidate_ordinals =
      loom_low_reg_class_uses_contiguous_physical_register_candidates(
          reg_class);
  const loom_low_physical_register_t* physical_register = NULL;
  const uint16_t* physical_atomic_units = NULL;
  const uint16_t* unit_candidate_ordinals = NULL;
  uint16_t first_candidate_ordinal = 0;
  if (uses_candidate_ordinals) {
    const uint32_t alignment =
        loom_low_reg_class_unit_alignment(reg_class, unit_count);
    if ((uint64_t)location_base + unit_count > reg_class->allocatable_count ||
        (location_base & (alignment - 1)) != 0) {
      return false;
    }
    first_candidate_ordinal = (uint16_t)location_base;
  } else {
    physical_register = loom_low_descriptor_set_physical_register_at(
        descriptor_set, location_base);
    if (physical_register == NULL) {
      return false;
    }
    physical_atomic_units = &descriptor_set->physical_register_atomic_units
                                 [physical_register->atomic_unit_start];
  }
  if (unit_count == 1 && !uses_candidate_ordinals) {
    if (!loom_low_descriptor_set_find_physical_register_candidate(
            descriptor_set, descriptor_reg_class_id, location_base,
            &first_candidate_ordinal)) {
      return false;
    }
  } else if (!uses_candidate_ordinals) {
    const loom_low_physical_register_view_t* physical_register_view =
        loom_low_descriptor_set_find_physical_register_view(
            descriptor_set, descriptor_reg_class_id, location_base, unit_count);
    if (physical_register_view == NULL) {
      return false;
    }
    unit_candidate_ordinals =
        loom_low_descriptor_set_physical_register_view_unit_candidate_ordinals(
            descriptor_set, physical_register_view);
    first_candidate_ordinal = unit_candidate_ordinals[0];
  }

  uint16_t pressure_extent = 0;
  uint16_t requested_unit_physical_register_id = 0;
  if (uses_candidate_ordinals) {
    pressure_extent = (uint16_t)(first_candidate_ordinal + unit_count);
    if (requested_unit_index < unit_count) {
      requested_unit_physical_register_id =
          loom_low_descriptor_set_physical_register_candidate(
              descriptor_set, descriptor_reg_class_id,
              (uint16_t)(first_candidate_ordinal + requested_unit_index));
    }
  } else {
    for (uint32_t unit_index = 0; unit_index < unit_count; ++unit_index) {
      const uint16_t candidate_ordinal =
          unit_candidate_ordinals ? unit_candidate_ordinals[unit_index]
                                  : first_candidate_ordinal;
      pressure_extent =
          iree_max(pressure_extent, (uint16_t)(candidate_ordinal + 1));
      if (unit_index == requested_unit_index) {
        requested_unit_physical_register_id =
            loom_low_descriptor_set_physical_register_candidate(
                descriptor_set, descriptor_reg_class_id, candidate_ordinal);
      }
    }
  }

  const uint32_t candidate_width =
      reg_class->storage.explicit_registers.atomic_unit_count;
  *out_location = (loom_low_allocation_explicit_register_location_t){
      .atomic_units = physical_atomic_units,
      .unit_candidate_ordinals = unit_candidate_ordinals,
      .atomic_unit_count = uses_candidate_ordinals
                               ? candidate_width * unit_count
                               : physical_register->atomic_unit_count,
      .unit_count = (uint16_t)unit_count,
      .first_candidate_ordinal = first_candidate_ordinal,
      .uses_candidate_ordinals = uses_candidate_ordinals,
      .pressure_extent = pressure_extent,
      .requested_unit_physical_register_id =
          requested_unit_physical_register_id,
  };
  return true;
}

bool loom_low_allocation_storage_explicit_physical_location(
    const loom_low_descriptor_set_t* descriptor_set,
    uint16_t descriptor_reg_class_id, uint32_t location_base,
    uint32_t unit_count, uint32_t* out_first_candidate_ordinal,
    uint32_t* out_pressure_extent) {
  loom_low_allocation_explicit_register_location_t location;
  if (!loom_low_allocation_storage_resolve_explicit_register_location(
          descriptor_set, descriptor_reg_class_id, location_base, unit_count,
          UINT32_MAX, &location)) {
    return false;
  }
  if (out_pressure_extent) {
    *out_pressure_extent = location.pressure_extent;
  }
  if (out_first_candidate_ordinal) {
    *out_first_candidate_ordinal = location.first_candidate_ordinal;
  }
  return true;
}

uint32_t loom_low_allocation_storage_explicit_location_candidate_count(
    const loom_low_descriptor_set_t* descriptor_set,
    uint16_t descriptor_reg_class_id, uint32_t unit_count) {
  const loom_low_reg_class_t* reg_class =
      &descriptor_set->reg_classes[descriptor_reg_class_id];
  return unit_count == 1 ||
                 loom_low_reg_class_uses_contiguous_physical_register_candidates(
                     reg_class)
             ? reg_class->allocatable_count
             : descriptor_set->physical_register_view_count;
}

bool loom_low_allocation_storage_explicit_location_candidate(
    const loom_low_descriptor_set_t* descriptor_set,
    uint16_t descriptor_reg_class_id, uint32_t unit_count,
    uint32_t candidate_index, uint32_t* out_location_base,
    uint32_t* out_first_candidate_ordinal, uint32_t* out_pressure_extent,
    uint32_t* out_packing_rank) {
  const loom_low_reg_class_t* reg_class =
      &descriptor_set->reg_classes[descriptor_reg_class_id];
  uint32_t location_base = 0;
  uint32_t packing_rank = 0;
  const bool uses_candidate_ordinals =
      loom_low_reg_class_uses_contiguous_physical_register_candidates(
          reg_class);
  if (uses_candidate_ordinals || unit_count == 1) {
    if (candidate_index >= reg_class->allocatable_count) {
      return false;
    }
    const uint16_t candidate_ordinal =
        descriptor_set->physical_register_allocation_ordinals
            [reg_class->physical_register_candidate_start + candidate_index];
    location_base =
        loom_low_physical_candidate(descriptor_set, descriptor_reg_class_id,
                                    candidate_ordinal)
            .location_base;
    packing_rank = candidate_index;
  } else {
    if (candidate_index >= descriptor_set->physical_register_view_count) {
      return false;
    }
    const loom_low_physical_register_view_t* view =
        &descriptor_set->physical_register_views[candidate_index];
    if (view->reg_class_id != descriptor_reg_class_id ||
        view->unit_count != unit_count) {
      return false;
    }
    location_base = view->physical_register_id;
    packing_rank = view->packing_rank;
  }
  if (!loom_low_allocation_storage_explicit_physical_location(
          descriptor_set, descriptor_reg_class_id, location_base, unit_count,
          out_first_candidate_ordinal, out_pressure_extent)) {
    return false;
  }
  *out_location_base = location_base;
  if (out_packing_rank) {
    *out_packing_rank = packing_rank;
  }
  return true;
}

bool loom_low_allocation_storage_assignment_unit_physical_register(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* assignment, uint32_t unit_index,
    uint32_t* out_physical_register_id) {
  IREE_ASSERT_ARGUMENT(out_physical_register_id);
  *out_physical_register_id = UINT32_MAX;
  if (!loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          descriptor_set, assignment) ||
      unit_index >= assignment->location_count) {
    return false;
  }
  if (loom_low_allocation_storage_assignment_uses_physical_candidate_ordinals(
          descriptor_set, assignment)) {
    const loom_low_reg_class_t* reg_class =
        &descriptor_set->reg_classes[assignment->descriptor_reg_class_id];
    if ((uint64_t)assignment->location_base + assignment->location_count >
        reg_class->allocatable_count) {
      return false;
    }
    *out_physical_register_id =
        loom_low_descriptor_set_physical_register_candidate(
            descriptor_set, assignment->descriptor_reg_class_id,
            (uint16_t)(assignment->location_base + unit_index));
    return true;
  }
  loom_low_allocation_explicit_register_location_t location;
  if (!loom_low_allocation_storage_resolve_explicit_register_location(
          descriptor_set, assignment->descriptor_reg_class_id,
          assignment->location_base, assignment->location_count, unit_index,
          &location)) {
    return false;
  }
  *out_physical_register_id = location.requested_unit_physical_register_id;
  return true;
}

bool loom_low_allocation_storage_find_corresponding_subrange_location(
    const loom_low_descriptor_set_t* descriptor_set,
    uint16_t candidate_reg_class_id,
    loom_low_allocation_location_kind_t candidate_location_kind,
    uint32_t candidate_location_count, uint32_t candidate_unit_start,
    const loom_low_allocation_assignment_t* reference,
    uint32_t reference_unit_start, uint32_t unit_count,
    uint32_t* out_candidate_location_base) {
  IREE_ASSERT_ARGUMENT(descriptor_set);
  IREE_ASSERT_ARGUMENT(reference);
  IREE_ASSERT_ARGUMENT(out_candidate_location_base);
  *out_candidate_location_base = UINT32_MAX;
  if (candidate_reg_class_id >= descriptor_set->reg_class_count ||
      unit_count == 0 || candidate_unit_start > candidate_location_count ||
      unit_count > candidate_location_count - candidate_unit_start ||
      reference_unit_start > reference->location_count ||
      unit_count > reference->location_count - reference_unit_start ||
      candidate_location_kind != reference->location_kind ||
      !loom_low_allocation_storage_reg_classes_share(
          descriptor_set, candidate_reg_class_id,
          reference->descriptor_reg_class_id)) {
    return false;
  }

  const loom_low_reg_class_t* candidate_reg_class =
      &descriptor_set->reg_classes[candidate_reg_class_id];
  const bool candidate_is_explicit =
      loom_low_reg_class_uses_explicit_physical_registers(candidate_reg_class);
  const bool reference_is_explicit =
      loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          descriptor_set, reference);
  if (candidate_is_explicit || reference_is_explicit) {
    if (!candidate_is_explicit || !reference_is_explicit) {
      return false;
    }
    // A direct candidate already names the exact storage. Candidates within
    // one class are disjoint, so no other candidate can be a better alias.
    if (candidate_location_count == 1 && reference->location_count == 1 &&
        candidate_reg_class_id == reference->descriptor_reg_class_id) {
      *out_candidate_location_base = reference->location_base;
      return true;
    }
    uint32_t best_candidate_ordinal = UINT32_MAX;
    const uint32_t candidate_count =
        loom_low_allocation_storage_explicit_location_candidate_count(
            descriptor_set, candidate_reg_class_id, candidate_location_count);
    for (uint32_t candidate_index = 0; candidate_index < candidate_count;
         ++candidate_index) {
      uint32_t location_base = 0;
      uint32_t candidate_ordinal = 0;
      if (!loom_low_allocation_storage_explicit_location_candidate(
              descriptor_set, candidate_reg_class_id, candidate_location_count,
              candidate_index, &location_base, &candidate_ordinal,
              /*out_pressure_extent=*/NULL,
              /*out_packing_rank=*/NULL)) {
        continue;
      }
      const loom_low_allocation_assignment_t candidate = {
          .descriptor_reg_class_id = candidate_reg_class_id,
          .location_kind = candidate_location_kind,
          .location_base = location_base,
          .location_count = candidate_location_count,
      };
      if (!loom_low_allocation_storage_assignment_subranges_correspond(
              descriptor_set, &candidate, candidate_unit_start, reference,
              reference_unit_start, unit_count) ||
          candidate_ordinal >= best_candidate_ordinal) {
        continue;
      }
      best_candidate_ordinal = candidate_ordinal;
      *out_candidate_location_base = location_base;
    }
    return *out_candidate_location_base != UINT32_MAX;
  }

  const uint64_t reference_location =
      (uint64_t)reference->location_base + reference_unit_start;
  if (reference_location < candidate_unit_start ||
      reference_location - candidate_unit_start > UINT32_MAX) {
    return false;
  }
  *out_candidate_location_base =
      (uint32_t)(reference_location - candidate_unit_start);
  return true;
}

static bool loom_low_allocation_storage_resolve_explicit_subrange(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* assignment, uint32_t unit_start,
    uint32_t unit_count,
    loom_low_allocation_explicit_register_subrange_t* out_subrange) {
  *out_subrange = (loom_low_allocation_explicit_register_subrange_t){0};
  if (unit_count == 0 || unit_start > assignment->location_count ||
      unit_count > assignment->location_count - unit_start) {
    return false;
  }
  if (!loom_low_allocation_storage_resolve_explicit_register_location(
          descriptor_set, assignment->descriptor_reg_class_id,
          assignment->location_base, assignment->location_count, UINT32_MAX,
          &out_subrange->location)) {
    return false;
  }
  out_subrange->unit_start = unit_start;
  out_subrange->unit_count = unit_count;
  return true;
}

static const loom_low_physical_register_t*
loom_low_allocation_storage_subrange_unit_physical_register(
    const loom_low_descriptor_set_t* descriptor_set,
    uint16_t descriptor_reg_class_id,
    const loom_low_allocation_explicit_register_subrange_t* subrange,
    uint32_t unit_index) {
  IREE_ASSERT_LT(unit_index, subrange->unit_count);
  const uint16_t candidate_ordinal =
      loom_low_allocation_storage_location_unit_candidate_ordinal(
          &subrange->location, subrange->unit_start + unit_index);
  const uint16_t physical_register_id =
      loom_low_descriptor_set_physical_register_candidate(
          descriptor_set, descriptor_reg_class_id, candidate_ordinal);
  return loom_low_descriptor_set_physical_register_at(descriptor_set,
                                                      physical_register_id);
}

static bool loom_low_allocation_storage_sorted_atomic_units_overlap(
    const uint16_t* lhs, uint32_t lhs_count, const uint16_t* rhs,
    uint32_t rhs_count) {
  uint32_t lhs_index = 0;
  uint32_t rhs_index = 0;
  while (lhs_index < lhs_count && rhs_index < rhs_count) {
    if (lhs[lhs_index] == rhs[rhs_index]) {
      return true;
    }
    if (lhs[lhs_index] < rhs[rhs_index]) {
      ++lhs_index;
    } else {
      ++rhs_index;
    }
  }
  return false;
}

static bool loom_low_allocation_storage_sorted_atomic_units_contain(
    const uint16_t* atomic_units, uint16_t atomic_unit_count,
    uint16_t requested_atomic_unit) {
  uint16_t begin = 0;
  uint16_t end = atomic_unit_count;
  while (begin < end) {
    const uint16_t mid = begin + (uint16_t)((end - begin) / 2);
    if (atomic_units[mid] < requested_atomic_unit) {
      begin = mid + 1;
    } else {
      end = mid;
    }
  }
  return begin < atomic_unit_count &&
         atomic_units[begin] == requested_atomic_unit;
}

static uint32_t loom_low_allocation_storage_explicit_subrange_atomic_unit_count(
    const loom_low_descriptor_set_t* descriptor_set,
    uint16_t descriptor_reg_class_id,
    const loom_low_allocation_explicit_register_subrange_t* subrange) {
  uint32_t atomic_unit_count = 0;
  for (uint32_t i = 0; i < subrange->unit_count; ++i) {
    const loom_low_physical_register_t* physical_register =
        loom_low_allocation_storage_subrange_unit_physical_register(
            descriptor_set, descriptor_reg_class_id, subrange, i);
    atomic_unit_count += physical_register->atomic_unit_count;
  }
  return atomic_unit_count;
}

static bool loom_low_allocation_storage_explicit_subrange_contains_atomic_unit(
    const loom_low_descriptor_set_t* descriptor_set,
    uint16_t descriptor_reg_class_id,
    const loom_low_allocation_explicit_register_subrange_t* subrange,
    uint16_t requested_atomic_unit) {
  for (uint32_t i = 0; i < subrange->unit_count; ++i) {
    const loom_low_physical_register_t* physical_register =
        loom_low_allocation_storage_subrange_unit_physical_register(
            descriptor_set, descriptor_reg_class_id, subrange, i);
    const uint16_t* atomic_units =
        descriptor_set->physical_register_atomic_units +
        physical_register->atomic_unit_start;
    if (loom_low_allocation_storage_sorted_atomic_units_contain(
            atomic_units, physical_register->atomic_unit_count,
            requested_atomic_unit)) {
      return true;
    }
  }
  return false;
}

static bool loom_low_allocation_storage_explicit_subrange_storage_sets_equal(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* lhs, uint32_t lhs_start,
    uint32_t lhs_count, const loom_low_allocation_assignment_t* rhs,
    uint32_t rhs_start, uint32_t rhs_count) {
  if (lhs->descriptor_reg_class_id == rhs->descriptor_reg_class_id &&
      loom_low_allocation_storage_assignment_uses_physical_candidate_ordinals(
          descriptor_set, lhs) &&
      loom_low_allocation_storage_assignment_uses_physical_candidate_ordinals(
          descriptor_set, rhs)) {
    return lhs_count == rhs_count &&
           (uint64_t)lhs->location_base + lhs_start ==
               (uint64_t)rhs->location_base + rhs_start;
  }
  if (lhs_count == 1 && rhs_count == 1) {
    uint32_t lhs_physical_register = UINT32_MAX;
    uint32_t rhs_physical_register = UINT32_MAX;
    if (loom_low_allocation_storage_assignment_unit_physical_register(
            descriptor_set, lhs, lhs_start, &lhs_physical_register) &&
        loom_low_allocation_storage_assignment_unit_physical_register(
            descriptor_set, rhs, rhs_start, &rhs_physical_register) &&
        lhs_physical_register == rhs_physical_register) {
      return true;
    }
  }
  loom_low_allocation_explicit_register_subrange_t lhs_subrange;
  loom_low_allocation_explicit_register_subrange_t rhs_subrange;
  if (!loom_low_allocation_storage_resolve_explicit_subrange(
          descriptor_set, lhs, lhs_start, lhs_count, &lhs_subrange) ||
      !loom_low_allocation_storage_resolve_explicit_subrange(
          descriptor_set, rhs, rhs_start, rhs_count, &rhs_subrange)) {
    return false;
  }
  if (lhs_start == 0 && lhs_count == lhs->location_count && rhs_start == 0 &&
      rhs_count == rhs->location_count &&
      lhs_subrange.location.atomic_units != NULL &&
      rhs_subrange.location.atomic_units != NULL) {
    return lhs_subrange.location.atomic_unit_count ==
               rhs_subrange.location.atomic_unit_count &&
           memcmp(lhs_subrange.location.atomic_units,
                  rhs_subrange.location.atomic_units,
                  (iree_host_size_t)lhs_subrange.location.atomic_unit_count *
                      sizeof(*lhs_subrange.location.atomic_units)) == 0;
  }
  const uint32_t lhs_atomic_unit_count =
      loom_low_allocation_storage_explicit_subrange_atomic_unit_count(
          descriptor_set, lhs->descriptor_reg_class_id, &lhs_subrange);
  const uint32_t rhs_atomic_unit_count =
      loom_low_allocation_storage_explicit_subrange_atomic_unit_count(
          descriptor_set, rhs->descriptor_reg_class_id, &rhs_subrange);
  if (lhs_atomic_unit_count != rhs_atomic_unit_count) {
    return false;
  }
  for (uint32_t i = 0; i < lhs_subrange.unit_count; ++i) {
    const loom_low_physical_register_t* physical_register =
        loom_low_allocation_storage_subrange_unit_physical_register(
            descriptor_set, lhs->descriptor_reg_class_id, &lhs_subrange, i);
    const uint16_t* atomic_units =
        descriptor_set->physical_register_atomic_units +
        physical_register->atomic_unit_start;
    for (uint16_t j = 0; j < physical_register->atomic_unit_count; ++j) {
      if (!loom_low_allocation_storage_explicit_subrange_contains_atomic_unit(
              descriptor_set, rhs->descriptor_reg_class_id, &rhs_subrange,
              atomic_units[j])) {
        return false;
      }
    }
  }
  return true;
}

static bool loom_low_allocation_storage_explicit_subranges_correspond(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* lhs, uint32_t lhs_start,
    const loom_low_allocation_assignment_t* rhs, uint32_t rhs_start,
    uint32_t unit_count) {
  if (unit_count == 0) {
    return false;
  }
  if (lhs->descriptor_reg_class_id == rhs->descriptor_reg_class_id &&
      lhs->location_base == rhs->location_base &&
      lhs->location_count == rhs->location_count && lhs_start == rhs_start) {
    return true;
  }
  if (lhs->descriptor_reg_class_id == rhs->descriptor_reg_class_id &&
      loom_low_allocation_storage_assignment_uses_physical_candidate_ordinals(
          descriptor_set, lhs) &&
      loom_low_allocation_storage_assignment_uses_physical_candidate_ordinals(
          descriptor_set, rhs)) {
    return (uint64_t)lhs->location_base + lhs_start ==
           (uint64_t)rhs->location_base + rhs_start;
  }

  loom_low_allocation_explicit_register_subrange_t lhs_subrange;
  loom_low_allocation_explicit_register_subrange_t rhs_subrange;
  if (!loom_low_allocation_storage_resolve_explicit_subrange(
          descriptor_set, lhs, lhs_start, unit_count, &lhs_subrange) ||
      !loom_low_allocation_storage_resolve_explicit_subrange(
          descriptor_set, rhs, rhs_start, unit_count, &rhs_subrange)) {
    return false;
  }
  for (uint32_t i = 0; i < unit_count; ++i) {
    const loom_low_physical_register_t* lhs_register =
        loom_low_allocation_storage_subrange_unit_physical_register(
            descriptor_set, lhs->descriptor_reg_class_id, &lhs_subrange, i);
    const loom_low_physical_register_t* rhs_register =
        loom_low_allocation_storage_subrange_unit_physical_register(
            descriptor_set, rhs->descriptor_reg_class_id, &rhs_subrange, i);
    if (lhs_register == rhs_register) {
      continue;
    }
    if (lhs_register->atomic_unit_count != rhs_register->atomic_unit_count ||
        memcmp(descriptor_set->physical_register_atomic_units +
                   lhs_register->atomic_unit_start,
               descriptor_set->physical_register_atomic_units +
                   rhs_register->atomic_unit_start,
               (iree_host_size_t)lhs_register->atomic_unit_count *
                   sizeof(*descriptor_set->physical_register_atomic_units)) !=
            0) {
      return false;
    }
  }
  return true;
}

static bool loom_low_allocation_storage_explicit_subranges_overlap(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* lhs, uint32_t lhs_start,
    uint32_t lhs_count, const loom_low_allocation_assignment_t* rhs,
    uint32_t rhs_start, uint32_t rhs_count) {
  if (lhs->descriptor_reg_class_id == rhs->descriptor_reg_class_id &&
      loom_low_allocation_storage_assignment_uses_physical_candidate_ordinals(
          descriptor_set, lhs) &&
      loom_low_allocation_storage_assignment_uses_physical_candidate_ordinals(
          descriptor_set, rhs)) {
    const uint64_t lhs_begin = (uint64_t)lhs->location_base + lhs_start;
    const uint64_t rhs_begin = (uint64_t)rhs->location_base + rhs_start;
    return lhs_begin < rhs_begin + rhs_count &&
           rhs_begin < lhs_begin + lhs_count;
  }
  if (lhs_count == 1 && rhs_count == 1) {
    uint32_t lhs_physical_register = UINT32_MAX;
    uint32_t rhs_physical_register = UINT32_MAX;
    if (loom_low_allocation_storage_assignment_unit_physical_register(
            descriptor_set, lhs, lhs_start, &lhs_physical_register) &&
        loom_low_allocation_storage_assignment_unit_physical_register(
            descriptor_set, rhs, rhs_start, &rhs_physical_register) &&
        lhs_physical_register == rhs_physical_register) {
      return true;
    }
  }
  loom_low_allocation_explicit_register_subrange_t lhs_subrange;
  loom_low_allocation_explicit_register_subrange_t rhs_subrange;
  if (!loom_low_allocation_storage_resolve_explicit_subrange(
          descriptor_set, lhs, lhs_start, lhs_count, &lhs_subrange) ||
      !loom_low_allocation_storage_resolve_explicit_subrange(
          descriptor_set, rhs, rhs_start, rhs_count, &rhs_subrange)) {
    return false;
  }
  if (lhs_start == 0 && lhs_count == lhs->location_count && rhs_start == 0 &&
      rhs_count == rhs->location_count &&
      lhs_subrange.location.atomic_units != NULL &&
      rhs_subrange.location.atomic_units != NULL) {
    return loom_low_allocation_storage_sorted_atomic_units_overlap(
        lhs_subrange.location.atomic_units,
        lhs_subrange.location.atomic_unit_count,
        rhs_subrange.location.atomic_units,
        rhs_subrange.location.atomic_unit_count);
  }
  for (uint32_t lhs_index = 0; lhs_index < lhs_subrange.unit_count;
       ++lhs_index) {
    const loom_low_physical_register_t* lhs_physical_register =
        loom_low_allocation_storage_subrange_unit_physical_register(
            descriptor_set, lhs->descriptor_reg_class_id, &lhs_subrange,
            lhs_index);
    const uint16_t* lhs_atomic_units =
        descriptor_set->physical_register_atomic_units +
        lhs_physical_register->atomic_unit_start;
    for (uint32_t rhs_index = 0; rhs_index < rhs_subrange.unit_count;
         ++rhs_index) {
      const loom_low_physical_register_t* rhs_physical_register =
          loom_low_allocation_storage_subrange_unit_physical_register(
              descriptor_set, rhs->descriptor_reg_class_id, &rhs_subrange,
              rhs_index);
      const uint16_t* rhs_atomic_units =
          descriptor_set->physical_register_atomic_units +
          rhs_physical_register->atomic_unit_start;
      if (loom_low_allocation_storage_sorted_atomic_units_overlap(
              lhs_atomic_units, lhs_physical_register->atomic_unit_count,
              rhs_atomic_units, rhs_physical_register->atomic_unit_count)) {
        return true;
      }
    }
  }
  return false;
}

loom_low_allocation_location_kind_t
loom_low_allocation_storage_reg_class_location_kind(
    const loom_low_reg_class_t* reg_class) {
  IREE_ASSERT_ARGUMENT(reg_class);
  if (reg_class->allocatable_count > 0 ||
      iree_any_bit_set(reg_class->flags, LOOM_LOW_REG_CLASS_FLAG_PHYSICAL)) {
    return LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER;
  }
  return LOOM_LOW_ALLOCATION_LOCATION_TARGET_ID;
}

bool loom_low_allocation_storage_assignment_uses_explicit_physical_register(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* assignment) {
  if (assignment->location_kind !=
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER ||
      assignment->descriptor_reg_class_id >= descriptor_set->reg_class_count) {
    return false;
  }
  return loom_low_reg_class_uses_explicit_physical_registers(
      &descriptor_set->reg_classes[assignment->descriptor_reg_class_id]);
}

bool loom_low_allocation_storage_assignment_uses_physical_candidate_ordinals(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* assignment) {
  return loom_low_allocation_storage_assignment_uses_explicit_physical_register(
             descriptor_set, assignment) &&
         loom_low_reg_class_uses_contiguous_physical_register_candidates(
             &descriptor_set->reg_classes[assignment->descriptor_reg_class_id]);
}

uint32_t loom_low_allocation_storage_assignment_atomic_unit_count(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* assignment) {
  if (!loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          descriptor_set, assignment)) {
    return assignment->location_count;
  }
  const loom_low_reg_class_t* reg_class =
      &descriptor_set->reg_classes[assignment->descriptor_reg_class_id];
  if (loom_low_allocation_storage_assignment_uses_physical_candidate_ordinals(
          descriptor_set, assignment)) {
    return (uint32_t)reg_class->storage.explicit_registers.atomic_unit_count *
           assignment->location_count;
  }
  return descriptor_set->physical_registers[assignment->location_base]
      .atomic_unit_count;
}

void loom_low_allocation_storage_assignment_atomic_unit(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* assignment,
    uint32_t atomic_unit_ordinal, uint32_t* out_storage_key,
    uint32_t* out_location) {
  if (!loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          descriptor_set, assignment)) {
    *out_storage_key = loom_low_reg_class_storage_key(
        descriptor_set, assignment->descriptor_reg_class_id);
    *out_location = assignment->location_base + atomic_unit_ordinal;
    return;
  }
  if (!loom_low_allocation_storage_assignment_uses_physical_candidate_ordinals(
          descriptor_set, assignment)) {
    const loom_low_physical_register_t* physical_register =
        &descriptor_set->physical_registers[assignment->location_base];
    *out_storage_key = 0;
    *out_location =
        descriptor_set->physical_register_atomic_units
            [physical_register->atomic_unit_start + atomic_unit_ordinal];
    return;
  }
  const loom_low_reg_class_t* reg_class =
      &descriptor_set->reg_classes[assignment->descriptor_reg_class_id];
  const uint32_t candidate_width =
      reg_class->storage.explicit_registers.atomic_unit_count;
  const uint32_t allocation_unit = atomic_unit_ordinal / candidate_width;
  const uint32_t unit_atomic_ordinal = atomic_unit_ordinal % candidate_width;
  uint32_t physical_register_id = 0;
  const bool resolved =
      loom_low_allocation_storage_assignment_unit_physical_register(
          descriptor_set, assignment, allocation_unit, &physical_register_id);
  IREE_ASSERT_TRUE(resolved);
  const loom_low_physical_register_t* physical_register =
      &descriptor_set->physical_registers[physical_register_id];
  *out_storage_key = 0;
  *out_location =
      descriptor_set->physical_register_atomic_units
          [physical_register->atomic_unit_start + unit_atomic_ordinal];
}

uint32_t loom_low_allocation_storage_assignment_pressure_extent(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* assignment) {
  if (!loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          descriptor_set, assignment)) {
    const uint64_t end =
        (uint64_t)assignment->location_base + assignment->location_count;
    return end > UINT32_MAX ? UINT32_MAX : (uint32_t)end;
  }
  uint32_t pressure_extent = 0;
  const bool resolved = loom_low_allocation_storage_explicit_physical_location(
      descriptor_set, assignment->descriptor_reg_class_id,
      assignment->location_base, assignment->location_count,
      /*out_first_candidate_ordinal=*/NULL, &pressure_extent);
  IREE_ASSERT_TRUE(resolved);
  return pressure_extent;
}

bool loom_low_allocation_storage_reg_classes_share(
    const loom_low_descriptor_set_t* descriptor_set, uint16_t lhs_reg_class_id,
    uint16_t rhs_reg_class_id) {
  IREE_ASSERT_ARGUMENT(descriptor_set);
  if (lhs_reg_class_id == rhs_reg_class_id) {
    return true;
  }
  if (lhs_reg_class_id >= descriptor_set->reg_class_count ||
      rhs_reg_class_id >= descriptor_set->reg_class_count) {
    return false;
  }
  const bool lhs_is_explicit =
      loom_low_reg_class_uses_explicit_physical_registers(
          &descriptor_set->reg_classes[lhs_reg_class_id]);
  const bool rhs_is_explicit =
      loom_low_reg_class_uses_explicit_physical_registers(
          &descriptor_set->reg_classes[rhs_reg_class_id]);
  if (lhs_is_explicit || rhs_is_explicit) {
    return lhs_is_explicit && rhs_is_explicit;
  }
  return loom_low_reg_class_storage_key(descriptor_set, lhs_reg_class_id) ==
         loom_low_reg_class_storage_key(descriptor_set, rhs_reg_class_id);
}

bool loom_low_allocation_storage_assignment_classes_share(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* lhs,
    const loom_low_allocation_assignment_t* rhs) {
  IREE_ASSERT_ARGUMENT(descriptor_set);
  IREE_ASSERT_ARGUMENT(lhs);
  IREE_ASSERT_ARGUMENT(rhs);
  return lhs->location_kind == rhs->location_kind &&
         loom_low_allocation_storage_reg_classes_share(
             descriptor_set, lhs->descriptor_reg_class_id,
             rhs->descriptor_reg_class_id);
}

bool loom_low_allocation_storage_assignment_ranges_equal(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* lhs,
    const loom_low_allocation_assignment_t* rhs) {
  IREE_ASSERT_ARGUMENT(descriptor_set);
  IREE_ASSERT_ARGUMENT(lhs);
  IREE_ASSERT_ARGUMENT(rhs);
  if (lhs->location_count == 0 || rhs->location_count == 0 ||
      !loom_low_allocation_storage_assignment_classes_share(descriptor_set, lhs,
                                                            rhs)) {
    return false;
  }
  // Direct candidates in one class have disjoint storage by construction.
  if (lhs->descriptor_reg_class_id == rhs->descriptor_reg_class_id &&
      lhs->location_count == 1 && rhs->location_count == 1) {
    return lhs->location_base == rhs->location_base;
  }
  const bool lhs_is_explicit =
      loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          descriptor_set, lhs);
  const bool rhs_is_explicit =
      loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          descriptor_set, rhs);
  if (lhs_is_explicit || rhs_is_explicit) {
    if (!lhs_is_explicit || !rhs_is_explicit) {
      return false;
    }
    const bool lhs_is_range =
        loom_low_allocation_storage_assignment_uses_physical_candidate_ordinals(
            descriptor_set, lhs);
    const bool rhs_is_range =
        loom_low_allocation_storage_assignment_uses_physical_candidate_ordinals(
            descriptor_set, rhs);
    if (lhs_is_range || rhs_is_range) {
      return loom_low_allocation_storage_explicit_subrange_storage_sets_equal(
          descriptor_set, lhs, 0, lhs->location_count, rhs, 0,
          rhs->location_count);
    }
    const loom_low_physical_register_t* lhs_register =
        &descriptor_set->physical_registers[lhs->location_base];
    const loom_low_physical_register_t* rhs_register =
        &descriptor_set->physical_registers[rhs->location_base];
    return lhs_register->atomic_unit_count == rhs_register->atomic_unit_count &&
           memcmp(descriptor_set->physical_register_atomic_units +
                      lhs_register->atomic_unit_start,
                  descriptor_set->physical_register_atomic_units +
                      rhs_register->atomic_unit_start,
                  lhs_register->atomic_unit_count * sizeof(uint16_t)) == 0;
  }
  return lhs->location_base == rhs->location_base &&
         lhs->location_count == rhs->location_count;
}

bool loom_low_allocation_storage_assignment_locations_correspond(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* lhs,
    const loom_low_allocation_assignment_t* rhs) {
  IREE_ASSERT_ARGUMENT(descriptor_set);
  IREE_ASSERT_ARGUMENT(lhs);
  IREE_ASSERT_ARGUMENT(rhs);
  if (lhs->location_count != rhs->location_count) {
    return false;
  }
  if (lhs->location_count != 0) {
    return loom_low_allocation_storage_assignment_subranges_correspond(
        descriptor_set, lhs, 0, rhs, 0, lhs->location_count);
  }
  return lhs->location_base == rhs->location_base &&
         lhs->location_count == rhs->location_count &&
         loom_low_allocation_storage_assignment_classes_share(descriptor_set,
                                                              lhs, rhs);
}

bool loom_low_physical_registers_overlap(
    const loom_low_descriptor_set_t* descriptor_set, uint32_t lhs_register_id,
    uint32_t rhs_register_id) {
  const loom_low_physical_register_t* lhs_register =
      &descriptor_set->physical_registers[lhs_register_id];
  const loom_low_physical_register_t* rhs_register =
      &descriptor_set->physical_registers[rhs_register_id];
  return loom_low_allocation_storage_sorted_atomic_units_overlap(
      descriptor_set->physical_register_atomic_units +
          lhs_register->atomic_unit_start,
      lhs_register->atomic_unit_count,
      descriptor_set->physical_register_atomic_units +
          rhs_register->atomic_unit_start,
      rhs_register->atomic_unit_count);
}

bool loom_low_allocation_storage_assignment_ranges_overlap(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* lhs,
    const loom_low_allocation_assignment_t* rhs) {
  IREE_ASSERT_ARGUMENT(descriptor_set);
  IREE_ASSERT_ARGUMENT(lhs);
  IREE_ASSERT_ARGUMENT(rhs);
  if (lhs->location_count == 0 || rhs->location_count == 0 ||
      !loom_low_allocation_storage_assignment_classes_share(descriptor_set, lhs,
                                                            rhs)) {
    return false;
  }
  if (lhs->descriptor_reg_class_id == rhs->descriptor_reg_class_id &&
      lhs->location_count == 1 && rhs->location_count == 1) {
    return lhs->location_base == rhs->location_base;
  }
  const bool lhs_is_explicit =
      loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          descriptor_set, lhs);
  const bool rhs_is_explicit =
      loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          descriptor_set, rhs);
  if (lhs_is_explicit || rhs_is_explicit) {
    if (!lhs_is_explicit || !rhs_is_explicit) {
      return false;
    }
    const bool lhs_is_range =
        loom_low_allocation_storage_assignment_uses_physical_candidate_ordinals(
            descriptor_set, lhs);
    const bool rhs_is_range =
        loom_low_allocation_storage_assignment_uses_physical_candidate_ordinals(
            descriptor_set, rhs);
    if (lhs_is_range || rhs_is_range) {
      return loom_low_allocation_storage_explicit_subranges_overlap(
          descriptor_set, lhs, 0, lhs->location_count, rhs, 0,
          rhs->location_count);
    }
    return loom_low_physical_registers_overlap(
        descriptor_set, lhs->location_base, rhs->location_base);
  }
  const uint64_t lhs_begin = lhs->location_base;
  const uint64_t rhs_begin = rhs->location_base;
  const uint64_t lhs_end = lhs_begin + lhs->location_count;
  const uint64_t rhs_end = rhs_begin + rhs->location_count;
  return lhs_begin < rhs_end && rhs_begin < lhs_end;
}

bool loom_low_allocation_storage_assignment_subranges_correspond(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* lhs, uint32_t lhs_start,
    const loom_low_allocation_assignment_t* rhs, uint32_t rhs_start,
    uint32_t unit_count) {
  IREE_ASSERT_ARGUMENT(descriptor_set);
  IREE_ASSERT_ARGUMENT(lhs);
  IREE_ASSERT_ARGUMENT(rhs);
  if (unit_count == 0 || !loom_low_allocation_storage_assignment_classes_share(
                             descriptor_set, lhs, rhs)) {
    return false;
  }
  if (loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          descriptor_set, lhs) ||
      loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          descriptor_set, rhs)) {
    return loom_low_allocation_storage_explicit_subranges_correspond(
        descriptor_set, lhs, lhs_start, rhs, rhs_start, unit_count);
  }
  return (uint64_t)lhs->location_base + lhs_start ==
         (uint64_t)rhs->location_base + rhs_start;
}

bool loom_low_allocation_storage_assignment_subranges_overlap(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* lhs, uint32_t lhs_start,
    const loom_low_allocation_assignment_t* rhs, uint32_t rhs_start,
    uint32_t unit_count) {
  IREE_ASSERT_ARGUMENT(descriptor_set);
  IREE_ASSERT_ARGUMENT(lhs);
  IREE_ASSERT_ARGUMENT(rhs);
  if (!loom_low_allocation_storage_assignment_classes_share(descriptor_set, lhs,
                                                            rhs)) {
    return false;
  }
  if (loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          descriptor_set, lhs) ||
      loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          descriptor_set, rhs)) {
    return loom_low_allocation_storage_explicit_subranges_overlap(
        descriptor_set, lhs, lhs_start, unit_count, rhs, rhs_start, unit_count);
  }
  const uint64_t lhs_begin = (uint64_t)lhs->location_base + lhs_start;
  const uint64_t rhs_begin = (uint64_t)rhs->location_base + rhs_start;
  const uint64_t lhs_end = lhs_begin + unit_count;
  const uint64_t rhs_end = rhs_begin + unit_count;
  return lhs_begin < rhs_end && rhs_begin < lhs_end;
}

bool loom_low_allocation_storage_relation_satisfied(
    const loom_low_descriptor_set_t* descriptor_set,
    loom_low_placement_relation_kind_t kind, uint32_t result_unit_offset,
    uint32_t source_unit_offset, uint32_t unit_count, uint32_t location_mask,
    const loom_low_allocation_assignment_t* result_assignment,
    const loom_low_allocation_assignment_t* source_assignment) {
  IREE_ASSERT_ARGUMENT(descriptor_set);
  IREE_ASSERT_ARGUMENT(result_assignment);
  IREE_ASSERT_ARGUMENT(source_assignment);
  IREE_ASSERT_LE(result_unit_offset, result_assignment->unit_count);
  IREE_ASSERT_LE(unit_count,
                 result_assignment->unit_count - result_unit_offset);
  IREE_ASSERT_LE(source_unit_offset, source_assignment->unit_count);
  IREE_ASSERT_LE(unit_count,
                 source_assignment->unit_count - source_unit_offset);

  switch (kind) {
    case LOOM_LOW_PLACEMENT_RELATION_SAME_STORAGE:
    case LOOM_LOW_PLACEMENT_RELATION_SUBRANGE:
    case LOOM_LOW_PLACEMENT_RELATION_CONTIGUOUS_PART:
      return loom_low_allocation_storage_assignment_subranges_correspond(
          descriptor_set, result_assignment, result_unit_offset,
          source_assignment, source_unit_offset, unit_count);
    case LOOM_LOW_PLACEMENT_RELATION_DIFFERENT_MASKED_LOCATION:
      IREE_ASSERT_NE(location_mask, 0u);
      if (!loom_low_allocation_storage_assignment_classes_share(
              descriptor_set, result_assignment, source_assignment)) {
        return false;
      }
      if (loom_low_allocation_storage_assignment_uses_explicit_physical_register(
              descriptor_set, result_assignment)) {
        return false;
      }
      return ((((uint64_t)result_assignment->location_base +
                result_unit_offset) ^
               ((uint64_t)source_assignment->location_base +
                source_unit_offset)) &
              location_mask) != 0;
    case LOOM_LOW_PLACEMENT_RELATION_DISJOINT_STORAGE:
      return !loom_low_allocation_storage_assignment_subranges_overlap(
          descriptor_set, result_assignment, result_unit_offset,
          source_assignment, source_unit_offset, unit_count);
    case LOOM_LOW_PLACEMENT_RELATION_SAME_REGISTER_ORDINAL: {
      if (result_unit_offset != 0 || source_unit_offset != 0 ||
          unit_count != 1 ||
          result_assignment->location_kind !=
              LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER ||
          source_assignment->location_kind !=
              LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER ||
          result_assignment->location_count != 1 ||
          source_assignment->location_count != 1) {
        return false;
      }
      uint16_t result_candidate_ordinal = 0;
      uint16_t source_candidate_ordinal = 0;
      return loom_low_find_physical_candidate_ordinal(
                 descriptor_set, result_assignment->descriptor_reg_class_id,
                 result_assignment->location_base, &result_candidate_ordinal) &&
             loom_low_find_physical_candidate_ordinal(
                 descriptor_set, source_assignment->descriptor_reg_class_id,
                 source_assignment->location_base, &source_candidate_ordinal) &&
             result_candidate_ordinal == source_candidate_ordinal;
    }
    default:
      return false;
  }
}

bool loom_low_allocation_storage_placement_relation_satisfied(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_placement_relation_t* relation,
    const loom_low_allocation_assignment_t* result_assignment,
    const loom_low_allocation_assignment_t* source_assignment) {
  return loom_low_allocation_storage_relation_satisfied(
      descriptor_set, relation->kind, relation->result_unit_offset,
      relation->source_unit_offset, relation->unit_count,
      relation->location_mask, result_assignment, source_assignment);
}
