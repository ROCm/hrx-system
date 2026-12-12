// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Descriptor-alias-aware allocation storage predicates. Assignment queries
// consume valid producer-owned locations; candidate/view queries establish
// whether a prospective location is legal before constructing an assignment.

#ifndef LOOM_CODEGEN_LOW_ALLOCATION_STORAGE_H_
#define LOOM_CODEGEN_LOW_ALLOCATION_STORAGE_H_

#include "iree/base/api.h"
#include "loom/codegen/low/allocation/assignment.h"
#include "loom/codegen/low/descriptors.h"
#include "loom/codegen/low/placement.h"

#ifdef __cplusplus
extern "C" {
#endif

// Maps a generated register class's spill space to its function-local storage
// domain. The slot space must be known, as established by descriptor
// generation.
loom_storage_space_t loom_low_allocation_storage_space_for_spill_slot(
    loom_low_spill_slot_space_t slot_space);

// Returns the allocation location kind used for values in |reg_class|.
loom_low_allocation_location_kind_t
loom_low_allocation_storage_reg_class_location_kind(
    const loom_low_reg_class_t* reg_class);

// Returns true when |assignment| uses an explicit physical-register class.
bool loom_low_allocation_storage_assignment_uses_explicit_physical_register(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* assignment);

// Returns true when |assignment| uses a candidate-ordinal location in an
// explicit physical-register class.
bool loom_low_allocation_storage_assignment_uses_physical_candidate_ordinals(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* assignment);

// Both coordinates of one explicit physical candidate.
typedef struct loom_low_physical_candidate_t {
  // Assignment, reservation and pressure coordinate in this register class.
  uint16_t location_base;
  // Concrete register ID for moves, clobbers and atomic storage comparisons.
  uint16_t register_id;
} loom_low_physical_candidate_t;

// Resolves a class ordinal once for consumers of either coordinate.
static inline loom_low_physical_candidate_t loom_low_physical_candidate(
    const loom_low_descriptor_set_t* descriptor_set, uint16_t reg_class_id,
    uint16_t ordinal) {
  const loom_low_reg_class_t* reg_class =
      &descriptor_set->reg_classes[reg_class_id];
  const uint16_t register_id =
      descriptor_set->physical_register_candidate_ids
          [reg_class->physical_register_candidate_start + ordinal];
  const loom_low_physical_candidate_t candidate = {
      loom_low_reg_class_uses_contiguous_physical_register_candidates(reg_class)
          ? ordinal
          : register_id,
      register_id,
  };
  return candidate;
}

// Resolves the class ordinal of a single-unit physical assignment. An
// aggregate view with no direct candidate cannot satisfy an ordinal tie.
static inline bool loom_low_find_physical_candidate_ordinal(
    const loom_low_descriptor_set_t* descriptor_set, uint16_t reg_class_id,
    uint32_t location_base, uint16_t* out_ordinal) {
  const loom_low_reg_class_t* reg_class =
      &descriptor_set->reg_classes[reg_class_id];
  if (loom_low_reg_class_uses_contiguous_physical_register_candidates(
          reg_class)) {
    *out_ordinal = (uint16_t)location_base;
    return location_base < reg_class->allocatable_count;
  }
  return loom_low_descriptor_set_find_physical_register_candidate(
      descriptor_set, reg_class_id, location_base, out_ordinal);
}

// Returns whether two concrete registers share any atomic storage.
bool loom_low_physical_registers_overlap(
    const loom_low_descriptor_set_t* descriptor_set, uint32_t lhs_register_id,
    uint32_t rhs_register_id);

// Returns true when |location_base| names a legal ordered |unit_count|-unit
// location in |descriptor_reg_class_id|. Locations are either contiguous
// class-candidate ordinal ranges or physical register/view IDs, as selected by
// the register class. The returned pressure extent is one past the highest
// direct candidate ordinal occupied by the location.
bool loom_low_allocation_storage_explicit_physical_location(
    const loom_low_descriptor_set_t* descriptor_set,
    uint16_t descriptor_reg_class_id, uint32_t location_base,
    uint32_t unit_count, uint32_t* out_first_candidate_ordinal,
    uint32_t* out_pressure_extent);

// Returns the scan bound for allocation candidates of the explicit physical
// location described by |descriptor_reg_class_id| and |unit_count|.
uint32_t loom_low_allocation_storage_explicit_location_candidate_count(
    const loom_low_descriptor_set_t* descriptor_set,
    uint16_t descriptor_reg_class_id, uint32_t unit_count);

// Resolves one allocation-order candidate within the scan bound above. Returns
// false when the indexed aggregate view belongs to another class or width, or
// when a contiguous range misses the class alignment or extends past capacity.
bool loom_low_allocation_storage_explicit_location_candidate(
    const loom_low_descriptor_set_t* descriptor_set,
    uint16_t descriptor_reg_class_id, uint32_t unit_count,
    uint32_t candidate_index, uint32_t* out_location_base,
    uint32_t* out_first_candidate_ordinal, uint32_t* out_pressure_extent,
    uint32_t* out_packing_rank);

// Resolves one logical unit of an explicit physical-register assignment to
// the direct class-candidate register that names it.
bool loom_low_allocation_storage_assignment_unit_physical_register(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* assignment, uint32_t unit_index,
    uint32_t* out_physical_register_id);

// Finds a location for a |candidate_location_count|-unit assignment whose
// |candidate_unit_start| subrange corresponds unit-for-unit with the selected
// |reference| subrange. Explicit physical-register classes search their
// candidate ranges or declared register views instead of assuming physical
// register IDs are linear.
bool loom_low_allocation_storage_find_corresponding_subrange_location(
    const loom_low_descriptor_set_t* descriptor_set,
    uint16_t candidate_reg_class_id,
    loom_low_allocation_location_kind_t candidate_location_kind,
    uint32_t candidate_location_count, uint32_t candidate_unit_start,
    const loom_low_allocation_assignment_t* reference,
    uint32_t reference_unit_start, uint32_t unit_count,
    uint32_t* out_candidate_location_base);

// Returns the number of atomic storage units used to index |assignment|.
// Linear assignments return |location_count|; explicit physical-register
// views return their arbitrary atomic-unit set size.
uint32_t loom_low_allocation_storage_assignment_atomic_unit_count(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* assignment);

// Resolves one assignment atomic unit to its storage namespace and location.
// |atomic_unit_ordinal| must be less than the count returned above.
void loom_low_allocation_storage_assignment_atomic_unit(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* assignment,
    uint32_t atomic_unit_ordinal, uint32_t* out_storage_key,
    uint32_t* out_location);

// Returns the class-local pressure extent of |assignment|. Linear assignments
// use their exclusive numeric end; explicit physical-register views use one
// past their highest occupied direct-candidate preference ordinal.
uint32_t loom_low_allocation_storage_assignment_pressure_extent(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* assignment);

// Returns true when the two descriptor register classes address the same
// backing storage space. Linear classes share when they are the same class or
// opt into the same non-zero alias set. All explicit physical-register classes
// share the descriptor set's global atomic-unit namespace.
bool loom_low_allocation_storage_reg_classes_share(
    const loom_low_descriptor_set_t* descriptor_set, uint16_t lhs_reg_class_id,
    uint16_t rhs_reg_class_id);

// Returns true when two assignments name the same target-visible storage space
// under |descriptor_set|'s alias contracts.
bool loom_low_allocation_storage_assignment_classes_share(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* lhs,
    const loom_low_allocation_assignment_t* rhs);

// Returns true when two assignments cover the same non-empty, unordered set of
// target storage units under |descriptor_set|'s alias contracts. Logical unit
// order is deliberately ignored; value transport uses ordered correspondence.
bool loom_low_allocation_storage_assignment_ranges_equal(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* lhs,
    const loom_low_allocation_assignment_t* rhs);

// Returns true when equal-length assignments correspond unit-for-unit under
// |descriptor_set|'s alias contracts. Empty assignments correspond when their
// storage classes and empty locations match.
bool loom_low_allocation_storage_assignment_locations_correspond(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* lhs,
    const loom_low_allocation_assignment_t* rhs);

// Returns true when two non-empty assignments overlap in target storage under
// |descriptor_set|'s alias contracts.
bool loom_low_allocation_storage_assignment_ranges_overlap(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* lhs,
    const loom_low_allocation_assignment_t* rhs);

// Returns true when two same-length assignment subranges correspond in logical
// unit order under |descriptor_set|'s alias contracts. Unit N on the left must
// name the same target storage as unit N on the right.
bool loom_low_allocation_storage_assignment_subranges_correspond(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* lhs, uint32_t lhs_start,
    const loom_low_allocation_assignment_t* rhs, uint32_t rhs_start,
    uint32_t unit_count);

// Returns true when two same-length assignment subranges overlap in target
// storage under |descriptor_set|'s alias contracts.
bool loom_low_allocation_storage_assignment_subranges_overlap(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* lhs, uint32_t lhs_start,
    const loom_low_allocation_assignment_t* rhs, uint32_t rhs_start,
    uint32_t unit_count);

// Returns true when assignments satisfy a concrete placement relation.
bool loom_low_allocation_storage_placement_relation_satisfied(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_placement_relation_t* relation,
    const loom_low_allocation_assignment_t* result_assignment,
    const loom_low_allocation_assignment_t* source_assignment);

// Tests the shared predicate semantics without materializing a placement row.
// Explicit physical registers are interpreted by their declared views and
// candidate ordinals, never by arithmetic on their encoded register IDs.
bool loom_low_allocation_storage_relation_satisfied(
    const loom_low_descriptor_set_t* descriptor_set,
    loom_low_placement_relation_kind_t kind, uint32_t result_unit_offset,
    uint32_t source_unit_offset, uint32_t unit_count, uint32_t location_mask,
    const loom_low_allocation_assignment_t* result_assignment,
    const loom_low_allocation_assignment_t* source_assignment);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_ALLOCATION_STORAGE_H_
