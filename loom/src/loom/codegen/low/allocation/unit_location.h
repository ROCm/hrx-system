// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Concrete per-unit target storage locations.

#ifndef LOOM_CODEGEN_LOW_ALLOCATION_UNIT_LOCATION_H_
#define LOOM_CODEGEN_LOW_ALLOCATION_UNIT_LOCATION_H_

#include "iree/base/api.h"
#include "loom/codegen/low/allocation/assignment.h"
#include "loom/codegen/low/allocation/move.h"
#include "loom/codegen/low/descriptors.h"

#ifdef __cplusplus
extern "C" {
#endif

// Returns the concrete storage location for one in-range unit of |assignment|.
loom_low_move_location_t loom_low_allocation_assignment_unit_location(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_assignment_t* assignment, uint32_t unit_index);

// Atomic storage of one resolved unit. An explicit move location already
// names the physical register, even if the original assignment used candidate
// ordinals. Linear locations occupy one unit within their class alias set.
typedef struct loom_low_unit_storage_t {
  // Global atomic register namespace or the class's linear storage namespace.
  uint32_t key;
  // Linear unit location when physical_register is NULL.
  uint32_t linear_location;
  // Register whose atomic units this location occupies, or NULL.
  const loom_low_physical_register_t* physical_register;
} loom_low_unit_storage_t;

// Resolves one concrete location to its atomic storage without an inverse
// lookup into the register class's candidate list.
static inline loom_low_unit_storage_t loom_low_unit_storage(
    const loom_low_descriptor_set_t* descriptor_set,
    loom_low_move_location_t location) {
  const uint32_t key = loom_low_reg_class_storage_key(
      descriptor_set, location.descriptor_reg_class_id);
  const bool is_explicit = location.location_kind ==
                               LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER &&
                           key == 0;
  const loom_low_unit_storage_t storage = {
      key,
      location.location,
      is_explicit ? &descriptor_set->physical_registers[location.location]
                  : NULL,
  };
  return storage;
}

// Returns the number of distinct storage units occupied by the location.
static inline uint32_t loom_low_unit_storage_count(
    loom_low_unit_storage_t storage) {
  return storage.physical_register
             ? storage.physical_register->atomic_unit_count
             : 1;
}

// Returns the location of an in-range atomic unit within storage.key.
static inline uint32_t loom_low_unit_storage_location(
    const loom_low_descriptor_set_t* descriptor_set,
    loom_low_unit_storage_t storage, uint32_t atomic_unit) {
  return storage.physical_register
             ? descriptor_set->physical_register_atomic_units
                   [storage.physical_register->atomic_unit_start + atomic_unit]
             : storage.linear_location;
}

// Returns true when two unit locations name the same concrete unit.
bool loom_low_allocation_unit_locations_equal(
    const loom_low_move_location_t* lhs, const loom_low_move_location_t* rhs);

// Returns true when two unit locations are in the same allocation storage
// class. This ignores the concrete unit ordinal.
bool loom_low_allocation_unit_storage_classes_equal(
    const loom_low_move_location_t* lhs, const loom_low_move_location_t* rhs);

// Returns true when |source| to |destination| requires a target-register move.
bool loom_low_allocation_unit_locations_form_register_move(
    const loom_low_move_location_t* source,
    const loom_low_move_location_t* destination);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_ALLOCATION_UNIT_LOCATION_H_
