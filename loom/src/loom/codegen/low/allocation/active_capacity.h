// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Simultaneous storage demand of the assignment calendar and operand ranges.

#ifndef LOOM_CODEGEN_LOW_ALLOCATION_ACTIVE_CAPACITY_H_
#define LOOM_CODEGEN_LOW_ALLOCATION_ACTIVE_CAPACITY_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/analysis/liveness.h"
#include "loom/codegen/low/allocation/concat_affinity.h"
#include "loom/codegen/low/allocation/unit_liveness.h"
#include "loom/codegen/low/descriptors.h"
#include "loom/codegen/low/placement.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_low_allocation_active_capacity_t {
  // One past the last storage end, including dead definition reservations.
  iree_host_size_t program_point_count;
  // Upper bound on simultaneously indexed atomic units, including aliases.
  iree_host_size_t unit_count;
} loom_low_allocation_active_capacity_t;

// Bounds active storage before assignment. A placement component can reserve
// storage at its earliest acquisition or when an upstream producer requests
// a downstream concat via |concat_affinity|. Each assignment remains charged
// through its own storage end, including aliases of the same physical units.
//
// Work is linear in values, placement relations, units, and program points.
// Temporary storage is released before returning the two scalar bounds.
iree_status_t loom_low_allocation_active_capacity_calculate(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_liveness_analysis_t* liveness,
    const loom_low_allocation_unit_liveness_t* unit_liveness,
    const loom_low_placement_table_t* placement,
    const loom_low_allocation_concat_affinity_t* concat_affinity,
    iree_arena_block_pool_t* block_pool,
    loom_low_allocation_active_capacity_t* out_capacity);

// Measures concurrent demand for the first |addressable_unit_count| registers
// of a linear bank. Each interval confined to that prefix contributes its
// full width from acquisition through its storage end. Overlapping SSA views
// can share storage, so this is a placement preference capped at the prefix
// size. The preference is zero if no interval in the bank can address the
// registers beyond the prefix.
//
// |placement| supplies the operand constraints that established the prefix.
// |capacity| was calculated for these same tables. The temporary calendar
// borrows the tail of |scratch_arena| and is released before returning.
iree_status_t loom_low_allocation_active_capacity_prefix_units(
    const loom_low_allocation_active_capacity_t* capacity,
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_liveness_analysis_t* liveness,
    const loom_low_allocation_unit_liveness_t* unit_liveness,
    const loom_low_placement_table_t* placement,
    uint16_t descriptor_reg_class_id, uint16_t addressable_unit_count,
    iree_arena_allocator_t* scratch_arena, uint16_t* out_units);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_ALLOCATION_ACTIVE_CAPACITY_H_
