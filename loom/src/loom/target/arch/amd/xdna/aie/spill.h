// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Native tile-local traffic for the shared allocator's retained spill
// decisions.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE_SPILL_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE_SPILL_H_

#include "loom/codegen/low/allocation_materialization.h"

#ifdef __cplusplus
extern "C" {
#endif

// One native component of a register payload. Byte positions are affine in
// the logical unit and complete slot size, allowing packed component planes.
typedef struct loom_aie_spill_piece_t {
  // Native descriptor ordinals, indexed by store and explicit pointer
  // addressing.
  uint16_t descriptors[2][2];
  // Loads preserving already defined parts, indexed by explicit pointer
  // addressing.
  uint16_t continuation_descriptors[2];
  // Constant byte position within the component plane.
  uint16_t byte_offset;
  // Byte stride between logical units within this component plane.
  uint16_t unit_byte_stride;
  // Bytes per complete slot unit preceding this component plane.
  uint16_t plane_byte_stride;
  // Defined register parts transferred, or zero for a complete carrier.
  uint32_t register_parts;
} loom_aie_spill_piece_t;

// Native transfer for a complete carrier or one chunk of a register tuple.
// Multiple pieces construct disjoint parts through tied continuations.
typedef struct loom_aie_spill_recipe_t {
  // Native carrier class; a differing source class uses an ordinary Low copy.
  uint16_t reg_class_id;
  // First component in the immutable piece table.
  uint16_t piece_start;
  // Number of native components transferred in order.
  uint8_t piece_count;
  // Number of logical register units per recipe instance.
  uint8_t unit_count;
} loom_aie_spill_recipe_t;

// Instructions for accessing reservations outside the SP-relative immediate.
typedef struct loom_aie_spill_stack_t {
  // Reads the stack pointer into an ordinary pointer register.
  uint16_t read_pointer;
  // Builds a signed stack displacement.
  uint16_t displacement;
  // Adds the displacement to the pointer.
  uint16_t add;
  // Register class of the displacement.
  uint16_t modifier_class;
} loom_aie_spill_stack_t;

// Build-time verified transfers for every spillable register carrier.
typedef struct loom_aie_spill_set_t {
  // Single-unit and optional aligned pair recipes by register class.
  const uint8_t (*class_recipes)[2];
  // Chunk shapes referenced by the class index.
  const loom_aie_spill_recipe_t* recipes;
  // Native accesses composing each chunk.
  const loom_aie_spill_piece_t* pieces;
  // Address register for explicitly addressed transfers.
  uint16_t pointer_class;
  // Addressing forms used when the target supplies stack depths.
  loom_aie_spill_stack_t stack;
} loom_aie_spill_set_t;

// Selects per-action native traffic from the retained generic spill plan.
// Optional |stack_depths| anchor reservations below SP. Otherwise the target
// assigns each private reservation an absolute address in tile memory.
iree_status_t loom_aie_spill_plan_native(
    const loom_aie_spill_set_t* set, const uint64_t* stack_depths,
    const loom_low_allocation_table_t* table,
    const loom_low_allocation_spill_plan_t* spill_plans,
    const loom_low_spill_materialization_plan_t* materialization_plan,
    iree_arena_allocator_t* arena,
    loom_low_spill_materialization_traffic_plan_t* out_plan);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE_SPILL_H_
