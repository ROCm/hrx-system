// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Bit-preserving transposes within and across 512-bit AIE vector packets.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE_TRANSPOSE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE_TRANSPOSE_H_

#include "loom/codegen/low/lower/lower.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
  LOOM_AIE_TRANSPOSE_MAX_PACKETS = 4,
  // Exchange packets 1 and 2 without issuing an instruction.
  LOOM_AIE_TRANSPOSE_EXCHANGE = 127,
  // Use consecutive selectors on each pair of packets.
  LOOM_AIE_TRANSPOSE_PAIR = 128,
};

typedef struct loom_aie_transpose_route_t {
  // Single selectors, paired selectors, or a packet exchange. Zero ends a
  // shorter route. The generator proves the composed byte map for each row.
  uint8_t steps[4];
} loom_aie_transpose_route_t;

// Indexed by the three bit positions delimiting adjacent fields in a byte
// address. All triples from [0, 8] fit in 84 rows per core.
extern const loom_aie_transpose_route_t loom_aie2p_transpose_routes[];
extern const loom_aie_transpose_route_t loom_aie4_transpose_routes[];

typedef struct loom_aie_transpose_rules_t {
  // Materializes a VSHUFFLE control.
  uint32_t shuffle_constant;
  // Writes one X from two X operands and a control.
  uint32_t shuffle;
  // Materializes a VSHIFT byte distance.
  uint32_t shift_constant;
  // Shifts a pair of X registers by a scalar byte distance.
  uint32_t shift;
  // Selects between two X registers with one bit per byte.
  uint32_t select;
  // Register class for shuffle controls.
  uint16_t shuffle_class;
  // Register class for byte distances.
  uint16_t shift_class;
  // Constructs the core-specific 64-bit byte selector for an irregular swap.
  iree_status_t (*emit_selector)(void* user_data, uint64_t mask,
                                 loom_value_id_t* out_value);
} loom_aie_transpose_rules_t;

typedef struct loom_aie_transpose_plan_t {
  // Sequence for an exchange of adjacent power-of-two dimensions.
  loom_aie_transpose_route_t route;
  // Number of X packets participating in the permutation.
  uint8_t packet_count;
  // Physical size of each lane after unpacking predicates.
  uint8_t lane_bytes;
  // Core-specific carrier family selected for both source and result.
  uint8_t carrier;
  // Switch stages following the plan for an irregular permutation.
  uint8_t stage_count;
} loom_aie_transpose_plan_t;

// Retains a route for a verified, addressable transpose. An identity inherits
// the source binding and needs no plan storage (NULL target_data).
iree_status_t loom_aie_select_transpose_plan(
    loom_low_lower_context_t* context, const loom_op_t* op,
    const loom_aie_transpose_route_t* routes, uint8_t lane_bytes,
    uint8_t carrier, loom_type_t result_type, loom_low_lower_plan_id_t id,
    loom_low_lower_plan_t* out_plan);

// Identifies the selected permutation mechanism for compiler reports.
iree_string_view_t loom_aie_transpose_plan_key(
    const loom_aie_transpose_plan_t* plan, bool predicate);

// Replaces the source X packets in place with the permuted packets.
// |selector_data| bridges the core's mask carrier for irregular shapes.
iree_status_t loom_aie_emit_transpose_packets(
    loom_low_lower_context_t* context, loom_location_id_t location,
    const loom_aie_transpose_rules_t* rules,
    const loom_aie_transpose_plan_t* plan, loom_type_t packet_type,
    void* selector_data, loom_value_id_t* packets);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE_TRANSPOSE_H_
