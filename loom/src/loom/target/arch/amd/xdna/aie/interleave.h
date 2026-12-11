// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Even/odd permutations over 512-bit AIE packets.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE_INTERLEAVE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE_INTERLEAVE_H_

#include "loom/codegen/low/lower/lower.h"
#include "loom/ops/vector/interleave.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
  LOOM_AIE_INTERLEAVE_PACKET_BYTES = 64,
  LOOM_AIE_INTERLEAVE_NO_SHUFFLE = UINT8_MAX,
};

typedef struct loom_aie_interleave_rules_t {
  // Instruction that materializes the shuffle selector.
  uint32_t constant;
  // Scalar register bank read by VSHUFFLE.
  uint16_t control_class;
  // Low selectors for zip and unzip, indexed by log2(row bytes).
  uint8_t selectors[2][6];
} loom_aie_interleave_rules_t;

typedef struct loom_aie_interleave_plan_t {
  // Byte geometry, including the contiguous run below the selected axis.
  loom_vector_interleave_packet_plan_t route;
  // First of two adjacent selectors, or LOOM_AIE_INTERLEAVE_NO_SHUFFLE.
  uint8_t low_control;
} loom_aie_interleave_plan_t;

// Plans a verified interleave or deinterleave against the projected types.
// Rows without a shuffle selector retain their byte route.
bool loom_aie_plan_interleave(const loom_aie_interleave_rules_t* rules,
                              const loom_op_t* op, loom_type_t source,
                              loom_type_t result,
                              uint16_t physical_element_bits,
                              uint8_t maximum_packets,
                              loom_aie_interleave_plan_t* out_plan);

// Identifies the permutation and its physical lowering in the plan report.
iree_string_view_t loom_aie_interleave_plan_key(
    const loom_aie_interleave_plan_t* plan, bool predicate);

// Shuffles X packets in source-major order into packets in result-major order.
// The selected descriptor writes one X, optionally in the low half of a pair.
iree_status_t loom_aie_emit_interleave_shuffles(
    loom_low_lower_context_t* context, loom_location_id_t location,
    const loom_aie_interleave_rules_t* rules,
    const loom_aie_interleave_plan_t* plan, uint32_t shuffle,
    loom_type_t result_type, const loom_value_id_t* inputs,
    loom_value_id_t* outputs);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE_INTERLEAVE_H_
