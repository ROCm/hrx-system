// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AMD XDNA AIE2P source-to-target-Low lowering policy.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_LOWER_LOWER_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_LOWER_LOWER_H_

#include "loom/codegen/low/lower/lower.h"

#ifdef __cplusplus
extern "C" {
#endif

// Dense target-owned identity retained after source operation selection.
// Concrete source kinds are classified once; every later lowering phase
// dispatches on this semantic family without rediscovering source identity.
typedef enum loom_aie2p_plan_kind_e {
  LOOM_AIE2P_PLAN_FIFO_STATE_IMPORT = 0,
  LOOM_AIE2P_PLAN_VECTOR_TRANSFER_SCALAR_PACKETS = 1,
  LOOM_AIE2P_PLAN_VECTOR_CONSTRUCT_PUSH = 2,
  LOOM_AIE2P_PLAN_MATRIX_MMA_M8N8K8 = 3,
  LOOM_AIE2P_PLAN_INTERLEAVE_NATIVE = 4,
  LOOM_AIE2P_PLAN_TRANSPOSE_STATIC = 5,
  LOOM_AIE2P_PLAN_SHUFFLE_FIXED = 6,
  LOOM_AIE2P_PLAN_GATHER_IMMUTABLE = 7,
  LOOM_AIE2P_PLAN_RODATA_ADDRESS = 8,
  LOOM_AIE2P_PLAN_COUNT_ = 9,
} loom_aie2p_plan_kind_t;

// Number of native EX registers holding a packed block-float payload.
// Plain vectors and schemas stored in ordinary registers return zero.
uint16_t loom_aie2p_bfp_register_count(
    const loom_value_fact_table_t* fact_table, loom_value_id_t value,
    loom_type_t type);

// Returns the AIE2P compute-tile core lowering policy.
//
// Logical scalar values of up to 32 bits occupy one eR register; 64-bit values
// occupy two. Ordinary static vectors retain an ordered X- or Y-register
// carrier by payload width, independently of their logical rank. Specialized
// flat accumulator and matrix operand shapes retain their distinct register
// classes. Static i1 vectors of up to 128 elements occupy one or two ordered
// cross-width eL predicate registers. Their physical domain is the l8-l15
// intersection addressable by the native 8-, 16-, and 32-bit predicate forms.
// Source operations are selected through the generated AIE2P core descriptor
// rules.
const loom_low_lower_policy_t* loom_aie2p_core_low_lower_policy(void);

// Initializes the AIE2P target-contract to lowering-policy registry.
void loom_aie2p_low_lower_policy_registry_initialize(
    loom_low_lower_policy_registry_t* out_registry);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_LOWER_LOWER_H_
