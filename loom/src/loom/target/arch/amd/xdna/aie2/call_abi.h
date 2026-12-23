// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AIE2 module-internal direct-call ABI classification.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2_CALL_ABI_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2_CALL_ABI_H_

#include "loom/codegen/low/allocation/call.h"
#include "loom/codegen/low/allocation/target_constraints.h"
#include "loom/ir/types.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
  // r0-r7 carry scalar arguments; returns use r0-r1.
  LOOM_AIE2_CALL_ABI_SCALAR_ARGUMENT_REGISTER_COUNT = 8,
  LOOM_AIE2_CALL_ABI_SCALAR_RETURN_REGISTER_COUNT = 2,
  // p0-p5 carry pointer arguments; returns use p0-p1.
  LOOM_AIE2_CALL_ABI_POINTER_ARGUMENT_REGISTER_COUNT = 6,
  LOOM_AIE2_CALL_ABI_POINTER_RETURN_REGISTER_COUNT = 2,
  // l0-l7 carry 64-bit scalar and eL predicate payloads.
  LOOM_AIE2_CALL_ABI_L_REGISTER_COUNT = 8,
};

// Per-class argument or result demand and the cursor consumed when binding an
// admitted Low signature.
typedef struct loom_aie2_call_abi_requirements_t {
  // Allocation units in the scalar eR bank.
  uint32_t scalar_units;
  // Allocation units in the pointer eP bank.
  uint32_t pointer_units;
  // Allocation units in the 64-bit eL bank.
  uint32_t l_units;
  // Allocation units in the vector banks.
  uint32_t vec128_units;
  uint32_t vec256_units;
  uint32_t vec512_units;
  uint32_t vec1024_units;
  // Allocation units in the accumulator banks.
  uint32_t acc256_units;
  uint32_t acc512_units;
  uint32_t acc1024_units;
} loom_aie2_call_abi_requirements_t;

// Adds the physical direct-call carrier required by one source type. Buffers
// and views pass their data address in one pointer register. Returns false
// when the type has no representation in the module-internal direct-call ABI.
bool loom_aie2_call_abi_add_source_type(
    loom_type_t source_type,
    loom_aie2_call_abi_requirements_t* inout_requirements);

// Adds the physical direct-call carrier required by one lowered type. Returns
// false for register classes or tuple widths without a direct call carrier.
bool loom_aie2_call_abi_add_low_type(
    loom_type_t low_type,
    loom_aie2_call_abi_requirements_t* inout_requirements);

// Returns true when one argument side fits the fixed register ABI.
bool loom_aie2_call_abi_requirements_fit(
    loom_aie2_call_abi_requirements_t requirements);

// Returns true when one result side fits the fixed register ABI.
bool loom_aie2_call_abi_results_fit(
    loom_aie2_call_abi_requirements_t requirements);

// Binds a carrier in an admitted Low signature. Start with an empty cursor for
// each argument or result list and consume its values in source order.
loom_low_allocation_abi_location_t loom_aie2_call_abi_select_location(
    loom_type_t low_type, loom_aie2_call_abi_requirements_t* cursor);

// Returns the reserved callee-saved range descriptions for AIE2 functions.
// The returned borrowed array remains valid for the program lifetime.
iree_host_size_t loom_aie2_call_abi_reserved_ranges(
    const loom_low_allocation_reserved_range_t** out_ranges);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2_CALL_ABI_H_
