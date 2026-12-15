// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Register transport and caller-visible effects of module-local AIE4 calls.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_CALL_ABI_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_CALL_ABI_H_

#include "iree/base/internal/arena.h"
#include "loom/codegen/low/allocation/call.h"
#include "loom/codegen/low/descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/core_encoding_types.inl"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_aie4_register_set_t {
  // Atomic hardware registers in the order of the core descriptor set.
  uint64_t words[(LOOM_AIE4_REGISTER_UNIT_COUNT + 63) / 64];
} loom_aie4_register_set_t;

// Assigns one side of a call as parallel, aligned register tuples. A nonleaf
// needs a scratch address register while saving and restoring its link. Returns
// false if the values cannot be carried together in registers.
bool loom_aie4_call_bind_values(const loom_module_t* module,
                                const loom_value_id_t* values, uint16_t count,
                                bool saves_link,
                                loom_low_allocation_abi_location_t* locations,
                                loom_aie4_register_set_t* writes);

// Adds every atomic register touched by the written physical operands of one
// emitted instruction, including composed registers and implicit state.
void loom_aie4_call_record_writes(const loom_low_descriptor_set_t* set,
                                  uint32_t mask, const uint16_t* registers,
                                  loom_aie4_register_set_t* writes);

// Projects the completed transitive effects into the allocator's storage order.
// The arena owns the returned list. The only possible failure is allocation.
iree_status_t loom_aie4_call_clobbers(
    const loom_aie4_register_set_t* writes, iree_arena_allocator_t* arena,
    loom_low_call_clobber_list_t* out_clobbers);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_CALL_ABI_H_
