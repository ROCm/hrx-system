// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_EMIT_SPIRV_FUNCTION_MEMORY_H_
#define LOOM_TARGET_EMIT_SPIRV_FUNCTION_MEMORY_H_

#include "loom/target/arch/spirv/packet_rows.h"
#include "loom/target/emit/spirv/function_emitter.h"
#include "loom/target/emit/spirv/module_values.h"

#ifdef __cplusplus
extern "C" {
#endif

// Appends a payload access ending in the memory access mask and alignment.
iree_status_t loom_spirv_emit_aligned_instruction(
    loom_spirv_emit_state_t* state, const loom_spirv_packet_row_t* row,
    const uint32_t* operands, iree_host_size_t operand_count);

// Interns a Memory Semantics constant in the current function.
// Barriers specify the class to order. Ordered atomics apply to all classes
// accessed by the entry point, which may differ from the atomic pointer's.
iree_status_t loom_spirv_emit_memory_semantics(loom_spirv_emit_state_t* state,
                                               uint32_t semantics,
                                               uint32_t* out_id);

// Includes a callee's effects in this function and retains the calling context.
iree_status_t loom_spirv_include_function_memory(
    loom_spirv_emit_state_t* state, loom_spirv_function_memory_t* callee);

// Resolves recorded operands once the module model and callers are complete.
void loom_spirv_resolve_function_memory(loom_spirv_function_memory_t* memory,
                                        loom_spirv_module_builder_t* builder);

// Emits a load into the reserved |value| ID or a store of that ID. |alignment|
// describes the final pointer in bytes. The pointee and register types can
// differ for storage-only narrow components.
iree_status_t loom_spirv_emit_memory_transfer(
    loom_spirv_emit_state_t* state, const loom_spirv_packet_row_t* row,
    uint32_t access_mask, uint32_t alignment,
    const loom_spirv_module_value_ref_t* pointer,
    const loom_spirv_module_value_ref_t* value);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_EMIT_SPIRV_FUNCTION_MEMORY_H_
