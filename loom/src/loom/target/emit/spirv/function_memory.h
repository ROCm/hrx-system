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
