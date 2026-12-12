// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_VECTOR_TRANSFER_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_VECTOR_TRANSFER_H_

#include "loom/codegen/low/lower/lower.h"

#ifdef __cplusplus
extern "C" {
#endif

// Recognizes dense transfers that need multiple accesses to tile memory.
iree_status_t loom_aie4_query_vector_transfer(
    const loom_target_contract_query_environment_t* environment,
    const loom_op_t* op, loom_target_contract_query_result_t* out_result);

// Selects a cursor over the operation's retained source-memory access.
void loom_aie4_select_vector_transfer(loom_low_lower_context_t* context,
                                      const loom_op_t* op,
                                      loom_low_lower_plan_id_t id,
                                      loom_low_lower_plan_t* out_plan);

// Retains the origin, affine byte offset, and captured store value.
void loom_aie4_mark_vector_transfer(loom_low_lower_context_t* context,
                                    const loom_op_t* op,
                                    loom_low_lower_plan_t plan);

// Loads or stores exactly the active bytes of the packed vector.
iree_status_t loom_aie4_emit_vector_transfer(loom_low_lower_context_t* context,
                                             const loom_op_t* op,
                                             loom_low_lower_plan_t plan);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_VECTOR_TRANSFER_H_
