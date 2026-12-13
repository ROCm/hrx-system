// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AIE2P underaligned vector transfers through a scalar address cursor.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_LOWER_VECTOR_TRANSFER_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_LOWER_VECTOR_TRANSFER_H_

#include "loom/target/arch/amd/xdna/aie2p/lower/lower.h"

#ifdef __cplusplus
extern "C" {
#endif

// Queries the packet shape while retaining the authored transfer bounds.
iree_status_t loom_aie2p_query_vector_transfer_contract(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_op_t* source_op,
    loom_target_contract_query_result_t* out_result);

// Plans a transfer between SRAM and the native vector carrier.
iree_status_t loom_aie2p_prepare_vector_transfer_plan(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_low_lower_plan_t* out_plan);

// Marks the complete byte offset and any store payload needed by |plan|.
void loom_aie2p_mark_vector_transfer_plan_demands(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t plan);

// Describes the transfer direction for compile reports.
void loom_aie2p_describe_vector_transfer_plan(
    loom_low_lower_plan_t plan, loom_low_lower_plan_report_t* out_report);

// Emits one advancing memory cursor per vector packet.
iree_status_t loom_aie2p_emit_vector_transfer_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t plan);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_LOWER_VECTOR_TRANSFER_H_
