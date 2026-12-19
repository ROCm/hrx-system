// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AMDGPU lowering for ordinary scalar numeric conversions.

#ifndef LOOM_TARGET_ARCH_AMDGPU_LOWER_VALUE_SCALAR_CONVERSION_H_
#define LOOM_TARGET_ARCH_AMDGPU_LOWER_VALUE_SCALAR_CONVERSION_H_

#include "loom/codegen/low/lower/lower.h"
#include "loom/target/arch/amdgpu/lower/plan.h"
#include "loom/target/low_legality.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum loom_amdgpu_scalar_conversion_op_group_e {
  LOOM_AMDGPU_SCALAR_CONVERSION_OP_TRUNCI = 0,
  LOOM_AMDGPU_SCALAR_CONVERSION_OP_EXTF,
  LOOM_AMDGPU_SCALAR_CONVERSION_OP_FPTRUNC,
  LOOM_AMDGPU_SCALAR_CONVERSION_OP_EXTSI,
  LOOM_AMDGPU_SCALAR_CONVERSION_OP_EXTUI,
  LOOM_AMDGPU_SCALAR_CONVERSION_OP_SITOFP,
  LOOM_AMDGPU_SCALAR_CONVERSION_OP_UITOFP,
  LOOM_AMDGPU_SCALAR_CONVERSION_OP_FPTOSI,
  LOOM_AMDGPU_SCALAR_CONVERSION_OP_FPTOUI,
  LOOM_AMDGPU_SCALAR_CONVERSION_OP_BITCAST,
  LOOM_AMDGPU_SCALAR_CONVERSION_OP_COUNT_,
} loom_amdgpu_scalar_conversion_op_group_t;

// Returns the scalar numeric conversion family for |op_kind|.
loom_amdgpu_scalar_conversion_op_group_t loom_amdgpu_scalar_conversion_op_group(
    loom_op_kind_t op_kind);

// Queries scalar conversion capability from local facts and descriptors.
// Retains the semantic plan when the caller supplies a value domain and
// target state. Descriptor-owned conversions keep precedence.
iree_status_t loom_amdgpu_query_scalar_conversion_contract(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_op_t* source_op,
    loom_target_contract_query_result_t* out_result);

// Selects an AMDGPU scalar conversion plan.
iree_status_t loom_amdgpu_select_scalar_conversion_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_scalar_conversion_plan_t* out_plan, bool* out_selected);

// Publishes identity carriers and retains selected source materializations.
iree_status_t loom_amdgpu_finalize_scalar_conversion_plan(
    loom_low_lower_context_t* context,
    loom_amdgpu_scalar_conversion_plan_t* plan);

// Retains bit zero of an integer source in the result's planned predicate
// representation: SCC, a durable SGPR Boolean, or a native lane mask.
// Shared by scalar truncation and numeric index casts.
iree_status_t loom_amdgpu_lower_integer_to_predicate(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t source, loom_value_id_t result, loom_type_t result_type);

// Lowers an AMDGPU scalar conversion plan.
iree_status_t loom_amdgpu_lower_scalar_conversion(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_scalar_conversion_plan_t* plan);

// Verifies AMDGPU low legality for scalar conversions.
iree_status_t loom_amdgpu_low_legality_verify_scalar_conversion(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMDGPU_LOWER_VALUE_SCALAR_CONVERSION_H_
