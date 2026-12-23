// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Native AIE matrix contraction lowering.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE_MATRIX_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE_MATRIX_H_

#include "loom/analysis/contract_vector.h"
#include "loom/codegen/low/lower/lower.h"

#ifdef __cplusplus
extern "C" {
#endif

// Integer modes use bit 0 for an unsigned LHS and bit 1 for an unsigned RHS.
typedef enum loom_aie_matrix_numeric_mode_e {
  LOOM_AIE_MATRIX_NUMERIC_SS = 0,
  LOOM_AIE_MATRIX_NUMERIC_US = 1,
  LOOM_AIE_MATRIX_NUMERIC_SU = 2,
  LOOM_AIE_MATRIX_NUMERIC_UU = 3,
  LOOM_AIE_MATRIX_NUMERIC_BFP = 4,
  LOOM_AIE_MATRIX_NUMERIC_BF16 = 5,
  LOOM_AIE_MATRIX_NUMERIC_COUNT_ = 6,
} loom_aie_matrix_numeric_mode_t;

// Complete assignment of an implicit right-hand matrix operand.
typedef struct loom_aie_matrix_assignment_t {
  // Instruction projecting one value onto the next physical state.
  uint32_t descriptor;
  // Register class representing the whole new state.
  uint16_t result_class;
} loom_aie_matrix_assignment_t;

typedef struct loom_aie_matrix_instructions_t {
  // Descriptor for a product starting at zero, or UINT32_MAX if unsupported.
  uint32_t multiply;
  // Descriptor for extending a live accumulator.
  uint32_t accumulate;
} loom_aie_matrix_instructions_t;

typedef struct loom_aie_matrix_rules_t {
  // Descriptor that materializes the numeric control word.
  uint32_t constant;
  // Register class accepted for the control word.
  uint16_t control_class;
  // Register class holding the full output tile.
  uint16_t accumulator_class;
  // Consecutive units forming the output tile in that class.
  uint16_t accumulator_units;
  // Native dense tile dimensions. Zero selects the shared 8x8x8 default.
  uint16_t block_m;
  uint16_t block_n;
  uint16_t block_k;
  // K extent selecting BF16 accumulation. Zero selects 32.
  uint16_t bf16_k;
  // 32-bit payload word count for the accumulator tile. Zero selects 64.
  uint16_t accumulator_payload_words;
  // Numeric control word for BF16 accumulation.
  uint16_t bf16_control;
  // Two steps to stage and activate an 8x8 RHS in a weight bank, or NULL
  // for direct operands. A packed RHS arrives in the active bank already.
  const loom_aie_matrix_assignment_t* bank_broadcast;
  // Optional signed i32 clamp after a complete integer product. Without this
  // primitive, the vector legalizer expands initialized saturating sums.
  iree_status_t (*emit_saturating_add)(loom_low_lower_context_t* context,
                                       loom_location_id_t location,
                                       loom_value_id_t product,
                                       loom_value_id_t init,
                                       loom_type_t result_type,
                                       loom_value_id_t* out_result);
  // Native instructions by input and accumulator format.
  loom_aie_matrix_instructions_t operations[LOOM_AIE_MATRIX_NUMERIC_COUNT_];
} loom_aie_matrix_rules_t;

// Supplies AIE options for the shared vector.mma contract adapter.
iree_status_t loom_aie_descriptor_matrix_options(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_target_contract_descriptor_matrix_rule_t* rule,
    loom_contract_vector_mma_options_t* out_options);

// Selects the native AIE matrix packet for a generic matrix contract.
iree_status_t loom_aie_descriptor_matrix_query(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_target_contract_descriptor_matrix_rule_t* rule,
    const loom_op_t* source_op, const loom_contract_request_t* request,
    loom_target_contract_query_result_t* out_result);

// Selects a native matrix plan.
iree_status_t loom_aie_select_matrix_plan(const loom_aie_matrix_rules_t* rules,
                                          loom_low_lower_plan_id_t id,
                                          loom_low_lower_context_t* context,
                                          const loom_op_t* source_op,
                                          loom_low_lower_plan_t* out_plan);

// Marks source values required to emit a selected matrix plan.
void loom_aie_mark_matrix_plan_demands(loom_low_lower_context_t* context,
                                       const loom_op_t* source_op,
                                       loom_low_lower_plan_t plan);

// Describes a selected matrix plan for compile reports.
void loom_aie_describe_matrix_plan(loom_low_lower_context_t* context,
                                   const loom_op_t* source_op,
                                   loom_low_lower_plan_t plan,
                                   loom_low_lower_plan_report_t* out_report);

// Emits a selected matrix plan into target Low.
iree_status_t loom_aie_emit_matrix_plan(loom_low_lower_context_t* context,
                                        const loom_op_t* source_op,
                                        loom_low_lower_plan_t plan);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE_MATRIX_H_
