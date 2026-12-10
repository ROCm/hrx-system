// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/lower.h"

#include "loom/ops/vector/ops.h"
#include "loom/target/arch/amd/xdna/aie/matrix.h"
#include "loom/target/arch/amd/xdna/aie4/core_contract.h"
#include "loom/target/arch/amd/xdna/aie4/core_contract_lower_rules.h"
#include "loom/target/arch/amd/xdna/aie4/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/core_index.inl"
#include "loom/target/arch/amd/xdna/error_catalog.h"

static const loom_aie_matrix_assignment_t kAssignments[] = {
    {AIE4_CORE_DESCRIPTOR_REF_CORE_BROADCAST_ZA,
     AIE4_CORE_REG_CLASS_ID_AIE4_ZA},
    {AIE4_CORE_DESCRIPTOR_REF_CORE_ACTIVATE_ZB, AIE4_CORE_REG_CLASS_ID_AIE4_ZB},
};

// All byte modes use the same native opcode. The control word independently
// selects left and right signedness and whether the accumulator is read.
#define LOOM_AIE4_BYTE_PRODUCT \
  {AIE4_CORE_DESCRIPTOR_REF_CORE_MMUL_I, AIE4_CORE_DESCRIPTOR_REF_CORE_MMAC_I}
static const loom_aie_matrix_rules_t kMatrix = {
    .constant = AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_RV8,
    .control_class = AIE4_CORE_REG_CLASS_ID_AIE4_RV8,
    .accumulator_class = AIE4_CORE_REG_CLASS_ID_AIE4_CM,
    .accumulator_units = 2,
    .assignments = kAssignments,
    .operations =
        {
            [LOOM_AIE_MATRIX_NUMERIC_S8S8] = LOOM_AIE4_BYTE_PRODUCT,
            [LOOM_AIE_MATRIX_NUMERIC_U8S8] = LOOM_AIE4_BYTE_PRODUCT,
            [LOOM_AIE_MATRIX_NUMERIC_S8U8] = LOOM_AIE4_BYTE_PRODUCT,
            [LOOM_AIE_MATRIX_NUMERIC_U8U8] = LOOM_AIE4_BYTE_PRODUCT,
            [LOOM_AIE_MATRIX_NUMERIC_BFP] = {UINT32_MAX, UINT32_MAX},
        },
};
#undef LOOM_AIE4_BYTE_PRODUCT

static uint16_t loom_aie4_vector_class(loom_type_t type) {
  if (loom_type_is_vector(type) && loom_type_rank(type) == 1 &&
      !loom_type_dim_is_dynamic_at(type, 0) &&
      loom_type_dim_static_size_at(type, 0) == 64) {
    switch (loom_type_element_type(type)) {
      case LOOM_SCALAR_TYPE_I8:
        return AIE4_CORE_REG_CLASS_ID_AIE4_X;
      case LOOM_SCALAR_TYPE_I32:
        return kMatrix.accumulator_class;
      default:
        break;
    }
  }
  return UINT16_MAX;
}

static bool loom_aie4_vector_supported(
    void* user_data, const loom_target_facts_t* target_facts,
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    loom_value_id_t value_id, loom_type_t type) {
  return loom_aie4_vector_class(type) != UINT16_MAX;
}

static iree_status_t loom_aie4_map_type(void* user_data,
                                        loom_low_lower_context_t* context,
                                        const loom_op_t* source_op,
                                        loom_type_t type,
                                        loom_type_t* out_type) {
  uint16_t reg_class = loom_type_is_buffer(type) ? AIE4_CORE_REG_CLASS_ID_AIE4_P
                                                 : loom_aie4_vector_class(type);
  if (loom_type_is_scalar(type)) {
    switch (loom_type_element_type(type)) {
      case LOOM_SCALAR_TYPE_INDEX:
      case LOOM_SCALAR_TYPE_OFFSET:
      case LOOM_SCALAR_TYPE_I32:
        reg_class = AIE4_CORE_REG_CLASS_ID_AIE4_RV8;
        break;
      default:
        break;
    }
  }
  if (reg_class == UINT16_MAX) {
    return loom_low_lower_emit_source_type_unsupported(context, source_op,
                                                       IREE_SV("source"), type);
  }
  const uint16_t units =
      reg_class == kMatrix.accumulator_class ? kMatrix.accumulator_units : 1;
  return loom_low_lower_make_register_type(context, reg_class, units, out_type);
}

static iree_status_t loom_aie4_preselect(void* user_data,
                                         loom_low_lower_context_t* context,
                                         const loom_op_t* source_op,
                                         loom_low_lower_plan_t* out_plan) {
  *out_plan = loom_low_lower_plan_empty();
  if (loom_vector_mma_isa(source_op)) {
    return loom_aie_select_matrix_plan(&kMatrix, 0, context, source_op,
                                       out_plan);
  }
  return iree_ok_status();
}

static void loom_aie4_mark_demands(void* user_data,
                                   loom_low_lower_context_t* context,
                                   const loom_op_t* source_op,
                                   loom_low_lower_plan_t plan) {
  loom_aie_mark_matrix_plan_demands(context, source_op, plan);
}

static iree_status_t loom_aie4_describe_plan(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_low_lower_plan_t plan, bool is_elided,
    uint64_t execution_count_plus_one,
    loom_low_lower_plan_report_t* out_report) {
  loom_aie_describe_matrix_plan(context, source_op, plan, out_report);
  return iree_ok_status();
}

static iree_status_t loom_aie4_emit_op(void* user_data,
                                       loom_low_lower_context_t* context,
                                       const loom_op_t* source_op,
                                       loom_low_lower_plan_t plan) {
  return loom_aie_emit_matrix_plan(context, source_op, plan);
}

static const loom_low_lower_policy_t kCore = {
    .name = IREE_SVL("amd-xdna-aie4-core-low-lower"),
    .error_catalog = &loom_xdna_error_catalog,
    .source_vector_carrier_supported = {.fn = loom_aie4_vector_supported},
    .map_type = {.fn = loom_aie4_map_type},
    .contract = LOOM_AIE4_CORE_CONTRACT,
    .descriptor_matrix =
        {
            .options = loom_aie_descriptor_matrix_options,
            .query = loom_aie_descriptor_matrix_query,
            .user_data = (void*)&kMatrix,
        },
    .preselect_op = {.fn = loom_aie4_preselect},
    .mark_plan_storage_demands = {.fn = loom_aie4_mark_demands},
    .describe_plan = {.fn = loom_aie4_describe_plan},
    .emit_op = {.fn = loom_aie4_emit_op},
};

void loom_aie4_low_lower_policy_registry_initialize(
    loom_low_lower_policy_registry_t* out_registry) {
  static const loom_low_lower_policy_registry_entry_t kEntries[] = {
      {.contract_set_stable_id = AIE4_CORE_DESCRIPTOR_SET_ID, .policy = &kCore},
  };
  loom_low_lower_policy_registry_initialize_from_entries(
      kEntries, IREE_ARRAYSIZE(kEntries), out_registry);
}
