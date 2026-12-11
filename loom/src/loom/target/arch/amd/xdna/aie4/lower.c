// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/lower.h"

#include "loom/ops/low/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/target/arch/amd/xdna/aie/matrix.h"
#include "loom/target/arch/amd/xdna/aie/vector_memory.h"
#include "loom/target/arch/amd/xdna/aie4/core_contract.h"
#include "loom/target/arch/amd/xdna/aie4/core_contract_lower_rules.h"
#include "loom/target/arch/amd/xdna/aie4/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/core_index.inl"
#include "loom/target/arch/amd/xdna/error_catalog.h"

static iree_status_t loom_aie4_emit_register_op(
    loom_low_lower_context_t* context, loom_location_id_t location,
    uint32_t ordinal, const loom_value_id_t* operands,
    iree_host_size_t operand_count, loom_type_t result_type,
    loom_value_id_t* out_value) {
  const loom_low_descriptor_set_t* set =
      loom_low_lower_context_descriptor_set(context);
  const loom_low_lower_resolved_descriptor_t instruction = {
      .descriptor = &set->descriptors[ordinal]};
  loom_op_t* op;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
      context, &instruction, operands, operand_count,
      loom_named_attr_slice_empty(), &result_type, 1, NULL, 0, location, &op));
  *out_value = loom_low_op_results(op).values[0];
  return iree_ok_status();
}

// Controlled VADD takes one accumulator half and one vector. Its signed
// word mode uses crVecSat=1 to include INT32_MIN in the saturation range.
// The three-register VADD always wraps.
static iree_status_t loom_aie4_emit_saturating_add(
    loom_low_lower_context_t* context, loom_location_id_t location,
    loom_value_id_t product, loom_value_id_t init, loom_type_t result_type,
    loom_value_id_t* out_result) {
  loom_value_id_t mode, control;
  IREE_RETURN_IF_ERROR(loom_aie_emit_matrix_control(
      context, location, AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_VECSAT,
      AIE4_CORE_REG_CLASS_ID_AIE4_VECSAT, 1, &mode));
  // Signed X and VMAC 16x16 B-mode select 32 signed word additions.
  const uint16_t add_control = (1u << 9) | (1u << 3);
  IREE_RETURN_IF_ERROR(loom_aie_emit_matrix_control(
      context, location, AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_RV8,
      AIE4_CORE_REG_CLASS_ID_AIE4_RV8, add_control, &control));
  loom_type_t vector_type, half_type;
  IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
      context, AIE4_CORE_REG_CLASS_ID_AIE4_X, 2, &vector_type));
  IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
      context, AIE4_CORE_REG_CLASS_ID_AIE4_CM, 1, &half_type));
  static const uint32_t kMoves[2] = {
      AIE4_CORE_DESCRIPTOR_REF_CORE_VMOV_DM_LOW,
      AIE4_CORE_DESCRIPTOR_REF_CORE_VMOV_DM_HIGH};
  static const uint32_t kAdds[2] = {AIE4_CORE_DESCRIPTOR_REF_CORE_VADD_DM_LOW,
                                    AIE4_CORE_DESCRIPTOR_REF_CORE_VADD_DM_HIGH};
  // Products can issue well ahead of a dependent sum. Keep them in the
  // larger accumulator bank and use the vector pair for the live addend.
  loom_value_id_t halves[2];
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(halves); ++i) {
    loom_value_id_t addend, sum;
    IREE_RETURN_IF_ERROR(loom_aie4_emit_register_op(
        context, location, kMoves[i], &init, 1, vector_type, &addend));
    const loom_value_id_t args[] = {product, addend, control, mode};
    IREE_RETURN_IF_ERROR(loom_aie4_emit_register_op(context, location, kAdds[i],
                                                    args, IREE_ARRAYSIZE(args),
                                                    vector_type, &sum));
    IREE_RETURN_IF_ERROR(loom_aie4_emit_register_op(
        context, location, AIE4_CORE_DESCRIPTOR_REF_CORE_VMOV_Y, &sum, 1,
        half_type, &halves[i]));
  }
  loom_op_t* concat;
  IREE_RETURN_IF_ERROR(loom_low_concat_build(
      loom_low_lower_context_builder(context), halves, IREE_ARRAYSIZE(halves),
      result_type, location, &concat));
  *out_result = loom_low_concat_result(concat);
  return iree_ok_status();
}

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
    .emit_saturating_add = loom_aie4_emit_saturating_add,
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

static bool loom_aie4_is_matrix_accumulator(loom_scalar_type_t element,
                                            uint64_t lanes) {
  return element == LOOM_SCALAR_TYPE_I32 && lanes == 64;
}

// Floating arithmetic reads and writes a Y register even when the source
// only observes its low lanes. Reserving the pair keeps a running F32 sum
// in place. Transfers still touch exactly the bytes in the source view.
static uint16_t loom_aie4_vector_class(loom_type_t type, uint16_t* out_units) {
  uint64_t lanes = 0;
  if (!loom_type_is_vector(type) ||
      !loom_type_static_element_count(type, &lanes) || !lanes) {
    return UINT16_MAX;
  }
  const loom_scalar_type_t element = loom_type_element_type(type);
  if (loom_aie4_is_matrix_accumulator(element, lanes)) {
    *out_units = kMatrix.accumulator_units;
    return kMatrix.accumulator_class;
  }
  if (lanes > 128 ||
      !loom_scalar_type_set_contains(
          LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD | LOOM_SCALAR_TYPE_SET_FLOAT,
          element)) {
    return UINT16_MAX;
  }
  const uint32_t bits = (uint32_t)lanes * loom_scalar_type_bitwidth(element);
  if (bits > 1024) {
    return UINT16_MAX;
  }
  *out_units = element == LOOM_SCALAR_TYPE_F32 || bits > 512 ? 2 : 1;
  return AIE4_CORE_REG_CLASS_ID_AIE4_X;
}

static bool loom_aie4_vector_supported(
    void* user_data, const loom_target_facts_t* target_facts,
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    loom_value_id_t value_id, loom_type_t type) {
  uint16_t units;
  return loom_aie4_vector_class(type, &units) != UINT16_MAX;
}

static iree_status_t loom_aie4_map_type(void* user_data,
                                        loom_low_lower_context_t* context,
                                        const loom_op_t* source_op,
                                        loom_type_t type,
                                        loom_type_t* out_type) {
  uint16_t units = 1;
  uint16_t reg_class = loom_type_is_buffer(type)
                           ? AIE4_CORE_REG_CLASS_ID_AIE4_P
                           : loom_aie4_vector_class(type, &units);
  if (loom_type_is_scalar(type)) {
    switch (loom_type_element_type(type)) {
      case LOOM_SCALAR_TYPE_INDEX:
      case LOOM_SCALAR_TYPE_OFFSET:
      case LOOM_SCALAR_TYPE_I1:
      case LOOM_SCALAR_TYPE_I8:
      case LOOM_SCALAR_TYPE_I16:
      case LOOM_SCALAR_TYPE_I32:
      case LOOM_SCALAR_TYPE_F8E4M3:
      case LOOM_SCALAR_TYPE_F8E5M2:
      case LOOM_SCALAR_TYPE_BF16:
      case LOOM_SCALAR_TYPE_F16:
      case LOOM_SCALAR_TYPE_F32:
        reg_class = AIE4_CORE_REG_CLASS_ID_AIE4_R;
        break;
      default:
        break;
    }
  }
  if (reg_class == UINT16_MAX) {
    return loom_low_lower_emit_source_type_unsupported(context, source_op,
                                                       IREE_SV("source"), type);
  }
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

static const loom_low_lower_function_storage_mapping_t kStorage[] = {
    {LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE, LOOM_STORAGE_SPACE_PRIVATE,
     AIE4_CORE_REG_CLASS_ID_AIE4_P},
    {LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP, LOOM_STORAGE_SPACE_WORKGROUP,
     AIE4_CORE_REG_CLASS_ID_AIE4_P},
    {LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE, LOOM_STORAGE_SPACE_PRIVATE,
     AIE4_CORE_REG_CLASS_ID_AIE4_P,
     LOOM_LOW_LOWER_FUNCTION_STORAGE_SOURCE_SCALAR_VIEW},
    {LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP, LOOM_STORAGE_SPACE_WORKGROUP,
     AIE4_CORE_REG_CLASS_ID_AIE4_P,
     LOOM_LOW_LOWER_FUNCTION_STORAGE_SOURCE_SCALAR_VIEW},
};

// The matrix contract owns both halves of a CM transfer, including the
// displacement range of the second half. X/Y packets cannot form that value.
static bool loom_aie4_match_vector_memory(
    const loom_target_legalizer_entry_t* entry,
    const loom_target_legalization_context_t* context, const loom_op_t* op) {
  const loom_type_t type = loom_module_value_type(
      context->module, entry->root_kind == LOOM_OP_VECTOR_STORE
                           ? loom_vector_store_value(op)
                           : loom_vector_load_result(op));
  return loom_type_rank(type) != 1 ||
         !loom_aie4_is_matrix_accumulator(
             loom_type_element_type(type),
             loom_type_dim_static_size_at(type, 0));
}

static const loom_target_legalizer_rule_t kCoreRules[] = {
    {.root_kind = LOOM_OP_VECTOR_LOAD,
     .match = loom_aie4_match_vector_memory,
     .legalize = loom_aie_legalize_vector_memory},
    {.flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REWRITE_LEGAL,
     .root_kind = LOOM_OP_VECTOR_STORE,
     .match = loom_aie4_match_vector_memory,
     .legalize = loom_aie_legalize_vector_memory},
};
const loom_target_legalizer_provider_t loom_aie4_core_legalizer = {
    .name = IREE_SVL("aie4"),
    .scope = {.descriptor_set_stable_id = AIE4_CORE_DESCRIPTOR_SET_ID},
    .strategy = LOOM_TARGET_LEGALIZER_STRATEGY_TARGET,
    .rules = kCoreRules,
    .rule_count = IREE_ARRAYSIZE(kCoreRules),
};

// Transfers range from 128 bits through a pair of X registers. Projected
// contracts choose the lane count that fits every edge of a computation.
static const uint16_t kPacketBitCounts[] = {128, 256, 512, 1024};
static const uint16_t kPacketLaneCounts[] = {128, 64, 32, 16, 8, 4, 2};
static const loom_target_vector_packet_policy_t kPacketPolicy = {
    .native_bit_counts = kPacketBitCounts,
    .native_lane_counts = kPacketLaneCounts,
    .native_bit_count_count = IREE_ARRAYSIZE(kPacketBitCounts),
    .native_lane_count_count = IREE_ARRAYSIZE(kPacketLaneCounts),
    .index_bit_count = 32,
    .offset_bit_count = 32,
    .flags = LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_MEMORY_ROOT_COMPONENTS |
             LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_NO_PRIVATE_STAGING |
             LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_REPLAY_REQUIRES_CONTRACT,
};

static const loom_low_lower_policy_t kCore = {
    .vector_packet_policy = &kPacketPolicy,
    .function_storage = {kStorage, IREE_ARRAYSIZE(kStorage)},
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
