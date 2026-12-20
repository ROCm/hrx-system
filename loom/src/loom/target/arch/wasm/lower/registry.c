// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ir/module.h"
#include "loom/ops/vector/ops.h"
#include "loom/target/arch/wasm/contracts/core_simd128.h"
#include "loom/target/arch/wasm/contracts/core_simd128_lower_rules.h"
#include "loom/target/arch/wasm/descriptors/descriptors.h"
#include "loom/target/arch/wasm/error_catalog.h"
#include "loom/target/arch/wasm/lower/lower.h"
#include "loom/target/arch/wasm/lower/predicate_representation.h"
#include "loom/target/arch/wasm/lower/vector_carrier.h"
#include "loom/target/arch/wasm/lower/vector_structural.h"

static bool loom_wasm_type_is_i32_register(loom_type_t type) {
  if (!loom_type_is_scalar(type)) {
    return false;
  }
  switch (loom_type_element_type(type)) {
    case LOOM_SCALAR_TYPE_I1:
    case LOOM_SCALAR_TYPE_I8:
    case LOOM_SCALAR_TYPE_I16:
    case LOOM_SCALAR_TYPE_INDEX:
    case LOOM_SCALAR_TYPE_OFFSET:
    case LOOM_SCALAR_TYPE_I32:
    case LOOM_SCALAR_TYPE_F8E4M3:
    case LOOM_SCALAR_TYPE_F8E5M2:
    case LOOM_SCALAR_TYPE_F16:
    case LOOM_SCALAR_TYPE_BF16:
      return true;
    default:
      return false;
  }
}

static bool loom_wasm_type_is_scalar_f32(loom_type_t type) {
  return loom_type_is_scalar(type) &&
         loom_type_element_type(type) == LOOM_SCALAR_TYPE_F32;
}

static bool loom_wasm_type_is_scalar_i64(loom_type_t type) {
  return loom_type_is_scalar(type) &&
         loom_type_element_type(type) == LOOM_SCALAR_TYPE_I64;
}

static bool loom_wasm_type_is_scalar_f64(loom_type_t type) {
  return loom_type_is_scalar(type) &&
         loom_type_element_type(type) == LOOM_SCALAR_TYPE_F64;
}

bool loom_wasm_source_type_is_callable(loom_type_t source_type) {
  return loom_type_is_buffer(source_type) || loom_type_is_view(source_type) ||
         loom_wasm_type_is_i32_register(source_type) ||
         loom_wasm_type_is_scalar_f32(source_type) ||
         loom_wasm_type_is_scalar_i64(source_type) ||
         loom_wasm_type_is_scalar_f64(source_type) ||
         loom_wasm_vector_type_is_callable(source_type);
}

static bool loom_wasm_source_type_supported(void* user_data,
                                            const loom_module_t* module,
                                            loom_type_t source_type) {
  (void)user_data;
  (void)module;
  if (!loom_type_is_scalar(source_type)) {
    return false;
  }
  const loom_scalar_type_t scalar_type = loom_type_element_type(source_type);
  return scalar_type == LOOM_SCALAR_TYPE_F8E4M3 ||
         scalar_type == LOOM_SCALAR_TYPE_F8E5M2;
}

static bool loom_wasm_source_function_vector_carrier_supported(
    void* user_data, const loom_target_facts_t* target_facts,
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    loom_value_id_t value_id, loom_type_t source_type) {
  (void)user_data;
  (void)target_facts;
  (void)module;
  (void)fact_table;
  (void)value_id;
  return loom_wasm_vector_type_is_callable(source_type);
}

static bool loom_wasm_source_vector_carrier_supported(
    void* user_data, const loom_target_facts_t* target_facts,
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    loom_value_id_t value_id, loom_type_t source_type) {
  (void)user_data;
  (void)target_facts;
  (void)module;
  (void)fact_table;
  (void)value_id;
  return loom_wasm_vector_carrier_for_type(source_type).packet_count != 0;
}

static iree_status_t loom_wasm_make_i32_register_type(
    loom_low_lower_context_t* context, loom_type_t* out_type) {
  return loom_low_lower_make_register_type(
      context, WASM_CORE_SIMD128_REG_CLASS_ID_I32, 1, out_type);
}

static iree_status_t loom_wasm_make_f32_register_type(
    loom_low_lower_context_t* context, loom_type_t* out_type) {
  return loom_low_lower_make_register_type(
      context, WASM_CORE_SIMD128_REG_CLASS_ID_F32, 1, out_type);
}

static iree_status_t loom_wasm_make_i64_register_type(
    loom_low_lower_context_t* context, loom_type_t* out_type) {
  return loom_low_lower_make_register_type(
      context, WASM_CORE_SIMD128_REG_CLASS_ID_I64, 1, out_type);
}

static iree_status_t loom_wasm_make_f64_register_type(
    loom_low_lower_context_t* context, loom_type_t* out_type) {
  return loom_low_lower_make_register_type(
      context, WASM_CORE_SIMD128_REG_CLASS_ID_F64, 1, out_type);
}

static iree_status_t loom_wasm_make_v128_register_type(
    loom_low_lower_context_t* context, uint32_t packet_count,
    loom_type_t* out_type) {
  return loom_low_lower_make_register_type(
      context, WASM_CORE_SIMD128_REG_CLASS_ID_V128, packet_count, out_type);
}

static iree_status_t loom_wasm_map_type(void* user_data,
                                        loom_low_lower_context_t* context,
                                        const loom_op_t* source_op,
                                        loom_type_t source_type,
                                        loom_type_t* out_low_type) {
  (void)user_data;
  if (loom_type_is_buffer(source_type) || loom_type_is_view(source_type) ||
      loom_wasm_type_is_i32_register(source_type)) {
    return loom_wasm_make_i32_register_type(context, out_low_type);
  }
  if (loom_wasm_type_is_scalar_f32(source_type)) {
    return loom_wasm_make_f32_register_type(context, out_low_type);
  }
  if (loom_wasm_type_is_scalar_i64(source_type)) {
    return loom_wasm_make_i64_register_type(context, out_low_type);
  }
  if (loom_wasm_type_is_scalar_f64(source_type)) {
    return loom_wasm_make_f64_register_type(context, out_low_type);
  }
  const loom_wasm_vector_carrier_t carrier =
      loom_wasm_vector_carrier_for_type(source_type);
  if (carrier.packet_count != 0) {
    return loom_wasm_make_v128_register_type(context, carrier.packet_count,
                                             out_low_type);
  }
  return iree_ok_status();
}

static iree_status_t loom_wasm_map_value(void* user_data,
                                         loom_low_lower_context_t* context,
                                         const loom_op_t* source_op,
                                         loom_value_id_t source_value_id,
                                         loom_type_t source_type,
                                         loom_type_t* out_low_type) {
  if (!loom_wasm_predicate_type(source_type, NULL)) {
    return loom_wasm_map_type(user_data, context, source_op, source_type,
                              out_low_type);
  }
  loom_low_representation_id_t representation = LOOM_LOW_REPRESENTATION_ID_NONE;
  loom_low_lower_representation_lookup_if_ready(context, source_value_id,
                                                &representation);
  const loom_wasm_vector_carrier_t carrier =
      loom_wasm_predicate_carrier(source_type, representation);
  if (carrier.packet_count != 0) {
    return loom_wasm_make_v128_register_type(context, carrier.packet_count,
                                             out_low_type);
  }
  return iree_ok_status();
}

static iree_status_t loom_wasm_map_contract_value(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_op_t* source_op, loom_value_id_t source_value_id,
    loom_low_lower_rule_mapped_value_t* out_mapped_value) {
  (void)user_data;
  (void)source_op;
  *out_mapped_value = loom_low_lower_rule_mapped_value_none();
  const loom_type_t source_type =
      loom_module_value_type(environment->module, source_value_id);
  if (!loom_wasm_predicate_type(source_type, NULL)) {
    return iree_ok_status();
  }
  loom_low_representation_id_t representation = LOOM_LOW_REPRESENTATION_ID_NONE;
  IREE_RETURN_IF_ERROR(loom_low_lower_representation_query_lookup(
      environment, source_value_id, &representation));
  const loom_wasm_vector_carrier_t carrier =
      loom_wasm_predicate_carrier(source_type, representation);
  if (carrier.packet_count != 0) {
    *out_mapped_value = loom_low_lower_rule_mapped_value_register(
        WASM_CORE_SIMD128_REG_CLASS_ID_V128, representation,
        carrier.packet_count);
  }
  return iree_ok_status();
}

static iree_status_t loom_wasm_map_argument(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_function_op, uint16_t source_argument_index,
    loom_value_id_t source_argument_id,
    loom_low_lower_abi_argument_t* out_argument) {
  (void)source_argument_index;
  loom_type_t source_type = loom_module_value_type(
      loom_low_lower_context_module(context), source_argument_id);
  *out_argument = (loom_low_lower_abi_argument_t){
      .kind = LOOM_LOW_LOWER_ABI_ARGUMENT_DIRECT,
      .abi_type = loom_type_none(),
      .body_type = loom_type_none(),
  };
  if (!loom_wasm_source_type_is_callable(source_type)) {
    return iree_ok_status();
  }
  return loom_wasm_map_type(user_data, context, source_function_op, source_type,
                            &out_argument->abi_type);
}

static iree_status_t loom_wasm_preselect_op(void* user_data,
                                            loom_low_lower_context_t* context,
                                            const loom_op_t* source_op,
                                            loom_low_lower_plan_t* out_plan) {
  (void)user_data;
  return loom_wasm_select_vector_structural_plan(context, source_op, out_plan);
}

static void loom_wasm_mark_plan_storage_demands(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_low_lower_plan_t plan) {
  (void)user_data;
  if (loom_wasm_vector_structural_plan_isa(plan)) {
    loom_wasm_mark_vector_structural_plan_demands(context, source_op, plan);
    return;
  }
  IREE_ASSERT_UNREACHABLE("Wasm storage demand has unknown plan kind");
}

static iree_status_t loom_wasm_describe_plan(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_low_lower_plan_t plan, bool is_elided,
    uint64_t execution_count_plus_one,
    loom_low_lower_plan_report_t* out_report) {
  (void)user_data;
  (void)is_elided;
  (void)execution_count_plus_one;
  if (loom_wasm_vector_structural_plan_isa(plan)) {
    loom_wasm_describe_vector_structural_plan(context, source_op, plan,
                                              out_report);
  } else {
    IREE_ASSERT_UNREACHABLE("Wasm report has unknown plan kind");
  }
  return iree_ok_status();
}

static iree_status_t loom_wasm_finalize_plan(void* user_data,
                                             loom_low_lower_context_t* context,
                                             const loom_op_t* source_op,
                                             loom_low_lower_plan_t plan) {
  (void)user_data;
  if (loom_wasm_vector_structural_plan_isa(plan)) {
    return loom_wasm_finalize_vector_structural_plan(context, source_op, plan);
  }
  IREE_ASSERT_UNREACHABLE("Wasm finalization has unknown plan kind");
  IREE_BUILTIN_UNREACHABLE();
}

static iree_status_t loom_wasm_emit_op(void* user_data,
                                       loom_low_lower_context_t* context,
                                       const loom_op_t* source_op,
                                       loom_low_lower_plan_t plan) {
  (void)user_data;
  if (loom_wasm_vector_structural_plan_isa(plan)) {
    return loom_wasm_emit_vector_structural_plan(context, source_op, plan);
  }
  IREE_ASSERT_UNREACHABLE("Wasm emission has unknown plan kind");
  IREE_BUILTIN_UNREACHABLE();
}

#include "loom/target/arch/wasm/contracts/tables.inl"

static const uint16_t kWasmVectorPacketBitCounts[] = {128u, 64u, 32u, 16u, 8u};
static const uint16_t kWasmVectorPacketLaneCounts[] = {16u, 8u, 4u, 2u};
static const loom_target_vector_packet_lane_limit_t
    kWasmVectorPacketStructuralLaneLimits[] = {
        {
            .element_type = LOOM_SCALAR_TYPE_I1,
            .maximum_lane_count = 16u,
        },
};
static_assert(IREE_ARRAYSIZE(kWasmVectorPacketLaneCounts) <=
                  LOOM_TARGET_VECTOR_PACKET_LANE_COUNT_LIMIT,
              "packet lane candidates exceed the shared planner capacity");

// A SIMD128 engine can require several instructions for the two-lane
// products and extrema. Retain the ordinary expansion policy for these.
static const loom_scalar_type_set_t
    kWasmCostlyVectorElements[LOOM_OP_VECTOR_COUNT_] = {
        [(uint8_t)LOOM_OP_VECTOR_MULI] = LOOM_SCALAR_TYPE_SET_I64,
        [(uint8_t)LOOM_OP_VECTOR_MINSI] = LOOM_SCALAR_TYPE_SET_I64,
        [(uint8_t)LOOM_OP_VECTOR_MAXSI] = LOOM_SCALAR_TYPE_SET_I64,
        [(uint8_t)LOOM_OP_VECTOR_MINUI] = LOOM_SCALAR_TYPE_SET_I64,
        [(uint8_t)LOOM_OP_VECTOR_MAXUI] = LOOM_SCALAR_TYPE_SET_I64,
};

static const loom_target_vector_packet_policy_t kWasmVectorPacketPolicy = {
    .costly_vector_elements = kWasmCostlyVectorElements,
    .native_bit_counts = kWasmVectorPacketBitCounts,
    .native_lane_counts = kWasmVectorPacketLaneCounts,
    .index_bit_count = 32u,
    .offset_bit_count = 32u,
    .flags = LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_DYNAMIC_WINDOW_REPLAY |
             LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_DYNAMIC_SNAPSHOT_SELECTION |
             LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_PREFER_NATIVE_STREAMS |
             LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_BOUNDARY_PROJECTION |
             LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_NO_PRIVATE_STAGING,
    .structural_lane_limits = kWasmVectorPacketStructuralLaneLimits,
    .maximum_unpacketized_bit_count = 128u,
    .native_bit_count_count = IREE_ARRAYSIZE(kWasmVectorPacketBitCounts),
    .native_lane_count_count = IREE_ARRAYSIZE(kWasmVectorPacketLaneCounts),
    .structural_lane_limit_count =
        IREE_ARRAYSIZE(kWasmVectorPacketStructuralLaneLimits),
    // Keep independent SIMD packets close enough to overlap long products.
    .maximum_joined_packet_op_count = 8u,
};

static const loom_target_bitstream_policy_t kWasmBitstreamPolicy = {
    .word_bit_count = 32u,
    .packet_carrier_supported =
        {
            .fn = loom_wasm_source_vector_carrier_supported,
            .user_data = NULL,
        },
};

static const loom_low_lower_policy_t kWasmLowLowerPolicy = {
    .bulk_memory_policy = {.memory_spaces =
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN) |
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL) |
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_HOST) |
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_CONSTANT) |
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_GENERIC),
                           .scalar_byte_widths = 1 | 2 | 4 | 8,
                           .vector_byte_widths = 16,
                           .scalar_alignment = 1,
                           .vector_alignment = 1},
    .name = IREE_SVL("wasm-lower"),
    .error_catalog = &loom_wasm_error_catalog,
    .vector_packet_policy = &kWasmVectorPacketPolicy,
    .bitstream_policy = &kWasmBitstreamPolicy,
    .map_type = {.fn = loom_wasm_map_type, .user_data = NULL},
    .map_value = {.fn = loom_wasm_map_value, .user_data = NULL},
    .map_contract_value = {.fn = loom_wasm_map_contract_value,
                           .user_data = NULL},
    .map_argument = {.fn = loom_wasm_map_argument, .user_data = NULL},
    .source_type_supported = {.fn = loom_wasm_source_type_supported,
                              .user_data = NULL},
    .source_vector_carrier_supported =
        {
            .fn = loom_wasm_source_vector_carrier_supported,
            .user_data = NULL,
        },
    .source_function_vector_carrier_supported =
        {
            .fn = loom_wasm_source_function_vector_carrier_supported,
            .user_data = NULL,
        },
    .source_plan_observer = &loom_wasm_predicate_representation_observer,
    .contract = LOOM_WASM_CONTRACT,
    .query_op_contract =
        {
            .fn = loom_wasm_query_vector_structural_contract,
            .user_data = NULL,
            .first_terminal_rejection_op_kind = LOOM_OP_VECTOR_SLICE,
            .terminal_rejection_op_kind_count = 1,
        },
    .preselect_op = {.fn = loom_wasm_preselect_op, .user_data = NULL},
    .mark_plan_storage_demands =
        {
            .fn = loom_wasm_mark_plan_storage_demands,
            .user_data = NULL,
        },
    .describe_plan = {.fn = loom_wasm_describe_plan, .user_data = NULL},
    .finalize_plan = {.fn = loom_wasm_finalize_plan, .user_data = NULL},
    .emit_op = {.fn = loom_wasm_emit_op, .user_data = NULL},
};

const loom_low_lower_policy_t* loom_wasm_low_lower_policy(void) {
  return &kWasmLowLowerPolicy;
}

void loom_wasm_low_lower_policy_registry_initialize(
    loom_low_lower_policy_registry_t* out_registry) {
  static const loom_low_lower_policy_registry_entry_t kEntries[] = {
      {
          .contract_set_stable_id = UINT64_C(0x49e70aa103499a7e),
          .policy = &kWasmLowLowerPolicy,
      },
  };
  loom_low_lower_policy_registry_initialize_from_entries(
      kEntries, IREE_ARRAYSIZE(kEntries), out_registry);
}
