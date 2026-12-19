// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ir/module.h"
#include "loom/ir/scalar_type.h"
#include "loom/ops/global/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/vector/fragment.h"
#include "loom/ops/vector/ops.h"
#include "loom/target/arch/amd/xdna/aie/gather.h"
#include "loom/target/arch/amd/xdna/aie/matrix.h"
#include "loom/target/arch/amd/xdna/aie/rodata.h"
#include "loom/target/arch/amd/xdna/aie/transpose.h"
#include "loom/target/arch/amd/xdna/aie2p/contracts/core.h"
#include "loom/target/arch/amd/xdna/aie2p/contracts/core_lower_rules.h"
#include "loom/target/arch/amd/xdna/aie2p/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2p/lower/f32_representation.h"
#include "loom/target/arch/amd/xdna/aie2p/lower/fifo_state.h"
#include "loom/target/arch/amd/xdna/aie2p/lower/interleave.h"
#include "loom/target/arch/amd/xdna/aie2p/lower/lower.h"
#include "loom/target/arch/amd/xdna/aie2p/lower/shuffle.h"
#include "loom/target/arch/amd/xdna/aie2p/lower/transpose.h"
#include "loom/target/arch/amd/xdna/aie2p/lower/vector_construct.h"
#include "loom/target/arch/amd/xdna/aie2p/lower/vector_transfer.h"
#include "loom/target/arch/amd/xdna/aie2p/machine/machine.h"
#include "loom/target/arch/amd/xdna/aie2p/ops/ops.h"
#include "loom/target/arch/amd/xdna/aie2p/ops/source_types.h"
#include "loom/target/arch/amd/xdna/aie2p/vector_carrier.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"
#include "loom/target/contract.h"

static const loom_aie_rodata_rule_t kRodata = {
    .move = AIE2P_CORE_DESCRIPTOR_REF_MATERIALIZE_LOCAL_ADDRESS_I32,
    .pointer_class = AIE2P_CORE_REG_CLASS_ID_AIE2P_EP,
};

static const loom_aie_gather_rules_t kGather = {
    .bank_bytes = 16384,
    .stripe_bytes = 32,
    .vector_units = 2,
    .vector_class = AIE2P_CORE_REG_CLASS_ID_AIE2P_VEC256,
    .word_class = AIE2P_CORE_REG_CLASS_ID_AIE2P_ER,
    .mode_class = AIE2P_CORE_REG_CLASS_ID_AIE2P_ER,
    .read_address = AIE2P_CORE_DESCRIPTOR_REF_MOVE_LOCAL_ADDRESS_TO_SCALAR,
    .broadcast = AIE2P_CORE_DESCRIPTOR_REF_SPLAT_I32X16,
    .add = AIE2P_CORE_DESCRIPTOR_REF_ADD_I32X16,
    .mode = AIE2P_CORE_DESCRIPTOR_REF_CONSTANT_I32_MOVA,
    .shuffle = AIE2P_CORE_DESCRIPTOR_REF_SHUFFLE_X_CONFIGURED,
    .f32_shuffle =
        AIE2P_CORE_DESCRIPTOR_REF_SHUFFLE_X_TO_ACCUMULATOR512_CONFIGURED,
    .f32_shuffle_class = AIE2P_CORE_REG_CLASS_ID_AIE2P_MBMSM,
    .base_mode = 14,
    .widths =
        {
            {.loads = {{AIE2P_CORE_DESCRIPTOR_REF_LOAD_B_LOOKUP_4X16_LO,
                        AIE2P_CORE_DESCRIPTOR_REF_LOAD_B_LOOKUP_4X16_HI}},
             .shuffle_mode = 24},
            {.loads = {{AIE2P_CORE_DESCRIPTOR_REF_LOAD_B_LOOKUP_4X32_LO,
                        AIE2P_CORE_DESCRIPTOR_REF_LOAD_B_LOOKUP_4X32_HI}},
             .shuffle_mode = 4},
            {.loads = {{AIE2P_CORE_DESCRIPTOR_REF_LOAD_B_LOOKUP_4X64_LO,
                        AIE2P_CORE_DESCRIPTOR_REF_LOAD_B_LOOKUP_4X64_HI}}},
        },
    .suffixes = {IREE_SVL("$aie2p$lookup$ab"), IREE_SVL("$aie2p$lookup$cd")},
};

static const loom_aie_matrix_rules_t kMatrix = {
    .constant = AIE2P_CORE_DESCRIPTOR_REF_CONSTANT_I32_MOVA,
    .control_class = AIE2P_CORE_REG_CLASS_ID_AIE2P_ER,
    .accumulator_class = AIE2P_CORE_REG_CLASS_ID_AIE2P_MBMS,
    .accumulator_units = 4,
    .operations =
        {
            [LOOM_AIE_MATRIX_NUMERIC_SS] =
                {
                    AIE2P_CORE_DESCRIPTOR_REF_MATRIX_MULTIPLY_S8S8_M8N8K8_CONFIGURED,
                    AIE2P_CORE_DESCRIPTOR_REF_MATRIX_ACCUMULATE_S8S8_M8N8K8_CONFIGURED,
                },
            [LOOM_AIE_MATRIX_NUMERIC_US] =
                {
                    AIE2P_CORE_DESCRIPTOR_REF_MATRIX_MULTIPLY_U8S8_M8N8K8_CONFIGURED,
                    AIE2P_CORE_DESCRIPTOR_REF_MATRIX_ACCUMULATE_U8S8_M8N8K8_CONFIGURED,
                },
            [LOOM_AIE_MATRIX_NUMERIC_SU] =
                {
                    AIE2P_CORE_DESCRIPTOR_REF_MATRIX_MULTIPLY_S8U8_M8N8K8_CONFIGURED,
                    AIE2P_CORE_DESCRIPTOR_REF_MATRIX_ACCUMULATE_S8U8_M8N8K8_CONFIGURED,
                },
            [LOOM_AIE_MATRIX_NUMERIC_UU] =
                {
                    AIE2P_CORE_DESCRIPTOR_REF_MATRIX_MULTIPLY_U8U8_M8N8K8_CONFIGURED,
                    AIE2P_CORE_DESCRIPTOR_REF_MATRIX_ACCUMULATE_U8U8_M8N8K8_CONFIGURED,
                },
            [LOOM_AIE_MATRIX_NUMERIC_BFP] =
                {
                    AIE2P_CORE_DESCRIPTOR_REF_MATRIX_MULTIPLY_BFP16EBS8_M8N8K8,
                    AIE2P_CORE_DESCRIPTOR_REF_MATRIX_ACCUMULATE_BFP16EBS8_M8N8K8,
                },
            [LOOM_AIE_MATRIX_NUMERIC_BF16] = {UINT32_MAX, UINT32_MAX},
        },
};

static iree_status_t loom_aie2p_query_op_contract(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_op_t* source_op,
    loom_target_contract_query_result_t* out_result) {
  IREE_RETURN_IF_ERROR(loom_aie2p_query_fifo_state_contract(
      user_data, environment, source_op, out_result));
  if (out_result->outcome != LOOM_TARGET_CONTRACT_QUERY_UNHANDLED) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_aie2p_query_vector_transfer_contract(
      user_data, environment, source_op, out_result));
  if (out_result->outcome != LOOM_TARGET_CONTRACT_QUERY_UNHANDLED) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_aie2p_query_vector_construct_contract(
      user_data, environment, source_op, out_result));
  if (out_result->outcome != LOOM_TARGET_CONTRACT_QUERY_UNHANDLED) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_aie2p_query_interleave_contract(
      user_data, environment, source_op, out_result));
  if (out_result->outcome != LOOM_TARGET_CONTRACT_QUERY_UNHANDLED) {
    return iree_ok_status();
  }
  if (loom_vector_gather_isa(source_op)) {
    return loom_aie_query_gather_contract(&kGather, environment, source_op,
                                          out_result);
  }
  // Transposition preserves rank, element type, and carrier width.
  if (loom_vector_transpose_isa(source_op) &&
      !environment->vector_lane_projection.source_lane_count) {
    const loom_type_t type = loom_module_value_type(
        environment->module, loom_vector_transpose_source(source_op));
    if (loom_aie2p_vector_carrier_for_type(type).kind !=
        LOOM_AIE2P_VECTOR_CARRIER_NONE) {
      out_result->outcome = LOOM_TARGET_CONTRACT_QUERY_LEGAL;
    }
  }
  return iree_ok_status();
}

static bool loom_aie2p_source_type_supported(void* user_data,
                                             const loom_module_t* module,
                                             loom_type_t source_type) {
  (void)user_data;
  if (loom_aie2p_source_type_kind(module, source_type) !=
      LOOM_AIE2P_SOURCE_TYPE_NONE) {
    return true;
  }
  if (!loom_type_is_scalar(source_type)) {
    return false;
  }
  const loom_scalar_type_t element_type = loom_type_element_type(source_type);
  return element_type == LOOM_SCALAR_TYPE_F8E4M3 ||
         element_type == LOOM_SCALAR_TYPE_F8E5M2;
}

static bool loom_aie2p_source_vector_carrier_supported(
    void* user_data, const loom_target_facts_t* target_facts,
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    loom_value_id_t value_id, loom_type_t source_type) {
  (void)user_data;
  (void)target_facts;
  (void)module;
  (void)fact_table;
  (void)value_id;
  return loom_aie2p_vector_carrier_for_type(source_type).kind !=
         LOOM_AIE2P_VECTOR_CARRIER_NONE;
}

static iree_status_t loom_aie2p_map_type(void* user_data,
                                         loom_low_lower_context_t* context,
                                         const loom_op_t* source_op,
                                         loom_type_t source_type,
                                         loom_type_t* out_low_type) {
  (void)user_data;
  switch (loom_aie2p_source_type_kind(loom_low_lower_context_module(context),
                                      source_type)) {
    case LOOM_AIE2P_SOURCE_TYPE_LOAD_FIFO:
      return loom_low_lower_make_register_type(
          context, AIE2P_CORE_REG_CLASS_ID_AIE2P_ELDFIFOREG, 1, out_low_type);
    case LOOM_AIE2P_SOURCE_TYPE_STORE_FIFO:
      return loom_low_lower_make_register_type(
          context, AIE2P_CORE_REG_CLASS_ID_AIE2P_MSTFIFO, 1, out_low_type);
    case LOOM_AIE2P_SOURCE_TYPE_STORE_FIFO_POINTER:
      return loom_low_lower_make_register_type(
          context, AIE2P_CORE_REG_CLASS_ID_AIE2P_MPFS, 1, out_low_type);
    case LOOM_AIE2P_SOURCE_TYPE_STORE_FIFO_POSITION:
      return loom_low_lower_make_register_type(
          context, AIE2P_CORE_REG_CLASS_ID_AIE2P_MR26_FIFO_ST, 1, out_low_type);
    case LOOM_AIE2P_SOURCE_TYPE_BFP16EBS8_OPERAND:
      return loom_low_lower_make_register_type(
          context, AIE2P_CORE_REG_CLASS_ID_AIE2P_MEXA, 1, out_low_type);
    case LOOM_AIE2P_SOURCE_TYPE_NONE:
      break;
  }
  if (loom_type_is_buffer(source_type)) {
    return loom_low_lower_make_register_type(
        context, AIE2P_CORE_REG_CLASS_ID_AIE2P_EP, 1, out_low_type);
  }
  if (loom_type_is_scalar(source_type)) {
    switch (loom_type_element_type(source_type)) {
      case LOOM_SCALAR_TYPE_INDEX:
      case LOOM_SCALAR_TYPE_OFFSET:
      case LOOM_SCALAR_TYPE_I1:
      case LOOM_SCALAR_TYPE_I8:
      case LOOM_SCALAR_TYPE_I16:
      case LOOM_SCALAR_TYPE_I32:
      case LOOM_SCALAR_TYPE_F8E4M3:
      case LOOM_SCALAR_TYPE_F8E5M2:
      case LOOM_SCALAR_TYPE_F16:
      case LOOM_SCALAR_TYPE_BF16:
      case LOOM_SCALAR_TYPE_F32:
        return loom_low_lower_make_register_type(
            context, AIE2P_CORE_REG_CLASS_ID_AIE2P_ER, 1, out_low_type);
      case LOOM_SCALAR_TYPE_I64:
      case LOOM_SCALAR_TYPE_F64:
        return loom_low_lower_make_register_type(
            context, AIE2P_CORE_REG_CLASS_ID_AIE2P_ER, 2, out_low_type);
      default:
        break;
    }
  }
  if (loom_type_is_vector(source_type)) {
    const loom_aie2p_vector_carrier_t carrier =
        loom_aie2p_vector_carrier_for_type(source_type);
    switch (carrier.kind) {
      case LOOM_AIE2P_VECTOR_CARRIER_ORDINARY:
        return loom_low_lower_make_register_type(
            context, AIE2P_CORE_REG_CLASS_ID_AIE2P_VEC256, carrier.unit_count,
            out_low_type);
      case LOOM_AIE2P_VECTOR_CARRIER_PREDICATE:
        return loom_low_lower_make_register_type(
            context, AIE2P_CORE_REG_CLASS_ID_AIE2P_ELPREDICATE,
            carrier.unit_count, out_low_type);
      case LOOM_AIE2P_VECTOR_CARRIER_ACCUMULATOR:
        return loom_low_lower_make_register_type(
            context, AIE2P_CORE_REG_CLASS_ID_AIE2P_MBMS, carrier.unit_count,
            out_low_type);
      case LOOM_AIE2P_VECTOR_CARRIER_NONE:
      default:
        break;
    }
  }
  return loom_low_lower_emit_source_type_unsupported(
      context, source_op, IREE_SV("source"), source_type);
}

// Native BFP operands carry 64 signed mantissa bytes followed by eight shared
// exponent bytes in EX. Other schemas retain their ordinary vector carrier.
uint16_t loom_aie2p_bfp_register_count(
    const loom_value_fact_table_t* fact_table, loom_value_id_t value,
    loom_type_t type) {
  if (!loom_type_is_vector(type) || loom_type_rank(type) != 1 ||
      loom_type_element_type(type) != LOOM_SCALAR_TYPE_I8 ||
      loom_type_dim_is_dynamic_at(type, 0)) {
    return 0;
  }
  const int64_t bytes = loom_type_dim_static_size_at(type, 0);
  if (bytes <= 0 || bytes % 72 != 0 || bytes / 72 > UINT16_MAX) {
    return 0;
  }
  const loom_value_fact_encoded_operand_schema_t native = {
      .element_format = LOOM_VALUE_FACT_NUMERIC_FORMAT_BFP16EBS8,
      .payload_packing = LOOM_VALUE_FACT_PAYLOAD_PACKING_TARGET_FRAGMENT,
      .rounding_policy = LOOM_VALUE_FACT_ROUNDING_POLICY_FLUSH_SUBNORMAL,
      .payload_register_count = 18,
      .payload_element_count = 64,
  };
  const loom_value_facts_t facts =
      loom_value_fact_table_lookup(fact_table, value);
  loom_value_fact_storage_schema_t schema;
  if (!loom_vector_facts_query_payload_storage_schema(&fact_table->context,
                                                      facts, &schema) ||
      !loom_value_fact_encoded_operand_schema_equal(schema.encoded_operand,
                                                    native)) {
    return 0;
  }
  return (uint16_t)(bytes / 72);
}

static iree_status_t loom_aie2p_map_value(void* user_data,
                                          loom_low_lower_context_t* context,
                                          const loom_op_t* source_op,
                                          loom_value_id_t source_value_id,
                                          loom_type_t source_type,
                                          loom_type_t* out_low_type) {
  if (loom_type_is_view(source_type)) {
    return loom_low_lower_make_register_type(
        context, AIE2P_CORE_REG_CLASS_ID_AIE2P_EP, 1, out_low_type);
  }
  if (loom_aie2p_f32_packet_type(source_type)) {
    loom_low_representation_id_t representation =
        LOOM_LOW_REPRESENTATION_ID_NONE;
    loom_low_lower_representation_lookup_if_ready(context, source_value_id,
                                                  &representation);
    if (representation == LOOM_AIE2P_F32_REPRESENTATION_ACCUMULATOR) {
      return loom_low_lower_make_register_type(
          context, AIE2P_CORE_REG_CLASS_ID_AIE2P_EBMLL, 1, out_low_type);
    }
    IREE_ASSERT(representation == LOOM_LOW_REPRESENTATION_ID_NONE ||
                representation == LOOM_AIE2P_F32_REPRESENTATION_VECTOR);
  }
  const uint16_t blocks = loom_aie2p_bfp_register_count(
      loom_low_lower_context_fact_table(context), source_value_id, source_type);
  if (blocks) {
    return loom_low_lower_make_register_type(
        context, AIE2P_CORE_REG_CLASS_ID_AIE2P_MEXA, blocks, out_low_type);
  }
  return loom_aie2p_map_type(user_data, context, source_op, source_type,
                             out_low_type);
}

static iree_status_t loom_aie2p_map_argument(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_function_op, uint16_t source_argument_index,
    loom_value_id_t source_argument_id,
    loom_low_lower_abi_argument_t* out_argument) {
  loom_type_t source_type = loom_module_value_type(
      loom_low_lower_context_module(context), source_argument_id);
  const bool is_direct_helper =
      loom_low_lower_context_source_has_direct_callers(context);
  if (loom_type_is_view(source_type) && is_direct_helper) {
    *out_argument = (loom_low_lower_abi_argument_t){
        .kind = LOOM_LOW_LOWER_ABI_ARGUMENT_DIRECT,
        .abi_type = loom_type_none(),
        .body_type = loom_type_none(),
    };
    return loom_low_lower_make_register_type(
        context, AIE2P_CORE_REG_CLASS_ID_AIE2P_EP, 1, &out_argument->abi_type);
  }
  if (loom_type_is_buffer(source_type) && !is_direct_helper) {
    loom_type_t resource_type = loom_type_none();
    IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
        context, AIE2P_CORE_REG_CLASS_ID_AIE2P_EP, 1, &resource_type));
    *out_argument = (loom_low_lower_abi_argument_t){
        .kind = LOOM_LOW_LOWER_ABI_ARGUMENT_RESOURCE,
        .abi_type = resource_type,
        .resource_import_kind = LOOM_LOW_RESOURCE_IMPORT_KIND_NATIVE_POINTER,
        .resource_index = source_argument_index,
        .resource_source_type = source_type,
    };
    return iree_ok_status();
  }

  *out_argument = (loom_low_lower_abi_argument_t){
      .kind = LOOM_LOW_LOWER_ABI_ARGUMENT_DIRECT,
      .abi_type = loom_type_none(),
      .body_type = loom_type_none(),
  };
  return loom_aie2p_map_type(user_data, context, source_function_op,
                             source_type, &out_argument->abi_type);
}

#include "loom/target/arch/amd/xdna/aie2p/contracts/core_index.inl"

static iree_status_t loom_aie2p_preselect_op(void* user_data,
                                             loom_low_lower_context_t* context,
                                             const loom_op_t* source_op,
                                             loom_low_lower_plan_t* out_plan) {
  (void)user_data;
  switch (source_op->kind) {
    case LOOM_OP_AIE2P_LOAD_FIFO_STATE:
      return loom_aie2p_select_fifo_state_plan(context, source_op, out_plan);
    case LOOM_OP_VECTOR_FROM_ELEMENTS:
      return loom_aie2p_select_vector_construct_plan(context, source_op,
                                                     out_plan);
    case LOOM_OP_VECTOR_INTERLEAVE:
    case LOOM_OP_VECTOR_DEINTERLEAVE:
      return loom_aie2p_select_interleave_plan(context, source_op, out_plan);
    case LOOM_OP_VECTOR_TRANSPOSE:
      return loom_aie2p_select_transpose_plan(context, source_op, out_plan);
    case LOOM_OP_VECTOR_SHUFFLE:
      return loom_aie2p_select_shuffle_plan(context, source_op, out_plan);
    case LOOM_OP_VECTOR_MMA:
      return loom_aie_select_matrix_plan(&kMatrix,
                                         LOOM_AIE2P_PLAN_MATRIX_MMA_M8N8K8,
                                         context, source_op, out_plan);
    case LOOM_OP_VECTOR_GATHER:
      return loom_aie_select_gather_plan(&kGather,
                                         LOOM_AIE2P_PLAN_GATHER_IMMUTABLE,
                                         context, source_op, out_plan);
    case LOOM_OP_GLOBAL_LOAD:
      return loom_aie_select_rodata_plan(&kRodata,
                                         LOOM_AIE2P_PLAN_RODATA_ADDRESS,
                                         context, source_op, out_plan);
    default:
      *out_plan = loom_low_lower_plan_empty();
      return iree_ok_status();
  }
}

static void loom_aie2p_mark_plan_storage_demands(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_low_lower_plan_t plan) {
  (void)user_data;
  switch ((loom_aie2p_plan_kind_t)plan.id) {
    case LOOM_AIE2P_PLAN_FIFO_STATE_IMPORT:
      return;
    case LOOM_AIE2P_PLAN_VECTOR_TRANSFER_SCALAR_PACKETS:
      loom_aie2p_mark_vector_transfer_plan_demands(context, source_op, plan);
      return;
    case LOOM_AIE2P_PLAN_VECTOR_CONSTRUCT_PUSH:
    case LOOM_AIE2P_PLAN_INTERLEAVE_NATIVE:
    case LOOM_AIE2P_PLAN_TRANSPOSE_STATIC:
      loom_low_lower_require_source_operands_storage(context, source_op);
      return;
    case LOOM_AIE2P_PLAN_MATRIX_MMA_M8N8K8:
      loom_aie_mark_matrix_plan_demands(context, source_op, plan);
      return;
    case LOOM_AIE2P_PLAN_SHUFFLE_FIXED:
      loom_aie2p_mark_shuffle_plan_demands(context, source_op, plan);
      return;
    case LOOM_AIE2P_PLAN_GATHER_IMMUTABLE:
      loom_aie_mark_gather_demands(context, plan);
      return;
    case LOOM_AIE2P_PLAN_RODATA_ADDRESS:
      return;
    default:
      IREE_ASSERT_UNREACHABLE("AIE2P storage demand has unknown plan kind");
      IREE_BUILTIN_UNREACHABLE();
  }
}

static iree_status_t loom_aie2p_describe_plan(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_low_lower_plan_t plan, bool is_elided,
    uint64_t execution_count_plus_one,
    loom_low_lower_plan_report_t* out_report) {
  (void)user_data;
  (void)is_elided;
  (void)execution_count_plus_one;
  switch ((loom_aie2p_plan_kind_t)plan.id) {
    case LOOM_AIE2P_PLAN_FIFO_STATE_IMPORT:
      loom_aie2p_describe_fifo_state_plan(out_report);
      break;
    case LOOM_AIE2P_PLAN_VECTOR_TRANSFER_SCALAR_PACKETS:
      loom_aie2p_describe_vector_transfer_plan(plan, out_report);
      break;
    case LOOM_AIE2P_PLAN_VECTOR_CONSTRUCT_PUSH:
      loom_aie2p_describe_vector_construct_plan(out_report);
      break;
    case LOOM_AIE2P_PLAN_MATRIX_MMA_M8N8K8:
      loom_aie_describe_matrix_plan(context, source_op, plan, out_report);
      break;
    case LOOM_AIE2P_PLAN_INTERLEAVE_NATIVE:
      loom_aie2p_describe_interleave_plan(context, source_op, plan, out_report);
      break;
    case LOOM_AIE2P_PLAN_TRANSPOSE_STATIC: {
      const loom_aie_transpose_plan_t* transpose = plan.target_data;
      *out_report = (loom_low_lower_plan_report_t){
          .plan_key = loom_aie_transpose_plan_key(
              transpose, transpose && transpose->carrier ==
                                          LOOM_AIE2P_VECTOR_CARRIER_PREDICATE)};
      break;
    }
    case LOOM_AIE2P_PLAN_SHUFFLE_FIXED:
      loom_aie2p_describe_shuffle_plan(context, source_op, plan, out_report);
      break;
    case LOOM_AIE2P_PLAN_GATHER_IMMUTABLE:
      *out_report = loom_aie_describe_gather_plan(plan);
      break;
    case LOOM_AIE2P_PLAN_RODATA_ADDRESS:
      *out_report = (loom_low_lower_plan_report_t){
          .plan_key = IREE_SV("read-only-data.address")};
      break;
    default:
      IREE_ASSERT_UNREACHABLE("AIE2P report has unknown plan kind");
      IREE_BUILTIN_UNREACHABLE();
  }
  return iree_ok_status();
}

static iree_status_t loom_aie2p_emit_op(void* user_data,
                                        loom_low_lower_context_t* context,
                                        const loom_op_t* source_op,
                                        loom_low_lower_plan_t plan) {
  (void)user_data;
  switch ((loom_aie2p_plan_kind_t)plan.id) {
    case LOOM_AIE2P_PLAN_FIFO_STATE_IMPORT:
      return loom_aie2p_emit_fifo_state_plan(context, source_op, plan);
    case LOOM_AIE2P_PLAN_VECTOR_TRANSFER_SCALAR_PACKETS:
      return loom_aie2p_emit_vector_transfer_plan(context, source_op, plan);
    case LOOM_AIE2P_PLAN_VECTOR_CONSTRUCT_PUSH:
      return loom_aie2p_emit_vector_construct_plan(context, source_op, plan);
    case LOOM_AIE2P_PLAN_MATRIX_MMA_M8N8K8:
      return loom_aie_emit_matrix_plan(context, source_op, plan);
    case LOOM_AIE2P_PLAN_INTERLEAVE_NATIVE:
      return loom_aie2p_emit_interleave_plan(context, source_op, plan);
    case LOOM_AIE2P_PLAN_TRANSPOSE_STATIC:
      return loom_aie2p_emit_transpose_plan(context, source_op, plan);
    case LOOM_AIE2P_PLAN_SHUFFLE_FIXED:
      return loom_aie2p_emit_shuffle_plan(context, source_op, plan);
    case LOOM_AIE2P_PLAN_GATHER_IMMUTABLE:
      return loom_aie_emit_gather_plan(&kGather, &kRodata, context, source_op,
                                       plan);
    case LOOM_AIE2P_PLAN_RODATA_ADDRESS:
      return loom_aie_emit_rodata_plan(context, source_op, plan);
    default:
      IREE_ASSERT_UNREACHABLE("AIE2P emission has unknown plan kind");
      IREE_BUILTIN_UNREACHABLE();
  }
}

// Reassembling lanes keeps independent results live and adds moves. In
// measured F32 workers, chained products cost about 360 bytes per multiply
// and 870 per FMA. Reassembling the same products costs about 510 and 980
// bytes, respectively. A shared factor costs about 480 bytes per multiply
// and squaring about 440. Each reused FMA input saves about 50 bytes.
// Scale by rule length for power-of-two scales and F16 conversions.
static uint32_t loom_aie2p_estimate_software_product_bytes(
    const loom_module_t* module, const loom_op_t* op, uint16_t step_count,
    bool fused) {
  uint32_t bytes_per_four_steps = fused ? 17u : 14u;
  const loom_value_id_t result =
      fused ? loom_scalar_fmaf_result(op) : loom_scalar_mulf_result(op);
  const loom_use_t* use =
      loom_value_single_use(loom_module_value(module, result));
  if (use && loom_vector_from_elements_isa(loom_use_user_op(*use))) {
    if (fused) {
      const loom_value_id_t a = loom_scalar_fmaf_a(op);
      const loom_value_id_t b = loom_scalar_fmaf_b(op);
      const loom_value_id_t c = loom_scalar_fmaf_c(op);
      bytes_per_four_steps = 17u + (a != b) + (c != a && c != b);
    } else {
      const loom_value_id_t lhs = loom_scalar_mulf_lhs(op);
      const loom_value_id_t rhs = loom_scalar_mulf_rhs(op);
      if (lhs == rhs) {
        bytes_per_four_steps = 17u;
      } else if (loom_value_has_single_use(loom_module_value(module, lhs)) &&
                 loom_value_has_single_use(loom_module_value(module, rhs))) {
        bytes_per_four_steps = 20u;
      } else {
        bytes_per_four_steps = 18u;
      }
    }
  }
  return step_count * bytes_per_four_steps / 4u;
}

// Scalar floating-point products on AIE2P expand into integer programs.
// Price only the live, selected rules. A loop pays once regardless of its
// trip count, and a native vector packet pays nothing. Physical admission
// separately checks the exact size of the complete linked program.
static iree_status_t loom_aie2p_plan_software_products(
    void* user_data, loom_low_lower_context_t* context) {
  (void)user_data;
  const uint32_t capacity = LOOM_AIE2P_CORE_PROGRAM_MEMORY_SIZE;
  const uint32_t remark_bytes = capacity / 4;
  const uint32_t reject_bytes = capacity * 7 / 8;
  uint64_t multiplies = 0;
  uint64_t fmas = 0;
  uint64_t estimated_bytes = 0;
  const loom_op_t* cost_op = NULL;
  const loom_module_t* module = loom_low_lower_context_module(context);
  const iree_host_size_t plan_count =
      loom_low_lower_context_selected_plan_count(context);
  for (iree_host_size_t i = 0; i < plan_count; ++i) {
    const loom_low_lower_selected_plan_view_t selection =
        loom_low_lower_context_selected_plan_view(context, i);
    if (selection.elided || !selection.rule_emit_count) {
      continue;
    }
    const bool fused = loom_scalar_fmaf_isa(selection.source_op);
    if (!fused && !loom_scalar_mulf_isa(selection.source_op)) {
      continue;
    }
    fmas += fused;
    multiplies += !fused;
    const uint64_t prior_bytes = estimated_bytes;
    estimated_bytes += loom_aie2p_estimate_software_product_bytes(
        module, selection.source_op, selection.rule_emit_count, fused);
    if ((prior_bytes <= remark_bytes && estimated_bytes > remark_bytes) ||
        (prior_bytes < reject_bytes && estimated_bytes >= reject_bytes)) {
      cost_op = selection.source_op;
    }
  }
  if (!cost_op) {
    return iree_ok_status();
  }
  const bool reject = estimated_bytes >= reject_bytes;
  if (!reject &&
      !iree_any_bit_set(loom_low_lower_context_diagnostic_flags(context),
                        LOOM_TARGET_LOW_LEGALITY_DIAGNOSTIC_OPERAND_FORM)) {
    return iree_ok_status();
  }
  const loom_diagnostic_param_t params[] = {
      loom_param_u64(multiplies),
      loom_param_u64(fmas),
      loom_param_u64(estimated_bytes),
      loom_param_u32(capacity),
  };
  return loom_low_lower_emit_error_ref(
      context, cost_op, reject ? LOOM_ERR_XDNA_067_REF : LOOM_ERR_XDNA_068_REF,
      params, IREE_ARRAYSIZE(params));
}

static const uint16_t kAie2pVectorPacketBitCounts[] = {512u, 256u, 128u};
static const uint16_t kAie2pVectorPacketLaneCounts[] = {128u, 64u, 32u, 16u,
                                                        8u};
static const loom_target_vector_packet_lane_limit_t
    kAie2pVectorPacketStructuralLaneLimits[] = {
        {
            .element_type = LOOM_SCALAR_TYPE_I1,
            .maximum_lane_count = 64u,
        },
};
static_assert(IREE_ARRAYSIZE(kAie2pVectorPacketLaneCounts) <=
                  LOOM_TARGET_VECTOR_PACKET_LANE_COUNT_LIMIT,
              "packet lane candidates exceed the shared planner capacity");

static const loom_target_vector_packet_policy_t kAie2pVectorPacketPolicy = {
    .vector_register_units = 2,
    .vector_register_class = AIE2P_CORE_REG_CLASS_ID_AIE2P_VEC256,
    .maximum_indexed_bit_count = 2048,
    .native_bit_counts = kAie2pVectorPacketBitCounts,
    .native_lane_counts = kAie2pVectorPacketLaneCounts,
    .index_bit_count = LOOM_AIE2P_INDEX_CARRIER_BIT_COUNT,
    .offset_bit_count = LOOM_AIE2P_OFFSET_CARRIER_BIT_COUNT,
    .structural_lane_limits = kAie2pVectorPacketStructuralLaneLimits,
    .maximum_unpacketized_bit_count = 0,
    .native_bit_count_count = IREE_ARRAYSIZE(kAie2pVectorPacketBitCounts),
    .native_lane_count_count = IREE_ARRAYSIZE(kAie2pVectorPacketLaneCounts),
    .structural_lane_limit_count =
        IREE_ARRAYSIZE(kAie2pVectorPacketStructuralLaneLimits),
};

static const loom_target_bitstream_policy_t kAie2pBitstreamPolicy = {
    .word_bit_count = 32u,
    .packet_carrier_supported =
        {
            .fn = loom_aie2p_source_vector_carrier_supported,
            .user_data = NULL,
        },
};

static const loom_low_lower_function_storage_mapping_t kAie2pFunctionStorage[] =
    {
        {LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE, LOOM_STORAGE_SPACE_PRIVATE,
         AIE2P_CORE_REG_CLASS_ID_AIE2P_EP},
        {LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP, LOOM_STORAGE_SPACE_WORKGROUP,
         AIE2P_CORE_REG_CLASS_ID_AIE2P_EP},
        {LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE, LOOM_STORAGE_SPACE_PRIVATE,
         AIE2P_CORE_REG_CLASS_ID_AIE2P_EP,
         LOOM_LOW_LOWER_FUNCTION_STORAGE_SOURCE_SCALAR_VIEW},
        {LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP, LOOM_STORAGE_SPACE_WORKGROUP,
         AIE2P_CORE_REG_CLASS_ID_AIE2P_EP,
         LOOM_LOW_LOWER_FUNCTION_STORAGE_SOURCE_SCALAR_VIEW},
};

static const loom_low_lower_policy_t kAie2pCoreLowLowerPolicy = {
    .bulk_memory_policy = {.memory_spaces =
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN) |
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP) |
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE) |
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_CONSTANT) |
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_GENERIC),
                           .scalar_byte_widths = 1 | 2 | 4,
                           .vector_byte_widths = 16 | 32 | 64,
                           .scalar_alignment = 4,
                           .vector_alignment = 64},
    .name = IREE_SVL("amd-xdna-aie2p-core-low-lower"),
    .error_catalog = &loom_xdna_error_catalog,
    .vector_packet_policy = &kAie2pVectorPacketPolicy,
    .bitstream_policy = &kAie2pBitstreamPolicy,
    .function_storage = {kAie2pFunctionStorage,
                         IREE_ARRAYSIZE(kAie2pFunctionStorage)},
    .source_type_supported =
        {
            .fn = loom_aie2p_source_type_supported,
            .user_data = NULL,
        },
    .source_vector_carrier_supported =
        {
            .fn = loom_aie2p_source_vector_carrier_supported,
            .user_data = NULL,
        },
    .map_type = {.fn = loom_aie2p_map_type, .user_data = NULL},
    .map_value = {.fn = loom_aie2p_map_value, .user_data = NULL},
    .map_argument = {.fn = loom_aie2p_map_argument, .user_data = NULL},
    .emit_preamble = {.fn = loom_aie2p_emit_fifo_state_preamble,
                      .user_data = NULL},
    .entry_setup = {.plan = loom_aie2p_plan_software_products},
    .contract = LOOM_AIE2P_CORE_CONTRACT,
    .query_op_contract =
        {
            .fn = loom_aie2p_query_op_contract,
            .user_data = NULL,
        },
    .descriptor_matrix =
        {
            .options = loom_aie_descriptor_matrix_options,
            .query = loom_aie_descriptor_matrix_query,
            .user_data = (void*)&kMatrix,
        },
    .source_plan_observer = &loom_aie2p_f32_representation_observer,
    .single_memory_participant = true,
    .prepare_source_memory =
        {
            .fn = loom_aie2p_prepare_vector_transfer_plan,
            .user_data = NULL,
        },
    .preselect_op = {.fn = loom_aie2p_preselect_op, .user_data = NULL},
    .mark_plan_storage_demands =
        {
            .fn = loom_aie2p_mark_plan_storage_demands,
            .user_data = NULL,
        },
    .describe_plan = {.fn = loom_aie2p_describe_plan, .user_data = NULL},
    .emit_op = {.fn = loom_aie2p_emit_op, .user_data = NULL},
    .finalize_module = {.fn = loom_aie_finalize_gather_module,
                        .user_data = (void*)&kGather},
};

const loom_low_lower_policy_t* loom_aie2p_core_low_lower_policy(void) {
  return &kAie2pCoreLowLowerPolicy;
}

void loom_aie2p_low_lower_policy_registry_initialize(
    loom_low_lower_policy_registry_t* out_registry) {
  static const loom_low_lower_policy_registry_entry_t kEntries[] = {
      {
          .contract_set_stable_id = UINT64_C(0x25ed3c7d25a1452a),
          .policy = &kAie2pCoreLowLowerPolicy,
      },
  };
  loom_low_lower_policy_registry_initialize_from_entries(
      kEntries, IREE_ARRAYSIZE(kEntries), out_registry);
}
