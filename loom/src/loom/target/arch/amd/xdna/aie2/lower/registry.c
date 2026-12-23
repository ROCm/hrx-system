// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ir/module.h"
#include "loom/ops/vector/ops.h"
#include "loom/target/arch/amd/xdna/aie2/core_contract.h"
#include "loom/target/arch/amd/xdna/aie2/core_contract_lower_rules.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2/lower/f32_representation.h"
#include "loom/target/arch/amd/xdna/aie2/lower/lower.h"
#include "loom/target/arch/amd/xdna/aie2/vector_carrier.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"
#include "loom/target/contract.h"
#include "loom/target/registers.h"

static bool loom_aie2_scalar_type_supported(loom_scalar_type_t element_type) {
  switch (element_type) {
    case LOOM_SCALAR_TYPE_INDEX:
    case LOOM_SCALAR_TYPE_OFFSET:
    case LOOM_SCALAR_TYPE_I1:
    case LOOM_SCALAR_TYPE_I8:
    case LOOM_SCALAR_TYPE_I16:
    case LOOM_SCALAR_TYPE_I32:
    case LOOM_SCALAR_TYPE_I64:
    case LOOM_SCALAR_TYPE_F16:
    case LOOM_SCALAR_TYPE_BF16:
    case LOOM_SCALAR_TYPE_F32:
    case LOOM_SCALAR_TYPE_F64:
      return true;
    default:
      return false;
  }
}

static bool loom_aie2_source_type_supported(void* user_data,
                                            const loom_module_t* module,
                                            loom_type_t source_type) {
  (void)user_data;
  (void)module;
  if (loom_type_is_buffer(source_type) || loom_type_is_view(source_type)) {
    return true;
  }
  if (loom_type_is_scalar(source_type)) {
    return loom_aie2_scalar_type_supported(loom_type_element_type(source_type));
  }
  if (loom_type_is_vector(source_type)) {
    const loom_scalar_type_t element_type = loom_type_element_type(source_type);
    if (element_type != LOOM_SCALAR_TYPE_I1 &&
        !loom_aie2_scalar_type_supported(element_type)) {
      return false;
    }
    return loom_aie2_vector_carrier_for_type(source_type).kind !=
           LOOM_AIE2_VECTOR_CARRIER_NONE;
  }
  return false;
}

static bool loom_aie2_source_vector_carrier_supported(
    void* user_data, const loom_target_facts_t* target_facts,
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    loom_value_id_t value_id, loom_type_t source_type) {
  (void)user_data;
  (void)target_facts;
  (void)module;
  (void)fact_table;
  (void)value_id;
  const loom_scalar_type_t element_type = loom_type_element_type(source_type);
  if (element_type != LOOM_SCALAR_TYPE_I1 &&
      !loom_aie2_scalar_type_supported(element_type)) {
    return false;
  }
  return loom_aie2_vector_carrier_for_type(source_type).kind !=
         LOOM_AIE2_VECTOR_CARRIER_NONE;
}

static iree_status_t loom_aie2_map_type(void* user_data,
                                        loom_low_lower_context_t* context,
                                        const loom_op_t* source_op,
                                        loom_type_t source_type,
                                        loom_type_t* out_low_type) {
  (void)user_data;
  if (loom_type_is_buffer(source_type) || loom_type_is_view(source_type)) {
    return loom_low_lower_make_register_type(context, AIE2_CORE_REG_CLASS_ID_EP,
                                             1, out_low_type);
  }
  if (loom_type_is_scalar(source_type)) {
    const loom_scalar_type_t element_type = loom_type_element_type(source_type);
    if (loom_aie2_scalar_type_supported(element_type)) {
      const uint32_t unit_count = element_type == LOOM_SCALAR_TYPE_I64 ||
                                          element_type == LOOM_SCALAR_TYPE_F64
                                      ? 2
                                      : 1;
      return loom_low_lower_make_register_type(
          context, AIE2_CORE_REG_CLASS_ID_ER, unit_count, out_low_type);
    }
  } else if (loom_type_is_vector(source_type) &&
             loom_aie2_source_type_supported(user_data, NULL, source_type)) {
    const loom_aie2_vector_carrier_t carrier =
        loom_aie2_vector_carrier_for_type(source_type);
    return loom_low_lower_make_register_type(context, carrier.reg_class_id,
                                             carrier.unit_count, out_low_type);
  }
  return loom_low_lower_emit_source_type_unsupported(
      context, source_op, IREE_SV("source"), source_type);
}

static iree_status_t loom_aie2_map_value(void* user_data,
                                         loom_low_lower_context_t* context,
                                         const loom_op_t* source_op,
                                         loom_value_id_t source_value_id,
                                         loom_type_t source_type,
                                         loom_type_t* out_low_type) {
  if (loom_aie2_f32_packet_type(source_type)) {
    loom_low_representation_id_t representation =
        LOOM_LOW_REPRESENTATION_ID_NONE;
    loom_low_lower_representation_lookup_if_ready(context, source_value_id,
                                                  &representation);
    if (representation == LOOM_AIE2_F32_REPRESENTATION_ACCUMULATOR) {
      return loom_low_lower_make_register_type(
          context, AIE2_CORE_REG_CLASS_ID_MBMA, 1, out_low_type);
    }
    IREE_ASSERT(representation == LOOM_LOW_REPRESENTATION_ID_NONE ||
                representation == LOOM_AIE2_F32_REPRESENTATION_VECTOR);
  }
  return loom_aie2_map_type(user_data, context, source_op, source_type,
                            out_low_type);
}

static iree_status_t loom_aie2_map_argument(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_function_op, uint16_t source_argument_index,
    loom_value_id_t source_argument_id,
    loom_low_lower_abi_argument_t* out_argument) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_type_t source_type =
      loom_module_value_type(module, source_argument_id);
  const bool is_direct_helper =
      loom_low_lower_context_source_has_direct_callers(context);
  if (loom_type_is_view(source_type) && is_direct_helper) {
    *out_argument = (loom_low_lower_abi_argument_t){
        .kind = LOOM_LOW_LOWER_ABI_ARGUMENT_DIRECT,
        .abi_type = loom_type_none(),
        .body_type = loom_type_none(),
    };
    return loom_low_lower_make_register_type(context, AIE2_CORE_REG_CLASS_ID_EP,
                                             1, &out_argument->abi_type);
  }
  if (loom_type_is_buffer(source_type) && !is_direct_helper) {
    loom_type_t resource_type = loom_type_none();
    IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
        context, AIE2_CORE_REG_CLASS_ID_EP, 1, &resource_type));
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
  return loom_aie2_map_type(user_data, context, source_function_op, source_type,
                            &out_argument->abi_type);
}

#include "loom/target/arch/amd/xdna/aie2/core_index.inl"

static const uint16_t kAie2VectorPacketBitCounts[] = {1024u, 512u, 256u, 128u};
static const uint16_t kAie2VectorPacketLaneCounts[] = {128u, 64u, 32u, 16u,
                                                       8u,   4u,  2u};
static const loom_target_vector_packet_lane_limit_t
    kAie2VectorPacketStructuralLaneLimits[] = {
        {
            .element_type = LOOM_SCALAR_TYPE_I1,
            .maximum_lane_count = 64u,
        },
};
static_assert(IREE_ARRAYSIZE(kAie2VectorPacketLaneCounts) <=
                  LOOM_TARGET_VECTOR_PACKET_LANE_COUNT_LIMIT,
              "packet lane candidates exceed the shared planner capacity");

static const loom_target_vector_packet_policy_t kAie2VectorPacketPolicy = {
    .vector_register_units = 2,
    .vector_register_class = AIE2_CORE_REG_CLASS_ID_VEC512,
    .maximum_indexed_bit_count = 1024,
    .native_bit_counts = kAie2VectorPacketBitCounts,
    .native_lane_counts = kAie2VectorPacketLaneCounts,
    .index_bit_count = LOOM_AIE2_INDEX_CARRIER_BIT_COUNT,
    .offset_bit_count = LOOM_AIE2_OFFSET_CARRIER_BIT_COUNT,
    .structural_lane_limits = kAie2VectorPacketStructuralLaneLimits,
    .maximum_unpacketized_bit_count = 0,
    .native_bit_count_count = IREE_ARRAYSIZE(kAie2VectorPacketBitCounts),
    .native_lane_count_count = IREE_ARRAYSIZE(kAie2VectorPacketLaneCounts),
    .structural_lane_limit_count =
        IREE_ARRAYSIZE(kAie2VectorPacketStructuralLaneLimits),
};

static const loom_target_bitstream_policy_t kAie2BitstreamPolicy = {
    .word_bit_count = 32u,
    .packet_carrier_supported =
        {
            .fn = loom_aie2_source_vector_carrier_supported,
            .user_data = NULL,
        },
};

static const loom_low_lower_function_storage_mapping_t kAie2FunctionStorage[] =
    {
        {LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE, LOOM_STORAGE_SPACE_PRIVATE,
         AIE2_CORE_REG_CLASS_ID_EP},
        {LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP, LOOM_STORAGE_SPACE_WORKGROUP,
         AIE2_CORE_REG_CLASS_ID_EP},
        {LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE, LOOM_STORAGE_SPACE_PRIVATE,
         AIE2_CORE_REG_CLASS_ID_EP,
         LOOM_LOW_LOWER_FUNCTION_STORAGE_SOURCE_SCALAR_VIEW},
        {LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP, LOOM_STORAGE_SPACE_WORKGROUP,
         AIE2_CORE_REG_CLASS_ID_EP,
         LOOM_LOW_LOWER_FUNCTION_STORAGE_SOURCE_SCALAR_VIEW},
};

static const loom_low_lower_policy_t kAie2CoreLowLowerPolicy = {
    .bulk_memory_policy =
        {
            .memory_spaces = (1u << LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN) |
                             (1u << LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP) |
                             (1u << LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE) |
                             (1u << LOOM_VALUE_FACT_MEMORY_SPACE_CONSTANT) |
                             (1u << LOOM_VALUE_FACT_MEMORY_SPACE_GENERIC),
            .scalar_byte_widths = 1 | 2 | 4,
            .vector_byte_widths = 16 | 32 | 64,
            .scalar_alignment = 4,
            .vector_alignment = 32,
        },
    .name = IREE_SVL("amd-xdna-aie2-core-low-lower"),
    .error_catalog = &loom_xdna_error_catalog,
    .vector_packet_policy = &kAie2VectorPacketPolicy,
    .bitstream_policy = &kAie2BitstreamPolicy,
    .function_storage = {kAie2FunctionStorage,
                         IREE_ARRAYSIZE(kAie2FunctionStorage)},
    .source_type_supported =
        {
            .fn = loom_aie2_source_type_supported,
            .user_data = NULL,
        },
    .source_vector_carrier_supported =
        {
            .fn = loom_aie2_source_vector_carrier_supported,
            .user_data = NULL,
        },
    .map_type = {.fn = loom_aie2_map_type, .user_data = NULL},
    .map_value = {.fn = loom_aie2_map_value, .user_data = NULL},
    .map_argument = {.fn = loom_aie2_map_argument, .user_data = NULL},
    .contract = LOOM_AIE2_CORE_CONTRACT,
    .source_plan_observer = &loom_aie2_f32_representation_observer,
    .single_memory_participant = true,
};

const loom_low_lower_policy_t* loom_aie2_core_low_lower_policy(void) {
  return &kAie2CoreLowLowerPolicy;
}

void loom_aie2_low_lower_policy_registry_initialize(
    loom_low_lower_policy_registry_t* out_registry) {
  static const loom_low_lower_policy_registry_entry_t kEntries[] = {
      {
          .contract_set_stable_id = AIE2_CORE_DESCRIPTOR_SET_ID,
          .policy = &kAie2CoreLowLowerPolicy,
      },
  };
  loom_low_lower_policy_registry_initialize_from_entries(
      kEntries, IREE_ARRAYSIZE(kEntries), out_registry);
}
