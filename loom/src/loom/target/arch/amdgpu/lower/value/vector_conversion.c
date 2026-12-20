// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amdgpu/lower/value/vector_conversion.h"

#include <stdint.h>

#include "loom/ops/vector/ops.h"
#include "loom/ops/vector/scalarization.h"
#include "loom/target/arch/amdgpu/lower/arithmetic.h"
#include "loom/target/arch/amdgpu/lower/bitpack.h"
#include "loom/target/arch/amdgpu/lower/byte_permute.h"
#include "loom/target/arch/amdgpu/lower/descriptor_ref.h"
#include "loom/target/arch/amdgpu/lower/emit.h"
#include "loom/target/arch/amdgpu/lower/encoding/float16.h"
#include "loom/target/arch/amdgpu/lower/encoding/float_to_integer64.h"
#include "loom/target/arch/amdgpu/lower/legality.h"
#include "loom/target/arch/amdgpu/lower/mask.h"
#include "loom/target/arch/amdgpu/lower/source_integer_representation.h"
#include "loom/target/arch/amdgpu/lower/types.h"
#include "loom/target/arch/amdgpu/lower/value/scalar_conversion.h"
#include "loom/target/arch/amdgpu/target_info_defs.h"

static void loom_amdgpu_vector_extract_plan_from_accepted_op(
    const loom_module_t* module, const loom_op_t* source_op,
    loom_amdgpu_vector_extract_plan_t* out_plan) {
  *out_plan = (loom_amdgpu_vector_extract_plan_t){0};
  IREE_ASSERT(loom_vector_extract_isa(source_op));
  loom_attribute_t static_indices =
      loom_vector_extract_static_indices(source_op);
  IREE_ASSERT_EQ(static_indices.kind, LOOM_ATTR_I64_ARRAY);
  const loom_value_slice_t indices = loom_vector_extract_indices(source_op);

  const loom_value_id_t source = loom_vector_extract_source(source_op);
  const loom_value_id_t result = loom_vector_extract_result(source_op);
  const loom_type_t source_type = loom_module_value_type(module, source);
  const loom_type_t result_type = loom_module_value_type(module, result);

  loom_amdgpu_vector_storage_t source_storage = {0};
  const bool source_storage_matches =
      loom_amdgpu_type_vector_storage(source_type, &source_storage);
  IREE_ASSERT(source_storage_matches);

  uint32_t result_register_count = 0;
  uint32_t result_lane_count = 1;
  loom_amdgpu_vector_extract_flags_t flags = 0;
  const loom_amdgpu_vector_storage_kind_flags_t storage_flags =
      loom_amdgpu_vector_storage_kind_flags(source_storage.kind);
  if (iree_any_bit_set(storage_flags,
                       LOOM_AMDGPU_VECTOR_STORAGE_KIND_FLAG_PACKED_PAYLOAD)) {
    flags |= LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_PACKED;
  }
  if (iree_any_bit_set(storage_flags,
                       LOOM_AMDGPU_VECTOR_STORAGE_KIND_FLAG_SGPR_MASK)) {
    flags |= LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_MASK;
  }
  if (loom_type_is_scalar(result_type)) {
    IREE_ASSERT_EQ(loom_type_element_type(result_type),
                   source_storage.element_type);
    switch (source_storage.kind) {
      case LOOM_AMDGPU_VECTOR_STORAGE_KIND_FULL_32BIT:
      case LOOM_AMDGPU_VECTOR_STORAGE_KIND_FULL_64BIT:
      case LOOM_AMDGPU_VECTOR_STORAGE_KIND_I1_MASK:
      case LOOM_AMDGPU_VECTOR_STORAGE_KIND_PACKED_16BIT_FLOAT:
      case LOOM_AMDGPU_VECTOR_STORAGE_KIND_PACKED_8BIT_FLOAT:
      case LOOM_AMDGPU_VECTOR_STORAGE_KIND_PACKED_INTEGER:
        result_register_count = source_storage.element_register_count;
        break;
      case LOOM_AMDGPU_VECTOR_STORAGE_KIND_NONE:
      default:
        IREE_ASSERT_UNREACHABLE(
            "accepted AMDGPU vector.extract has unsupported source storage");
        IREE_BUILTIN_UNREACHABLE();
    }
  } else {
    loom_amdgpu_vector_storage_t result_storage = {0};
    const bool result_storage_matches =
        loom_amdgpu_type_vector_storage(result_type, &result_storage);
    IREE_ASSERT(result_storage_matches);
    IREE_ASSERT_EQ(result_storage.kind, source_storage.kind);
    IREE_ASSERT_EQ(result_storage.element_type, source_storage.element_type);
    switch (source_storage.kind) {
      case LOOM_AMDGPU_VECTOR_STORAGE_KIND_FULL_32BIT:
      case LOOM_AMDGPU_VECTOR_STORAGE_KIND_FULL_64BIT:
      case LOOM_AMDGPU_VECTOR_STORAGE_KIND_I1_MASK:
        result_register_count = result_storage.register_count;
        result_lane_count = result_storage.element_count;
        break;
      case LOOM_AMDGPU_VECTOR_STORAGE_KIND_NONE:
      case LOOM_AMDGPU_VECTOR_STORAGE_KIND_PACKED_16BIT_FLOAT:
      case LOOM_AMDGPU_VECTOR_STORAGE_KIND_PACKED_8BIT_FLOAT:
      case LOOM_AMDGPU_VECTOR_STORAGE_KIND_PACKED_INTEGER:
      default:
        IREE_ASSERT_UNREACHABLE(
            "accepted AMDGPU vector.extract has unsupported result storage");
        IREE_BUILTIN_UNREACHABLE();
    }
  }
  IREE_ASSERT_NE(source_storage.element_count, 0u);
  IREE_ASSERT_NE(source_storage.register_count, 0u);
  IREE_ASSERT_NE(result_register_count, 0u);

  IREE_ASSERT_LE(static_indices.count, loom_type_rank(source_type));
  if (loom_type_is_scalar(result_type)) {
    IREE_ASSERT_EQ(static_indices.count, loom_type_rank(source_type));
  } else {
    IREE_ASSERT_EQ(static_indices.count + loom_type_rank(result_type),
                   loom_type_rank(source_type));
  }

  uint32_t lane_offset = 0;
  loom_value_id_t dynamic_index = LOOM_VALUE_ID_INVALID;
  if (static_indices.count == 1 && static_indices.i64_array[0] == INT64_MIN) {
    IREE_ASSERT_EQ(indices.count, 1u);
    IREE_ASSERT(loom_type_is_scalar(result_type));
    flags |= LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_DYNAMIC;
    dynamic_index = indices.values[0];
  } else {
    IREE_ASSERT_EQ(indices.count, 0u);
    int64_t source_indices[LOOM_TYPE_MAX_RANK] = {0};
    for (uint16_t i = 0; i < static_indices.count; ++i) {
      const int64_t index = static_indices.i64_array[i];
      IREE_ASSERT_GE(index, 0);
      source_indices[i] = index;
    }
    const bool has_static_lane_offset =
        loom_amdgpu_static_vector_flat_register_from_indices(
            source_type, source_indices, &lane_offset);
    IREE_ASSERT(has_static_lane_offset);
    IREE_ASSERT_LE((uint64_t)lane_offset + result_lane_count,
                   (uint64_t)source_storage.element_count);
  }

  *out_plan = (loom_amdgpu_vector_extract_plan_t){
      .source = source,
      .dynamic_index = dynamic_index,
      .result = result,
      .lane_offset = lane_offset,
      .lane_count = source_storage.element_count,
      .register_count = source_storage.register_count,
      .result_register_count = result_register_count,
      .element_register_count = source_storage.element_register_count,
      .lane_bit_count = source_storage.element_bit_count,
      .flags = flags,
  };
}

iree_status_t loom_amdgpu_select_vector_extract_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_vector_extract_plan_t* out_plan, bool* out_selected) {
  *out_plan = (loom_amdgpu_vector_extract_plan_t){0};
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_select_arithmetic_contract(context, source_op, out_selected));
  if (*out_selected) {
    loom_amdgpu_vector_extract_plan_from_accepted_op(
        loom_low_lower_context_module(context), source_op, out_plan);
    const loom_type_t source_result_type = loom_module_value_type(
        loom_low_lower_context_module(context), out_plan->result);
    if (loom_amdgpu_source_integer_representation_type_is_narrow(
            source_result_type)) {
      const loom_low_representation_id_t representation =
          loom_amdgpu_source_integer_representation_lookup(context,
                                                           out_plan->result);
      if (representation ==
          LOOM_AMDGPU_NARROW_INTEGER_REPRESENTATION_SIGN_EXTENDED) {
        out_plan->flags |= LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_SIGN_EXTEND;
      } else if (representation ==
                 LOOM_AMDGPU_NARROW_INTEGER_REPRESENTATION_ZERO_EXTENDED) {
        out_plan->flags |= LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_ZERO_EXTEND;
      }
    }
    if (out_plan->dynamic_index == LOOM_VALUE_ID_INVALID) {
      loom_type_t result_type = loom_type_none();
      IREE_RETURN_IF_ERROR(loom_amdgpu_low_result_type(
          context, source_op, out_plan->result, &result_type));
      IREE_RETURN_IF_ERROR(loom_low_lower_plan_value_type(
          context, out_plan->result, result_type));
    }
  }
  return iree_ok_status();
}

iree_status_t loom_amdgpu_finalize_vector_extract_plan(
    loom_low_lower_context_t* context,
    const loom_amdgpu_vector_extract_plan_t* plan) {
  if (plan->dynamic_index == LOOM_VALUE_ID_INVALID) {
    return iree_ok_status();
  }
  const bool aliases_source =
      plan->lane_count == 1 &&
      !iree_any_bit_set(plan->flags,
                        LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_SIGN_EXTEND |
                            LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_ZERO_EXTEND);
  const uint16_t register_class =
      iree_any_bit_set(plan->flags, LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_MASK)
          ? LOOM_AMDGPU_REG_CLASS_ID_SGPR
          : LOOM_AMDGPU_REG_CLASS_ID_VGPR;
  const loom_type_t result_type =
      aliases_source
          ? loom_low_lower_value_binding_type(context, plan->source)
          : loom_low_register_type(
                loom_low_lower_context_descriptor_set(context)->stable_id,
                register_class, plan->result_register_count);
  return loom_low_lower_plan_value_type(context, plan->result, result_type);
}

enum {
  LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_SIGN_EXTEND_SOURCE = 1u << 0,
  LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_SOURCE_WIDER_THAN_RESULT = 1u << 1,
  LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_CONSUME_FULL_SOURCE_LANE = 1u << 2,
};
typedef uint8_t loom_amdgpu_vector_conversion_lane_rule_flags_t;

typedef struct loom_amdgpu_vector_conversion_lane_rule_t {
  // Descriptor emitted by lanes that perform a numeric conversion packet.
  loom_amdgpu_descriptor_ref_t convert_descriptor_ref;
  // Allowed result scalar element types.
  loom_scalar_type_set_t result_element_types;
  // Bitfield of LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_* flags.
  loom_amdgpu_vector_conversion_lane_rule_flags_t flags;
} loom_amdgpu_vector_conversion_lane_rule_t;

typedef uint8_t loom_amdgpu_vector_conversion_lane_rule_index_t;
enum loom_amdgpu_vector_conversion_lane_rule_index_e {
  LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_NONE = 0,
  LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_EXTSI,
  LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_EXTUI,
  LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_TRUNCI,
  LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_SITOFP,
  LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_UITOFP,
  LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_FPTOSI_F32,
  LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_FPTOSI_F64,
  LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_FPTOUI_F32,
  LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_FPTOUI_F64,
  LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_COUNT_,
};

#define LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_ROW(            \
    rule_index, descriptor_ref_, result_element_types_, flags_) \
  [LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_##rule_index] = {    \
      .convert_descriptor_ref = (descriptor_ref_),              \
      .result_element_types = (result_element_types_),          \
      .flags = (flags_),                                        \
  }

static const loom_amdgpu_vector_conversion_lane_rule_t kAmdgpuVectorConversionLaneRules
    [LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_COUNT_] = {
        LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_ROW(
            EXTSI, LOOM_AMDGPU_DESCRIPTOR_REF_NONE,
            LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD,
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_SIGN_EXTEND_SOURCE),
        LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_ROW(
            EXTUI, LOOM_AMDGPU_DESCRIPTOR_REF_NONE,
            LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD, 0),
        LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_ROW(
            TRUNCI, LOOM_AMDGPU_DESCRIPTOR_REF_NONE,
            LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD,
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_SOURCE_WIDER_THAN_RESULT),
        LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_ROW(
            SITOFP, LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_F32_I32,
            LOOM_SCALAR_TYPE_SET_F32,
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_SIGN_EXTEND_SOURCE),
        LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_ROW(
            UITOFP, LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_F32_U32,
            LOOM_SCALAR_TYPE_SET_F32, 0),
        LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_ROW(
            FPTOSI_F32, LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_I32_F32,
            LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD_LE32, 0),
        LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_ROW(
            FPTOSI_F64, LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_I32_F64,
            LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD_LE32,
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_CONSUME_FULL_SOURCE_LANE),
        LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_ROW(
            FPTOUI_F32, LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_U32_F32,
            LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD_LE32, 0),
        LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_ROW(
            FPTOUI_F64, LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_U32_F64,
            LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD_LE32,
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_CONSUME_FULL_SOURCE_LANE),
};

#undef LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_ROW

#define LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(scalar_op, source_type, \
                                                      rule_index)             \
  [LOOM_AMDGPU_SCALAR_CONVERSION_OP_##                                        \
      scalar_op][LOOM_SCALAR_TYPE_##source_type] =                            \
      LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_##rule_index

static const loom_amdgpu_vector_conversion_lane_rule_index_t
    kAmdgpuVectorConversionLaneRuleIndexes
        [LOOM_AMDGPU_SCALAR_CONVERSION_OP_COUNT_][LOOM_SCALAR_TYPE_COUNT_] = {
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(EXTSI, I8, EXTSI),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(EXTSI, I16, EXTSI),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(EXTSI, I32, EXTSI),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(EXTUI, I8, EXTUI),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(EXTUI, I16, EXTUI),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(EXTUI, I32, EXTUI),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(TRUNCI, I8, TRUNCI),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(TRUNCI, I16, TRUNCI),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(TRUNCI, I32, TRUNCI),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(TRUNCI, I64, TRUNCI),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(SITOFP, I8, SITOFP),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(SITOFP, I16, SITOFP),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(SITOFP, I32, SITOFP),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(UITOFP, I8, UITOFP),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(UITOFP, I16, UITOFP),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(UITOFP, I32, UITOFP),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(FPTOSI, F32,
                                                          FPTOSI_F32),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(FPTOSI, F64,
                                                          FPTOSI_F64),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(FPTOUI, F32,
                                                          FPTOUI_F32),
            LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX(FPTOUI, F64,
                                                          FPTOUI_F64),
};

#undef LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_INDEX

static_assert(LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_COUNT_ <= UINT8_MAX,
              "vector conversion lane rule indexes must fit in uint8_t");

static const loom_amdgpu_vector_conversion_lane_rule_t*
loom_amdgpu_vector_conversion_lane_rule(
    loom_amdgpu_scalar_conversion_op_group_t op_group,
    loom_scalar_type_t source_element_type,
    loom_scalar_type_t result_element_type) {
  if (op_group >= LOOM_AMDGPU_SCALAR_CONVERSION_OP_COUNT_) {
    return NULL;
  }
  if (!loom_scalar_type_is_valid(source_element_type) ||
      !loom_scalar_type_is_valid(result_element_type)) {
    return NULL;
  }
  const loom_amdgpu_vector_conversion_lane_rule_index_t rule_index =
      kAmdgpuVectorConversionLaneRuleIndexes[op_group][source_element_type];
  if (rule_index == LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_NONE) {
    return NULL;
  }
  IREE_ASSERT_LT(rule_index, IREE_ARRAYSIZE(kAmdgpuVectorConversionLaneRules));
  const loom_amdgpu_vector_conversion_lane_rule_t* rule =
      &kAmdgpuVectorConversionLaneRules[rule_index];
  if (!loom_scalar_type_set_contains(rule->result_element_types,
                                     result_element_type)) {
    return NULL;
  }
  if (iree_all_bits_set(
          rule->flags,
          LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_SOURCE_WIDER_THAN_RESULT) &&
      loom_amdgpu_integer_scalar_type_bit_count(source_element_type) <=
          loom_amdgpu_integer_scalar_type_bit_count(result_element_type)) {
    return NULL;
  }
  return rule;
}

static loom_amdgpu_scalar_conversion_op_group_t
loom_amdgpu_vector_conversion_op_group(loom_op_kind_t op_kind) {
  const loom_vector_scalarization_t* scalarization =
      loom_vector_scalarization_lookup(op_kind);
  return scalarization != NULL ? loom_amdgpu_scalar_conversion_op_group(
                                     scalarization->lane_op_kind)
                               : LOOM_AMDGPU_SCALAR_CONVERSION_OP_COUNT_;
}

typedef uint8_t loom_amdgpu_vector_conversion_kind_flags_t;

enum {
  LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_SOURCE = 1u << 0,
  LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_RESULT = 1u << 1,
  LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_SOURCE_MATERIALIZATION = 1u << 2,
  LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_64_RESULT = 1u << 3,
};

static const loom_amdgpu_vector_conversion_kind_t kAmdgpuVectorConversionKindByStorage
    [LOOM_AMDGPU_VECTOR_STORAGE_KIND_COUNT_]
    [LOOM_AMDGPU_VECTOR_STORAGE_KIND_COUNT_] = {
        [LOOM_AMDGPU_VECTOR_STORAGE_KIND_FULL_32BIT]
            [LOOM_AMDGPU_VECTOR_STORAGE_KIND_FULL_32BIT] =
                LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_32_TO_FULL_32,
        [LOOM_AMDGPU_VECTOR_STORAGE_KIND_FULL_32BIT]
            [LOOM_AMDGPU_VECTOR_STORAGE_KIND_FULL_64BIT] =
                LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_32_TO_FULL_64,
        [LOOM_AMDGPU_VECTOR_STORAGE_KIND_FULL_32BIT]
            [LOOM_AMDGPU_VECTOR_STORAGE_KIND_PACKED_INTEGER] =
                LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_32_TO_PACKED_INTEGER,
        [LOOM_AMDGPU_VECTOR_STORAGE_KIND_FULL_64BIT]
            [LOOM_AMDGPU_VECTOR_STORAGE_KIND_FULL_32BIT] =
                LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_64_TO_FULL_32,
        [LOOM_AMDGPU_VECTOR_STORAGE_KIND_FULL_64BIT]
            [LOOM_AMDGPU_VECTOR_STORAGE_KIND_PACKED_INTEGER] =
                LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_64_TO_PACKED_INTEGER,
        [LOOM_AMDGPU_VECTOR_STORAGE_KIND_PACKED_INTEGER]
            [LOOM_AMDGPU_VECTOR_STORAGE_KIND_FULL_32BIT] =
                LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_INTEGER_TO_FULL_32,
        [LOOM_AMDGPU_VECTOR_STORAGE_KIND_PACKED_INTEGER]
            [LOOM_AMDGPU_VECTOR_STORAGE_KIND_FULL_64BIT] =
                LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_INTEGER_TO_FULL_64,
        [LOOM_AMDGPU_VECTOR_STORAGE_KIND_PACKED_INTEGER]
            [LOOM_AMDGPU_VECTOR_STORAGE_KIND_PACKED_INTEGER] =
                LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_INTEGER_TO_PACKED_INTEGER,
};

static const loom_amdgpu_vector_conversion_kind_flags_t
    kAmdgpuVectorConversionKindFlags[LOOM_AMDGPU_VECTOR_CONVERSION_KIND_COUNT_] = {
        [LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_32_TO_FULL_32] =
            LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_SOURCE_MATERIALIZATION,
        [LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_32_TO_FULL_64] =
            LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_SOURCE_MATERIALIZATION |
            LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_64_RESULT,
        [LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_64_TO_FULL_32] =
            LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_SOURCE_MATERIALIZATION,
        [LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_32_TO_PACKED_INTEGER] =
            LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_RESULT |
            LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_SOURCE_MATERIALIZATION,
        [LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_64_TO_PACKED_INTEGER] =
            LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_RESULT |
            LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_SOURCE_MATERIALIZATION,
        [LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_INTEGER_TO_FULL_32] =
            LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_SOURCE,
        [LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_INTEGER_TO_FULL_64] =
            LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_SOURCE |
            LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_64_RESULT,
        [LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_INTEGER_TO_PACKED_INTEGER] =
            LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_SOURCE |
            LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_RESULT,
};

static const loom_amdgpu_descriptor_ref_t kAmdgpuPackedU8ToF32LaneDescriptorRefs
    [LOOM_AMDGPU_PACKED_I8_LANES_PER_REGISTER] = {
        LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_F32_UBYTE0,
        LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_F32_UBYTE1,
        LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_F32_UBYTE2,
        LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_F32_UBYTE3,
};

static loom_amdgpu_vector_conversion_kind_flags_t
loom_amdgpu_vector_conversion_kind_flags(
    loom_amdgpu_vector_conversion_kind_t kind) {
  if (kind >= LOOM_AMDGPU_VECTOR_CONVERSION_KIND_COUNT_) {
    return 0;
  }
  return kAmdgpuVectorConversionKindFlags[kind];
}

static bool loom_amdgpu_vector_conversion_select_storage_kind(
    const loom_amdgpu_vector_storage_t* source_storage,
    const loom_amdgpu_vector_storage_t* result_storage,
    loom_amdgpu_vector_conversion_kind_t* out_kind) {
  *out_kind = LOOM_AMDGPU_VECTOR_CONVERSION_KIND_NONE;
  if (source_storage->kind >= LOOM_AMDGPU_VECTOR_STORAGE_KIND_COUNT_ ||
      result_storage->kind >= LOOM_AMDGPU_VECTOR_STORAGE_KIND_COUNT_) {
    return false;
  }
  *out_kind = kAmdgpuVectorConversionKindByStorage[source_storage->kind]
                                                  [result_storage->kind];
  return *out_kind != LOOM_AMDGPU_VECTOR_CONVERSION_KIND_NONE;
}

static bool loom_amdgpu_vector_conversion_descriptor_refs_present(
    const loom_low_descriptor_set_t* descriptor_set,
    loom_amdgpu_vector_conversion_kind_t kind,
    loom_amdgpu_descriptor_ref_t convert_descriptor_ref,
    bool sign_extend_source) {
  const loom_amdgpu_vector_conversion_kind_flags_t kind_flags =
      loom_amdgpu_vector_conversion_kind_flags(kind);
  if (convert_descriptor_ref != LOOM_AMDGPU_DESCRIPTOR_REF_NONE &&
      !loom_amdgpu_descriptor_set_has_ref(descriptor_set,
                                          convert_descriptor_ref)) {
    return false;
  }

  static const loom_amdgpu_descriptor_ref_t kFullSourceRefs[] = {
      LOOM_AMDGPU_DESCRIPTOR_REF_V_MOV_B32_COPY,
  };
  if (convert_descriptor_ref != LOOM_AMDGPU_DESCRIPTOR_REF_NONE &&
      iree_any_bit_set(
          kind_flags,
          LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_SOURCE_MATERIALIZATION) &&
      !loom_amdgpu_descriptor_set_has_all_refs(
          descriptor_set, kFullSourceRefs, IREE_ARRAYSIZE(kFullSourceRefs))) {
    return false;
  }

  static const loom_amdgpu_descriptor_ref_t kPackedResultRefs[] = {
      LOOM_AMDGPU_DESCRIPTOR_REF_V_AND_B32_LIT,
      LOOM_AMDGPU_DESCRIPTOR_REF_V_LSHLREV_B32_LIT,
      LOOM_AMDGPU_DESCRIPTOR_REF_V_OR_B32,
  };
  if (iree_any_bit_set(kind_flags,
                       LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_RESULT) &&
      !loom_amdgpu_descriptor_set_has_all_refs(
          descriptor_set, kPackedResultRefs,
          IREE_ARRAYSIZE(kPackedResultRefs))) {
    return false;
  }

  static const loom_amdgpu_descriptor_ref_t kPackedSourceSignedRefs[] = {
      LOOM_AMDGPU_DESCRIPTOR_REF_V_LSHRREV_B32_LIT,
      LOOM_AMDGPU_DESCRIPTOR_REF_V_LSHLREV_B32_LIT,
      LOOM_AMDGPU_DESCRIPTOR_REF_V_ASHRREV_I32_LIT,
  };
  static const loom_amdgpu_descriptor_ref_t kPackedSourceUnsignedRefs[] = {
      LOOM_AMDGPU_DESCRIPTOR_REF_V_LSHRREV_B32_LIT,
      LOOM_AMDGPU_DESCRIPTOR_REF_V_AND_B32_LIT,
  };
  if (!iree_any_bit_set(kind_flags,
                        LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_SOURCE)) {
    return true;
  }
  if (sign_extend_source) {
    return loom_amdgpu_descriptor_set_has_all_refs(
        descriptor_set, kPackedSourceSignedRefs,
        IREE_ARRAYSIZE(kPackedSourceSignedRefs));
  }
  return loom_amdgpu_descriptor_set_has_all_refs(
      descriptor_set, kPackedSourceUnsignedRefs,
      IREE_ARRAYSIZE(kPackedSourceUnsignedRefs));
}

IREE_ATTRIBUTE_NOINLINE static bool
loom_amdgpu_select_vector_float_to_integer64_plan(
    const loom_low_descriptor_set_t* descriptor_set,
    loom_amdgpu_scalar_conversion_op_group_t op_group, loom_value_id_t source,
    loom_value_id_t result, const loom_amdgpu_vector_storage_t* source_storage,
    const loom_amdgpu_vector_storage_t* result_storage,
    loom_amdgpu_vector_conversion_plan_t* out_plan) {
  if (result_storage->element_type != LOOM_SCALAR_TYPE_I64 ||
      result_storage->kind != LOOM_AMDGPU_VECTOR_STORAGE_KIND_FULL_64BIT) {
    return false;
  }
  loom_amdgpu_float_to_integer64_signedness_t integer_signedness = 0;
  if (op_group == LOOM_AMDGPU_SCALAR_CONVERSION_OP_FPTOSI) {
    integer_signedness = LOOM_AMDGPU_FLOAT_TO_INTEGER64_SIGNEDNESS_SIGNED;
  } else if (op_group == LOOM_AMDGPU_SCALAR_CONVERSION_OP_FPTOUI) {
    integer_signedness = LOOM_AMDGPU_FLOAT_TO_INTEGER64_SIGNEDNESS_UNSIGNED;
  } else {
    return false;
  }
  loom_amdgpu_float_to_integer64_plan_t float_to_integer64 = {0};
  if (!loom_amdgpu_select_float_to_integer64_plan(
          descriptor_set, source_storage->element_type, integer_signedness,
          &float_to_integer64)) {
    return false;
  }
  *out_plan = (loom_amdgpu_vector_conversion_plan_t){
      .source = source,
      .result = result,
      .kind = LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FLOAT_TO_INTEGER64,
      .source_element_type = source_storage->element_type,
      .result_element_type = result_storage->element_type,
      .source_bit_count = source_storage->element_bit_count,
      .result_bit_count = result_storage->element_bit_count,
      .lane_count = source_storage->element_count,
      .source_register_count = source_storage->register_count,
      .result_register_count = result_storage->register_count,
      .source_element_register_count = source_storage->element_register_count,
      .float_to_integer64 = float_to_integer64,
  };
  return true;
}

static bool loom_amdgpu_select_vector_conversion_plan_for_op(
    const loom_module_t* module,
    const loom_low_descriptor_set_t* descriptor_set, const loom_op_t* source_op,
    loom_amdgpu_vector_conversion_plan_t* out_plan) {
  *out_plan = (loom_amdgpu_vector_conversion_plan_t){0};
  if (source_op->operand_count != 1 || source_op->result_count != 1) {
    return false;
  }

  const loom_value_id_t source = loom_op_const_operands(source_op)[0];
  const loom_value_id_t result = loom_op_const_results(source_op)[0];
  loom_amdgpu_vector_storage_t source_storage = {0};
  loom_amdgpu_vector_storage_t result_storage = {0};
  if (!loom_amdgpu_type_vector_storage(loom_module_value_type(module, source),
                                       &source_storage) ||
      !loom_amdgpu_type_vector_storage(loom_module_value_type(module, result),
                                       &result_storage) ||
      source_storage.element_count != result_storage.element_count) {
    return false;
  }

  const loom_amdgpu_scalar_conversion_op_group_t op_group =
      loom_amdgpu_vector_conversion_op_group(source_op->kind);
  if (source_storage.element_type == LOOM_SCALAR_TYPE_I8 &&
      result_storage.element_type == LOOM_SCALAR_TYPE_F16 &&
      (op_group == LOOM_AMDGPU_SCALAR_CONVERSION_OP_SITOFP ||
       op_group == LOOM_AMDGPU_SCALAR_CONVERSION_OP_UITOFP)) {
    loom_amdgpu_byte_permute_plan_t byte_permute = {0};
    loom_amdgpu_select_byte_permute_plan(descriptor_set, &byte_permute);
    static const loom_amdgpu_descriptor_ref_t kRequiredRefs[] = {
        LOOM_AMDGPU_DESCRIPTOR_REF_S_MOV_B32,
        LOOM_AMDGPU_DESCRIPTOR_REF_V_MOV_B32,
        LOOM_AMDGPU_DESCRIPTOR_REF_V_MOV_B32_COPY,
        LOOM_AMDGPU_DESCRIPTOR_REF_V_PK_ADD_F16,
    };
    const bool is_signed = op_group == LOOM_AMDGPU_SCALAR_CONVERSION_OP_SITOFP;
    if (byte_permute.kind == LOOM_AMDGPU_BYTE_PERMUTE_KIND_NONE ||
        !loom_amdgpu_descriptor_set_has_all_refs(
            descriptor_set, kRequiredRefs, IREE_ARRAYSIZE(kRequiredRefs)) ||
        (is_signed &&
         !loom_amdgpu_descriptor_set_has_ref(
             descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_XOR_B32_LIT))) {
      return false;
    }
    *out_plan = (loom_amdgpu_vector_conversion_plan_t){
        .source = source,
        .result = result,
        .kind = LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_I8_TO_F16,
        .source_element_type = source_storage.element_type,
        .result_element_type = result_storage.element_type,
        .source_bit_count = source_storage.element_bit_count,
        .result_bit_count = result_storage.element_bit_count,
        .lane_count = source_storage.element_count,
        .source_register_count = source_storage.register_count,
        .result_register_count = result_storage.register_count,
        .source_element_register_count = source_storage.element_register_count,
        .convert_descriptor_ref = LOOM_AMDGPU_DESCRIPTOR_REF_V_PK_ADD_F16,
        .byte_permute = byte_permute,
        .sign_extend_source = is_signed,
        .scalar_exponent = loom_amdgpu_descriptor_set_info_has_flags(
            loom_amdgpu_target_info_descriptor_set_at(
                descriptor_set->descriptor_set_ordinal),
            LOOM_AMDGPU_DESCRIPTOR_SET_INFO_FLAG_VOP3_TWO_SCALAR_SOURCES),
    };
    return true;
  }
  const loom_amdgpu_vector_conversion_lane_rule_t* lane_rule =
      loom_amdgpu_vector_conversion_lane_rule(
          op_group, source_storage.element_type, result_storage.element_type);
  if (lane_rule == NULL) {
    return loom_amdgpu_select_vector_float_to_integer64_plan(
        descriptor_set, op_group, source, result, &source_storage,
        &result_storage, out_plan);
  }
  const bool sign_extend_source = iree_all_bits_set(
      lane_rule->flags,
      LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_SIGN_EXTEND_SOURCE);

  loom_amdgpu_vector_conversion_kind_t kind =
      LOOM_AMDGPU_VECTOR_CONVERSION_KIND_NONE;
  if (!loom_amdgpu_vector_conversion_select_storage_kind(
          &source_storage, &result_storage, &kind)) {
    return false;
  }
  if (kind == LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_INTEGER_TO_FULL_32 &&
      source_storage.element_type == LOOM_SCALAR_TYPE_I8 &&
      result_storage.element_type == LOOM_SCALAR_TYPE_F32 &&
      lane_rule->convert_descriptor_ref ==
          LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_F32_U32 &&
      loom_amdgpu_descriptor_set_has_all_refs(
          descriptor_set, kAmdgpuPackedU8ToF32LaneDescriptorRefs,
          IREE_ARRAYSIZE(kAmdgpuPackedU8ToF32LaneDescriptorRefs))) {
    kind = LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_U8_TO_F32;
  }
  loom_amdgpu_descriptor_ref_t convert_descriptor_ref =
      lane_rule->convert_descriptor_ref;
  if (result_storage.kind == LOOM_AMDGPU_VECTOR_STORAGE_KIND_FULL_64BIT) {
    convert_descriptor_ref = sign_extend_source
                                 ? LOOM_AMDGPU_DESCRIPTOR_REF_V_ASHRREV_I32_LIT
                                 : LOOM_AMDGPU_DESCRIPTOR_REF_V_MOV_B32;
  }
  if (kind != LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_U8_TO_F32 &&
      !loom_amdgpu_vector_conversion_descriptor_refs_present(
          descriptor_set, kind, convert_descriptor_ref, sign_extend_source)) {
    return false;
  }

  loom_amdgpu_byte_permute_plan_t permute = {0};
  if (result_storage.kind == LOOM_AMDGPU_VECTOR_STORAGE_KIND_PACKED_INTEGER &&
      result_storage.element_count > 1u) {
    loom_amdgpu_select_byte_permute_plan(descriptor_set, &permute);
  }

  *out_plan = (loom_amdgpu_vector_conversion_plan_t){
      .source = source,
      .result = result,
      .kind = kind,
      .source_element_type = source_storage.element_type,
      .result_element_type = result_storage.element_type,
      .source_bit_count = source_storage.element_bit_count,
      .result_bit_count = result_storage.element_bit_count,
      .lane_count = source_storage.element_count,
      .source_register_count = source_storage.register_count,
      .result_register_count = result_storage.register_count,
      .source_element_register_count = source_storage.element_register_count,
      .convert_descriptor_ref =
          kind == LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_U8_TO_F32
              ? LOOM_AMDGPU_DESCRIPTOR_REF_NONE
              : convert_descriptor_ref,
      .byte_permute = permute,
      .sign_extend_source = sign_extend_source,
      .consume_full_source_lane = iree_all_bits_set(
          lane_rule->flags,
          LOOM_AMDGPU_VECTOR_CONVERSION_LANE_RULE_CONSUME_FULL_SOURCE_LANE),
  };
  return true;
}

iree_status_t loom_amdgpu_select_vector_conversion_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_vector_conversion_plan_t* out_plan, bool* out_selected) {
  *out_selected = loom_amdgpu_select_vector_conversion_plan_for_op(
      loom_low_lower_context_module(context),
      loom_low_lower_context_descriptor_set(context), source_op, out_plan);
  if (!*out_selected) {
    return iree_ok_status();
  }
  loom_type_t result_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_amdgpu_make_vgpr_range_type(
      context, out_plan->result_register_count, &result_type));
  return loom_low_lower_plan_value_type(context, out_plan->result, result_type);
}

iree_status_t loom_amdgpu_low_legality_verify_vector_conversion(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled) {
  (void)provider;

  loom_amdgpu_vector_conversion_plan_t plan = {0};
  if (!loom_amdgpu_select_vector_conversion_plan_for_op(
          loom_target_low_legality_module(context),
          loom_target_low_legality_descriptor_set(context), op, &plan)) {
    return iree_ok_status();
  }
  *out_handled = true;
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_extract_packed_register_lane(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t low_source, const loom_amdgpu_vector_extract_plan_t* plan,
    uint32_t lane_offset, loom_amdgpu_bitfield_extract_mode_t mode,
    loom_type_t lane_type, loom_value_id_t* out_lane) {
  *out_lane = LOOM_VALUE_ID_INVALID;
  IREE_ASSERT(plan->lane_bit_count == 8 || plan->lane_bit_count == 16);
  const uint32_t lanes_per_register = 32u / plan->lane_bit_count;
  const uint32_t register_offset = lane_offset / lanes_per_register;
  const uint32_t register_bit_offset =
      (lane_offset % lanes_per_register) * plan->lane_bit_count;
  const loom_type_t source_lane_type = loom_amdgpu_low_register_lane_type(
      loom_low_lower_context_module(context), low_source);
  loom_value_id_t source_register = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_extract_low_register_unit(
      context, source_op, low_source, plan->register_count, register_offset,
      source_lane_type, &source_register));
  return loom_amdgpu_extract_register_bitfield(
      context, source_op, source_register, register_bit_offset,
      plan->lane_bit_count, mode, lane_type, out_lane);
}

static iree_status_t loom_amdgpu_extract_vector_conversion_packed_lane(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_vector_conversion_plan_t* plan,
    loom_value_id_t low_source, uint32_t lane_index, loom_type_t lane_type,
    loom_value_id_t* out_lane) {
  *out_lane = LOOM_VALUE_ID_INVALID;
  loom_amdgpu_vector_extract_plan_t extract_plan = {
      .source = plan->source,
      .result = plan->result,
      .lane_count = plan->lane_count,
      .register_count = plan->source_register_count,
      .result_register_count = 1,
      .element_register_count = 1,
      .lane_bit_count = plan->source_bit_count,
      .flags = LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_PACKED,
  };
  loom_amdgpu_bitfield_extract_mode_t extract_mode =
      plan->sign_extend_source ? LOOM_AMDGPU_BITFIELD_EXTRACT_MODE_SIGN_EXTEND
                               : LOOM_AMDGPU_BITFIELD_EXTRACT_MODE_RAW_SHIFTED;
  if (plan->kind ==
          LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_INTEGER_TO_PACKED_INTEGER &&
      plan->convert_descriptor_ref == LOOM_AMDGPU_DESCRIPTOR_REF_NONE &&
      plan->source_bit_count > plan->result_bit_count) {
    // Narrowing masks away adjacent source lanes when packing the result.
    // Widening must first clear those bits to preserve zero extension.
    return loom_amdgpu_extract_packed_register_lane(
        context, source_op, low_source, &extract_plan, lane_index, extract_mode,
        lane_type, out_lane);
  }
  if (!plan->sign_extend_source) {
    extract_mode = LOOM_AMDGPU_BITFIELD_EXTRACT_MODE_ZERO_EXTEND;
  }
  return loom_amdgpu_extract_packed_register_lane(
      context, source_op, low_source, &extract_plan, lane_index, extract_mode,
      lane_type, out_lane);
}

static iree_status_t loom_amdgpu_extract_vector_conversion_full_lane(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_vector_conversion_plan_t* plan,
    loom_value_id_t low_source, uint32_t lane_index,
    loom_type_t source_lane_type, loom_value_id_t* out_lane) {
  *out_lane = LOOM_VALUE_ID_INVALID;
  const uint32_t register_offset =
      lane_index * plan->source_element_register_count;
  if (plan->consume_full_source_lane) {
    const loom_type_t source_element_type =
        loom_low_register_carrier_type_with_unit_count(
            source_lane_type, plan->source_element_register_count);
    return loom_amdgpu_emit_low_slice(context, source_op, low_source,
                                      register_offset, source_element_type,
                                      out_lane);
  }
  return loom_amdgpu_extract_low_register_unit(
      context, source_op, low_source, plan->source_register_count,
      register_offset, source_lane_type, out_lane);
}

static iree_status_t loom_amdgpu_extract_vector_conversion_lane(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_vector_conversion_plan_t* plan,
    loom_value_id_t low_source, uint32_t lane_index,
    loom_type_t source_lane_type, loom_type_t lane_type,
    loom_value_id_t* out_lane) {
  *out_lane = LOOM_VALUE_ID_INVALID;
  const loom_amdgpu_vector_conversion_kind_flags_t kind_flags =
      loom_amdgpu_vector_conversion_kind_flags(plan->kind);
  if (iree_any_bit_set(kind_flags,
                       LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_SOURCE)) {
    return loom_amdgpu_extract_vector_conversion_packed_lane(
        context, source_op, plan, low_source, lane_index, lane_type, out_lane);
  }
  if (plan->kind != LOOM_AMDGPU_VECTOR_CONVERSION_KIND_NONE &&
      plan->kind < LOOM_AMDGPU_VECTOR_CONVERSION_KIND_COUNT_) {
    return loom_amdgpu_extract_vector_conversion_full_lane(
        context, source_op, plan, low_source, lane_index, source_lane_type,
        out_lane);
  }
  IREE_ASSERT_UNREACHABLE("invalid AMDGPU vector conversion source kind");
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_convert_vector_conversion_lane(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_vector_conversion_plan_t* plan, loom_value_id_t lane,
    loom_type_t lane_type, loom_value_id_t* out_lane) {
  *out_lane = LOOM_VALUE_ID_INVALID;
  if (plan->convert_descriptor_ref == LOOM_AMDGPU_DESCRIPTOR_REF_NONE) {
    *out_lane = lane;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32_registers(
      context, source_op, lane, &lane));
  return loom_amdgpu_emit_vgpr_unary(context, source_op,
                                     plan->convert_descriptor_ref, lane,
                                     lane_type, out_lane);
}

static iree_status_t loom_amdgpu_lower_vector_conversion_full_result(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_vector_conversion_plan_t* plan,
    loom_value_id_t low_source, loom_type_t source_lane_type,
    loom_type_t lane_type) {
  loom_value_id_t lanes[LOOM_AMDGPU_MAX_SCALARIZED_32BIT_LANES];
  for (uint32_t i = 0; i < plan->lane_count; ++i) {
    loom_value_id_t source_lane = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_extract_vector_conversion_lane(
        context, source_op, plan, low_source, i, source_lane_type, lane_type,
        &source_lane));
    IREE_RETURN_IF_ERROR(loom_amdgpu_convert_vector_conversion_lane(
        context, source_op, plan, source_lane, lane_type, &lanes[i]));
  }
  return loom_amdgpu_bind_low_register_range(
      context, source_op, plan->result, lanes, plan->result_register_count);
}

static iree_status_t loom_amdgpu_lower_vector_conversion_full_64_result(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_vector_conversion_plan_t* plan,
    loom_value_id_t low_source, loom_type_t source_lane_type,
    loom_type_t lane_type) {
  loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
  if (!plan->sign_extend_source) {
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_const_u32(
        context, source_op, plan->convert_descriptor_ref, 0, lane_type, &zero));
  }
  loom_value_id_t registers[LOOM_AMDGPU_MAX_SCALARIZED_32BIT_LANES];
  for (uint32_t i = 0; i < plan->lane_count; ++i) {
    loom_value_id_t low_word = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_extract_vector_conversion_lane(
        context, source_op, plan, low_source, i, source_lane_type, lane_type,
        &low_word));
    IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
        context, source_op, low_word, &low_word));
    registers[i * 2] = low_word;
    registers[i * 2 + 1] = zero;
    if (plan->sign_extend_source) {
      IREE_RETURN_IF_ERROR(loom_amdgpu_emit_vgpr_shift(
          context, source_op, plan->convert_descriptor_ref, 31, low_word,
          lane_type, &registers[i * 2 + 1]));
    }
  }
  return loom_amdgpu_bind_low_register_range(
      context, source_op, plan->result, registers, plan->result_register_count);
}

static iree_status_t loom_amdgpu_lower_vector_conversion_packed_u8_to_f32(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_vector_conversion_plan_t* plan,
    loom_value_id_t low_source, loom_type_t source_lane_type,
    loom_type_t lane_type) {
  loom_value_id_t lanes[LOOM_AMDGPU_MAX_SCALARIZED_32BIT_LANES];
  uint32_t lane_index = 0;
  for (uint32_t register_index = 0;
       register_index < plan->source_register_count; ++register_index) {
    loom_value_id_t source_register = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_extract_low_register_unit(
        context, source_op, low_source, plan->source_register_count,
        register_index, source_lane_type, &source_register));
    for (uint32_t register_lane = 0;
         register_lane < LOOM_AMDGPU_PACKED_I8_LANES_PER_REGISTER &&
         lane_index < plan->lane_count;
         ++register_lane, ++lane_index) {
      IREE_RETURN_IF_ERROR(loom_amdgpu_emit_vgpr_unary(
          context, source_op,
          kAmdgpuPackedU8ToF32LaneDescriptorRefs[register_lane],
          source_register, lane_type, &lanes[lane_index]));
    }
  }
  return loom_amdgpu_bind_low_register_range(
      context, source_op, plan->result, lanes, plan->result_register_count);
}

// Selectors 0..3 read SRC1 and 4..7 read SRC0. Selector 12 supplies a
// zero byte, including padding in a partial destination word.
static uint32_t loom_amdgpu_pad_permute_selector(uint32_t selector,
                                                 uint32_t bytes) {
  const uint32_t mask = UINT32_MAX >> (8u * (4u - bytes));
  return (selector & mask) | (0x0C0C0C0Cu & ~mask);
}

// Take the low byte of each halfword from SRC0 followed by SRC1.
static uint32_t loom_amdgpu_halfword_byte_selector(uint32_t count) {
  return loom_amdgpu_pad_permute_selector(0x02000604u, count);
}

// Four lanes occupy one byte-packed word and two halfword-packed words.
// A short group may have only one word on both sides of the conversion.
static iree_status_t loom_amdgpu_repack_integer_words(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_vector_conversion_plan_t* plan,
    loom_amdgpu_byte_permute_emitter_t* emitter, loom_value_id_t low_source,
    loom_type_t source_lane_type, loom_type_t lane_type,
    loom_value_id_t* results) {
  uint32_t source_index = 0;
  uint32_t result_index = 0;
  for (uint32_t i = 0; i < plan->lane_count; i += 4u) {
    const uint32_t count = iree_min(4u, plan->lane_count - i);
    const uint32_t word_count = (count * plan->source_bit_count + 31u) / 32u;
    loom_value_id_t words[2];
    for (uint32_t j = 0; j < word_count; ++j) {
      loom_value_id_t word;
      IREE_RETURN_IF_ERROR(loom_amdgpu_extract_low_register_unit(
          context, source_op, low_source, plan->source_register_count,
          source_index++, source_lane_type, &word));
      IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
          context, source_op, word, &words[j]));
    }
    if (plan->result_bit_count == 8) {
      // Take the low byte of both halfwords in each source word.
      IREE_RETURN_IF_ERROR(loom_amdgpu_byte_permute_emitter_emit(
          context, source_op, emitter, words[0], words[word_count - 1u],
          loom_amdgpu_halfword_byte_selector(count), lane_type,
          &results[result_index++]));
    } else {
      // Selectors 8..11 replicate the sign of bytes 1, 3, 5 and 7.
      // Shifting SRC0 by one byte exposes the signs of the even lanes
      // at 5 and 7 while SRC1 supplies the odd signs and all payloads.
      loom_value_id_t even_signs = words[0];
      if (plan->sign_extend_source) {
        IREE_RETURN_IF_ERROR(loom_amdgpu_emit_vgpr_shift(
            context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_LSHLREV_B32_LIT,
            8u, words[0], lane_type, &even_signs));
      }
      const uint32_t selectors[2] = {
          plan->sign_extend_source ? 0x08010A00u : 0x0C010C00u,
          plan->sign_extend_source ? 0x09030B02u : 0x0C030C02u,
      };
      for (uint32_t j = 0; j < count; j += 2u) {
        const uint32_t bytes = 2u * iree_min(2u, count - j);
        IREE_RETURN_IF_ERROR(loom_amdgpu_byte_permute_emitter_emit(
            context, source_op, emitter, even_signs, words[0],
            loom_amdgpu_pad_permute_selector(selectors[j / 2u], bytes),
            lane_type, &results[result_index++]));
      }
    }
  }
  return iree_ok_status();
}

// Form complete pairs in SGPRs. A byte result drops the high bytes with
// one permutation. A third, unpaired input already has its byte in place.
static iree_status_t loom_amdgpu_pack_scalar_pairs(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_byte_permute_emitter_t* emitter, loom_type_t scalar_type,
    loom_type_t vector_type, uint32_t result_bits, loom_value_id_t* lanes,
    uint32_t count, loom_value_id_t* out_word) {
  for (uint32_t i = 0; i + 1u < count; i += 2u) {
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_binary(
        context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_PACK_LL_B32_B16,
        lanes[i], lanes[i + 1u], scalar_type, &lanes[i]));
  }
  if (result_bits == 16) {
    *out_word = lanes[0];
    return iree_ok_status();
  }
  // The permute can read one distinct scalar word in addition to the
  // selector. A short pair uses the same word twice.
  loom_value_id_t high = lanes[0];
  if (count > 2u) {
    IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
        context, source_op, lanes[2], &high));
  }
  return loom_amdgpu_byte_permute_emitter_emit(
      context, source_op, emitter, lanes[0], high,
      loom_amdgpu_halfword_byte_selector(count), vector_type, out_word);
}

// Transfer packed scalar words in native store groups. One large cross-bank
// concat pins all of its scalar inputs until the entire tuple is ready.
static iree_status_t loom_amdgpu_transfer_packed_words(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t result, loom_type_t lane_type, loom_value_id_t* words,
    uint32_t count) {
  uint32_t groups = 0;
  for (uint32_t i = 0; i < count; i += LOOM_AMDGPU_MAX_MEMORY_32BIT_LANES) {
    const uint32_t width =
        iree_min(count - i, LOOM_AMDGPU_MAX_MEMORY_32BIT_LANES);
    loom_value_id_t group;
    if (width == 1) {
      IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
          context, source_op, words[i], &group));
    } else {
      IREE_RETURN_IF_ERROR(loom_amdgpu_build_low_register_range(
          context, source_op, words + i, width,
          loom_low_register_carrier_type_with_unit_count(lane_type, width),
          &group));
    }
    words[groups++] = group;
  }
  return loom_amdgpu_bind_low_register_range(context, source_op, result, words,
                                             groups);
}

static iree_status_t loom_amdgpu_lower_vector_conversion_packed_result(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_vector_conversion_plan_t* plan,
    loom_value_id_t low_source, loom_type_t source_lane_type,
    loom_type_t lane_type) {
  loom_value_id_t result_registers[LOOM_AMDGPU_MAX_PACKED_32BIT_REGISTERS];
  loom_amdgpu_byte_permute_emitter_t emitter;
  if (plan->byte_permute.kind != LOOM_AMDGPU_BYTE_PERMUTE_KIND_NONE) {
    IREE_RETURN_IF_ERROR(loom_amdgpu_byte_permute_emitter_initialize(
        context, &plan->byte_permute, &emitter));
    if (plan->kind ==
        LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_INTEGER_TO_PACKED_INTEGER) {
      IREE_RETURN_IF_ERROR(loom_amdgpu_repack_integer_words(
          context, source_op, plan, &emitter, low_source, source_lane_type,
          lane_type, result_registers));
      return loom_amdgpu_bind_low_register_range(context, source_op,
                                                 plan->result, result_registers,
                                                 plan->result_register_count);
    }
  }

  const bool pack_scalar =
      plan->byte_permute.kind != LOOM_AMDGPU_BYTE_PERMUTE_KIND_NONE &&
      plan->convert_descriptor_ref == LOOM_AMDGPU_DESCRIPTOR_REF_NONE &&
      loom_low_register_type_class_id(source_lane_type) ==
          LOOM_AMDGPU_REG_CLASS_ID_SGPR;
  if (pack_scalar) {
    // CDNA has one scalar source on the constant bus, used for the low
    // pair. RDNA can encode a literal selector alongside the scalar data.
    emitter.selector_type = lane_type;
  }
  const uint32_t lanes_per_word = 32u / plan->result_bit_count;
  for (uint32_t i = 0; i < plan->result_register_count; ++i) {
    const uint32_t first = i * lanes_per_word;
    const uint32_t count = iree_min(plan->lane_count - first, lanes_per_word);
    const bool scalar_pairs = pack_scalar && count > 1u;
    loom_value_id_t lanes[LOOM_AMDGPU_PACKED_I8_LANES_PER_REGISTER];
    for (uint32_t j = 0; j < count; ++j) {
      loom_value_id_t lane = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_amdgpu_extract_vector_conversion_lane(
          context, source_op, plan, low_source, first + j, source_lane_type,
          lane_type, &lane));
      if (scalar_pairs) {
        lanes[j] = lane;
      } else {
        IREE_RETURN_IF_ERROR(loom_amdgpu_convert_vector_conversion_lane(
            context, source_op, plan, lane, lane_type, &lane));
        IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
            context, source_op, lane, &lanes[j]));
      }
    }
    if (scalar_pairs) {
      IREE_RETURN_IF_ERROR(loom_amdgpu_pack_scalar_pairs(
          context, source_op, &emitter, source_lane_type, lane_type,
          plan->result_bit_count, lanes, count, &result_registers[i]));
    } else if (plan->byte_permute.kind != LOOM_AMDGPU_BYTE_PERMUTE_KIND_NONE &&
               count > 1u) {
      IREE_RETURN_IF_ERROR(loom_amdgpu_pack_word_with_permute(
          context, source_op, &emitter, lanes, plan->result_bit_count, count,
          lane_type, &result_registers[i]));
    } else {
      // Leave unused bits of the last register zero.
      loom_value_id_t packed = LOOM_VALUE_ID_INVALID;
      for (uint32_t j = 0; j < count; ++j) {
        IREE_RETURN_IF_ERROR(loom_amdgpu_pack_lane_bits_into_register(
            context, source_op, lanes[j], plan->result_bit_count,
            j * plan->result_bit_count, lane_type, &packed));
      }
      result_registers[i] = packed;
    }
  }
  if (pack_scalar && plan->result_bit_count == 16) {
    return loom_amdgpu_transfer_packed_words(context, source_op, plan->result,
                                             lane_type, result_registers,
                                             plan->result_register_count);
  }
  return loom_amdgpu_bind_low_register_range(context, source_op, plan->result,
                                             result_registers,
                                             plan->result_register_count);
}

static iree_status_t loom_amdgpu_lower_vector_conversion_packed_i8_to_f16(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_vector_conversion_plan_t* plan,
    loom_value_id_t low_source, loom_type_t source_lane_type,
    loom_type_t lane_type) {
  loom_amdgpu_byte_permute_emitter_t permute;
  IREE_RETURN_IF_ERROR(loom_amdgpu_byte_permute_emitter_initialize(
      context, &plan->byte_permute, &permute));
  loom_low_lower_resolved_descriptor_t add_descriptor;
  IREE_RETURN_IF_ERROR(loom_amdgpu_resolve_descriptor_ref(
      context, plan->convert_descriptor_ref, &add_descriptor));
  loom_low_lower_resolved_descriptor_t xor_descriptor;
  if (plan->sign_extend_source) {
    IREE_RETURN_IF_ERROR(loom_amdgpu_resolve_descriptor_ref(
        context, LOOM_AMDGPU_DESCRIPTOR_REF_V_XOR_B32_LIT, &xor_descriptor));
  }

  // Interleaving 0x64 with each byte constructs exactly 1024 + unsigned_byte
  // in F16. Flipping signed bytes' sign bits adds 128 to their numeric value,
  // so subtracting 1152 instead recovers the signed value. Both subtraction
  // paths produce the exact integer, with positive zero in round-to-nearest.
  // Broadcast the exponent without occupying a per-lane register when the
  // constant bus can also serve the selector. One-source targets dedicate
  // their scalar operand to the selector and keep the exponent in a VGPR.
  loom_type_t scalar_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_amdgpu_make_sgpr_type(context, &scalar_type));
  loom_value_id_t exponent = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_const_u32(
      context, source_op,
      plan->scalar_exponent ? LOOM_AMDGPU_DESCRIPTOR_REF_S_MOV_B32
                            : LOOM_AMDGPU_DESCRIPTOR_REF_V_MOV_B32,
      0x64646464u, plan->scalar_exponent ? scalar_type : lane_type, &exponent));
  loom_value_id_t bias = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_const_u32(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_MOV_B32,
      plan->sign_extend_source ? 0xe480e480u : 0xe400e400u, scalar_type,
      &bias));

  loom_value_id_t
      result_registers[LOOM_AMDGPU_MAX_PACKED_16BIT_FLOAT_REGISTERS];
  for (uint32_t word = 0; word < plan->source_register_count; ++word) {
    loom_value_id_t bytes = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_extract_low_register_unit(
        context, source_op, low_source, plan->source_register_count, word,
        source_lane_type, &bytes));
    IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
        context, source_op, bytes, &bytes));
    if (plan->sign_extend_source) {
      IREE_RETURN_IF_ERROR(loom_amdgpu_emit_resolved_vgpr_unary_immediate(
          context, source_op, &xor_descriptor, bytes, 0x80808080u, lane_type,
          &bytes));
    }
    for (uint32_t pair = 0; pair < 2 && word * 4 + pair * 2 < plan->lane_count;
         ++pair) {
      const uint32_t first = pair * 2;
      // A partial final register duplicates its last live lane; no padding
      // byte from the input participates in the conversion.
      const uint32_t second =
          word * 4 + first + 1 < plan->lane_count ? first + 1 : first;
      const uint32_t selector = 0x04000400u | first | (second << 16);
      loom_value_id_t packed = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_amdgpu_byte_permute_emitter_emit(
          context, source_op, &permute, exponent, bytes, selector, lane_type,
          &packed));
      IREE_RETURN_IF_ERROR(loom_amdgpu_emit_resolved_vgpr_binary(
          context, source_op, &add_descriptor, packed, bias, lane_type,
          &result_registers[word * 2 + pair]));
    }
  }
  return loom_amdgpu_bind_low_register_range(context, source_op, plan->result,
                                             result_registers,
                                             plan->result_register_count);
}

static iree_status_t loom_amdgpu_lower_vector_float_to_integer64(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_vector_conversion_plan_t* plan,
    loom_value_id_t low_source, loom_type_t source_lane_type) {
  loom_amdgpu_float_to_integer64_emission_t emission = {0};
  IREE_RETURN_IF_ERROR(loom_amdgpu_initialize_float_to_integer64_emission(
      context, source_op, &plan->float_to_integer64, &emission));

  loom_value_id_t result_registers[LOOM_AMDGPU_MAX_SCALARIZED_32BIT_LANES];
  for (uint32_t lane_index = 0; lane_index < plan->lane_count; ++lane_index) {
    loom_value_id_t source_lane = LOOM_VALUE_ID_INVALID;
    if (plan->source_element_type == LOOM_SCALAR_TYPE_BF16) {
      IREE_RETURN_IF_ERROR(loom_amdgpu_extract_bf16_range_lane_as_f32_bits(
          context, source_op, low_source, plan->source_register_count,
          lane_index, source_lane_type, emission.word_type, &source_lane));
    } else if (plan->source_element_type == LOOM_SCALAR_TYPE_F32) {
      IREE_RETURN_IF_ERROR(loom_amdgpu_extract_low_register_unit(
          context, source_op, low_source, plan->source_register_count,
          lane_index, source_lane_type, &source_lane));
    } else {
      IREE_ASSERT_EQ(plan->source_element_type, LOOM_SCALAR_TYPE_F64);
      IREE_RETURN_IF_ERROR(loom_amdgpu_emit_low_slice(
          context, source_op, low_source, lane_index * 2u, emission.pair_type,
          &source_lane));
    }

    loom_value_id_t result_lane = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_float_to_integer64(
        context, source_op, &plan->float_to_integer64, &emission, source_lane,
        &result_lane));
    IREE_RETURN_IF_ERROR(loom_amdgpu_extract_low_register_unit(
        context, source_op, result_lane, /*register_count=*/2,
        /*register_offset=*/0, emission.word_type,
        &result_registers[lane_index * 2u]));
    IREE_RETURN_IF_ERROR(loom_amdgpu_extract_low_register_unit(
        context, source_op, result_lane, /*register_count=*/2,
        /*register_offset=*/1, emission.word_type,
        &result_registers[lane_index * 2u + 1u]));
  }
  return loom_amdgpu_bind_low_register_range(context, source_op, plan->result,
                                             result_registers,
                                             plan->result_register_count);
}

iree_status_t loom_amdgpu_lower_vector_conversion(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_vector_conversion_plan_t* plan) {
  loom_value_id_t low_source =
      loom_low_lower_lookup_value(context, plan->source);

  const loom_module_t* module = loom_low_lower_context_module(context);
  loom_type_t source_lane_type =
      loom_amdgpu_low_register_lane_type(module, low_source);
  if (loom_type_kind(source_lane_type) == LOOM_TYPE_NONE) {
    IREE_RETURN_IF_ERROR(
        loom_amdgpu_make_vgpr_type(context, &source_lane_type));
  }
  loom_type_t lane_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_amdgpu_make_vgpr_type(context, &lane_type));

  if (plan->kind == LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FLOAT_TO_INTEGER64) {
    return loom_amdgpu_lower_vector_float_to_integer64(
        context, source_op, plan, low_source, source_lane_type);
  }

  if (plan->kind == LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_U8_TO_F32) {
    return loom_amdgpu_lower_vector_conversion_packed_u8_to_f32(
        context, source_op, plan, low_source, source_lane_type, lane_type);
  }
  if (plan->kind == LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_I8_TO_F16) {
    return loom_amdgpu_lower_vector_conversion_packed_i8_to_f16(
        context, source_op, plan, low_source, source_lane_type, lane_type);
  }

  const loom_amdgpu_vector_conversion_kind_flags_t kind_flags =
      loom_amdgpu_vector_conversion_kind_flags(plan->kind);
  if (iree_any_bit_set(kind_flags,
                       LOOM_AMDGPU_VECTOR_CONVERSION_KIND_FULL_64_RESULT)) {
    return loom_amdgpu_lower_vector_conversion_full_64_result(
        context, source_op, plan, low_source, source_lane_type, lane_type);
  }
  if (iree_any_bit_set(kind_flags,
                       LOOM_AMDGPU_VECTOR_CONVERSION_KIND_PACKED_RESULT)) {
    return loom_amdgpu_lower_vector_conversion_packed_result(
        context, source_op, plan, low_source, source_lane_type, lane_type);
  }
  if (plan->kind != LOOM_AMDGPU_VECTOR_CONVERSION_KIND_NONE &&
      plan->kind < LOOM_AMDGPU_VECTOR_CONVERSION_KIND_COUNT_) {
    return loom_amdgpu_lower_vector_conversion_full_result(
        context, source_op, plan, low_source, source_lane_type, lane_type);
  }
  IREE_ASSERT_UNREACHABLE("invalid AMDGPU vector conversion plan kind");
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_extract_vector_register_unit(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t low_source, const loom_amdgpu_vector_extract_plan_t* plan,
    uint32_t lane_offset, uint32_t result_register_index, loom_type_t unit_type,
    loom_value_id_t* out_register_unit) {
  *out_register_unit = LOOM_VALUE_ID_INVALID;
  if (iree_any_bit_set(plan->flags, LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_PACKED)) {
    IREE_ASSERT_TRUE(result_register_index == 0);
    const loom_amdgpu_bitfield_extract_mode_t extract_mode =
        iree_any_bit_set(plan->flags,
                         LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_SIGN_EXTEND)
            ? LOOM_AMDGPU_BITFIELD_EXTRACT_MODE_SIGN_EXTEND
        : iree_any_bit_set(plan->flags,
                           LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_ZERO_EXTEND)
            ? LOOM_AMDGPU_BITFIELD_EXTRACT_MODE_ZERO_EXTEND
            : LOOM_AMDGPU_BITFIELD_EXTRACT_MODE_RAW_SHIFTED;
    return loom_amdgpu_extract_packed_register_lane(
        context, source_op, low_source, plan, lane_offset, extract_mode,
        unit_type, out_register_unit);
  }

  IREE_ASSERT_TRUE(plan->lane_bit_count == 32 || plan->lane_bit_count == 64);
  const uint32_t register_offset =
      lane_offset * plan->element_register_count + result_register_index;
  IREE_ASSERT(register_offset < plan->register_count);
  return loom_amdgpu_extract_low_register_unit(
      context, source_op, low_source, plan->register_count, register_offset,
      unit_type, out_register_unit);
}

static iree_status_t loom_amdgpu_lower_static_vector_extract(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_vector_extract_plan_t* plan) {
  loom_value_id_t low_source =
      loom_low_lower_lookup_value(context, plan->source);
  const loom_type_t result_type =
      loom_low_lower_value_binding_type(context, plan->result);
  const loom_type_t source_type = loom_module_value_type(
      loom_low_lower_context_module(context), low_source);
  if (plan->lane_offset == 0 &&
      plan->result_register_count == plan->register_count &&
      loom_type_equal(source_type, result_type) &&
      !iree_any_bit_set(plan->flags,
                        LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_SIGN_EXTEND |
                            LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_ZERO_EXTEND)) {
    return loom_low_lower_bind_value(context, plan->result, low_source);
  }

  IREE_ASSERT_EQ(loom_low_register_type_unit_count(result_type),
                 plan->result_register_count);
  loom_value_id_t low_result = LOOM_VALUE_ID_INVALID;
  if (iree_any_bit_set(plan->flags, LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_PACKED)) {
    IREE_RETURN_IF_ERROR(loom_amdgpu_extract_vector_register_unit(
        context, source_op, low_source, plan, plan->lane_offset, 0, result_type,
        &low_result));
  } else {
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_low_slice(
        context, source_op, low_source,
        plan->lane_offset * plan->element_register_count, result_type,
        &low_result));
  }
  return loom_low_lower_bind_value(context, plan->result, low_result);
}

static iree_status_t loom_amdgpu_lower_dynamic_predicate_extract(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_vector_extract_plan_t* plan, loom_value_id_t low_source) {
  loom_type_t mask_type = loom_type_none();
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_make_sgpr_range_type(context, 2, &mask_type));
  loom_type_t index_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_amdgpu_make_vgpr_type(context, &index_type));
  loom_value_id_t index = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_lookup_or_materialize_vgpr_registers(
      context, source_op, plan->dynamic_index, &index));

  loom_value_id_t selected = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_low_slice(
      context, source_op, low_source, 0, mask_type, &selected));
  for (uint32_t i = 1; i < plan->lane_count; ++i) {
    loom_value_id_t ordinal = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_const_u32(
        context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_MOV_B32, i, index_type,
        &ordinal));
    loom_value_id_t condition = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_binary(
        context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_CMP_EQ_I32, index,
        ordinal, mask_type, &condition));
    loom_value_id_t candidate = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_low_slice(
        context, source_op, low_source, i * plan->element_register_count,
        mask_type, &candidate));

    IREE_RETURN_IF_ERROR(
        loom_amdgpu_emit_i1_mask_select(context, source_op, selected, candidate,
                                        condition, mask_type, &selected));
  }
  return loom_low_lower_bind_value(context, plan->result, selected);
}

static iree_status_t loom_amdgpu_lower_dynamic_vector_extract(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_vector_extract_plan_t* plan) {
  loom_value_id_t low_source =
      loom_low_lower_lookup_value(context, plan->source);
  if (plan->lane_count == 1 &&
      !iree_any_bit_set(plan->flags,
                        LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_SIGN_EXTEND |
                            LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_ZERO_EXTEND)) {
    return loom_low_lower_bind_value(context, plan->result, low_source);
  }
  if (iree_any_bit_set(plan->flags, LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_MASK)) {
    return loom_amdgpu_lower_dynamic_predicate_extract(context, source_op, plan,
                                                       low_source);
  }

  const loom_module_t* module = loom_low_lower_context_module(context);
  loom_type_t source_lane_type =
      loom_amdgpu_low_register_lane_type(module, low_source);
  if (loom_type_kind(source_lane_type) == LOOM_TYPE_NONE) {
    IREE_RETURN_IF_ERROR(
        loom_amdgpu_make_vgpr_type(context, &source_lane_type));
  }
  loom_type_t lane_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_amdgpu_make_vgpr_type(context, &lane_type));
  loom_type_t mask_lane_type = loom_type_none();
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_make_sgpr_range_type(context, 2, &mask_lane_type));

  loom_value_id_t selected_registers[LOOM_AMDGPU_MAX_SCALARIZED_32BIT_LANES];
  for (uint32_t register_index = 0;
       register_index < plan->result_register_count; ++register_index) {
    IREE_RETURN_IF_ERROR(loom_amdgpu_extract_vector_register_unit(
        context, source_op, low_source, plan, 0, register_index,
        source_lane_type, &selected_registers[register_index]));
    if (!loom_type_equal(source_lane_type, lane_type)) {
      IREE_RETURN_IF_ERROR(loom_amdgpu_emit_vgpr_b32_copy(
          context, source_op, selected_registers[register_index],
          &selected_registers[register_index]));
    }
  }

  loom_value_id_t index_lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_lookup_or_materialize_vgpr_registers(
      context, source_op, plan->dynamic_index, &index_lane));
  for (uint32_t i = 1; i < plan->lane_count; ++i) {
    loom_value_id_t ordinal = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_const_u32(
        context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_MOV_B32, i, lane_type,
        &ordinal));

    const loom_value_id_t compare_operands[] = {
        index_lane,
        ordinal,
    };
    loom_op_t* compare_op = NULL;
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_low_op(
        context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_CMP_EQ_I32,
        compare_operands, IREE_ARRAYSIZE(compare_operands),
        loom_make_named_attr_slice(NULL, 0), &mask_lane_type, 1, &compare_op));

    const loom_value_id_t condition =
        loom_value_slice_get(loom_low_op_results(compare_op), 0);
    for (uint32_t register_index = 0;
         register_index < plan->result_register_count; ++register_index) {
      loom_value_id_t table_lane = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_amdgpu_extract_vector_register_unit(
          context, source_op, low_source, plan, i, register_index,
          source_lane_type, &table_lane));
      if (!loom_type_equal(source_lane_type, lane_type)) {
        IREE_RETURN_IF_ERROR(loom_amdgpu_emit_vgpr_b32_copy(
            context, source_op, table_lane, &table_lane));
      }
      const loom_value_id_t select_operands[] = {
          selected_registers[register_index],
          table_lane,
          condition,
      };
      loom_op_t* select_op = NULL;
      IREE_RETURN_IF_ERROR(loom_amdgpu_emit_low_op(
          context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_CNDMASK_B32,
          select_operands, IREE_ARRAYSIZE(select_operands),
          loom_make_named_attr_slice(NULL, 0), &lane_type, 1, &select_op));
      selected_registers[register_index] =
          loom_value_slice_get(loom_low_op_results(select_op), 0);
    }
  }
  return loom_amdgpu_bind_low_register_range(context, source_op, plan->result,
                                             selected_registers,
                                             plan->result_register_count);
}

iree_status_t loom_amdgpu_lower_vector_extract(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_vector_extract_plan_t* plan) {
  return iree_any_bit_set(plan->flags, LOOM_AMDGPU_VECTOR_EXTRACT_FLAG_DYNAMIC)
             ? loom_amdgpu_lower_dynamic_vector_extract(context, source_op,
                                                        plan)
             : loom_amdgpu_lower_static_vector_extract(context, source_op,
                                                       plan);
}
