// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2p/legalization_float.h"

#include "loom/ir/float_facts.h"
#include "loom/ir/module.h"
#include "loom/ops/vector/combining.h"
#include "loom/ops/vector/ops.h"
#include "loom/transforms/math/legalize.h"
#include "loom/util/fact_table.h"
#include "loom/util/numeric_format.h"

typedef enum loom_aie2p_float_compare_relation_e {
  LOOM_AIE2P_FLOAT_COMPARE_RELATION_EQ = 0,
  LOOM_AIE2P_FLOAT_COMPARE_RELATION_GT,
  LOOM_AIE2P_FLOAT_COMPARE_RELATION_GE,
  LOOM_AIE2P_FLOAT_COMPARE_RELATION_LT,
  LOOM_AIE2P_FLOAT_COMPARE_RELATION_LE,
  LOOM_AIE2P_FLOAT_COMPARE_RELATION_NE,
  LOOM_AIE2P_FLOAT_COMPARE_RELATION_ORDERED,
  LOOM_AIE2P_FLOAT_COMPARE_RELATION_UNORDERED,
} loom_aie2p_float_compare_relation_t;

typedef enum loom_aie2p_float_compare_nan_policy_e {
  LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_CLEAR = 0,
  LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_SET,
} loom_aie2p_float_compare_nan_policy_t;

typedef enum loom_aie2p_float_zero_ordering_e {
  // Treats both signed-zero encodings as the same numeric value.
  LOOM_AIE2P_FLOAT_ZERO_ORDERING_EQUAL = 0,
  // Orders negative zero immediately below positive zero.
  LOOM_AIE2P_FLOAT_ZERO_ORDERING_DISTINCT,
} loom_aie2p_float_zero_ordering_t;

typedef enum loom_aie2p_float_extremum_result_e {
  // Materializes only the selected floating-point encoding.
  LOOM_AIE2P_FLOAT_EXTREMUM_RESULT_BITS = 0,
  // Also carries the selected order key into another extrema step.
  LOOM_AIE2P_FLOAT_EXTREMUM_RESULT_BITS_AND_KEY,
} loom_aie2p_float_extremum_result_t;

typedef struct loom_aie2p_float_compare_plan_t {
  // Numeric relation evaluated after mapping non-NaN values to integer keys.
  uint8_t relation;
  // Result behavior when either operand is a NaN.
  uint8_t nan_policy;
} loom_aie2p_float_compare_plan_t;

static const loom_aie2p_float_compare_plan_t kAie2pFloatComparePlans[] = {
    [LOOM_VECTOR_CMPF_PREDICATE_OEQ] =
        {LOOM_AIE2P_FLOAT_COMPARE_RELATION_EQ,
         LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_CLEAR},
    [LOOM_VECTOR_CMPF_PREDICATE_OGT] =
        {LOOM_AIE2P_FLOAT_COMPARE_RELATION_GT,
         LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_CLEAR},
    [LOOM_VECTOR_CMPF_PREDICATE_OGE] =
        {LOOM_AIE2P_FLOAT_COMPARE_RELATION_GE,
         LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_CLEAR},
    [LOOM_VECTOR_CMPF_PREDICATE_OLT] =
        {LOOM_AIE2P_FLOAT_COMPARE_RELATION_LT,
         LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_CLEAR},
    [LOOM_VECTOR_CMPF_PREDICATE_OLE] =
        {LOOM_AIE2P_FLOAT_COMPARE_RELATION_LE,
         LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_CLEAR},
    [LOOM_VECTOR_CMPF_PREDICATE_ONE] =
        {LOOM_AIE2P_FLOAT_COMPARE_RELATION_NE,
         LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_CLEAR},
    [LOOM_VECTOR_CMPF_PREDICATE_ORD] =
        {LOOM_AIE2P_FLOAT_COMPARE_RELATION_ORDERED,
         LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_CLEAR},
    [LOOM_VECTOR_CMPF_PREDICATE_UEQ] =
        {LOOM_AIE2P_FLOAT_COMPARE_RELATION_EQ,
         LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_SET},
    [LOOM_VECTOR_CMPF_PREDICATE_UGT] =
        {LOOM_AIE2P_FLOAT_COMPARE_RELATION_GT,
         LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_SET},
    [LOOM_VECTOR_CMPF_PREDICATE_UGE] =
        {LOOM_AIE2P_FLOAT_COMPARE_RELATION_GE,
         LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_SET},
    [LOOM_VECTOR_CMPF_PREDICATE_ULT] =
        {LOOM_AIE2P_FLOAT_COMPARE_RELATION_LT,
         LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_SET},
    [LOOM_VECTOR_CMPF_PREDICATE_ULE] =
        {LOOM_AIE2P_FLOAT_COMPARE_RELATION_LE,
         LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_SET},
    [LOOM_VECTOR_CMPF_PREDICATE_UNE] =
        {LOOM_AIE2P_FLOAT_COMPARE_RELATION_NE,
         LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_SET},
    [LOOM_VECTOR_CMPF_PREDICATE_UNO] =
        {LOOM_AIE2P_FLOAT_COMPARE_RELATION_UNORDERED,
         LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_SET},
};
static_assert(IREE_ARRAYSIZE(kAie2pFloatComparePlans) ==
                  LOOM_VECTOR_CMPF_PREDICATE_COUNT_,
              "float comparison plan table out of sync");

static const uint8_t kAie2pFloatCompareIntegerPredicates[] = {
    [LOOM_AIE2P_FLOAT_COMPARE_RELATION_EQ] = LOOM_VECTOR_CMPI_PREDICATE_EQ,
    [LOOM_AIE2P_FLOAT_COMPARE_RELATION_GT] = LOOM_VECTOR_CMPI_PREDICATE_UGT,
    [LOOM_AIE2P_FLOAT_COMPARE_RELATION_GE] = LOOM_VECTOR_CMPI_PREDICATE_UGE,
    [LOOM_AIE2P_FLOAT_COMPARE_RELATION_LT] = LOOM_VECTOR_CMPI_PREDICATE_ULT,
    [LOOM_AIE2P_FLOAT_COMPARE_RELATION_LE] = LOOM_VECTOR_CMPI_PREDICATE_ULE,
    [LOOM_AIE2P_FLOAT_COMPARE_RELATION_NE] = LOOM_VECTOR_CMPI_PREDICATE_NE,
};
static_assert(IREE_ARRAYSIZE(kAie2pFloatCompareIntegerPredicates) ==
                  LOOM_AIE2P_FLOAT_COMPARE_RELATION_NE + 1,
              "float comparison relation table out of sync");

typedef struct loom_aie2p_float_ordering_context_t {
  // Builder receiving the integer-vector ordering operations.
  loom_builder_t* builder;
  // Original floating-point vector type.
  loom_type_t float_type;
  // Same-shape integer vector type carrying the encoded bits.
  loom_type_t integer_type;
  // Same-shape predicate vector type used by comparisons.
  loom_type_t predicate_type;
  // Encoded floating-point layout for the element type.
  loom_numeric_float_encoding_t encoding;
  // Source location copied to generated operations.
  loom_location_id_t location;
} loom_aie2p_float_ordering_context_t;

typedef struct loom_aie2p_float_ordering_value_t {
  // Original floating-point encoding carried in a same-width integer vector.
  loom_value_id_t bits;
  // Encoded magnitude with the sign bit removed.
  loom_value_id_t magnitude;
  // Monotonic unsigned ordering key for non-NaN values.
  loom_value_id_t key;
  // Per-lane predicate identifying every NaN encoding.
  loom_value_id_t is_nan;
} loom_aie2p_float_ordering_value_t;

// Floating semantic recipes are expressed in the same 512-bit packets used by
// AIE2P's integer-vector contract. Building the recipe at its authored
// 1024-bit carrier width would expose generated wide integer operations to the
// reference scalarizer before component packetization gets another turn.
#define LOOM_AIE2P_FLOAT_ORDERING_PACKET_BIT_COUNT 512u

static loom_type_t loom_aie2p_vector_type_with_element(
    loom_type_t source_type, loom_scalar_type_t element_type) {
  source_type.header = loom_type_make_header(
      loom_type_kind(source_type), element_type, loom_type_rank(source_type),
      loom_type_flags(source_type));
  return source_type;
}

static loom_type_t loom_aie2p_linear_vector_type(loom_type_t source_type,
                                                 uint32_t lane_count) {
  return loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, loom_type_element_type(source_type),
      loom_dim_pack_static(lane_count),
      loom_type_rank(source_type) == 1 ? source_type.encoding_id : 0);
}

static iree_status_t loom_aie2p_float_ordering_linearize_value(
    loom_builder_t* builder, loom_value_id_t value, loom_type_t source_type,
    uint32_t lane_count, loom_location_id_t location,
    loom_value_id_t* out_value) {
  const loom_type_t linear_type =
      loom_aie2p_linear_vector_type(source_type, lane_count);
  if (loom_type_equal(source_type, linear_type)) {
    *out_value = value;
    return iree_ok_status();
  }
  loom_op_t* bitcast_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(
      builder, value, source_type, linear_type, location, &bitcast_op));
  *out_value = loom_vector_bitcast_result(bitcast_op);
  return iree_ok_status();
}

static iree_status_t loom_aie2p_float_ordering_slice_value(
    loom_builder_t* builder, loom_value_id_t value, loom_type_t source_type,
    uint32_t lane_offset, uint32_t lane_count, loom_location_id_t location,
    loom_value_id_t* out_value) {
  const int64_t static_offset = lane_offset;
  const loom_type_t packet_type =
      loom_aie2p_linear_vector_type(source_type, lane_count);
  loom_op_t* slice_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_slice_build(
      builder, value, /*offsets=*/NULL, /*offsets_count=*/0, &static_offset,
      /*static_offsets_count=*/1, packet_type, location, &slice_op));
  *out_value = loom_vector_slice_result(slice_op);
  return iree_ok_status();
}

static void loom_aie2p_float_ordering_initialize(
    loom_builder_t* builder, loom_type_t float_type,
    loom_numeric_float_encoding_t encoding, loom_location_id_t location,
    loom_aie2p_float_ordering_context_t* out_ordering) {
  *out_ordering = (loom_aie2p_float_ordering_context_t){
      .builder = builder,
      .float_type = float_type,
      .integer_type = loom_aie2p_vector_type_with_element(
          float_type, encoding.integer_type),
      .predicate_type =
          loom_aie2p_vector_type_with_element(float_type, LOOM_SCALAR_TYPE_I1),
      .encoding = encoding,
      .location = location,
  };
}

static iree_status_t loom_aie2p_float_ordering_build_constant(
    loom_aie2p_float_ordering_context_t* ordering, int64_t value,
    loom_value_id_t* out_value) {
  loom_op_t* constant_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_vector_splati_build(ordering->builder, value, ordering->integer_type,
                               ordering->location, &constant_op));
  *out_value = loom_vector_splati_result(constant_op);
  return iree_ok_status();
}

static iree_status_t loom_aie2p_float_ordering_build_compare(
    loom_aie2p_float_ordering_context_t* ordering, uint8_t predicate,
    loom_value_id_t lhs, loom_value_id_t rhs, loom_value_id_t* out_value) {
  loom_op_t* compare_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
      ordering->builder, predicate, lhs, rhs, ordering->integer_type,
      ordering->predicate_type, ordering->location, &compare_op));
  *out_value = loom_vector_cmpi_result(compare_op);
  return iree_ok_status();
}

static iree_status_t loom_aie2p_float_ordering_build_value(
    loom_aie2p_float_ordering_context_t* ordering, loom_value_id_t value,
    loom_aie2p_float_ordering_value_t* out_value) {
  loom_op_t* bitcast_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(
      ordering->builder, value, ordering->float_type, ordering->integer_type,
      ordering->location, &bitcast_op));
  *out_value = (loom_aie2p_float_ordering_value_t){
      .bits = loom_vector_bitcast_result(bitcast_op),
  };
  return iree_ok_status();
}

static iree_status_t loom_aie2p_float_ordering_build_magnitude(
    loom_aie2p_float_ordering_context_t* ordering,
    loom_value_id_t magnitude_mask, loom_aie2p_float_ordering_value_t* value) {
  loom_op_t* magnitude_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_andi_build(
      ordering->builder, value->bits, magnitude_mask, ordering->integer_type,
      ordering->location, &magnitude_op));
  value->magnitude = loom_vector_andi_result(magnitude_op);
  return iree_ok_status();
}

static iree_status_t loom_aie2p_float_ordering_build_nan(
    loom_aie2p_float_ordering_context_t* ordering,
    loom_value_id_t special_magnitude,
    loom_aie2p_float_ordering_value_t* value) {
  const loom_vector_cmpi_predicate_t nan_predicate =
      ordering->encoding.special_layout ==
              LOOM_NUMERIC_FLOAT_SPECIAL_LAYOUT_IEEE
          ? LOOM_VECTOR_CMPI_PREDICATE_UGT
          : LOOM_VECTOR_CMPI_PREDICATE_EQ;
  return loom_aie2p_float_ordering_build_compare(
      ordering, nan_predicate, value->magnitude, special_magnitude,
      &value->is_nan);
}

static iree_status_t loom_aie2p_float_ordering_build_key(
    loom_aie2p_float_ordering_context_t* ordering, loom_value_id_t zero,
    loom_value_id_t sign_mask, loom_value_id_t all_ones,
    loom_aie2p_float_zero_ordering_t zero_ordering,
    loom_aie2p_float_ordering_value_t* value) {
  // AIE2P has no packed i64 add/sub contract. Form the equivalent order key
  // with bitwise operations; strict callers normalize signed zero afterward.
  if (ordering->encoding.integer_type == LOOM_SCALAR_TYPE_I64) {
    loom_value_id_t is_negative = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_compare(
        ordering, LOOM_VECTOR_CMPI_PREDICATE_SLT, value->bits, zero,
        &is_negative));
    loom_op_t* adjustment_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_select_build(
        ordering->builder, is_negative, all_ones, sign_mask,
        ordering->integer_type, ordering->location, &adjustment_op));
    loom_op_t* key_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_xori_build(
        ordering->builder, value->bits,
        loom_vector_select_result(adjustment_op), ordering->integer_type,
        ordering->location, &key_op));
    value->key = loom_vector_xori_result(key_op);
    return iree_ok_status();
  }

  loom_value_id_t ordered_bits = value->bits;
  if (zero_ordering == LOOM_AIE2P_FLOAT_ZERO_ORDERING_EQUAL) {
    loom_value_id_t is_zero = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_compare(
        ordering, LOOM_VECTOR_CMPI_PREDICATE_EQ, value->magnitude, zero,
        &is_zero));
    loom_op_t* canonical_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_select_build(
        ordering->builder, is_zero, zero, value->bits, ordering->integer_type,
        ordering->location, &canonical_op));
    ordered_bits = loom_vector_select_result(canonical_op);
  }

  loom_value_id_t is_negative = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_compare(
      ordering, LOOM_VECTOR_CMPI_PREDICATE_SLT, ordered_bits, zero,
      &is_negative));
  loom_op_t* positive_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_addi_build(
      ordering->builder, /*overflow=*/0, ordered_bits, sign_mask,
      ordering->integer_type, ordering->location, &positive_op));
  loom_op_t* negative_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_subi_build(
      ordering->builder, /*overflow=*/0, all_ones, ordered_bits,
      ordering->integer_type, ordering->location, &negative_op));
  loom_op_t* key_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_select_build(
      ordering->builder, is_negative, loom_vector_subi_result(negative_op),
      loom_vector_addi_result(positive_op), ordering->integer_type,
      ordering->location, &key_op));
  value->key = loom_vector_select_result(key_op);
  return iree_ok_status();
}

static iree_status_t loom_aie2p_float_ordering_normalize_zero(
    loom_aie2p_float_ordering_context_t* ordering, loom_value_id_t zero,
    loom_value_id_t sign_mask, loom_aie2p_float_ordering_value_t* value) {
  loom_value_id_t is_zero = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_compare(
      ordering, LOOM_VECTOR_CMPI_PREDICATE_EQ, value->magnitude, zero,
      &is_zero));
  loom_op_t* key_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_select_build(
      ordering->builder, is_zero, sign_mask, value->key, ordering->integer_type,
      ordering->location, &key_op));
  value->key = loom_vector_select_result(key_op);
  return iree_ok_status();
}

static iree_status_t loom_aie2p_float_ordering_select_value(
    loom_aie2p_float_ordering_context_t* ordering, loom_value_id_t predicate,
    const loom_aie2p_float_ordering_value_t* true_value,
    const loom_aie2p_float_ordering_value_t* false_value,
    loom_aie2p_float_extremum_result_t result_kind,
    loom_aie2p_float_ordering_value_t* out_value) {
  loom_op_t* bits_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_select_build(
      ordering->builder, predicate, true_value->bits, false_value->bits,
      ordering->integer_type, ordering->location, &bits_op));
  *out_value = (loom_aie2p_float_ordering_value_t){
      .bits = loom_vector_select_result(bits_op),
      .key = LOOM_VALUE_ID_INVALID,
  };
  if (result_kind == LOOM_AIE2P_FLOAT_EXTREMUM_RESULT_BITS_AND_KEY) {
    loom_op_t* key_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_select_build(
        ordering->builder, predicate, true_value->key, false_value->key,
        ordering->integer_type, ordering->location, &key_op));
    out_value->key = loom_vector_select_result(key_op);
  }
  return iree_ok_status();
}

static iree_status_t loom_aie2p_float_ordering_select_extremum(
    loom_aie2p_float_ordering_context_t* ordering, loom_combining_kind_t kind,
    loom_op_kind_t bound_op, bool is_ordered_clamp,
    const loom_aie2p_float_ordering_value_t* lhs,
    const loom_aie2p_float_ordering_value_t* rhs, bool is_relaxed,
    loom_aie2p_float_extremum_result_t result_kind,
    loom_aie2p_float_ordering_value_t* out_value) {
  loom_aie2p_float_ordering_value_t ordered_value = {0};
  if (bound_op != LOOM_OP_KIND_UNKNOWN) {
    loom_op_t* extremum;
    IREE_RETURN_IF_ERROR(loom_builder_build_binary_op(
        ordering->builder, bound_op, 0, lhs->bits, rhs->bits,
        ordering->integer_type, ordering->location, &extremum));
    ordered_value.bits = loom_op_results(extremum)[0];
  } else {
    const bool is_minimum = loom_combining_kind_is_minimum_float_extremum(kind);
    const loom_vector_cmpi_predicate_t comparison_predicate =
        is_ordered_clamp ? (is_minimum ? LOOM_VECTOR_CMPI_PREDICATE_ULE
                                       : LOOM_VECTOR_CMPI_PREDICATE_UGE)
                         : (is_minimum ? LOOM_VECTOR_CMPI_PREDICATE_ULT
                                       : LOOM_VECTOR_CMPI_PREDICATE_UGT);
    loom_value_id_t ordered_predicate = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_compare(
        ordering, comparison_predicate, lhs->key, rhs->key,
        &ordered_predicate));
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_select_value(
        ordering, ordered_predicate, lhs, rhs, result_kind, &ordered_value));
  }
  if (is_relaxed) {
    *out_value = ordered_value;
    return iree_ok_status();
  }

  const loom_aie2p_float_ordering_value_t* rhs_nan_value = NULL;
  const loom_aie2p_float_ordering_value_t* lhs_nan_value = NULL;
  if (is_ordered_clamp) {
    // Ordered clamp uses strict compare/select: a NaN bound is ignored and a
    // NaN value stays in the value position.
    rhs_nan_value = lhs;
    lhs_nan_value = lhs;
    out_value->is_nan = lhs->is_nan;
  } else if (kind == LOOM_COMBINING_KIND_MINNUMF ||
             kind == LOOM_COMBINING_KIND_MAXNUMF) {
    rhs_nan_value = lhs;
    lhs_nan_value = rhs;
    loom_op_t* is_nan_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_andi_build(
        ordering->builder, lhs->is_nan, rhs->is_nan, ordering->predicate_type,
        ordering->location, &is_nan_op));
    out_value->is_nan = loom_vector_andi_result(is_nan_op);
  } else {
    rhs_nan_value = rhs;
    lhs_nan_value = lhs;
    loom_op_t* is_nan_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_ori_build(
        ordering->builder, lhs->is_nan, rhs->is_nan, ordering->predicate_type,
        ordering->location, &is_nan_op));
    out_value->is_nan = loom_vector_ori_result(is_nan_op);
  }

  loom_aie2p_float_ordering_value_t rhs_selected = {0};
  IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_select_value(
      ordering, rhs->is_nan, rhs_nan_value, &ordered_value, result_kind,
      &rhs_selected));
  loom_aie2p_float_ordering_value_t selected = {0};
  IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_select_value(
      ordering, lhs->is_nan, lhs_nan_value, &rhs_selected, result_kind,
      &selected));
  out_value->bits = selected.bits;
  out_value->key = selected.key;
  return iree_ok_status();
}

static iree_status_t loom_aie2p_float_ordering_quiet_nan(
    loom_aie2p_float_ordering_context_t* ordering,
    loom_value_id_t quiet_nan_bit, loom_aie2p_float_ordering_value_t* value) {
  if (ordering->encoding.special_layout !=
      LOOM_NUMERIC_FLOAT_SPECIAL_LAYOUT_IEEE) {
    return iree_ok_status();
  }
  loom_op_t* quiet_bits_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_ori_build(
      ordering->builder, value->bits, quiet_nan_bit, ordering->integer_type,
      ordering->location, &quiet_bits_op));
  loom_op_t* selected_bits_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_select_build(
      ordering->builder, value->is_nan, loom_vector_ori_result(quiet_bits_op),
      value->bits, ordering->integer_type, ordering->location,
      &selected_bits_op));
  value->bits = loom_vector_select_result(selected_bits_op);
  return iree_ok_status();
}

static iree_status_t loom_aie2p_float_ordering_bitcast_result(
    loom_aie2p_float_ordering_context_t* ordering,
    const loom_aie2p_float_ordering_value_t* value,
    loom_value_id_t* out_result) {
  loom_op_t* bitcast_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(
      ordering->builder, value->bits, ordering->integer_type,
      ordering->float_type, ordering->location, &bitcast_op));
  *out_result = loom_vector_bitcast_result(bitcast_op);
  return iree_ok_status();
}

// A zero operand needs only the other operand's sign and magnitude. In
// particular, ordered equality and unordered inequality already classify NaNs
// correctly without a separate NaN test.
static iree_status_t loom_aie2p_float_compare_zero_build_packet(
    loom_builder_t* builder, loom_location_id_t location,
    loom_numeric_float_encoding_t encoding,
    const loom_aie2p_float_compare_plan_t* plan, bool no_nan,
    loom_value_id_t operand, loom_type_t float_type,
    loom_value_id_t* out_result) {
  loom_aie2p_float_ordering_context_t ordering = {0};
  loom_aie2p_float_ordering_initialize(builder, float_type, encoding, location,
                                       &ordering);
  loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_aie2p_float_ordering_build_constant(&ordering, 0, &zero));
  loom_value_id_t magnitude_mask = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_constant(
      &ordering, (int64_t)encoding.magnitude_mask, &magnitude_mask));
  loom_aie2p_float_ordering_value_t value = {0};
  IREE_RETURN_IF_ERROR(
      loom_aie2p_float_ordering_build_value(&ordering, operand, &value));
  IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_magnitude(
      &ordering, magnitude_mask, &value));

  if (plan->relation == LOOM_AIE2P_FLOAT_COMPARE_RELATION_ORDERED ||
      plan->relation == LOOM_AIE2P_FLOAT_COMPARE_RELATION_UNORDERED) {
    const bool ordered =
        plan->relation == LOOM_AIE2P_FLOAT_COMPARE_RELATION_ORDERED;
    if (no_nan) {
      return loom_aie2p_float_ordering_build_compare(
          &ordering,
          ordered ? LOOM_VECTOR_CMPI_PREDICATE_EQ
                  : LOOM_VECTOR_CMPI_PREDICATE_NE,
          zero, zero, out_result);
    }
    loom_value_id_t special = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_constant(
        &ordering, (int64_t)encoding.special_magnitude, &special));
    const bool ieee =
        encoding.special_layout == LOOM_NUMERIC_FLOAT_SPECIAL_LAYOUT_IEEE;
    return loom_aie2p_float_ordering_build_compare(
        &ordering,
        ieee ? (ordered ? LOOM_VECTOR_CMPI_PREDICATE_ULE
                        : LOOM_VECTOR_CMPI_PREDICATE_UGT)
             : (ordered ? LOOM_VECTOR_CMPI_PREDICATE_NE
                        : LOOM_VECTOR_CMPI_PREDICATE_EQ),
        value.magnitude, special, out_result);
  }

  static const uint8_t kZeroPredicates[] = {
      [LOOM_AIE2P_FLOAT_COMPARE_RELATION_EQ] = LOOM_VECTOR_CMPI_PREDICATE_EQ,
      [LOOM_AIE2P_FLOAT_COMPARE_RELATION_GT] = LOOM_VECTOR_CMPI_PREDICATE_SGT,
      [LOOM_AIE2P_FLOAT_COMPARE_RELATION_GE] = LOOM_VECTOR_CMPI_PREDICATE_SGE,
      [LOOM_AIE2P_FLOAT_COMPARE_RELATION_LT] = LOOM_VECTOR_CMPI_PREDICATE_SLT,
      [LOOM_AIE2P_FLOAT_COMPARE_RELATION_LE] = LOOM_VECTOR_CMPI_PREDICATE_SLE,
      [LOOM_AIE2P_FLOAT_COMPARE_RELATION_NE] = LOOM_VECTOR_CMPI_PREDICATE_NE,
  };
  const bool equality =
      plan->relation == LOOM_AIE2P_FLOAT_COMPARE_RELATION_EQ ||
      plan->relation == LOOM_AIE2P_FLOAT_COMPARE_RELATION_NE;
  loom_value_id_t result = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_compare(
      &ordering, kZeroPredicates[plan->relation],
      equality ? value.magnitude : value.bits, zero, &result));
  if (plan->relation == LOOM_AIE2P_FLOAT_COMPARE_RELATION_GE ||
      plan->relation == LOOM_AIE2P_FLOAT_COMPARE_RELATION_LT) {
    // Integer signed ordering places -0 below +0. Include it in >= and
    // exclude it from <; > and <= already give the numeric zero result.
    const bool include_zero =
        plan->relation == LOOM_AIE2P_FLOAT_COMPARE_RELATION_GE;
    loom_value_id_t zero_test = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_compare(
        &ordering,
        include_zero ? LOOM_VECTOR_CMPI_PREDICATE_EQ
                     : LOOM_VECTOR_CMPI_PREDICATE_NE,
        value.magnitude, zero, &zero_test));
    loom_op_t* combine_op = NULL;
    if (include_zero) {
      IREE_RETURN_IF_ERROR(loom_vector_ori_build(builder, result, zero_test,
                                                 ordering.predicate_type,
                                                 location, &combine_op));
      result = loom_vector_ori_result(combine_op);
    } else {
      IREE_RETURN_IF_ERROR(loom_vector_andi_build(builder, result, zero_test,
                                                  ordering.predicate_type,
                                                  location, &combine_op));
      result = loom_vector_andi_result(combine_op);
    }
  }
  const bool natural_nan_result =
      (plan->relation == LOOM_AIE2P_FLOAT_COMPARE_RELATION_EQ &&
       plan->nan_policy == LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_CLEAR) ||
      (plan->relation == LOOM_AIE2P_FLOAT_COMPARE_RELATION_NE &&
       plan->nan_policy == LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_SET);
  if (!no_nan && !natural_nan_result) {
    loom_value_id_t special = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_constant(
        &ordering, (int64_t)encoding.special_magnitude, &special));
    IREE_RETURN_IF_ERROR(
        loom_aie2p_float_ordering_build_nan(&ordering, special, &value));
    loom_op_t* combine_op = NULL;
    if (plan->nan_policy == LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_SET) {
      IREE_RETURN_IF_ERROR(loom_vector_ori_build(builder, result, value.is_nan,
                                                 ordering.predicate_type,
                                                 location, &combine_op));
      result = loom_vector_ori_result(combine_op);
    } else {
      IREE_RETURN_IF_ERROR(loom_vector_andi_build(builder, result, value.is_nan,
                                                  ordering.predicate_type,
                                                  location, &combine_op));
      IREE_RETURN_IF_ERROR(loom_vector_xori_build(
          builder, result, loom_vector_andi_result(combine_op),
          ordering.predicate_type, location, &combine_op));
      result = loom_vector_xori_result(combine_op);
    }
  }
  *out_result = result;
  return iree_ok_status();
}

static bool loom_aie2p_float_compare_is_zero(
    const loom_value_fact_table_t* fact_table, loom_value_id_t value,
    loom_scalar_type_t element_type) {
  const loom_value_facts_t facts =
      loom_value_fact_table_lookup(fact_table, value);
  loom_value_fact_uniform_element_t uniform = {0};
  double element = 0.0;
  return loom_value_facts_query_uniform_element(&fact_table->context, facts,
                                                &uniform) &&
         loom_value_facts_as_exact_float(element_type, uniform.element,
                                         &element) &&
         element == 0.0;
}

static iree_status_t loom_aie2p_float_compare_build_packet(
    loom_builder_t* builder, loom_location_id_t location,
    loom_numeric_float_encoding_t encoding,
    const loom_aie2p_float_compare_plan_t* plan, bool no_nan,
    loom_value_id_t lhs, loom_value_id_t rhs, loom_type_t float_type,
    loom_value_id_t* out_result) {
  loom_aie2p_float_ordering_context_t ordering = {0};
  loom_aie2p_float_ordering_initialize(builder, float_type, encoding, location,
                                       &ordering);
  loom_value_id_t magnitude_mask = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_constant(
      &ordering, (int64_t)encoding.magnitude_mask, &magnitude_mask));
  loom_aie2p_float_ordering_value_t lhs_value = {0};
  IREE_RETURN_IF_ERROR(
      loom_aie2p_float_ordering_build_value(&ordering, lhs, &lhs_value));
  IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_magnitude(
      &ordering, magnitude_mask, &lhs_value));
  loom_aie2p_float_ordering_value_t rhs_value = {0};
  IREE_RETURN_IF_ERROR(
      loom_aie2p_float_ordering_build_value(&ordering, rhs, &rhs_value));
  IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_magnitude(
      &ordering, magnitude_mask, &rhs_value));
  loom_value_id_t unordered = LOOM_VALUE_ID_INVALID;
  if (!no_nan) {
    loom_value_id_t special_magnitude = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_constant(
        &ordering, (int64_t)encoding.special_magnitude, &special_magnitude));
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_nan(
        &ordering, special_magnitude, &lhs_value));
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_nan(
        &ordering, special_magnitude, &rhs_value));
    loom_op_t* unordered_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_ori_build(
        ordering.builder, lhs_value.is_nan, rhs_value.is_nan,
        ordering.predicate_type, ordering.location, &unordered_op));
    unordered = loom_vector_ori_result(unordered_op);
  } else if (plan->relation == LOOM_AIE2P_FLOAT_COMPARE_RELATION_ORDERED ||
             plan->relation == LOOM_AIE2P_FLOAT_COMPARE_RELATION_UNORDERED) {
    loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(
        loom_aie2p_float_ordering_build_constant(&ordering, 0, &zero));
    return loom_aie2p_float_ordering_build_compare(
        &ordering,
        plan->relation == LOOM_AIE2P_FLOAT_COMPARE_RELATION_ORDERED
            ? LOOM_VECTOR_CMPI_PREDICATE_EQ
            : LOOM_VECTOR_CMPI_PREDICATE_NE,
        zero, zero, out_result);
  }

  loom_value_id_t result = unordered;
  if (plan->relation != LOOM_AIE2P_FLOAT_COMPARE_RELATION_UNORDERED) {
    loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(
        loom_aie2p_float_ordering_build_constant(&ordering, 0, &zero));
    if (plan->relation == LOOM_AIE2P_FLOAT_COMPARE_RELATION_ORDERED) {
      loom_value_id_t all_true = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_compare(
          &ordering, LOOM_VECTOR_CMPI_PREDICATE_EQ, zero, zero, &all_true));
      loom_op_t* invert_op = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_xori_build(
          ordering.builder, all_true, unordered, ordering.predicate_type,
          ordering.location, &invert_op));
      result = loom_vector_xori_result(invert_op);
    } else {
      const uint64_t sign_bit = encoding.magnitude_mask + 1;
      const int64_t signed_sign_bit =
          encoding.integer_type == LOOM_SCALAR_TYPE_I64 ? INT64_MIN
                                                        : -(int64_t)sign_bit;
      loom_value_id_t sign_mask = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_constant(
          &ordering, signed_sign_bit, &sign_mask));
      loom_value_id_t all_ones = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(
          loom_aie2p_float_ordering_build_constant(&ordering, -1, &all_ones));
      IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_key(
          &ordering, zero, sign_mask, all_ones,
          LOOM_AIE2P_FLOAT_ZERO_ORDERING_EQUAL, &lhs_value));
      IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_key(
          &ordering, zero, sign_mask, all_ones,
          LOOM_AIE2P_FLOAT_ZERO_ORDERING_EQUAL, &rhs_value));
      if (encoding.integer_type == LOOM_SCALAR_TYPE_I64) {
        IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_normalize_zero(
            &ordering, zero, sign_mask, &lhs_value));
        IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_normalize_zero(
            &ordering, zero, sign_mask, &rhs_value));
      }
      loom_value_id_t base = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_compare(
          &ordering, kAie2pFloatCompareIntegerPredicates[plan->relation],
          lhs_value.key, rhs_value.key, &base));

      loom_op_t* combine_op = NULL;
      if (no_nan) {
        result = base;
      } else if (plan->nan_policy == LOOM_AIE2P_FLOAT_COMPARE_NAN_POLICY_SET) {
        IREE_RETURN_IF_ERROR(loom_vector_ori_build(
            ordering.builder, base, unordered, ordering.predicate_type,
            ordering.location, &combine_op));
        result = loom_vector_ori_result(combine_op);
      } else {
        // Clear unordered lanes without materializing an all-true predicate:
        // base ^ (base & unordered) is equivalent to base & ~unordered.
        IREE_RETURN_IF_ERROR(loom_vector_andi_build(
            ordering.builder, base, unordered, ordering.predicate_type,
            ordering.location, &combine_op));
        const loom_value_id_t unordered_base =
            loom_vector_andi_result(combine_op);
        IREE_RETURN_IF_ERROR(loom_vector_xori_build(
            ordering.builder, base, unordered_base, ordering.predicate_type,
            ordering.location, &combine_op));
        result = loom_vector_xori_result(combine_op);
      }
    }
  }

  *out_result = result;
  return iree_ok_status();
}

static iree_status_t loom_aie2p_float_extrema_build_packet(
    loom_builder_t* builder, loom_location_id_t location,
    loom_numeric_float_encoding_t encoding, bool is_relaxed,
    loom_op_kind_t op_kind, loom_op_kind_t bound_op,
    loom_vector_clampf_mode_t clamp_mode, const loom_value_id_t* operands,
    loom_type_t float_type, loom_value_id_t* out_result) {
  loom_aie2p_float_ordering_context_t ordering = {0};
  loom_aie2p_float_ordering_initialize(builder, float_type, encoding, location,
                                       &ordering);
  loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
  if (bound_op == LOOM_OP_KIND_UNKNOWN) {
    IREE_RETURN_IF_ERROR(
        loom_aie2p_float_ordering_build_constant(&ordering, 0, &zero));
  }
  loom_value_id_t magnitude_mask = LOOM_VALUE_ID_INVALID;
  loom_value_id_t special_magnitude = LOOM_VALUE_ID_INVALID;
  loom_value_id_t quiet_nan_bit = LOOM_VALUE_ID_INVALID;
  if (!is_relaxed) {
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_constant(
        &ordering, (int64_t)encoding.magnitude_mask, &magnitude_mask));
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_constant(
        &ordering, (int64_t)encoding.special_magnitude, &special_magnitude));
    if (encoding.special_layout == LOOM_NUMERIC_FLOAT_SPECIAL_LAYOUT_IEEE &&
        (op_kind != LOOM_OP_VECTOR_CLAMPF ||
         clamp_mode != LOOM_VECTOR_CLAMPF_MODE_ORDERED)) {
      IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_constant(
          &ordering, (int64_t)encoding.quiet_nan_bit, &quiet_nan_bit));
    }
  }
  loom_value_id_t sign_mask = LOOM_VALUE_ID_INVALID;
  loom_value_id_t all_ones = LOOM_VALUE_ID_INVALID;
  if (bound_op == LOOM_OP_KIND_UNKNOWN) {
    const uint64_t sign_bit = encoding.magnitude_mask + 1;
    const int64_t signed_sign_bit =
        encoding.integer_type == LOOM_SCALAR_TYPE_I64 ? INT64_MIN
                                                      : -(int64_t)sign_bit;
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_constant(
        &ordering, signed_sign_bit, &sign_mask));
    IREE_RETURN_IF_ERROR(
        loom_aie2p_float_ordering_build_constant(&ordering, -1, &all_ones));
  }

  const uint32_t operand_count = op_kind == LOOM_OP_VECTOR_CLAMPF ? 3u : 2u;
  loom_aie2p_float_ordering_value_t values[3] = {0};
  for (uint32_t i = 0; i < operand_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_value(
        &ordering, operands[i], &values[i]));
    if (!is_relaxed) {
      IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_magnitude(
          &ordering, magnitude_mask, &values[i]));
      IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_nan(
          &ordering, special_magnitude, &values[i]));
    }
    if (bound_op == LOOM_OP_KIND_UNKNOWN) {
      IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_build_key(
          &ordering, zero, sign_mask, all_ones,
          LOOM_AIE2P_FLOAT_ZERO_ORDERING_DISTINCT, &values[i]));
    }
  }

  loom_aie2p_float_ordering_value_t result = {0};
  if (op_kind == LOOM_OP_VECTOR_CLAMPF) {
    loom_combining_kind_t lower_kind = LOOM_COMBINING_KIND_MAXIMUMF;
    loom_combining_kind_t upper_kind = LOOM_COMBINING_KIND_MINIMUMF;
    bool is_ordered_clamp = false;
    switch (clamp_mode) {
      case LOOM_VECTOR_CLAMPF_MODE_ORDERED:
        is_ordered_clamp = true;
        // Strict comparisons consider signed zeros equal and retain the value
        // operand on a tie.
        if (!is_relaxed) {
          for (uint32_t i = 0; i < operand_count; ++i) {
            IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_normalize_zero(
                &ordering, zero, sign_mask, &values[i]));
          }
        }
        break;
      case LOOM_VECTOR_CLAMPF_MODE_NUMBER:
        lower_kind = LOOM_COMBINING_KIND_MAXNUMF;
        upper_kind = LOOM_COMBINING_KIND_MINNUMF;
        break;
      case LOOM_VECTOR_CLAMPF_MODE_IEEE:
        break;
      case LOOM_VECTOR_CLAMPF_MODE_COUNT_:
        IREE_ASSERT_UNREACHABLE("invalid vector floating clamp mode");
        IREE_BUILTIN_UNREACHABLE();
    }
    loom_aie2p_float_ordering_value_t lower_bounded = {0};
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_select_extremum(
        &ordering, lower_kind, LOOM_OP_KIND_UNKNOWN, is_ordered_clamp,
        &values[0], &values[1], is_relaxed,
        LOOM_AIE2P_FLOAT_EXTREMUM_RESULT_BITS_AND_KEY, &lower_bounded));
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_select_extremum(
        &ordering, upper_kind, LOOM_OP_KIND_UNKNOWN, is_ordered_clamp,
        &lower_bounded, &values[2], is_relaxed,
        LOOM_AIE2P_FLOAT_EXTREMUM_RESULT_BITS, &result));
  } else {
    const loom_combining_kind_t kind =
        loom_vector_float_extremum_combining_kind(op_kind);
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_select_extremum(
        &ordering, kind, bound_op, /*is_ordered_clamp=*/false, &values[0],
        &values[1], is_relaxed, LOOM_AIE2P_FLOAT_EXTREMUM_RESULT_BITS,
        &result));
  }

  if (!is_relaxed && (op_kind != LOOM_OP_VECTOR_CLAMPF ||
                      clamp_mode != LOOM_VECTOR_CLAMPF_MODE_ORDERED)) {
    IREE_RETURN_IF_ERROR(
        loom_aie2p_float_ordering_quiet_nan(&ordering, quiet_nan_bit, &result));
  }
  return loom_aie2p_float_ordering_bitcast_result(&ordering, &result,
                                                  out_result);
}

iree_status_t loom_aie2p_legalize_vector_cmpf(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };
  if (!loom_target_legalization_op_has_source_vector_carriers(context, op)) {
    return iree_ok_status();
  }

  loom_value_id_t lhs = loom_vector_cmpf_lhs(op);
  loom_value_id_t rhs = loom_vector_cmpf_rhs(op);
  const loom_type_t float_type = loom_module_value_type(context->module, lhs);
  loom_numeric_float_encoding_t encoding = {0};
  const bool has_encoding = loom_numeric_float_encoding(
      loom_type_element_type(float_type), &encoding);
  IREE_ASSERT(has_encoding && "matched float type must have an encoding");
  (void)has_encoding;

  uint64_t lane_count_u64 = 0;
  const bool has_static_lane_count =
      loom_type_static_element_count(float_type, &lane_count_u64);
  IREE_ASSERT(has_static_lane_count && lane_count_u64 > 0 &&
              lane_count_u64 <= UINT32_MAX &&
              "source vector carrier must have a static lane count");
  (void)has_static_lane_count;
  const uint32_t lane_count = (uint32_t)lane_count_u64;
  const uint32_t element_bit_count =
      loom_scalar_type_bitwidth(loom_type_element_type(float_type));
  const uint32_t packet_lane_count =
      LOOM_AIE2P_FLOAT_ORDERING_PACKET_BIT_COUNT / element_bit_count;
  const uint32_t packet_count =
      (lane_count + packet_lane_count - 1u) / packet_lane_count;

  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  loom_aie2p_float_compare_plan_t plan =
      kAie2pFloatComparePlans[loom_vector_cmpf_predicate(op)];
  const loom_scalar_type_t element_type = loom_type_element_type(float_type);
  bool compare_zero =
      loom_aie2p_float_compare_is_zero(context->fact_table, rhs, element_type);
  if (!compare_zero && loom_aie2p_float_compare_is_zero(context->fact_table,
                                                        lhs, element_type)) {
    static const uint8_t kReversedRelations[] = {
        LOOM_AIE2P_FLOAT_COMPARE_RELATION_EQ,
        LOOM_AIE2P_FLOAT_COMPARE_RELATION_LT,
        LOOM_AIE2P_FLOAT_COMPARE_RELATION_LE,
        LOOM_AIE2P_FLOAT_COMPARE_RELATION_GT,
        LOOM_AIE2P_FLOAT_COMPARE_RELATION_GE,
        LOOM_AIE2P_FLOAT_COMPARE_RELATION_NE,
        LOOM_AIE2P_FLOAT_COMPARE_RELATION_ORDERED,
        LOOM_AIE2P_FLOAT_COMPARE_RELATION_UNORDERED,
    };
    plan.relation = kReversedRelations[plan.relation];
    const loom_value_id_t original_lhs = lhs;
    lhs = rhs;
    rhs = original_lhs;
    compare_zero = true;
  }
  const bool no_nan =
      (loom_vector_cmpf_fastmath(op) & LOOM_VECTOR_FASTMATHFLAGS_NNAN) != 0;
  loom_value_id_t linear_lhs = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_linearize_value(
      &rewriter->builder, lhs, float_type, lane_count, op->location,
      &linear_lhs));
  loom_value_id_t linear_rhs = LOOM_VALUE_ID_INVALID;
  if (!compare_zero) {
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_linearize_value(
        &rewriter->builder, rhs, float_type, lane_count, op->location,
        &linear_rhs));
  }

  loom_value_id_t* packets = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->arena, packet_count, sizeof(*packets), (void**)&packets));
  for (uint32_t packet_index = 0; packet_index < packet_count; ++packet_index) {
    const uint32_t lane_offset = packet_index * packet_lane_count;
    const uint32_t current_lane_count =
        iree_min(lane_count - lane_offset, packet_lane_count);
    loom_value_id_t packet_lhs = linear_lhs;
    loom_value_id_t packet_rhs = linear_rhs;
    if (packet_count > 1) {
      IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_slice_value(
          &rewriter->builder, linear_lhs, float_type, lane_offset,
          current_lane_count, op->location, &packet_lhs));
      if (!compare_zero) {
        IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_slice_value(
            &rewriter->builder, linear_rhs, float_type, lane_offset,
            current_lane_count, op->location, &packet_rhs));
      }
    }
    const loom_type_t packet_type =
        loom_aie2p_linear_vector_type(float_type, current_lane_count);
    if (compare_zero) {
      IREE_RETURN_IF_ERROR(loom_aie2p_float_compare_zero_build_packet(
          &rewriter->builder, op->location, encoding, &plan, no_nan, packet_lhs,
          packet_type, &packets[packet_index]));
    } else {
      IREE_RETURN_IF_ERROR(loom_aie2p_float_compare_build_packet(
          &rewriter->builder, op->location, encoding, &plan, no_nan, packet_lhs,
          packet_rhs, packet_type, &packets[packet_index]));
    }
  }

  const loom_type_t result_type =
      loom_module_value_type(context->module, loom_vector_cmpf_result(op));
  const loom_type_t linear_result_type =
      loom_aie2p_linear_vector_type(result_type, lane_count);
  loom_value_id_t replacement = packets[0];
  if (packet_count > 1) {
    loom_op_t* concat_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_concat_build(
        &rewriter->builder, /*axis=*/0, packets, packet_count,
        linear_result_type, op->location, &concat_op));
    replacement = loom_vector_concat_result(concat_op);
  }
  if (!loom_type_equal(linear_result_type, result_type)) {
    loom_op_t* bitcast_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(
        &rewriter->builder, replacement, linear_result_type, result_type,
        op->location, &bitcast_op));
    replacement = loom_vector_bitcast_result(bitcast_op);
  }

  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN,
  };
  return iree_ok_status();
}

iree_status_t loom_aie2p_legalize_vector_float_extrema(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };
  if (!loom_target_legalization_op_has_source_vector_carriers(context, op)) {
    return iree_ok_status();
  }

  const uint32_t operand_count = loom_vector_clampf_isa(op) ? 3u : 2u;
  const loom_value_id_t* operands = loom_op_operands(op);
  const loom_type_t float_type =
      loom_module_value_type(context->module, operands[0]);
  loom_numeric_float_encoding_t encoding = {0};
  const bool has_encoding = loom_numeric_float_encoding(
      loom_type_element_type(float_type), &encoding);
  IREE_ASSERT(has_encoding && "matched float type must have an encoding");
  (void)has_encoding;

  uint64_t lane_count_u64 = 0;
  const bool has_static_lane_count =
      loom_type_static_element_count(float_type, &lane_count_u64);
  IREE_ASSERT(has_static_lane_count && lane_count_u64 > 0 &&
              lane_count_u64 <= UINT32_MAX &&
              "source vector carrier must have a static lane count");
  (void)has_static_lane_count;
  const uint32_t lane_count = (uint32_t)lane_count_u64;
  const uint32_t element_bit_count =
      loom_scalar_type_bitwidth(loom_type_element_type(float_type));
  const uint32_t packet_lane_count =
      LOOM_AIE2P_FLOAT_ORDERING_PACKET_BIT_COUNT / element_bit_count;
  const uint32_t packet_count =
      (lane_count + packet_lane_count - 1u) / packet_lane_count;

  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  loom_value_id_t linear_operands[3] = {LOOM_VALUE_ID_INVALID};
  for (uint32_t i = 0; i < operand_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_linearize_value(
        &rewriter->builder, operands[i], float_type, lane_count, op->location,
        &linear_operands[i]));
  }

  loom_value_id_t* packets = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->arena, packet_count, sizeof(*packets), (void**)&packets));
  const loom_vector_clampf_mode_t clamp_mode =
      loom_vector_clampf_isa(op) ? loom_vector_clampf_mode(op)
                                 : LOOM_VECTOR_CLAMPF_MODE_COUNT_;
  // Both numeric orders distinguish signed zeros. Only an ordered clamp
  // needs additional logic to retain the input zero on a tie.
  const bool is_relaxed =
      iree_any_bit_set(op->instance_flags, LOOM_VECTOR_FASTMATHFLAGS_NNAN) &&
      (clamp_mode != LOOM_VECTOR_CLAMPF_MODE_ORDERED ||
       iree_any_bit_set(op->instance_flags, LOOM_VECTOR_FASTMATHFLAGS_NSZ));
  const loom_op_kind_t bound_op =
      operand_count == 2
          ? loom_math_extremum_bound_op(
                rewriter, op, float_type,
                loom_vector_float_extremum_combining_kind(op->kind))
          : LOOM_OP_KIND_UNKNOWN;
  for (uint32_t packet_index = 0; packet_index < packet_count; ++packet_index) {
    const uint32_t lane_offset = packet_index * packet_lane_count;
    const uint32_t current_lane_count =
        iree_min(lane_count - lane_offset, packet_lane_count);
    loom_value_id_t packet_operands[3] = {LOOM_VALUE_ID_INVALID};
    for (uint32_t i = 0; i < operand_count; ++i) {
      packet_operands[i] = linear_operands[i];
      if (packet_count > 1) {
        IREE_RETURN_IF_ERROR(loom_aie2p_float_ordering_slice_value(
            &rewriter->builder, linear_operands[i], float_type, lane_offset,
            current_lane_count, op->location, &packet_operands[i]));
      }
    }
    const loom_type_t packet_type =
        loom_aie2p_linear_vector_type(float_type, current_lane_count);
    IREE_RETURN_IF_ERROR(loom_aie2p_float_extrema_build_packet(
        &rewriter->builder, op->location, encoding, is_relaxed, op->kind,
        bound_op, clamp_mode, packet_operands, packet_type,
        &packets[packet_index]));
  }

  const loom_type_t result_type =
      loom_module_value_type(context->module, loom_op_results(op)[0]);
  const loom_type_t linear_result_type =
      loom_aie2p_linear_vector_type(result_type, lane_count);
  loom_value_id_t replacement = packets[0];
  if (packet_count > 1) {
    loom_op_t* concat_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_concat_build(
        &rewriter->builder, /*axis=*/0, packets, packet_count,
        linear_result_type, op->location, &concat_op));
    replacement = loom_vector_concat_result(concat_op);
  }
  if (!loom_type_equal(linear_result_type, result_type)) {
    loom_op_t* bitcast_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(
        &rewriter->builder, replacement, linear_result_type, result_type,
        op->location, &bitcast_op));
    replacement = loom_vector_bitcast_result(bitcast_op);
  }

  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN,
  };
  return iree_ok_status();
}

#undef LOOM_AIE2P_FLOAT_ORDERING_PACKET_BIT_COUNT
