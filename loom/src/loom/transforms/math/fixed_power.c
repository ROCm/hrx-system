// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/fixed_power.h"

#include <math.h>

#include "iree/base/internal/math.h"
#include "loom/ir/float_facts.h"
#include "loom/ops/builder.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/vector/ops.h"

typedef loom_math_evaluation_value_t loom_power_value_t;

typedef struct loom_power_product_t {
  // Leading half of the significand, whose product with another head is exact.
  loom_power_value_t head;
  // Residual, or invalid when source precision proves all products exact.
  loom_power_value_t tail;
} loom_power_product_t;

// Compute a*b as an exact leading product plus the three remaining terms.
// Only round to the destination precision after the last product. For a
// square the cross terms coincide, leaving a single tail multiplication.
static iree_status_t loom_power_multiply(loom_math_evaluation_t* evaluation,
                                         loom_power_product_t* a,
                                         loom_power_product_t* b, bool last,
                                         loom_power_product_t* out_product) {
  loom_power_value_t high, low, partial;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &a->head, &b->head, &high));
  if (a->tail.accumulator == LOOM_VALUE_ID_INVALID) {
    out_product->head = high;
    return iree_ok_status();
  }
  if (a == b) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, &a->head, &a->head,
        &partial));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, &partial, &a->tail,
        &partial));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &a->tail, &partial,
        &low));
  } else {
    loom_power_value_t cross;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, &b->head, &b->tail,
        &partial));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &a->tail, &partial,
        &partial));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &a->head, &b->tail,
        &cross));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, &partial, &cross, &low));
  }
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, &high, &low,
      &out_product->head));
  if (last) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_product_head(
      evaluation, &out_product->head, &out_product->head));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_SUBF, &high, &out_product->head,
      &partial));
  return loom_math_evaluation_build_binary(evaluation,
                                           LOOM_MATH_EVALUATION_BINARY_ADDF,
                                           &partial, &low, &out_product->tail);
}

static iree_status_t loom_power_integer_product(
    loom_math_evaluation_t* evaluation, loom_power_value_t base,
    unsigned numerator, bool exact, loom_power_value_t* out_value) {
  if (numerator == 1) {
    *out_value = base;
    return iree_ok_status();
  }
  loom_power_product_t factor = {.head = base,
                                 .tail = loom_math_evaluation_value_invalid()};
  if (!exact) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_product_head(
        evaluation, &base, &factor.head));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_SUBF, &base, &factor.head,
        &factor.tail));
  }
  loom_power_product_t product = factor;
  unsigned bit =
      (UINT32_C(1) << (31 - iree_math_count_leading_zeros_u32(numerator))) >> 1;
  iree_status_t status = iree_ok_status();
  for (; bit && iree_status_is_ok(status); bit >>= 1) {
    const bool multiply = (numerator & bit) != 0;
    status = loom_power_multiply(evaluation, &product, &product,
                                 bit == 1 && !multiply, &product);
    if (multiply && iree_status_is_ok(status)) {
      status = loom_power_multiply(evaluation, &product, &factor, bit == 1,
                                   &product);
    }
  }
  *out_value = product.head;
  return status;
}

static iree_status_t loom_power_integer_constant(
    loom_math_evaluation_t* evaluation, loom_type_t type, int value,
    loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  if (loom_type_is_vector(type)) {
    IREE_RETURN_IF_ERROR(
        loom_vector_splati_build(&evaluation->rewriter->builder, value, type,
                                 evaluation->location, &op));
  } else {
    IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
        &evaluation->rewriter->builder, loom_attr_i64(value), type,
        evaluation->location, &op));
  }
  *out_value = loom_op_results(op)[0];
  return iree_ok_status();
}

static iree_status_t loom_power_integer_op(
    loom_math_evaluation_t* evaluation, loom_op_kind_t scalar,
    loom_op_kind_t vector, loom_type_t type, loom_value_id_t lhs,
    loom_value_id_t rhs, loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_builder_build_binary_op(
      &evaluation->rewriter->builder,
      loom_type_is_vector(type) ? vector : scalar, 0, lhs, rhs, type,
      evaluation->location, &op));
  *out_value = loom_op_results(op)[0];
  return iree_ok_status();
}

// x = fraction * 2^e. Move the low k exponent bits into the fraction so
// taking k roots leaves an integral power of two to restore at the end.
static iree_status_t loom_power_divide_exponent(
    loom_math_evaluation_t* evaluation, unsigned root_count,
    loom_power_value_t* magnitude, loom_value_id_t* exponent) {
  loom_type_t type =
      loom_module_value_type(evaluation->rewriter->module, *exponent);
  loom_value_id_t one, mask, shift, remainder, factor;
  IREE_RETURN_IF_ERROR(loom_power_integer_constant(evaluation, type, 1, &one));
  IREE_RETURN_IF_ERROR(loom_power_integer_constant(
      evaluation, type, (1 << root_count) - 1, &mask));
  IREE_RETURN_IF_ERROR(
      loom_power_integer_constant(evaluation, type, root_count, &shift));
  IREE_RETURN_IF_ERROR(loom_power_integer_op(evaluation, LOOM_OP_SCALAR_ANDI,
                                             LOOM_OP_VECTOR_ANDI, type,
                                             *exponent, mask, &remainder));
  IREE_RETURN_IF_ERROR(loom_power_integer_op(evaluation, LOOM_OP_SCALAR_SHRSI,
                                             LOOM_OP_VECTOR_SHRSI, type,
                                             *exponent, shift, exponent));
  IREE_RETURN_IF_ERROR(loom_power_integer_op(evaluation, LOOM_OP_SCALAR_SHLI,
                                             LOOM_OP_VECTOR_SHLI, type, one,
                                             remainder, &factor));
  loom_op_t* converted = NULL;
  IREE_RETURN_IF_ERROR((loom_type_is_vector(type) ? loom_vector_sitofp_build
                                                  : loom_scalar_sitofp_build)(
      &evaluation->rewriter->builder, factor, type, evaluation->value_type,
      evaluation->location, &converted));
  loom_power_value_t scale =
      loom_math_evaluation_value_from_id(loom_op_results(converted)[0]);
  return loom_math_evaluation_build_binary(evaluation,
                                           LOOM_MATH_EVALUATION_BINARY_MULF,
                                           magnitude, &scale, magnitude);
}

static iree_status_t loom_power_restore_exponent(
    loom_math_evaluation_t* evaluation, loom_power_value_t* magnitude,
    loom_value_id_t exponent, int numerator) {
  loom_type_t type =
      loom_module_value_type(evaluation->rewriter->module, exponent);
  loom_value_id_t factor;
  IREE_RETURN_IF_ERROR(
      loom_power_integer_constant(evaluation, type, numerator, &factor));
  IREE_RETURN_IF_ERROR(loom_power_integer_op(evaluation, LOOM_OP_SCALAR_MULI,
                                             LOOM_OP_VECTOR_MULI, type,
                                             exponent, factor, &exponent));
  loom_op_t* scaled = NULL;
  IREE_RETURN_IF_ERROR((loom_type_is_vector(type) ? loom_vector_ldexpf_build
                                                  : loom_scalar_ldexpf_build)(
      &evaluation->rewriter->builder, magnitude->accumulator, exponent,
      evaluation->value_type, evaluation->location, &scaled));
  *magnitude = loom_math_evaluation_value_from_id(loom_op_results(scaled)[0]);
  return iree_ok_status();
}

// One ulp of intermediate rounding can cross the zero or infinity midpoint.
// Both transitions are monotone in |x|. The exact input interval determines
// the result class while the computed magnitude determines its finite bits.
static iree_status_t loom_power_round_endpoints(
    loom_math_evaluation_t* evaluation, loom_power_degree_t degree,
    loom_power_value_t* result) {
  const loom_scalar_type_t element_type =
      loom_type_element_type(evaluation->value_type);
  const bool wide = element_type == LOOM_SCALAR_TYPE_F64;
  const bool inverse = degree.numerator < 0;
  double first_input, last_input;
  loom_powf_degree_interval(degree, element_type, &first_input, &last_input);
  loom_power_value_t first, last, zero, infinity, magnitude;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, first_input, &first));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, last_input, &last));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0.0, &zero));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, INFINITY, &infinity));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_ABSF, &evaluation->input,
      &magnitude));
  loom_value_id_t above_first, below_last;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      evaluation, &magnitude, &first, &above_first));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      evaluation, &last, &magnitude, &below_last));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_clamped_encoding(
      evaluation, result, 1,
      wide ? INT64_C(0x7fefffffffffffff) : INT32_C(0x7f7fffff), result));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, above_first, result, inverse ? &infinity : &zero, result));
  return loom_math_evaluation_build_select(evaluation, below_last, result,
                                           inverse ? &zero : &infinity, result);
}

iree_status_t loom_math_build_fixed_power(
    loom_math_evaluation_t* evaluation, loom_power_degree_t degree,
    loom_value_facts_t base_facts, loom_math_evaluation_value_t* out_value) {
  // Reassociation and reciprocal approximation can erase a compensation term.
  evaluation->fastmath_flags = 0;
  const int numerator = degree.numerator;
  const unsigned magnitude = (unsigned)(numerator < 0 ? -numerator : numerator);
  const unsigned denominator = 1u << degree.root_count;
  loom_power_value_t one;
  if (numerator <= 0) {
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, 1.0, &one));
  }
  if (!magnitude) {
    *out_value = one;
    return iree_ok_status();
  }
  if (!degree.root_count && (magnitude == 1 || numerator == 2)) {
    if (numerator == 1) {
      *out_value = evaluation->input;
      return iree_ok_status();
    }
    return loom_math_evaluation_build_binary(
        evaluation,
        numerator == 2 ? LOOM_MATH_EVALUATION_BINARY_MULF
                       : LOOM_MATH_EVALUATION_BINARY_DIVF,
        numerator == 2 ? &evaluation->input : &one, &evaluation->input,
        out_value);
  }
  double lower = 0.0, upper = 0.0;
  const bool ranged = loom_value_facts_as_float_range(
      loom_type_element_type(evaluation->source_result_type), &base_facts,
      &lower, &upper);
  // Within this interval all four permitted products and their tails stay
  // normal in binary32 as well as binary64, before and after reciprocation.
  const bool bounded = ranged && lower >= 0.25 && upper <= 4.0;
  loom_power_value_t part = evaluation->input, base = part;
  loom_value_id_t exponent = LOOM_VALUE_ID_INVALID;
  if (!bounded) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_frexp(
        evaluation, &evaluation->input, &part, &exponent));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
        evaluation, LOOM_MATH_EVALUATION_UNARY_ABSF, &part, &base));
    if (degree.root_count) {
      IREE_RETURN_IF_ERROR(loom_power_divide_exponent(
          evaluation, degree.root_count, &base, &exponent));
    }
  }
  // The n-th power of a p-bit significand needs at most n*p bits. A proved
  // narrow representation can make the complete numerator power exact.
  const unsigned source_precision = loom_value_facts_float_precision(
      loom_type_element_type(evaluation->source_result_type), base_facts);
  const unsigned working_precision =
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64
          ? 53
          : 24;
  const bool exact = magnitude * source_precision <= working_precision;
  loom_power_value_t result;
  IREE_RETURN_IF_ERROR(
      loom_power_integer_product(evaluation, base, magnitude, exact, &result));
  if (!exact && !bounded && magnitude > 1 && magnitude < denominator &&
      !loom_value_facts_is_not_inf(base_facts)) {
    // Splitting infinity produces an indeterminate tail. For |y| < 1 a
    // finite nonzero x stays finite and nonzero; only infinity needs repair.
    loom_power_value_t infinity;
    loom_value_id_t infinite;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, INFINITY, &infinity));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_equal(
        evaluation, &base, &infinity, &infinite));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, infinite, &infinity, &result, &result));
  }
  if (numerator < 0) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_DIVF, &one, &result, &result));
  }
  iree_status_t status = iree_ok_status();
  for (unsigned i = 0; i < degree.root_count && iree_status_is_ok(status);
       ++i) {
    status = loom_math_evaluation_build_unary(
        evaluation, LOOM_MATH_EVALUATION_UNARY_SQRTF, &result, &result);
  }
  IREE_RETURN_IF_ERROR(status);
  if (bounded) {
    *out_value = result;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_power_restore_exponent(evaluation, &result, exponent, numerator));
  const bool fenced = degree.interval != 0;
  if (fenced) {
    IREE_RETURN_IF_ERROR(
        loom_power_round_endpoints(evaluation, degree, &result));
  }
  if (degree.root_count && !(ranged && lower >= 0.0)) {
    // Only finite negative numbers are outside the real domain. frexp's
    // signed fraction also distinguishes negative subnormals under flushing.
    loom_power_value_t zero, minus_infinity, nan;
    loom_value_id_t nonnegative, negative_infinity, valid;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, 0.0, &zero));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
        evaluation, -INFINITY, &minus_infinity));
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, NAN, &nan));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
        evaluation, &part, &zero, &nonnegative));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_equal(
        evaluation, &part, &minus_infinity, &negative_infinity));
    IREE_RETURN_IF_ERROR(loom_power_integer_op(
        evaluation, LOOM_OP_SCALAR_ORI, LOOM_OP_VECTOR_ORI,
        loom_module_value_type(evaluation->rewriter->module, nonnegative),
        nonnegative, negative_infinity, &valid));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, valid, &result, &nan, &result));
  } else if (fenced && !loom_value_facts_is_not_nan(base_facts)) {
    loom_value_id_t ordered;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_equal(
        evaluation, &part, &part, &ordered));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, ordered, &result, &part, &result));
  }
  if (!degree.root_count && (magnitude & 1) &&
      !loom_value_facts_float_sign_clear(base_facts)) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_COPYSIGNF, &result,
        &evaluation->input, &result));
  }
  *out_value = result;
  return iree_ok_status();
}
