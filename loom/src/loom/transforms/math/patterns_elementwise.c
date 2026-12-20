// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <math.h>
#include <string.h>

#include "loom/ir/float_facts.h"
#include "loom/ir/module.h"
#include "loom/ops/power.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/rewrite/rewriter.h"
#include "loom/transforms/math/activation.h"
#include "loom/transforms/math/elementwise_program.h"
#include "loom/transforms/math/error_functions.h"
#include "loom/transforms/math/evaluation.h"
#include "loom/transforms/math/exponent.h"
#include "loom/transforms/math/exponential.h"
#include "loom/transforms/math/fixed_power.h"
#include "loom/transforms/math/inverse_hyperbolic.h"
#include "loom/transforms/math/inverse_trigonometry.h"
#include "loom/transforms/math/logarithm.h"
#include "loom/transforms/math/narrow_arithmetic.h"
#include "loom/transforms/math/patterns.h"
#include "loom/transforms/math/trigonometry.h"
#include "loom/transforms/vector/packet_plan.h"

typedef iree_status_t (*loom_math_legalize_cast_build_fn_t)(
    loom_builder_t* builder, uint8_t instance_flags, loom_value_id_t input,
    loom_type_t input_type, loom_type_t result_type,
    loom_location_id_t location, loom_op_t** out_op);

static double loom_math_legalize_gelu_logistic_scale(const loom_op_t* op) {
  return loom_scalar_geluf_isa(op) ? loom_scalar_geluf_scale(op)
                                   : loom_vector_geluf_scale(op);
}

typedef loom_math_evaluation_t loom_math_legalize_source_t;
typedef loom_math_evaluation_value_t loom_math_legalize_value_t;

static iree_status_t loom_math_legalize_build_constant(
    loom_builder_t* builder, loom_math_legalize_source_t* source, double value,
    loom_math_legalize_value_t* out_value) {
  (void)builder;
  return loom_math_evaluation_build_constant(source, value, out_value);
}

static iree_status_t loom_math_legalize_build_unary(
    loom_builder_t* builder, loom_math_legalize_source_t* source,
    loom_math_evaluation_unary_op_t unary_op,
    const loom_math_legalize_value_t* input,
    loom_math_legalize_value_t* out_value) {
  (void)builder;
  return loom_math_evaluation_build_unary(source, unary_op, input, out_value);
}

static iree_status_t loom_math_legalize_build_binary(
    loom_builder_t* builder, loom_math_legalize_source_t* source,
    loom_math_evaluation_binary_op_t binary_op, loom_math_legalize_value_t* lhs,
    loom_math_legalize_value_t* rhs, loom_math_legalize_value_t* out_value) {
  (void)builder;
  return loom_math_evaluation_build_binary(source, binary_op, lhs, rhs,
                                           out_value);
}

static iree_status_t loom_math_legalize_build_cast(
    loom_builder_t* builder, loom_math_legalize_cast_build_fn_t build,
    loom_value_id_t input, loom_type_t input_type, loom_type_t result_type,
    loom_location_id_t location, loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(build(builder, /*instance_flags=*/0, input, input_type,
                             result_type, location, &op));
  *out_value = loom_op_results(op)[0];
  return iree_ok_status();
}

static iree_status_t loom_math_legalize_build_division(
    loom_builder_t* builder, loom_math_legalize_source_t* source,
    loom_math_legalize_value_t* lhs, loom_math_legalize_value_t* rhs,
    loom_math_legalize_value_t* out_value) {
  return loom_math_legalize_build_binary(
      builder, source, LOOM_MATH_EVALUATION_BINARY_DIVF, lhs, rhs, out_value);
}

static iree_status_t loom_math_legalize_build_rsqrt_sqrt_div(
    loom_builder_t* builder, loom_math_legalize_source_t* source,
    loom_math_legalize_value_t* out_value) {
  loom_math_legalize_value_t one = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t root = loom_math_evaluation_value_invalid();
  IREE_RETURN_IF_ERROR(
      loom_math_legalize_build_constant(builder, source, 1.0, &one));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_unary(
      builder, source, LOOM_MATH_EVALUATION_UNARY_SQRTF, &source->input,
      &root));
  return loom_math_legalize_build_division(builder, source, &one, &root,
                                           out_value);
}

static bool loom_math_legalize_proves_positive_normal_finite(
    const loom_rewriter_t* rewriter, loom_type_t type, loom_value_id_t input) {
  return loom_value_facts_all_positive_normal_finite(
      rewriter->fact_table ? &rewriter->fact_table->context : NULL, type,
      loom_rewriter_value_facts(rewriter, input));
}

static iree_status_t loom_math_legalize_build_rsqrt_newton(
    loom_builder_t* builder, loom_math_legalize_source_t* source,
    iree_host_size_t step_count, loom_math_legalize_value_t* out_value) {
  loom_math_legalize_value_t half = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t one_and_half =
      loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t estimate = loom_math_evaluation_value_invalid();
  IREE_RETURN_IF_ERROR(
      loom_math_legalize_build_constant(builder, source, 0.5, &half));
  IREE_RETURN_IF_ERROR(
      loom_math_legalize_build_constant(builder, source, 1.5, &one_and_half));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_unary(
      builder, source, LOOM_MATH_EVALUATION_UNARY_RSQRTF, &source->input,
      &estimate));

  loom_math_legalize_value_t refined = estimate;
  for (iree_host_size_t i = 0; i < step_count; ++i) {
    loom_math_legalize_value_t scaled = loom_math_evaluation_value_invalid();
    loom_math_legalize_value_t correction_product =
        loom_math_evaluation_value_invalid();
    loom_math_legalize_value_t half_product =
        loom_math_evaluation_value_invalid();
    loom_math_legalize_value_t correction =
        loom_math_evaluation_value_invalid();
    IREE_RETURN_IF_ERROR(loom_math_legalize_build_binary(
        builder, source, LOOM_MATH_EVALUATION_BINARY_MULF, &source->input,
        &refined, &scaled));
    IREE_RETURN_IF_ERROR(loom_math_legalize_build_binary(
        builder, source, LOOM_MATH_EVALUATION_BINARY_MULF, &scaled, &refined,
        &correction_product));
    IREE_RETURN_IF_ERROR(loom_math_legalize_build_binary(
        builder, source, LOOM_MATH_EVALUATION_BINARY_MULF, &half,
        &correction_product, &half_product));
    IREE_RETURN_IF_ERROR(loom_math_legalize_build_binary(
        builder, source, LOOM_MATH_EVALUATION_BINARY_SUBF, &one_and_half,
        &half_product, &correction));
    IREE_RETURN_IF_ERROR(loom_math_legalize_build_binary(
        builder, source, LOOM_MATH_EVALUATION_BINARY_MULF, &refined,
        &correction, &refined));
  }

  if (loom_math_legalize_proves_positive_normal_finite(
          source->rewriter, source->source_result_type, source->source_input)) {
    *out_value = refined;
    return iree_ok_status();
  }
  loom_value_id_t condition = LOOM_VALUE_ID_INVALID;
  const double minimum_normal =
      loom_type_element_type(source->value_type) == LOOM_SCALAR_TYPE_F64
          ? 0x1p-1022
          : 0x1p-126;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_finite_interval(
      source, &source->input, minimum_normal, &condition));
  return loom_math_evaluation_build_select(source, condition, &refined,
                                           &estimate, out_value);
}

static iree_status_t loom_math_legalize_build_exp_exp2(
    loom_builder_t* builder, loom_math_legalize_source_t* source,
    loom_math_legalize_value_t* out_value) {
  loom_math_legalize_value_t log2_e = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t scaled = loom_math_evaluation_value_invalid();
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_constant(
      builder, source, 1.44269504088896340736, &log2_e));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_binary(
      builder, source, LOOM_MATH_EVALUATION_BINARY_MULF, &source->input,
      &log2_e, &scaled));
  return loom_math_legalize_build_unary(
      builder, source, LOOM_MATH_EVALUATION_UNARY_EXP2F, &scaled, out_value);
}

static iree_status_t loom_math_legalize_build_log_log2(
    loom_builder_t* builder, loom_math_legalize_source_t* source,
    loom_math_legalize_value_t* out_value) {
  loom_math_legalize_value_t ln2 = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t log2_input = loom_math_evaluation_value_invalid();
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_constant(
      builder, source, 0.69314718055994530942, &ln2));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_unary(
      builder, source, LOOM_MATH_EVALUATION_UNARY_LOG2F, &source->input,
      &log2_input));
  return loom_math_legalize_build_binary(builder, source,
                                         LOOM_MATH_EVALUATION_BINARY_MULF,
                                         &log2_input, &ln2, out_value);
}

static bool loom_math_legalize_value_matches_float_constant(
    const loom_math_legalize_source_t* source,
    const loom_math_legalize_value_t* value, double expected) {
  const loom_value_id_t value_id = loom_math_evaluation_value_id(value);
  loom_value_facts_t facts =
      loom_rewriter_value_facts(source->rewriter, value_id);
  if (source->rewriter->fact_table != NULL) {
    loom_value_fact_uniform_element_t uniform_element = {0};
    if (loom_value_facts_query_uniform_element(
            &source->rewriter->fact_table->context, facts, &uniform_element)) {
      facts = uniform_element.element;
    }
  }
  const loom_scalar_type_t scalar_type = loom_type_element_type(
      loom_module_value_type(source->rewriter->module, value_id));
  double actual = 0.0;
  if (!loom_value_facts_as_exact_float(scalar_type, facts, &actual)) {
    return false;
  }
  loom_value_facts_t expected_facts =
      loom_value_facts_exact_float(scalar_type, expected);
  double rounded_expected = 0.0;
  return loom_value_facts_as_exact_float(scalar_type, expected_facts,
                                         &rounded_expected) &&
         actual == rounded_expected;
}

static bool loom_math_legalize_try_project_turns_input(
    const loom_math_legalize_source_t* source,
    loom_math_legalize_value_t* out_input) {
  const loom_value_t* input_value = loom_module_value(
      source->rewriter->module, loom_math_evaluation_value_id(&source->input));
  if (loom_value_is_block_arg(input_value)) {
    return false;
  }
  const loom_op_t* input_op = loom_value_def_op(input_value);
  if (input_op == NULL) {
    return false;
  }

  loom_value_id_t lhs = LOOM_VALUE_ID_INVALID;
  loom_value_id_t rhs = LOOM_VALUE_ID_INVALID;
  switch (input_op->kind) {
    case LOOM_OP_SCALAR_MULF:
      lhs = loom_scalar_mulf_lhs(input_op);
      rhs = loom_scalar_mulf_rhs(input_op);
      break;
    case LOOM_OP_VECTOR_MULF:
      lhs = loom_vector_mulf_lhs(input_op);
      rhs = loom_vector_mulf_rhs(input_op);
      break;
    default:
      return false;
  }

  const double two_pi = 6.28318530717958647692;
  loom_math_legalize_value_t lhs_value =
      loom_math_evaluation_value_from_id(lhs);
  loom_math_legalize_value_t rhs_value =
      loom_math_evaluation_value_from_id(rhs);
  if (loom_math_legalize_value_matches_float_constant(source, &rhs_value,
                                                      two_pi)) {
    *out_input = lhs_value;
    return true;
  }
  if (loom_math_legalize_value_matches_float_constant(source, &lhs_value,
                                                      two_pi)) {
    *out_input = rhs_value;
    return true;
  }
  return false;
}

// Native trigonometric leaves consume whole turns. Half-turn inputs have an
// exact binary scale except at underflow, which AFN permits here. Only radian
// inputs can project a preexisting multiplication by two pi.
static iree_status_t loom_math_legalize_build_native_turns(
    loom_math_legalize_source_t* source, loom_target_math_op_t math_op,
    loom_math_evaluation_unary_op_t projection,
    loom_math_legalize_value_t* out_value) {
  const bool half_turns = math_op == LOOM_TARGET_MATH_OP_SINPIF ||
                          math_op == LOOM_TARGET_MATH_OP_COSPIF;
  loom_math_legalize_value_t turns;
  if (half_turns ||
      !loom_math_legalize_try_project_turns_input(source, &turns)) {
    loom_math_legalize_value_t scale;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
        source, half_turns ? 0.5 : 0.15915494309189533577, &scale));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        source, LOOM_MATH_EVALUATION_BINARY_MULF, &source->input, &scale,
        &turns));
  }
  return loom_math_evaluation_build_unary(source, projection, &turns,
                                          out_value);
}

static iree_status_t loom_math_legalize_build_logistic_exp2(
    loom_math_legalize_source_t* source, double scale,
    loom_math_legalize_value_t* out_value) {
  // The exponential can overflow at finite negative inputs. Its reciprocal
  // then rounds to zero. Subnormal exponentials round away in 1 + exp2(z).
  source->fastmath_flags &= ~LOOM_TARGET_MATH_FASTMATH_FLAG_NINF;
  loom_math_legalize_value_t slope, one, scaled, exponent, denominator;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      source, -1.44269504088896340736 * scale, &slope));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(source, 1.0, &one));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      source, LOOM_MATH_EVALUATION_BINARY_MULF, &source->input, &slope,
      &scaled));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      source, LOOM_MATH_EVALUATION_UNARY_EXP2F, &scaled, &exponent));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      source, LOOM_MATH_EVALUATION_BINARY_ADDF, &one, &exponent, &denominator));
  return loom_math_evaluation_build_binary(
      source, LOOM_MATH_EVALUATION_BINARY_DIVF, &one, &denominator, out_value);
}

// On targets without a native exponential, evaluate the 11-term convergent
// of x / (1 + x^2 / (3 + x^2 / (5 + ...))). The odd and even coefficients
// of the [11/11] Pade numerator for exp(2x) form two independent Horner
// chains. Both constant terms are 1, so their ratio is 1 for tiny x. Keeping
// the final x outside the division preserves its sign and magnitude there.
static iree_status_t loom_math_legalize_build_tanh_rational(
    loom_math_legalize_source_t* source,
    loom_math_legalize_value_t* out_value) {
  static const double kOdd[] = {
      1.0,           1.0 / 7.0,       4.0 / 855.0,
      1.0 / 20349.0, 1.0 / 6409935.0, 1.0 / 13749310575.0,
  };
  static const double kEven[] = {
      1.0,           10.0 / 21.0,    4.0 / 133.0,
      8.0 / 14535.0, 1.0 / 305235.0, 2.0 / 416645775.0,
  };
  // The odd convergent grows past one where tanh rounds toward saturation.
  // Bound its argument to keep both chains finite, even for input infinity.
  source->fastmath_flags &= ~LOOM_TARGET_MATH_FASTMATH_FLAG_REASSOC;
  loom_math_legalize_value_t argument, square, odd, even, ratio, tangent;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_clamp(
      source, &source->input, -16.0, 16.0, &argument));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      source, LOOM_MATH_EVALUATION_BINARY_MULF, &argument, &argument, &square));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
      source, &square, kOdd, IREE_ARRAYSIZE(kOdd), &odd));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
      source, &square, kEven, IREE_ARRAYSIZE(kEven), &even));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      source, LOOM_MATH_EVALUATION_BINARY_DIVF, &odd, &even, &ratio));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      source, LOOM_MATH_EVALUATION_BINARY_MULF, &argument, &ratio, &tangent));
  return loom_math_evaluation_build_clamp(source, &tangent, -1.0, 1.0,
                                          out_value);
}

// Where exp2 is native, 2 * logistic(2x) - 1 is inexpensive but subtraction
// loses small inputs. Below 1/8 the first omitted Taylor term, 17x^7 / 315,
// is smaller than 2.1e-7 * |x|. The odd polynomial preserves signed zero.
static iree_status_t loom_math_legalize_build_tanh_logistic(
    loom_math_legalize_source_t* source,
    loom_math_legalize_value_t* out_value) {
  static const double kTaylor[] = {1.0, -1.0 / 3.0, 2.0 / 15.0};
  // The logistic builder clears ninf. The polynomial on unselected lanes
  // can also overflow for finite inputs, though the result is bounded.
  source->fastmath_flags &= ~LOOM_TARGET_MATH_FASTMATH_FLAG_REASSOC;
  loom_math_legalize_value_t probability, two, negative_one, outer;
  IREE_RETURN_IF_ERROR(
      loom_math_legalize_build_logistic_exp2(source, 2.0, &probability));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(source, 2.0, &two));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(source, -1.0, &negative_one));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      source, &probability, &two, &negative_one, &outer));

  // |x - tanh(x)| <= |x|^3 / 3. Below 1/64 the relative error is
  // less than 2^-13, below half an ULP even in binary16. Narrow results
  // can take the input directly, so no multiplication flushes BF16 inputs
  // that are still subnormal after extension to F32.
  const bool narrow = loom_type_element_type(source->source_result_type) !=
                      LOOM_SCALAR_TYPE_F32;
  loom_math_legalize_value_t square, central = source->input;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      source, LOOM_MATH_EVALUATION_BINARY_MULF, &source->input, &source->input,
      &square));
  if (!narrow) {
    loom_math_legalize_value_t factor;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
        source, &square, kTaylor, IREE_ARRAYSIZE(kTaylor), &factor));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        source, LOOM_MATH_EVALUATION_BINARY_MULF, &source->input, &factor,
        &central));
  }
  // Both cutoffs are powers of two. Comparing x^2 to the squared cutoff
  // reuses the polynomial argument with the same transition lanes.
  const double cutoff = narrow ? 1.0 / 64.0 : 1.0 / 8.0;
  loom_math_legalize_value_t cutoff_squared;
  loom_value_id_t use_outer;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      source, cutoff * cutoff, &cutoff_squared));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      source, &square, &cutoff_squared, &use_outer));
  return loom_math_evaluation_build_select(source, use_outer, &outer, &central,
                                           out_value);
}

static iree_status_t loom_math_legalize_build_logistic_tanh(
    loom_builder_t* builder, loom_math_legalize_source_t* source,
    loom_math_legalize_value_t* out_value) {
  loom_math_legalize_value_t half = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t one = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t scaled = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t tangent = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t shifted = loom_math_evaluation_value_invalid();
  IREE_RETURN_IF_ERROR(
      loom_math_legalize_build_constant(builder, source, 0.5, &half));
  IREE_RETURN_IF_ERROR(
      loom_math_legalize_build_constant(builder, source, 1.0, &one));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_binary(
      builder, source, LOOM_MATH_EVALUATION_BINARY_MULF, &source->input, &half,
      &scaled));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_unary(
      builder, source, LOOM_MATH_EVALUATION_UNARY_TANHF, &scaled, &tangent));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_binary(
      builder, source, LOOM_MATH_EVALUATION_BINARY_ADDF, &one, &tangent,
      &shifted));
  return loom_math_legalize_build_binary(builder, source,
                                         LOOM_MATH_EVALUATION_BINARY_MULF,
                                         &half, &shifted, out_value);
}

static iree_status_t loom_math_legalize_build_power(
    loom_math_legalize_source_t* source, bool approximate,
    loom_math_legalize_value_t* out_value) {
  const loom_value_facts_t base = loom_rewriter_float_element_facts(
      source->rewriter, source->input.accumulator, source->value_type);
  const loom_value_facts_t exponent = loom_rewriter_float_element_facts(
      source->rewriter, source->secondary_input.accumulator,
      source->value_type);
  return loom_math_build_power(source, base, exponent, approximate, NULL, NULL,
                               out_value);
}

// When |argument| >= |input|, shifting the denominator by eight exponent
// bits leaves enough range for every normal weighted tail. Divide before
// applying the scale so a tiny input is not flushed before amplification.
static iree_status_t loom_math_legalize_build_shifted_sigmoid(
    loom_math_legalize_source_t* source, loom_math_legalize_value_t* argument,
    bool negative_scale, loom_math_legalize_value_t* out_value) {
  loom_math_legalize_value_t slope, bias, unit, exponent, probability;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      source, -1.44269504088896340736, &slope));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(source, -8.0, &bias));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(source, 0x1p-8, &unit));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      source, argument, &slope, &bias, &exponent));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      source, LOOM_MATH_EVALUATION_UNARY_EXP2F, &exponent, &probability));
  loom_math_legalize_value_t denominator, limit, bounded, quotient, result;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      source, LOOM_MATH_EVALUATION_BINARY_ADDF, &probability, &unit,
      &denominator));
  // Cap the magnitude on the fading side so its infinity yields signed zero.
  // Unsigned ordering puts negative encodings last. Signed ordering puts
  // positive encodings last. The exponent still observes the original NaNs.
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      source, negative_scale ? 0x1.fffffep127 : -0x1.fffffep127, &limit));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_minimum_encoding(
      source, &source->input, &limit, negative_scale, &bounded));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      source, LOOM_MATH_EVALUATION_BINARY_DIVF, &bounded, &denominator,
      &quotient));
  if (loom_type_element_type(source->source_result_type) ==
      LOOM_SCALAR_TYPE_BF16) {
    // A subnormal F32 value can round to a normal BF16 value. Preserve the
    // final scaling until that conversion has rounded the result.
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_integral_scale(
        source, quotient, bias, &result));
  } else {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        source, LOOM_MATH_EVALUATION_BINARY_MULF, &quotient, &unit, &result));
  }
  // On the nonfading side the quotient can overflow before rescaling.
  // Both operands have the same sign, so unsigned encoding order selects
  // the smaller magnitude. The weighted result cannot exceed |input|.
  return loom_math_evaluation_build_minimum_encoding(
      source, &result, &source->input, false, out_value);
}

// Splitting the negative exponential preserves the product when the
// probability alone would underflow. Correct the rounded base conversion
// with a fused residual where available; otherwise reduce the natural
// exponential directly. Neither path requires a runtime branch.
static iree_status_t loom_math_legalize_build_split_sigmoid(
    loom_math_legalize_source_t* source, loom_math_legalize_value_t* argument,
    double scale, bool weighted, bool fused,
    loom_math_legalize_value_t* out_value) {
  // The half exponential becomes subnormal past |z| = 252 * ln(2).
  // For |scale| >= 2^-118 the fading tail there is already bounded by
  // (252 * ln(2)) * 2^118 * 2^-252 < 2^-126 and only decreases.
  // In binary64 the corresponding bound is
  // (2044 * ln(2)) * 2^1010 * 2^-2044 < 2^-1022.
  const bool wide =
      loom_type_element_type(source->value_type) == LOOM_SCALAR_TYPE_F64;
  const bool quarter =
      scale != 0.0 && fabs(scale) < (wide ? 0x1p-1010 : 0x1p-118);
  loom_math_legalize_value_t magnitude, rate, power, exponential;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      source, LOOM_MATH_EVALUATION_UNARY_ABSF, argument, &magnitude));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      source, (quarter ? -0.25 : -0.5) * (fused ? 1.44269504088896340736 : 1.0),
      &rate));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      source, LOOM_MATH_EVALUATION_BINARY_MULF, &magnitude, &rate, &power));
  if (fused) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
        source, LOOM_MATH_EVALUATION_UNARY_EXP2F, &power, &exponential));
  } else {
    loom_math_legalize_source_t natural = *source;
    natural.fastmath_flags = 0;
    natural.recipe_fastmath_flags = 0;
    IREE_RETURN_IF_ERROR(loom_math_exponential_nonpositive(
        &natural, power, false, &exponential));
  }
  // Four factors cover the full finite input domain for extremely small
  // authored scales, where even a half exponential may underflow first.
  loom_math_legalize_value_t half = exponential;
  if (quarter) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        source, LOOM_MATH_EVALUATION_BINARY_MULF, &exponential, &exponential,
        &half));
  }
  loom_math_legalize_value_t one, zero, denominator;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(source, 1.0, &one));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(source, 0.0, &zero));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      source, &half, &half, &one, &denominator));
  loom_math_legalize_value_t numerator_weight = weighted ? source->input : one;
  loom_math_legalize_value_t tail = weighted ? numerator_weight : exponential;
  iree_status_t status = iree_ok_status();
  for (int i = weighted ? 0 : 1;
       i < (quarter ? 4 : 2) && iree_status_is_ok(status); ++i) {
    status = loom_math_evaluation_build_binary(
        source, LOOM_MATH_EVALUATION_BINARY_MULF, &tail, &exponential, &tail);
  }
  IREE_RETURN_IF_ERROR(status);
  loom_math_legalize_value_t corrected = tail;
  if (fused) {
    // The leading error is -(magnitude + power * n * ln(2)). Rounding
    // ln(2) alone biases normal tails near -90 by more than two epsilons.
    // Keep its low part through the cancellation in the first FMA.
    const double inverse_rate = (quarter ? 4.0 : 2.0) * 0.69314718055994530942;
    const double rounding_error = (double)(float)inverse_rate - inverse_rate;
    loom_math_legalize_value_t high, low, excess, deficit, error;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(source, inverse_rate, &high));
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(source, rounding_error, &low));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_fma(source, &power, &high,
                                                        &magnitude, &excess));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
        source, LOOM_MATH_EVALUATION_UNARY_NEGF, &excess, &deficit));
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_fma(source, &power, &low, &deficit, &error));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
        source, &tail, &error, &tail, &corrected));
  }
  // Infinity*zero and the correction at infinite arguments are unselected.
  // Observe the uncorrected tail's sign to preserve the fading signed limit.
  const bool positive_tail = !weighted || scale < 0.0;
  loom_math_legalize_value_t signed_zero = zero, finite, numerator;
  if (!positive_tail) {
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(source, -0.0, &signed_zero));
  }
  loom_value_id_t nonzero_tail, nonnegative;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater(
      source, positive_tail ? &tail : &zero, positive_tail ? &zero : &tail,
      &nonzero_tail));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      source, nonzero_tail, &corrected, &signed_zero, &finite));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      source, argument, &zero, &nonnegative));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      source, nonnegative, &numerator_weight, &finite, &numerator));
  return loom_math_evaluation_build_binary(source,
                                           LOOM_MATH_EVALUATION_BINARY_DIVF,
                                           &numerator, &denominator, out_value);
}

// Source or widened weighted sigmoid. Grouped-product policies retain
// their own product ordering and native nonlinear leaves.
static iree_status_t loom_math_legalize_build_weighted_sigmoid(
    loom_target_math_op_t math_op, loom_math_legalize_source_t* source,
    double authored_scale, loom_math_legalize_value_t* out_value) {
  const loom_scalar_type_t element =
      loom_type_element_type(source->source_result_type);
  const bool wide = element == LOOM_SCALAR_TYPE_F64;
  const bool direct =
      !wide && (element != LOOM_SCALAR_TYPE_F32 ||
                (source->fastmath_flags & LOOM_TARGET_MATH_FASTMATH_FLAG_AFN));
  // Finite inputs may overflow the cubic or exponential, and unselected
  // products may be NaN. Reassociation would recombine split exponentials.
  source->fastmath_flags &= ~(LOOM_TARGET_MATH_FASTMATH_FLAG_REASSOC |
                              LOOM_TARGET_MATH_FASTMATH_FLAG_NINF |
                              LOOM_TARGET_MATH_FASTMATH_FLAG_NNAN);
  loom_math_legalize_value_t argument = source->input;
  double scale = 1.0;
  if (math_op == LOOM_TARGET_MATH_OP_GELUF_LOGISTIC) {
    scale = wide ? authored_scale : (float)authored_scale;
    loom_math_legalize_value_t factor;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(source, scale, &factor));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        source, LOOM_MATH_EVALUATION_BINARY_MULF, &source->input, &factor,
        &argument));
  } else if (math_op == LOOM_TARGET_MATH_OP_GELUF_TANH) {
    loom_math_legalize_value_t cubic, slope, linear, quadratic, cube, sum;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(source, 0.044715, &cubic));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
        source, 1.59576912160573071176, &slope));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        source, LOOM_MATH_EVALUATION_BINARY_MULF, &source->input, &cubic,
        &linear));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        source, LOOM_MATH_EVALUATION_BINARY_MULF, &linear, &source->input,
        &quadratic));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        source, LOOM_MATH_EVALUATION_BINARY_MULF, &quadratic, &source->input,
        &cube));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        source, LOOM_MATH_EVALUATION_BINARY_ADDF, &cube, &source->input, &sum));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        source, LOOM_MATH_EVALUATION_BINARY_MULF, &sum, &slope, &argument));
  }
  if (direct && isfinite(scale) && fabs(scale) >= 1.0) {
    return loom_math_legalize_build_shifted_sigmoid(source, &argument,
                                                    scale < 0.0, out_value);
  }
  const bool fused = !wide && loom_rewriter_prefers_fma(
                                  source->rewriter, source->value_type,
                                  LOOM_TARGET_MATH_FASTMATH_FLAG_CONTRACT);
  return loom_math_legalize_build_split_sigmoid(source, &argument, scale, true,
                                                fused, out_value);
}

static iree_status_t loom_math_legalize_build_silu_logistic(
    loom_builder_t* builder, loom_math_legalize_source_t* source,
    loom_math_legalize_value_t* out_value) {
  if (source->descriptor.kind != LOOM_TARGET_MATH_EVALUATION_GROUPED_PRODUCT) {
    return loom_math_legalize_build_weighted_sigmoid(LOOM_TARGET_MATH_OP_SILUF,
                                                     source, 1.0, out_value);
  }
  loom_math_legalize_value_t logistic = loom_math_evaluation_value_invalid();
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_unary(
      builder, source, LOOM_MATH_EVALUATION_UNARY_LOGISTICF, &source->input,
      &logistic));
  return loom_math_legalize_build_binary(builder, source,
                                         LOOM_MATH_EVALUATION_BINARY_MULF,
                                         &source->input, &logistic, out_value);
}

// In binary32, t = exp(-abs(x)) lies in [0, 1]. Fit (log1p(t) - t) / t^2
// at the nine Chebyshev roots on that interval. The relative interpolation
// error in log1p(t) is below 3e-8 before rounding. Factor out t to preserve
// the negative tail without squaring a normal t into the subnormal range.
static iree_status_t loom_math_legalize_build_softplus_tail(
    loom_math_legalize_source_t* source, loom_math_legalize_value_t* t,
    loom_math_legalize_value_t* out_value) {
  static const double kBinary32[] = {
      1.0,           -0x1.fffffep-2, 0x1.55540cp-2, -0x1.ffb95cp-3,
      0x1.969cb2p-3, -0x1.448ee2p-3, 0x1.d992bcp-4, -0x1.11708cp-4,
      0x1.9d455ap-6, -0x1.24b298p-8,
  };
  const bool wide =
      loom_type_element_type(source->value_type) == LOOM_SCALAR_TYPE_F64;
  loom_math_legalize_value_t linear = *t, factor;
  if (wide) {
    // u = t/(1 + t/2) gives log1p(t) = 2*atanh(u/2). The bounded
    // atanh polynomial halves the degree at the cost of one division.
    loom_math_legalize_value_t one, half, denominator;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(source, 1.0, &one));
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(source, 0.5, &half));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
        source, t, &half, &one, &denominator));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        source, LOOM_MATH_EVALUATION_BINARY_DIVF, t, &denominator, &linear));
    // Keep u^2 normal throughout the polynomial. At u >= 2^-27 the
    // increment rounds away. Below that, the factor rounds to exactly one
    // either way and the final multiply still uses the original u.
    loom_math_legalize_value_t increment, bounded, square, correction;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(source, 0x1p-81, &increment));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        source, LOOM_MATH_EVALUATION_BINARY_ADDF, &linear, &increment,
        &bounded));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        source, LOOM_MATH_EVALUATION_BINARY_MULF, &bounded, &bounded, &square));
    IREE_RETURN_IF_ERROR(
        loom_math_build_atanh_correction(source, &square, &correction));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
        source, &correction, &square, &one, &factor));
  } else {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
        source, t, kBinary32, IREE_ARRAYSIZE(kBinary32), &factor));
  }
  return loom_math_evaluation_build_binary(
      source, LOOM_MATH_EVALUATION_BINARY_MULF, &linear, &factor, out_value);
}

// One nonpositive exponential serves both signs. This prevents overflow
// at negative logistic inputs and cancellation at negative softplus inputs.
static iree_status_t loom_math_legalize_build_activation(
    loom_math_legalize_source_t* source, loom_target_math_op_t math_op,
    bool native_exp2, loom_math_legalize_value_t* out_value) {
  const bool direct_exp2 =
      native_exp2 &&
      ((source->fastmath_flags & LOOM_TARGET_MATH_FASTMATH_FLAG_AFN) ||
       loom_type_element_type(source->source_result_type) !=
           LOOM_SCALAR_TYPE_F32);
  if (direct_exp2 && math_op == LOOM_TARGET_MATH_OP_LOGISTICF) {
    return loom_math_legalize_build_logistic_exp2(source, 1.0, out_value);
  }
  // Reassociation would erase the reduction. Even finite inputs can
  // overflow the direct base conversion.
  source->fastmath_flags = 0;
  // A unit numerator reuses the weighted sigmoid's fused correction.
  if (native_exp2 && math_op == LOOM_TARGET_MATH_OP_LOGISTICF &&
      loom_rewriter_prefers_fma(source->rewriter, source->value_type,
                                LOOM_TARGET_MATH_FASTMATH_FLAG_CONTRACT)) {
    return loom_math_legalize_build_split_sigmoid(source, &source->input, 1.0f,
                                                  false, true, out_value);
  }
  loom_math_legalize_value_t zero, magnitude, t;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(source, 0.0, &zero));
  loom_value_id_t nonnegative;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      source, &source->input, &zero, &nonnegative));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      source, LOOM_MATH_EVALUATION_UNARY_ABSF, &source->input, &magnitude));
  if (direct_exp2) {
    loom_math_legalize_value_t slope, exponent;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
        source, -1.44269504088896340736, &slope));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        source, LOOM_MATH_EVALUATION_BINARY_MULF, &magnitude, &slope,
        &exponent));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
        source, LOOM_MATH_EVALUATION_UNARY_EXP2F, &exponent, &t));
  } else {
    loom_math_legalize_value_t negative;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
        source, LOOM_MATH_EVALUATION_UNARY_NEGF, &magnitude, &negative));
    IREE_RETURN_IF_ERROR(
        loom_math_exponential_nonpositive(source, negative, native_exp2, &t));
  }
  if (math_op == LOOM_TARGET_MATH_OP_LOGISTICF) {
    loom_math_legalize_value_t one, numerator, denominator;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(source, 1.0, &one));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        source, nonnegative, &one, &t, &numerator));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        source, LOOM_MATH_EVALUATION_BINARY_ADDF, &one, &t, &denominator));
    return loom_math_evaluation_build_binary(
        source, LOOM_MATH_EVALUATION_BINARY_DIVF, &numerator, &denominator,
        out_value);
  }
  loom_math_legalize_value_t positive, tail;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      source, nonnegative, &source->input, &zero, &positive));
  IREE_RETURN_IF_ERROR(
      loom_math_legalize_build_softplus_tail(source, &t, &tail));
  return loom_math_evaluation_build_binary(
      source, LOOM_MATH_EVALUATION_BINARY_ADDF, &positive, &tail, out_value);
}

static iree_status_t loom_math_legalize_build_gelu_tanh(
    loom_builder_t* builder, loom_math_legalize_source_t* source,
    loom_math_legalize_value_t* out_value) {
  if (source->descriptor.kind != LOOM_TARGET_MATH_EVALUATION_GROUPED_PRODUCT) {
    return loom_math_legalize_build_weighted_sigmoid(
        LOOM_TARGET_MATH_OP_GELUF_TANH, source, 1.0, out_value);
  }
  loom_math_legalize_value_t half = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t one = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t cubic_coefficient =
      loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t sqrt_2_over_pi =
      loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t input_squared =
      loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t input_cubed = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t cubic_term = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t inner_sum = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t scaled = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t tangent = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t one_plus_tanh =
      loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t half_input = loom_math_evaluation_value_invalid();
  IREE_RETURN_IF_ERROR(
      loom_math_legalize_build_constant(builder, source, 0.5, &half));
  IREE_RETURN_IF_ERROR(
      loom_math_legalize_build_constant(builder, source, 1.0, &one));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_constant(
      builder, source, 0.044715, &cubic_coefficient));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_constant(
      builder, source, 0.79788456080286535588, &sqrt_2_over_pi));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_binary(
      builder, source, LOOM_MATH_EVALUATION_BINARY_MULF, &source->input,
      &source->input, &input_squared));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_binary(
      builder, source, LOOM_MATH_EVALUATION_BINARY_MULF, &input_squared,
      &source->input, &input_cubed));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_binary(
      builder, source, LOOM_MATH_EVALUATION_BINARY_MULF, &cubic_coefficient,
      &input_cubed, &cubic_term));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_binary(
      builder, source, LOOM_MATH_EVALUATION_BINARY_ADDF, &source->input,
      &cubic_term, &inner_sum));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_binary(
      builder, source, LOOM_MATH_EVALUATION_BINARY_MULF, &sqrt_2_over_pi,
      &inner_sum, &scaled));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_unary(
      builder, source, LOOM_MATH_EVALUATION_UNARY_TANHF, &scaled, &tangent));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_binary(
      builder, source, LOOM_MATH_EVALUATION_BINARY_ADDF, &one, &tangent,
      &one_plus_tanh));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_binary(
      builder, source, LOOM_MATH_EVALUATION_BINARY_MULF, &half, &source->input,
      &half_input));
  return loom_math_legalize_build_binary(
      builder, source, LOOM_MATH_EVALUATION_BINARY_MULF, &half_input,
      &one_plus_tanh, out_value);
}

typedef struct loom_math_legalize_widen_source_t {
  // Source result type preserved by the replacement expression.
  loom_type_t result_type;
  // Intermediate f32 scalar or vector type used for evaluation.
  loom_type_t widened_type;
  // Source location copied to replacement ops.
  loom_location_id_t location;
  // Builds the source-domain extension to f32.
  loom_math_legalize_cast_build_fn_t extf_build;
  // Builds the source-domain truncation from f32.
  loom_math_legalize_cast_build_fn_t fptrunc_build;
} loom_math_legalize_widen_source_t;

// Nearest-even and nearest-away differ only at ties rounded toward zero.
// For finite x the residual x - nearest is exact. A residual of 0.5 with
// the sign of x identifies those ties, where x + residual is the other
// integer. All other lanes keep nearest, including signed zeros, infinities
// and NaNs. No addition to a neighbor of a tie can change its rounding.
static iree_status_t loom_math_legalize_build_round_away(
    loom_math_legalize_source_t* source,
    loom_math_legalize_value_t* out_value) {
  loom_math_legalize_value_t nearest = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t residual = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t half = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t signed_half = loom_math_evaluation_value_invalid();
  loom_value_id_t tie_toward_zero = LOOM_VALUE_ID_INVALID;
  loom_math_legalize_value_t corrected = loom_math_evaluation_value_invalid();
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      source, LOOM_MATH_EVALUATION_UNARY_ROUNDEVENF, &source->input, &nearest));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      source, LOOM_MATH_EVALUATION_BINARY_SUBF, &source->input, &nearest,
      &residual));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(source, 0.5, &half));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      source, LOOM_MATH_EVALUATION_BINARY_COPYSIGNF, &half, &source->input,
      &signed_half));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_equal(
      source, &residual, &signed_half, &tie_toward_zero));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      source, LOOM_MATH_EVALUATION_BINARY_ADDF, &source->input, &residual,
      &corrected));
  return loom_math_evaluation_build_select(source, tie_toward_zero, &corrected,
                                           &nearest, out_value);
}

static void loom_math_legalize_widen_source_initialize(
    const loom_math_legalize_recipe_context_t* context, const loom_op_t* op,
    loom_math_legalize_widen_source_t* out_source) {
  *out_source = (loom_math_legalize_widen_source_t){
      .result_type =
          loom_module_value_type(context->module, loom_op_results(op)[0]),
      .location = op->location,
  };
  out_source->widened_type = loom_math_evaluation_type_with_element(
      out_source->result_type,
      context->decision.recipe == LOOM_TARGET_MATH_RECIPE_WIDEN_F64_ROUND
          ? LOOM_SCALAR_TYPE_F64
          : LOOM_SCALAR_TYPE_F32);
  if (loom_type_is_scalar(out_source->result_type)) {
    out_source->extf_build = loom_scalar_extf_build;
    out_source->fptrunc_build = loom_scalar_fptrunc_build;
  } else {
    out_source->extf_build = loom_vector_extf_build;
    out_source->fptrunc_build = loom_vector_fptrunc_build;
  }
}

// Projects through an exact extension already present on a recipe operand.
// The widening recipe owns the replacement expression and should present the
// original source type to target legalization instead of retaining an
// incidental intermediate representation selected by source IR.
static void loom_math_legalize_project_exact_float_extension(
    const loom_module_t* module, loom_value_id_t* value,
    loom_type_t* value_type) {
  const loom_value_t* input_value = loom_module_value(module, *value);
  if (loom_value_is_block_arg(input_value)) {
    return;
  }
  const loom_op_t* input_op = loom_value_def_op(input_value);
  if (input_op == NULL) {
    return;
  }
  if (input_op->instance_flags != 0) {
    return;
  }

  if (loom_type_is_scalar(*value_type) && loom_scalar_extf_isa(input_op)) {
    *value = loom_scalar_extf_input(input_op);
    *value_type = loom_module_value_type(module, *value);
  } else if (loom_type_is_vector(*value_type) &&
             loom_vector_extf_isa(input_op)) {
    *value = loom_vector_extf_input(input_op);
    *value_type = loom_module_value_type(module, *value);
  }
}

// Widens one recipe operand directly from its exact source representation.
// Uniform vectors retain their scalar representation so the target sees one
// scalar conversion followed by a splat instead of a lane-wise conversion.
static iree_status_t loom_math_legalize_build_widen_operand(
    loom_builder_t* builder, const loom_math_legalize_recipe_context_t* context,
    const loom_math_legalize_widen_source_t* source, loom_value_id_t input,
    loom_value_id_t* out_value) {
  loom_type_t input_type = source->result_type;
  const loom_value_t* input_value = loom_module_value(context->module, input);
  const loom_op_t* input_op = loom_value_is_block_arg(input_value)
                                  ? NULL
                                  : loom_value_def_op(input_value);
  if (loom_type_is_vector(input_type) && input_op != NULL &&
      loom_vector_splat_isa(input_op)) {
    loom_value_id_t scalar = loom_vector_splat_scalar(input_op);
    loom_type_t scalar_type = loom_module_value_type(context->module, scalar);
    loom_math_legalize_project_exact_float_extension(context->module, &scalar,
                                                     &scalar_type);

    loom_op_t* widened_scalar_op = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_extf_build(
        builder, /*instance_flags=*/0, scalar, scalar_type,
        loom_type_scalar(loom_type_element_type(source->widened_type)),
        source->location, &widened_scalar_op));
    loom_op_t* splat_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_splat_build(
        builder, loom_scalar_extf_result(widened_scalar_op),
        source->widened_type, source->location, &splat_op));
    *out_value = loom_vector_splat_result(splat_op);
    return iree_ok_status();
  }

  loom_math_legalize_project_exact_float_extension(context->module, &input,
                                                   &input_type);
  return loom_math_legalize_build_cast(builder, source->extf_build, input,
                                       input_type, source->widened_type,
                                       source->location, out_value);
}

// Target policy selects unary/binary operations whose wider evaluation followed
// by source-format rounding matches their narrow semantics. Rebuild the same
// operation with widened operands/results while retaining every semantic
// attribute, including GELU's variant and F64-authored scale. The scale is not
// narrowed to the source format before the selected-width operation consumes
// it.
static iree_status_t loom_math_legalize_build_widen_round(
    loom_builder_t* builder, const loom_math_legalize_recipe_context_t* context,
    const loom_op_t* op, loom_value_id_t* out_value) {
  loom_math_legalize_widen_source_t source;
  loom_math_legalize_widen_source_initialize(context, op, &source);

  loom_value_id_t wide_operands[2];
  IREE_ASSERT_LE(op->operand_count, IREE_ARRAYSIZE(wide_operands));
  iree_status_t status = iree_ok_status();
  for (uint16_t i = 0; i < op->operand_count && iree_status_is_ok(status);
       ++i) {
    status = loom_math_legalize_build_widen_operand(
        builder, context, &source, loom_op_const_operands(op)[i],
        &wide_operands[i]);
  }
  IREE_RETURN_IF_ERROR(status);

  if (context->decision.recipe == LOOM_TARGET_MATH_RECIPE_FP8_QUOTIENT_F32 ||
      context->decision.recipe ==
          LOOM_TARGET_MATH_RECIPE_FP8_FINITE_ARITHMETIC) {
    return loom_math_build_fp8_arithmetic(builder, op, &context->query,
                                          context->decision.recipe,
                                          wide_operands, out_value);
  }

  loom_op_t* wide_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_builder_allocate_op(builder, op->kind, op->operand_count, 1, 0, 0,
                               op->attribute_count, source.location, &wide_op));
  wide_op->instance_flags =
      op->instance_flags | context->decision.recipe_fastmath_flags;
  memcpy(loom_op_operands(wide_op), wide_operands,
         op->operand_count * sizeof(wide_operands[0]));
  memcpy(loom_op_attrs(wide_op), loom_op_const_attrs(op),
         op->attribute_count * sizeof(loom_attribute_t));
  IREE_RETURN_IF_ERROR(loom_builder_define_result(builder, source.widened_type,
                                                  loom_op_results(wide_op)));
  IREE_RETURN_IF_ERROR(loom_builder_finalize_op(builder, wide_op));

  return loom_math_legalize_build_cast(
      builder, source.fptrunc_build, loom_op_results(wide_op)[0],
      source.widened_type, source.result_type, source.location, out_value);
}

static iree_status_t loom_math_legalize_build_gelu_logistic(
    loom_builder_t* builder, loom_math_legalize_source_t* source,
    const loom_op_t* op, loom_math_legalize_value_t* out_value) {
  if (source->descriptor.kind != LOOM_TARGET_MATH_EVALUATION_GROUPED_PRODUCT) {
    return loom_math_legalize_build_weighted_sigmoid(
        LOOM_TARGET_MATH_OP_GELUF_LOGISTIC, source,
        loom_math_legalize_gelu_logistic_scale(op), out_value);
  }
  loom_math_legalize_value_t scale = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t scaled = loom_math_evaluation_value_invalid();
  loom_math_legalize_value_t logistic = loom_math_evaluation_value_invalid();
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_constant(
      builder, source, loom_math_legalize_gelu_logistic_scale(op), &scale));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_binary(
      builder, source, LOOM_MATH_EVALUATION_BINARY_MULF, &scale, &source->input,
      &scaled));
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_unary(
      builder, source, LOOM_MATH_EVALUATION_UNARY_LOGISTICF, &scaled,
      &logistic));
  return loom_math_legalize_build_binary(builder, source,
                                         LOOM_MATH_EVALUATION_BINARY_MULF,
                                         &source->input, &logistic, out_value);
}

iree_status_t loom_math_legalize_build_evaluated_recipe(
    const loom_math_legalize_recipe_context_t* context, loom_op_t* op,
    loom_rewriter_t* rewriter, loom_math_legalize_source_t* source,
    loom_math_legalize_value_t* out_value) {
  switch (context->decision.recipe) {
    case LOOM_TARGET_MATH_RECIPE_MUL_FMA: {
      // Under round-to-nearest, -0 leaves either sign of a zero product
      // intact. Required fusion also rounds subnormal products just once.
      loom_math_legalize_value_t addend;
      IREE_RETURN_IF_ERROR(
          loom_math_evaluation_build_constant(source, -0.0, &addend));
      return loom_math_evaluation_build_fma(
          source, &source->input, &source->secondary_input, &addend, out_value);
    }
    case LOOM_TARGET_MATH_RECIPE_FIXED_POWER:
      return loom_math_build_fixed_power(
          source, context->power_degree,
          loom_rewriter_float_element_facts(rewriter, source->source_input,
                                            source->value_type),
          out_value);
    case LOOM_TARGET_MATH_RECIPE_GRADUAL_EXP2_F32:
      return loom_math_build_gradual_exp2_f32(
          source,
          loom_rewriter_float_element_facts(rewriter, source->input.accumulator,
                                            source->value_type),
          out_value);
    case LOOM_TARGET_MATH_RECIPE_CUBE_ROOT:
    case LOOM_TARGET_MATH_RECIPE_CUBE_ROOT_LOG2_EXP2_F32:
      return loom_math_build_cube_root(context->decision.recipe, source,
                                       out_value);
    case LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_EXPONENTIAL:
      return loom_math_build_exponential(context->query.math_op, source,
                                         out_value);
    case LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_LOGARITHM:
      return loom_math_build_logarithm(
          context->query.math_op, source,
          loom_math_legalize_proves_positive_normal_finite(
              source->rewriter, source->source_result_type,
              source->source_input),
          out_value);
    case LOOM_TARGET_MATH_RECIPE_PRESERVE_TRIGONOMETRIC_ZEROS:
      return loom_math_build_preserved_trigonometric(
          context->query.math_op, op->kind, source, out_value);
    case LOOM_TARGET_MATH_RECIPE_INVERSE_HYPERBOLIC_F32:
      return loom_math_build_inverse_hyperbolic(context->query.math_op, source,
                                                out_value);
    case LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_HYPERBOLIC:
      // Each residual has deliberate rounding points. Individual
      // multiply-add steps in the recipe admit contraction.
      source->fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_NONE;
      if (context->query.math_op == LOOM_TARGET_MATH_OP_TANHF) {
        return loom_math_build_reduced_tanh(source, out_value);
      }
      return loom_math_build_reduced_inverse_hyperbolic(context->query.math_op,
                                                        source, out_value);
    case LOOM_TARGET_MATH_RECIPE_INVERSE_TRIGONOMETRY:
      return loom_math_build_inverse_trigonometry(context->query.math_op,
                                                  source, out_value);
    case LOOM_TARGET_MATH_RECIPE_FIXED_RADIANS_F32:
    case LOOM_TARGET_MATH_RECIPE_FIXED_TURNS_F32:
      return loom_math_build_fixed_trigonometry(context->query.math_op, source,
                                                out_value);
    case LOOM_TARGET_MATH_RECIPE_FOLDED_TURNS:
      return loom_math_build_folded_turns(context->query.math_op, source,
                                          out_value);
    case LOOM_TARGET_MATH_RECIPE_TRIGONOMETRIC_F32:
      return loom_math_build_trigonometric(context->query.math_op, source,
                                           out_value);
    case LOOM_TARGET_MATH_RECIPE_EXP_EXP2_F32:
      return loom_math_legalize_build_exp_exp2(&rewriter->builder, source,
                                               out_value);
    case LOOM_TARGET_MATH_RECIPE_LOG_LOG2_F32:
      return loom_math_legalize_build_log_log2(&rewriter->builder, source,
                                               out_value);
    case LOOM_TARGET_MATH_RECIPE_TANH_RATIONAL_F32:
      return loom_math_legalize_build_tanh_rational(source, out_value);
    case LOOM_TARGET_MATH_RECIPE_TANH_LOGISTIC_F32:
      return loom_math_legalize_build_tanh_logistic(source, out_value);
    case LOOM_TARGET_MATH_RECIPE_LOGISTIC_TANH_F32:
      return loom_math_legalize_build_logistic_tanh(&rewriter->builder, source,
                                                    out_value);
    case LOOM_TARGET_MATH_RECIPE_POW_LOG2_EXP2_F32:
    case LOOM_TARGET_MATH_RECIPE_EXTENDED_POWER:
      return loom_math_legalize_build_power(
          source,
          context->decision.recipe == LOOM_TARGET_MATH_RECIPE_POW_LOG2_EXP2_F32,
          out_value);
    case LOOM_TARGET_MATH_RECIPE_ROUND_AWAY:
      return loom_math_legalize_build_round_away(source, out_value);
    case LOOM_TARGET_MATH_RECIPE_SIN_TURNS_F32:
      return loom_math_legalize_build_native_turns(
          source, context->query.math_op, LOOM_MATH_EVALUATION_UNARY_SINTURNSF,
          out_value);
    case LOOM_TARGET_MATH_RECIPE_COS_TURNS_F32:
      return loom_math_legalize_build_native_turns(
          source, context->query.math_op, LOOM_MATH_EVALUATION_UNARY_COSTURNSF,
          out_value);
    case LOOM_TARGET_MATH_RECIPE_ERF:
    case LOOM_TARGET_MATH_RECIPE_SCALED_ERFC:
      return loom_math_build_error_function(context->query.math_op, source,
                                            out_value);
    case LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_ACTIVATION: {
      const loom_target_math_op_t math_op = context->query.math_op;
      if (source->descriptor.kind ==
          LOOM_TARGET_MATH_EVALUATION_CALLABLE_PACKET) {
        return loom_math_build_activation_packet(
            source, math_op != LOOM_TARGET_MATH_OP_SOFTPLUSF, out_value);
      }
      if (math_op == LOOM_TARGET_MATH_OP_LOGISTICF ||
          math_op == LOOM_TARGET_MATH_OP_SOFTPLUSF) {
        return loom_math_legalize_build_activation(source, math_op, false,
                                                   out_value);
      }
      const double scale = math_op == LOOM_TARGET_MATH_OP_GELUF_LOGISTIC
                               ? loom_math_legalize_gelu_logistic_scale(op)
                               : 1.0;
      return loom_math_legalize_build_weighted_sigmoid(math_op, source, scale,
                                                       out_value);
    }
    case LOOM_TARGET_MATH_RECIPE_LOGISTIC_EXP2_F32:
    case LOOM_TARGET_MATH_RECIPE_SOFTPLUS_EXP2_F32:
      return loom_math_legalize_build_activation(source, context->query.math_op,
                                                 true, out_value);
    case LOOM_TARGET_MATH_RECIPE_SILU_LOGISTIC_F32:
      return loom_math_legalize_build_silu_logistic(&rewriter->builder, source,
                                                    out_value);
    case LOOM_TARGET_MATH_RECIPE_GELU_TANH_F32:
      return loom_math_legalize_build_gelu_tanh(&rewriter->builder, source,
                                                out_value);
    case LOOM_TARGET_MATH_RECIPE_GELU_LOGISTIC_F32:
      return loom_math_legalize_build_gelu_logistic(&rewriter->builder, source,
                                                    op, out_value);
    case LOOM_TARGET_MATH_RECIPE_RSQRT_SQRT_DIV:
      return loom_math_legalize_build_rsqrt_sqrt_div(&rewriter->builder, source,
                                                     out_value);
    case LOOM_TARGET_MATH_RECIPE_RSQRT_NEWTON_ONE:
      return loom_math_legalize_build_rsqrt_newton(&rewriter->builder, source,
                                                   1, out_value);
    case LOOM_TARGET_MATH_RECIPE_RSQRT_NEWTON_TWO:
      return loom_math_legalize_build_rsqrt_newton(&rewriter->builder, source,
                                                   2, out_value);
    case LOOM_TARGET_MATH_RECIPE_APPROXIMATE_EXP2_F32:
      return loom_math_approximate_f32_build(
          source, LOOM_MATH_APPROXIMATE_F32_OP_EXP2, out_value);
    case LOOM_TARGET_MATH_RECIPE_APPROXIMATE_SIN_TURNS_F32:
      return loom_math_approximate_f32_build(
          source, LOOM_MATH_APPROXIMATE_F32_OP_SIN_TURNS, out_value);
    case LOOM_TARGET_MATH_RECIPE_APPROXIMATE_COS_TURNS_F32:
      return loom_math_approximate_f32_build(
          source, LOOM_MATH_APPROXIMATE_F32_OP_COS_TURNS, out_value);
    case LOOM_TARGET_MATH_RECIPE_ROUND_INTEGRAL:
    case LOOM_TARGET_MATH_RECIPE_ROUND_INTEGRAL_U32:
    case LOOM_TARGET_MATH_RECIPE_REMAINDER_U32:
    case LOOM_TARGET_MATH_RECIPE_REMAINDER_U64:
    case LOOM_TARGET_MATH_RECIPE_FP8_QUOTIENT_F32:
    case LOOM_TARGET_MATH_RECIPE_FP8_FINITE_ARITHMETIC:
    case LOOM_TARGET_MATH_RECIPE_RESTORING_DIV_F32:
    case LOOM_TARGET_MATH_RECIPE_RESTORING_SQRT_F32:
    case LOOM_TARGET_MATH_RECIPE_REDUCED_RADIANS:
    case LOOM_TARGET_MATH_RECIPE_WIDEN_F64_ROUND:
    case LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND:
      IREE_ASSERT_UNREACHABLE("recipe is not elementwise math legalization");
      IREE_BUILTIN_UNREACHABLE();
    case LOOM_TARGET_MATH_RECIPE_UNKNOWN:
      break;
  }
  IREE_ASSERT_UNREACHABLE("unknown math recipe");
  IREE_BUILTIN_UNREACHABLE();
}

static iree_status_t loom_math_legalize_evaluate(
    const loom_math_legalize_recipe_context_t* context, loom_op_t* op,
    loom_rewriter_t* rewriter, const loom_value_id_t* operands,
    loom_type_t type, loom_value_id_t* out_value) {
  loom_math_legalize_source_t source;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_initialize(
      rewriter, op, operands, type, context->query.fastmath_flags,
      &context->decision, context->matrix, &source));
  loom_math_legalize_value_t value = loom_math_evaluation_value_invalid();
  if (source.descriptor.kind == LOOM_TARGET_MATH_EVALUATION_CALLABLE_PACKET) {
    loom_value_id_t inputs[] = {source.input.accumulator,
                                source.secondary_input.accumulator};
    uint16_t arity = op->operand_count;
    if (loom_math_is_sigmoid_packet(context->decision.recipe,
                                    context->query.math_op)) {
      const float scale =
          context->query.math_op == LOOM_TARGET_MATH_OP_GELUF_LOGISTIC
              ? (float)loom_math_legalize_gelu_logistic_scale(op)
              : 1.0f;
      IREE_RETURN_IF_ERROR(loom_math_prepare_sigmoid_packet(
          &source, context->query.math_op, scale, inputs));
      arity = 2;
    }
    IREE_RETURN_IF_ERROR(loom_math_evaluation_call(
        &source, context->packet_function, inputs, arity, &value));
  } else {
    IREE_RETURN_IF_ERROR(loom_math_legalize_build_evaluated_recipe(
        context, op, rewriter, &source, &value));
  }
  return loom_math_evaluation_export(&source, &value, out_value);
}

static iree_status_t loom_math_legalize_evaluate_flat(
    const loom_math_legalize_recipe_context_t* context, loom_op_t* op,
    loom_rewriter_t* rewriter, const loom_value_id_t* operands,
    loom_type_t type, uint32_t count, uint32_t width, bool power_of_two,
    loom_value_id_t* out_value) {
  const bool fixed =
      loom_math_evaluation_has_fixed_width(context->decision.evaluation.kind);
  if (!width || (count <= width &&
                 (!power_of_two || iree_is_power_of_two_uint64(count)))) {
    return loom_math_legalize_evaluate(context, op, rewriter, operands, type,
                                       out_value);
  }
  const uint32_t needed = loom_math_packet_count(count, width, power_of_two);
  if (!fixed && needed > LOOM_VECTOR_PACKET_STATIC_OP_LIMIT) {
    return loom_math_legalize_evaluate(context, op, rewriter, operands, type,
                                       out_value);
  }

  // All packets share the authored permissions, degree and conversion mode.
  // Slice the existing SSA inputs without replaying any memory observation.
  loom_builder_t* builder = &rewriter->builder;
  loom_value_id_t small[LOOM_VECTOR_PACKET_STATIC_OP_LIMIT];
  loom_value_id_t* packets = small;
  if (needed > IREE_ARRAYSIZE(small)) {
    // A fixed-width evaluation cannot use the source-shaped fallback.
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        rewriter->arena, needed, sizeof(*packets), (void**)&packets));
  }
  uint32_t packet_count = 0;
  for (uint32_t base = 0; base < count;) {
    const uint32_t size =
        loom_math_packet_size(count - base, width, power_of_two);
    const loom_type_t packet = loom_vector_packet_type(type, size);
    const bool scalar = size == 1 && !fixed;
    const loom_type_t domain =
        scalar ? loom_type_scalar(context->query.element_type) : packet;
    loom_value_id_t inputs[2];
    IREE_RETURN_IF_ERROR(
        loom_math_packet_operands(builder, op, operands, domain, base, inputs));
    loom_value_id_t result;
    IREE_RETURN_IF_ERROR(loom_math_legalize_evaluate(context, op, rewriter,
                                                     inputs, domain, &result));
    if (scalar) {
      loom_op_t* splat = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_splat_build(builder, result, packet,
                                                   op->location, &splat));
      result = loom_vector_splat_result(splat);
    }
    packets[packet_count++] = result;
    base += size;
  }
  return loom_math_packet_concat(builder, op, type, packet_count, packets,
                                 out_value);
}

iree_status_t loom_math_legalize_evaluate_shaped(
    const loom_math_legalize_recipe_context_t* context, loom_op_t* op,
    loom_rewriter_t* rewriter, uint32_t count, uint32_t width,
    bool power_of_two, loom_value_id_t* out_value) {
  const loom_type_t type = context->query.value_type;
  const loom_value_id_t* operands = loom_op_const_operands(op);
  if (loom_type_rank(type) <= 1) {
    return loom_math_legalize_evaluate_flat(context, op, rewriter, operands,
                                            type, count, width, power_of_two,
                                            out_value);
  }

  // Ordinary shaped vectors have row-major lane order. Only the arithmetic
  // uses the flat type. The original coordinates of all observers survive.
  const loom_type_t flat_type = loom_vector_packet_type(type, count);
  loom_value_id_t inputs[2];
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_reshape(&rewriter->builder, operands[i], type,
                                     flat_type, op->location, &inputs[i]));
  }
  loom_value_id_t flat_result;
  IREE_RETURN_IF_ERROR(loom_math_legalize_evaluate_flat(
      context, op, rewriter, inputs, flat_type, count, width, power_of_two,
      &flat_result));
  return loom_math_evaluation_reshape(&rewriter->builder, flat_result,
                                      flat_type, type, op->location, out_value);
}

// Range reduction and classification mix floating, integer, and mask lanes.
// Partition those recipes before expansion so a missing short mask carrier or
// a scalar-only conversion cannot discard a legal full-width prefix.
static iree_status_t loom_math_legalize_evaluate_packets(
    const loom_math_legalize_recipe_context_t* context, loom_op_t* op,
    loom_rewriter_t* rewriter, loom_value_id_t* out_value) {
  const loom_target_math_policy_t* policy = rewriter->math_policy;
  const loom_target_math_evaluation_t evaluation = context->decision.evaluation;
  const loom_type_t type = context->query.value_type;
  if (evaluation.kind == LOOM_TARGET_MATH_EVALUATION_GROUPED_PRODUCT &&
      loom_type_is_vector(type)) {
    // The grouped-product policy selects a static extent. Split the SSA
    // value directly when its memory consumer cannot stream the packets.
    uint64_t count;
    loom_type_static_element_count(type, &count);
    return loom_math_legalize_evaluate_shaped(
        context, op, rewriter, (uint32_t)count, evaluation.packet_lane_count,
        false, out_value);
  }
  const bool widened = evaluation.kind == LOOM_TARGET_MATH_EVALUATION_WIDENED;
  const loom_scalar_type_t accumulator =
      widened ? evaluation.accumulator_element_type
              : context->query.element_type;
  const loom_target_math_capture_t capture =
      op->operand_count == 2 ? policy->binary_capture : policy->unary_capture;
  const uint32_t capture_limit =
      widened ? capture.widened_lanes : capture.source_lanes;
  uint32_t width =
      capture_limit                         ? evaluation.packet_lane_count
      : accumulator == LOOM_SCALAR_TYPE_F32 ? policy->f32_recipe_lanes
      : accumulator == LOOM_SCALAR_TYPE_F64 ? policy->f64_recipe_lanes
                                            : 0;
  const bool power_of_two =
      policy->recipe_shape == LOOM_TARGET_MATH_RECIPE_SHAPE_POWER_OF_TWO;
  const loom_value_id_t* operands = loom_op_const_operands(op);
  uint64_t count = 0;
  if (policy->recipe_shape == LOOM_TARGET_MATH_RECIPE_SHAPE_SOURCE ||
      !loom_type_is_vector(type) || (!width && loom_type_rank(type) == 1) ||
      context->matrix || type.encoding_id ||
      !loom_type_static_element_count(type, &count) || !count ||
      count > UINT32_MAX) {
    return loom_math_legalize_evaluate(context, op, rewriter, operands, type,
                                       out_value);
  }
  // A scalarized target bounds the arithmetic of selected recipes while
  // their inputs are captured in registers. An oversized flat vector can
  // stream through its store. Across a reshape, a static store consumes
  // one slice and one transfer per packet. Preserve loops beyond that budget.
  if (capture_limit) {
    const uint32_t limit =
        loom_type_rank(type) == 1
            ? capture_limit
            : width * (LOOM_VECTOR_PACKET_STATIC_OP_LIMIT / 2);
    if (count > limit) {
      width = 0;
    }
  } else if (power_of_two && loom_type_rank(type) == 1 && count > width &&
             (context->decision.recipe ==
                  LOOM_TARGET_MATH_RECIPE_INVERSE_TRIGONOMETRY ||
              context->decision.recipe == LOOM_TARGET_MATH_RECIPE_CUBE_ROOT ||
              context->decision.recipe == LOOM_TARGET_MATH_RECIPE_ERF ||
              context->decision.recipe ==
                  LOOM_TARGET_MATH_RECIPE_SCALED_ERFC)) {
    // These recipes preserve lane widths through range reduction. A SIMD
    // store can stream the full packets and decompose its own short suffix
    // without replicating the polynomials at every packet origin.
    width = 0;
  }
  return loom_math_legalize_evaluate_shaped(
      context, op, rewriter, (uint32_t)count, width, power_of_two, out_value);
}

iree_status_t loom_math_legalize_build_elementwise_recipe(
    const loom_math_legalize_recipe_context_t* context, loom_op_t* op,
    loom_rewriter_t* rewriter, loom_value_id_t* out_value) {
  *out_value = LOOM_VALUE_ID_INVALID;
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  const loom_target_math_recipe_t recipe = context->decision.recipe;
  switch (recipe) {
    case LOOM_TARGET_MATH_RECIPE_ROUND_INTEGRAL:
    case LOOM_TARGET_MATH_RECIPE_ROUND_INTEGRAL_U32: {
      IREE_RETURN_IF_ERROR(loom_math_build_integral_rounding(
          &rewriter->builder, op, &context->query, recipe, out_value));
      break;
    }
    case LOOM_TARGET_MATH_RECIPE_REMAINDER_U32:
    case LOOM_TARGET_MATH_RECIPE_REMAINDER_U64: {
      IREE_RETURN_IF_ERROR(loom_math_build_remainder(
          &rewriter->builder, op, &context->query, recipe, out_value));
      break;
    }
    case LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND:
    case LOOM_TARGET_MATH_RECIPE_WIDEN_F64_ROUND:
    case LOOM_TARGET_MATH_RECIPE_FP8_QUOTIENT_F32:
    case LOOM_TARGET_MATH_RECIPE_FP8_FINITE_ARITHMETIC: {
      IREE_RETURN_IF_ERROR(loom_math_legalize_build_widen_round(
          &rewriter->builder, context, op, out_value));
      break;
    }
    case LOOM_TARGET_MATH_RECIPE_GRADUAL_EXP2_F32:
    case LOOM_TARGET_MATH_RECIPE_CUBE_ROOT:
    case LOOM_TARGET_MATH_RECIPE_CUBE_ROOT_LOG2_EXP2_F32:
    case LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_EXPONENTIAL:
    case LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_LOGARITHM:
    case LOOM_TARGET_MATH_RECIPE_INVERSE_HYPERBOLIC_F32:
    case LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_HYPERBOLIC:
    case LOOM_TARGET_MATH_RECIPE_INVERSE_TRIGONOMETRY:
    case LOOM_TARGET_MATH_RECIPE_FIXED_RADIANS_F32:
    case LOOM_TARGET_MATH_RECIPE_FIXED_TURNS_F32:
    case LOOM_TARGET_MATH_RECIPE_FOLDED_TURNS:
    case LOOM_TARGET_MATH_RECIPE_TRIGONOMETRIC_F32:
    case LOOM_TARGET_MATH_RECIPE_POW_LOG2_EXP2_F32:
    case LOOM_TARGET_MATH_RECIPE_EXTENDED_POWER:
    case LOOM_TARGET_MATH_RECIPE_RSQRT_NEWTON_ONE:
    case LOOM_TARGET_MATH_RECIPE_RSQRT_NEWTON_TWO:
    case LOOM_TARGET_MATH_RECIPE_APPROXIMATE_EXP2_F32:
    case LOOM_TARGET_MATH_RECIPE_APPROXIMATE_SIN_TURNS_F32:
    case LOOM_TARGET_MATH_RECIPE_APPROXIMATE_COS_TURNS_F32:
    case LOOM_TARGET_MATH_RECIPE_TANH_LOGISTIC_F32:
    case LOOM_TARGET_MATH_RECIPE_LOGISTIC_TANH_F32:
    case LOOM_TARGET_MATH_RECIPE_SILU_LOGISTIC_F32:
    case LOOM_TARGET_MATH_RECIPE_GELU_TANH_F32:
    case LOOM_TARGET_MATH_RECIPE_GELU_LOGISTIC_F32:
    case LOOM_TARGET_MATH_RECIPE_ERF:
    case LOOM_TARGET_MATH_RECIPE_SCALED_ERFC:
    case LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_ACTIVATION:
    case LOOM_TARGET_MATH_RECIPE_LOGISTIC_EXP2_F32:
    case LOOM_TARGET_MATH_RECIPE_SOFTPLUS_EXP2_F32: {
      IREE_RETURN_IF_ERROR(loom_math_legalize_evaluate_packets(
          context, op, rewriter, out_value));
      break;
    }
    case LOOM_TARGET_MATH_RECIPE_FIXED_POWER:
    case LOOM_TARGET_MATH_RECIPE_PRESERVE_TRIGONOMETRIC_ZEROS:
    case LOOM_TARGET_MATH_RECIPE_MUL_FMA:
    case LOOM_TARGET_MATH_RECIPE_EXP_EXP2_F32:
    case LOOM_TARGET_MATH_RECIPE_LOG_LOG2_F32:
    case LOOM_TARGET_MATH_RECIPE_SIN_TURNS_F32:
    case LOOM_TARGET_MATH_RECIPE_COS_TURNS_F32:
    case LOOM_TARGET_MATH_RECIPE_TANH_RATIONAL_F32:
    case LOOM_TARGET_MATH_RECIPE_ROUND_AWAY:
    case LOOM_TARGET_MATH_RECIPE_RSQRT_SQRT_DIV: {
      // Ordinary floating-point chains can stream through the store planner.
      // Any nested mixed-domain recipe chooses its own packet shape.
      IREE_RETURN_IF_ERROR(loom_math_legalize_evaluate(
          context, op, rewriter, loom_op_const_operands(op),
          context->query.value_type, out_value));
      break;
    }
    case LOOM_TARGET_MATH_RECIPE_RESTORING_DIV_F32:
    case LOOM_TARGET_MATH_RECIPE_RESTORING_SQRT_F32:
    case LOOM_TARGET_MATH_RECIPE_REDUCED_RADIANS:
    case LOOM_TARGET_MATH_RECIPE_UNKNOWN:
      return iree_ok_status();
  }
  return loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, out_value, 1, checkpoint);
}
