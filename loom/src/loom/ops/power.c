// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/power.h"

#include "iree/base/internal/math.h"
#include "loom/ir/float_facts.h"
#include "loom/ir/module.h"
#include "loom/ops/builder.h"
#include "loom/ops/power_degrees.inl"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/target/math_policy.h"
#include "loom/util/fact_extensions.h"

static loom_value_facts_t loom_power_element_facts(loom_rewriter_t* rewriter,
                                                   loom_value_id_t value,
                                                   loom_type_t type) {
  loom_value_facts_t facts = loom_rewriter_value_facts(rewriter, value);
  if (loom_type_is_vector(type) &&
      (!rewriter->fact_table ||
       !loom_value_facts_query_all_equal_element(&rewriter->fact_table->context,
                                                 facts, &facts))) {
    return loom_value_facts_unknown();
  }
  return facts;
}

static iree_status_t loom_power_constant(loom_builder_t* builder,
                                         loom_type_t type, double value,
                                         loom_location_id_t location,
                                         loom_op_t** out_op) {
  return loom_type_is_vector(type)
             ? loom_vector_splatf_build(builder, value, type, location, out_op)
             : loom_scalar_constant_build(builder, loom_attr_f64(value), type,
                                          location, out_op);
}

static iree_status_t loom_power_reciprocal(loom_builder_t* builder,
                                           loom_value_id_t input,
                                           loom_type_t type, uint8_t flags,
                                           loom_location_id_t location,
                                           loom_value_id_t* out_result) {
  loom_op_t* one = NULL;
  loom_op_t* quotient = NULL;
  IREE_RETURN_IF_ERROR(loom_power_constant(builder, type, 1.0, location, &one));
  IREE_RETURN_IF_ERROR(loom_builder_build_binary_op(
      builder,
      loom_type_is_vector(type) ? LOOM_OP_VECTOR_DIVF : LOOM_OP_SCALAR_DIVF,
      flags, loom_op_results(one)[0], input, type, location, &quotient));
  *out_result = loom_op_results(quotient)[0];
  return iree_ok_status();
}

// sqrt(-infinity) is NaN and sqrt(-0) is -0. A fractional power returns
// the positive magnitude at both endpoints. Keep the sign of negative finite
// inputs so an ordinary square root still returns NaN for them.
static iree_status_t loom_power_first_root(
    loom_rewriter_t* rewriter, loom_value_id_t base, loom_type_t type,
    loom_value_facts_t facts, uint8_t flags, bool inverse,
    loom_location_id_t location, loom_value_id_t* out_magnitude,
    loom_value_id_t* out_root) {
  const bool vector = loom_type_is_vector(type);
  const loom_op_kind_t absolute =
      vector ? LOOM_OP_VECTOR_ABSF : LOOM_OP_SCALAR_ABSF;
  double lower = 0.0, upper = 0.0;
  const bool bounded = loom_value_facts_as_float_range(
      loom_type_element_type(type), &facts, &lower, &upper);
  const bool positive =
      loom_value_facts_is_positive(facts) || (bounded && lower > 0.0);
  const bool sign_clear = positive || loom_value_facts_float_sign_clear(facts);
  const bool magnitude_only = sign_clear || (bounded && lower >= 0.0) ||
                              loom_value_facts_is_non_negative(facts) ||
                              (flags & LOOM_SCALAR_FASTMATHFLAGS_NNAN);
  // A native approximate root may flush its input or have an undefined
  // negative domain. Its output on any positive finite normal input is normal.
  const uint8_t root_flags =
      magnitude_only && loom_value_facts_is_not_subnormal(facts)
          ? flags & LOOM_SCALAR_FASTMATHFLAGS_AFN
          : 0;
  // Preserve the power through target-independent canonicalization. A
  // legal power can require a strict root even when it carries afn; targets
  // without that root can still realize it through the compensated power.
  if (!loom_target_math_policy_supports(
          rewriter->math_policy, rewriter->math_target_bundle,
          inverse && root_flags ? LOOM_TARGET_MATH_OP_RSQRTF
                                : LOOM_TARGET_MATH_OP_SQRTF,
          type, root_flags)) {
    *out_root = LOOM_VALUE_ID_INVALID;
    return iree_ok_status();
  }
  loom_builder_t* builder = &rewriter->builder;
  loom_op_t* result = NULL;
  *out_magnitude = base;
  if (!sign_clear) {
    IREE_RETURN_IF_ERROR(loom_builder_build_unary_op(builder, absolute, 0, base,
                                                     type, location, &result));
    *out_magnitude = loom_op_results(result)[0];
  }
  loom_op_kind_t root = vector ? LOOM_OP_VECTOR_SQRTF : LOOM_OP_SCALAR_SQRTF;
  if (inverse && root_flags) {
    root = vector ? LOOM_OP_VECTOR_RSQRTF : LOOM_OP_SCALAR_RSQRTF;
  }
  IREE_RETURN_IF_ERROR(loom_builder_build_unary_op(
      builder, root, root_flags, magnitude_only ? *out_magnitude : base, type,
      location, &result));
  *out_root = loom_op_results(result)[0];
  if (!magnitude_only) {
    if (!loom_value_facts_is_not_inf(facts) &&
        !(flags & LOOM_SCALAR_FASTMATHFLAGS_NINF)) {
      loom_type_t mask_type = type;
      mask_type.header =
          loom_type_make_header(loom_type_kind(type), LOOM_SCALAR_TYPE_I1,
                                loom_type_rank(type), loom_type_flags(type));
      loom_op_t* infinite = NULL;
      IREE_RETURN_IF_ERROR(loom_builder_build_unary_op(
          builder, vector ? LOOM_OP_VECTOR_ISINFF : LOOM_OP_SCALAR_ISINFF, 0,
          base, mask_type, location, &infinite));
      IREE_RETURN_IF_ERROR(
          (vector ? loom_vector_select_build : loom_scf_select_build)(
              builder, loom_op_results(infinite)[0], base, *out_root, type,
              location, &result));
      *out_root = loom_op_results(result)[0];
    }
    IREE_RETURN_IF_ERROR(loom_builder_build_unary_op(
        builder, absolute, 0, *out_root, type, location, &result));
    *out_root = loom_op_results(result)[0];
  }
  if (inverse && !root_flags) {
    // A finite nonzero square root and its reciprocal are both normal.
    if (flags & LOOM_SCALAR_FASTMATHFLAGS_AFN) {
      flags |= LOOM_SCALAR_FASTMATHFLAGS_ARCP;
    }
    return loom_power_reciprocal(builder, *out_root, type, flags, location,
                                 out_root);
  }
  return iree_ok_status();
}

bool loom_powf_query_degree(const loom_op_t* op, loom_rewriter_t* rewriter,
                            loom_power_degree_t* out_degree) {
  const loom_value_id_t rhs = loom_vector_powf_isa(op)
                                  ? loom_vector_powf_rhs(op)
                                  : loom_scalar_powf_rhs(op);
  const loom_type_t type = loom_module_value_type(rewriter->module, rhs);
  double exponent;
  if (!loom_value_facts_as_exact_float(
          loom_type_element_type(type),
          loom_power_element_facts(rewriter, rhs, type), &exponent)) {
    return false;
  }
  const double maximum =
      (IREE_ARRAYSIZE(kPowerDegrees) - 1) / LOOM_POWER_DEGREE_DENOMINATOR;
  if (!(exponent >= -maximum && exponent <= maximum)) {
    return false;
  }
  const double units =
      (exponent < 0.0 ? -exponent : exponent) * LOOM_POWER_DEGREE_DENOMINATOR;
  if (units != (unsigned)units) {
    return false;
  }
  loom_power_degree_t degree = kPowerDegrees[(unsigned)units];
  if (!degree.numerator && units != 0.0) {
    return false;
  }
  if (exponent < 0.0) {
    degree.numerator = -degree.numerator;
  }
  *out_degree = degree;
  return true;
}

void loom_powf_degree_interval(loom_power_degree_t degree,
                               loom_scalar_type_t element_type,
                               double* out_first, double* out_last) {
  const unsigned row = degree.interval - 1;
  const bool inverse = degree.numerator < 0;
  if (element_type == LOOM_SCALAR_TYPE_F64) {
    *out_first = kPowerIntervalsF64[row][inverse][0];
    *out_last = kPowerIntervalsF64[row][inverse][1];
  } else {
    *out_first = kPowerIntervalsF32[row][inverse][0];
    *out_last = kPowerIntervalsF32[row][inverse][1];
  }
}

iree_status_t loom_powf_build_value(loom_op_t* op, loom_rewriter_t* rewriter,
                                    loom_value_id_t* out_value) {
  *out_value = LOOM_VALUE_ID_INVALID;
  const bool vector = loom_vector_powf_isa(op);
  const loom_value_id_t base =
      vector ? loom_vector_powf_lhs(op) : loom_scalar_powf_lhs(op);
  const loom_type_t type = loom_module_value_type(rewriter->module, base);
  const loom_scalar_type_t element_type = loom_type_element_type(type);
  const loom_value_facts_t base_facts =
      loom_power_element_facts(rewriter, base, type);
  double base_value = 0.0;
  if (loom_value_facts_as_exact_float(element_type, base_facts, &base_value) &&
      base_value == 1.0) {
    *out_value = base;
    return iree_ok_status();
  }
  loom_power_degree_t degree;
  if (!loom_powf_query_degree(op, rewriter, &degree)) {
    return iree_ok_status();
  }
  const int integer = degree.numerator;
  const uint32_t magnitude = (uint32_t)(integer < 0 ? -integer : integer);
  unsigned root_count = degree.root_count;
  const int squares = 31 - iree_math_count_leading_zeros_u32(magnitude | 1u);
  const bool approximate = op->instance_flags & LOOM_SCALAR_FASTMATHFLAGS_AFN;
  // A composed root in a narrow format would round every operation. Leave
  // the ordinary power intact so target math can widen once and round once.
  if (!approximate &&
      (root_count
           ? (magnitude != 1 || loom_scalar_type_bitwidth(element_type) < 32)
           : (integer < -1 || integer > 2))) {
    return iree_ok_status();
  }
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_value_id_t factor = base;
  // The base and successive roots are already available squares. For x^2.5,
  // reuse x rather than squaring the rounded square root back to x.
  loom_value_id_t squares_of_root[2];
  if (root_count) {
    // For x^(-1/4), invert the first root while both operands are normal.
    // The last square root attenuates the division's rounding error.
    const bool inverse_first_root =
        integer < 0 && (root_count == 1 || !approximate);
    IREE_RETURN_IF_ERROR(loom_power_first_root(
        rewriter, base, type, base_facts, op->instance_flags,
        inverse_first_root, op->location, &squares_of_root[0], &factor));
    if (factor == LOOM_VALUE_ID_INVALID) {
      return iree_ok_status();
    }
    if (root_count == 2) {
      squares_of_root[1] = factor;
      loom_op_t* fourth_root = NULL;
      const loom_op_kind_t root =
          integer < 0 && !inverse_first_root
              ? (vector ? LOOM_OP_VECTOR_RSQRTF : LOOM_OP_SCALAR_RSQRTF)
              : (vector ? LOOM_OP_VECTOR_SQRTF : LOOM_OP_SCALAR_SQRTF);
      IREE_RETURN_IF_ERROR(loom_builder_build_unary_op(
          builder, root, op->instance_flags & LOOM_SCALAR_FASTMATHFLAGS_AFN,
          factor, type, op->location, &fourth_root));
      factor = loom_op_results(fourth_root)[0];
    }
  }
  if (integer == 0) {
    loom_op_t* unit = NULL;
    IREE_RETURN_IF_ERROR(
        loom_power_constant(builder, type, 1.0, op->location, &unit));
    factor = loom_op_results(unit)[0];
  } else if (integer < 0) {
    if (!root_count) {
      // Invert first: x^n can overflow even when x^-n is representable. For
      // |n| >= 2, a subnormal reciprocal rounds to zero in the final product.
      const uint8_t flags =
          op->instance_flags |
          (magnitude >= 2 ? LOOM_SCALAR_FASTMATHFLAGS_ARCP : 0);
      IREE_RETURN_IF_ERROR(loom_power_reciprocal(builder, factor, type, flags,
                                                 op->location, &factor));
    }
    root_count = 0;
  }
  loom_value_id_t result = factor;
  const loom_op_kind_t multiply =
      vector ? LOOM_OP_VECTOR_MULF : LOOM_OP_SCALAR_MULF;
  for (uint32_t bit = (1u << squares) >> 1; bit; bit >>= 1) {
    loom_op_t* product = NULL;
    if (root_count) {
      result = squares_of_root[--root_count];
    } else {
      IREE_RETURN_IF_ERROR(loom_builder_build_binary_op(
          builder, multiply, op->instance_flags, result, result, type,
          op->location, &product));
      result = loom_op_results(product)[0];
    }
    if (magnitude & bit) {
      root_count = 0;
      IREE_RETURN_IF_ERROR(loom_builder_build_binary_op(
          builder, multiply, op->instance_flags, result, factor, type,
          op->location, &product));
      result = loom_op_results(product)[0];
    }
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &result, 1, checkpoint));
  *out_value = result;
  return iree_ok_status();
}

iree_status_t loom_powf_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter) {
  loom_value_id_t value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_powf_build_value(op, rewriter, &value));
  return value != LOOM_VALUE_ID_INVALID
             ? loom_rewriter_replace_all_uses_and_erase(rewriter, op, &value, 1)
             : iree_ok_status();
}
