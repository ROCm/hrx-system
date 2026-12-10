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
#include "loom/ops/scalar/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/util/fact_extensions.h"

static bool loom_power_exact_operand(loom_rewriter_t* rewriter,
                                     loom_value_id_t value, loom_type_t type,
                                     double* out_value) {
  loom_value_facts_t facts = loom_rewriter_value_facts(rewriter, value);
  if (loom_type_is_vector(type) &&
      (!rewriter->fact_table ||
       !loom_value_facts_query_all_equal_element(&rewriter->fact_table->context,
                                                 facts, &facts))) {
    return false;
  }
  return loom_value_facts_as_exact_float(loom_type_element_type(type), facts,
                                         out_value);
}

iree_status_t loom_powf_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter) {
  const bool vector = loom_vector_powf_isa(op);
  const loom_value_id_t base =
      vector ? loom_vector_powf_lhs(op) : loom_scalar_powf_lhs(op);
  const loom_type_t type = loom_module_value_type(rewriter->module, base);
  double base_value = 0.0;
  if (loom_power_exact_operand(rewriter, base, type, &base_value) &&
      base_value == 1.0) {
    return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &base, 1);
  }
  const loom_value_id_t rhs =
      vector ? loom_vector_powf_rhs(op) : loom_scalar_powf_rhs(op);
  double exponent = 0.0;
  // Binary exponentiation needs floor(log2(n)) squares and popcount(n) - 1
  // other products. Bound expansion before converting an arbitrary float.
  const int max_products = 4;
  const int max_magnitude = 1 << max_products;
  if (!loom_power_exact_operand(rewriter, rhs, type, &exponent) ||
      !(exponent >= -max_magnitude && exponent <= max_magnitude)) {
    return iree_ok_status();
  }
  const int integer = (int)exponent;
  const uint32_t magnitude = (uint32_t)(integer < 0 ? -integer : integer);
  const int squares = 31 - iree_math_count_leading_zeros_u32(magnitude | 1u);
  const int products =
      magnitude ? squares + iree_math_count_ones_u32(magnitude) - 1 : 0;
  if (exponent != integer || products > max_products ||
      (!(op->instance_flags & LOOM_SCALAR_FASTMATHFLAGS_AFN) &&
       (integer < -1 || integer > 2))) {
    return iree_ok_status();
  }
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_value_id_t factor = base;
  if (exponent <= 0.0) {
    loom_op_t* unit = NULL;
    if (vector) {
      IREE_RETURN_IF_ERROR(
          loom_vector_splatf_build(builder, 1.0, type, op->location, &unit));
    } else {
      IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
          builder, loom_attr_f64(1.0), type, op->location, &unit));
    }
    factor = loom_op_results(unit)[0];
    if (exponent < 0.0) {
      // Invert first: x^n can overflow even when x^-n is representable.
      // For |n| >= 2 a subnormal reciprocal already rounds to zero in the
      // final product. A subnormal base likewise produces overflow. AFN can
      // therefore use a native reciprocal for this intermediate, including
      // targets whose reciprocal flushes subnormals.
      const uint8_t division_flags =
          op->instance_flags |
          (magnitude >= 2 ? LOOM_SCALAR_FASTMATHFLAGS_ARCP : 0);
      loom_op_t* reciprocal = NULL;
      IREE_RETURN_IF_ERROR(loom_builder_build_binary_op(
          builder, vector ? LOOM_OP_VECTOR_DIVF : LOOM_OP_SCALAR_DIVF,
          division_flags, factor, base, type, op->location, &reciprocal));
      factor = loom_op_results(reciprocal)[0];
    }
  }
  loom_value_id_t result = factor;
  const loom_op_kind_t multiply =
      vector ? LOOM_OP_VECTOR_MULF : LOOM_OP_SCALAR_MULF;
  for (uint32_t bit = (1u << squares) >> 1; bit; bit >>= 1) {
    loom_op_t* product = NULL;
    IREE_RETURN_IF_ERROR(loom_builder_build_binary_op(
        builder, multiply, op->instance_flags, result, result, type,
        op->location, &product));
    result = loom_op_results(product)[0];
    if (magnitude & bit) {
      IREE_RETURN_IF_ERROR(loom_builder_build_binary_op(
          builder, multiply, op->instance_flags, result, factor, type,
          op->location, &product));
      result = loom_op_results(product)[0];
    }
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &result, 1, checkpoint));
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &result, 1);
}
