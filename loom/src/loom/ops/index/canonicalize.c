// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/internal/math.h"
#include "loom/ir/module.h"
#include "loom/ops/index/carrier.h"
#include "loom/ops/index/cast.h"
#include "loom/ops/index/compare.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/rewrite/rewriter.h"

//===----------------------------------------------------------------------===//
// Utilities
//===----------------------------------------------------------------------===//

static bool loom_index_type_is_index(loom_type_t type) {
  return loom_type_is_scalar(type) &&
         loom_type_element_type(type) == LOOM_SCALAR_TYPE_INDEX;
}

static bool loom_index_query_exact_i64(loom_rewriter_t* rewriter,
                                       loom_value_id_t value,
                                       int64_t* out_value) {
  loom_value_facts_t facts = loom_rewriter_value_facts(rewriter, value);
  if (!loom_value_facts_is_exact(facts) || loom_value_facts_is_float(facts)) {
    return false;
  }
  *out_value = facts.range_lo;
  return true;
}

static bool loom_index_value_facts_are_exact_i64(loom_rewriter_t* rewriter,
                                                 loom_value_id_t value,
                                                 int64_t expected_value) {
  int64_t actual_value = 0;
  return loom_index_query_exact_i64(rewriter, value, &actual_value) &&
         actual_value == expected_value;
}

static const loom_fact_context_t* loom_index_rewriter_fact_context(
    const loom_rewriter_t* rewriter) {
  return rewriter->fact_table ? &rewriter->fact_table->context : NULL;
}

static int32_t loom_index_rewriter_target_bitwidth(
    const loom_rewriter_t* rewriter) {
  return loom_index_target_carrier_bitwidth(
      loom_index_rewriter_fact_context(rewriter), LOOM_SCALAR_TYPE_INDEX);
}

static bool loom_index_value_facts_are_non_negative(loom_rewriter_t* rewriter,
                                                    loom_value_id_t value) {
  return loom_value_facts_is_non_negative(
      loom_rewriter_value_facts(rewriter, value));
}

static bool loom_index_value_facts_are_positive(loom_rewriter_t* rewriter,
                                                loom_value_id_t value) {
  return loom_value_facts_is_positive(
      loom_rewriter_value_facts(rewriter, value));
}

static bool loom_index_value_facts_are_non_negative_in_signed_target_carrier(
    loom_rewriter_t* rewriter, loom_value_id_t value) {
  loom_value_facts_t facts = loom_rewriter_value_facts(rewriter, value);
  loom_type_t type = loom_module_value_type(rewriter->module, value);
  return loom_type_is_scalar(type) && loom_value_facts_is_non_negative(facts) &&
         loom_index_value_facts_fit_signed_target_carrier(
             loom_index_rewriter_fact_context(rewriter),
             loom_type_element_type(type), facts);
}

static bool loom_index_value_facts_are_non_negative_in_unsigned_target_carrier(
    loom_rewriter_t* rewriter, loom_value_id_t value) {
  loom_value_facts_t facts = loom_rewriter_value_facts(rewriter, value);
  loom_type_t type = loom_module_value_type(rewriter->module, value);
  return loom_type_is_scalar(type) && loom_value_facts_is_non_negative(facts) &&
         loom_index_value_facts_fit_unsigned_target_carrier(
             loom_index_rewriter_fact_context(rewriter),
             loom_type_element_type(type), facts);
}

static iree_status_t loom_index_replace_single_result_with_value(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t replacement) {
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement,
                                                  1);
}

static iree_status_t loom_index_replace_single_result_with_index_constant(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_type_t result_type,
    int64_t value) {
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);

  loom_op_t* constant_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_index_constant_build(&rewriter->builder, loom_attr_i64(value),
                                result_type, op->location, &constant_op));
  loom_value_id_t replacement = loom_index_constant_result(constant_op);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_index_replace_single_result_with_value(op, rewriter, replacement);
}

static iree_status_t loom_index_replace_single_result_with_i1_constant(
    loom_op_t* op, loom_rewriter_t* rewriter, bool value) {
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);

  loom_op_t* constant_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
      &rewriter->builder, loom_attr_bool(value),
      loom_type_scalar(LOOM_SCALAR_TYPE_I1), op->location, &constant_op));
  loom_value_id_t replacement = loom_scalar_constant_result(constant_op);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_index_replace_single_result_with_value(op, rewriter, replacement);
}

static iree_status_t loom_index_replace_single_result_with_binary_op(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_op_kind_t kind,
    loom_value_id_t lhs, loom_value_id_t rhs) {
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_op_const_results(op)[0]);

  loom_op_t* replacement_op = NULL;
  switch (kind) {
    case LOOM_OP_INDEX_ADD: {
      IREE_RETURN_IF_ERROR(loom_index_add_build(&rewriter->builder, lhs, rhs,
                                                result_type, op->location,
                                                &replacement_op));
      break;
    }
    case LOOM_OP_INDEX_MUL: {
      IREE_RETURN_IF_ERROR(loom_index_mul_build(&rewriter->builder, lhs, rhs,
                                                op->location, &replacement_op));
      break;
    }
    case LOOM_OP_INDEX_REM: {
      IREE_RETURN_IF_ERROR(loom_index_rem_build(&rewriter->builder, lhs, rhs,
                                                op->location, &replacement_op));
      break;
    }
    case LOOM_OP_INDEX_ANDI: {
      IREE_RETURN_IF_ERROR(loom_index_andi_build(
          &rewriter->builder, lhs, rhs, op->location, &replacement_op));
      break;
    }
    case LOOM_OP_INDEX_ORI: {
      IREE_RETURN_IF_ERROR(loom_index_ori_build(&rewriter->builder, lhs, rhs,
                                                op->location, &replacement_op));
      break;
    }
    case LOOM_OP_INDEX_XORI: {
      IREE_RETURN_IF_ERROR(loom_index_xori_build(
          &rewriter->builder, lhs, rhs, op->location, &replacement_op));
      break;
    }
    case LOOM_OP_INDEX_SHLI: {
      IREE_RETURN_IF_ERROR(loom_index_shli_build(
          &rewriter->builder, lhs, rhs, op->location, &replacement_op));
      break;
    }
    case LOOM_OP_INDEX_SHRSI: {
      IREE_RETURN_IF_ERROR(loom_index_shrsi_build(
          &rewriter->builder, lhs, rhs, op->location, &replacement_op));
      break;
    }
    case LOOM_OP_INDEX_SHRUI: {
      IREE_RETURN_IF_ERROR(loom_index_shrui_build(
          &rewriter->builder, lhs, rhs, op->location, &replacement_op));
      break;
    }
    case LOOM_OP_INDEX_ROTLI: {
      IREE_RETURN_IF_ERROR(loom_index_rotli_build(
          &rewriter->builder, lhs, rhs, op->location, &replacement_op));
      break;
    }
    case LOOM_OP_INDEX_ROTRI: {
      IREE_RETURN_IF_ERROR(loom_index_rotri_build(
          &rewriter->builder, lhs, rhs, op->location, &replacement_op));
      break;
    }
    default:
      IREE_ASSERT_UNREACHABLE("unsupported replacement index op kind");
      IREE_BUILTIN_UNREACHABLE();
  }

  loom_value_id_t replacement = loom_op_const_results(replacement_op)[0];
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_index_replace_single_result_with_value(op, rewriter, replacement);
}

static iree_status_t loom_index_materialize_or_reuse_index_constant(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t candidate,
    int64_t value, loom_value_id_t* out_value) {
  int64_t candidate_value = 0;
  if (candidate != LOOM_VALUE_ID_INVALID &&
      loom_index_query_exact_i64(rewriter, candidate, &candidate_value) &&
      candidate_value == value) {
    *out_value = candidate;
    return iree_ok_status();
  }

  loom_op_t* constant_op = NULL;
  loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_op_const_results(op)[0]);
  IREE_RETURN_IF_ERROR(
      loom_index_constant_build(&rewriter->builder, loom_attr_i64(value),
                                result_type, op->location, &constant_op));
  *out_value = loom_index_constant_result(constant_op);
  return iree_ok_status();
}

static iree_status_t loom_index_replace_single_result_with_binary_constant_op(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_op_kind_t kind,
    loom_value_id_t lhs, int64_t rhs, loom_value_id_t reusable_constant) {
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t rhs_value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_index_materialize_or_reuse_index_constant(
      op, rewriter, reusable_constant, rhs, &rhs_value));
  return loom_index_replace_single_result_with_binary_op(op, rewriter, kind,
                                                         lhs, rhs_value);
}

static iree_status_t loom_index_replace_single_result_with_madd_op(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t a,
    loom_value_id_t b, loom_value_id_t c) {
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);

  loom_op_t* replacement_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_madd_build(&rewriter->builder, a, b, c,
                                             op->location, &replacement_op));
  loom_value_id_t replacement = loom_index_madd_result(replacement_op);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_index_replace_single_result_with_value(op, rewriter, replacement);
}

static iree_status_t loom_index_replace_single_result_with_scaled_madd_op(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t value,
    int64_t factor, loom_value_id_t factor_value, loom_value_id_t addend) {
  if (factor == 1) {
    return loom_index_replace_single_result_with_binary_op(
        op, rewriter, LOOM_OP_INDEX_ADD, addend, value);
  }
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t scale_value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_index_materialize_or_reuse_index_constant(
      op, rewriter, factor_value, factor, &scale_value));
  return loom_index_replace_single_result_with_madd_op(op, rewriter, value,
                                                       scale_value, addend);
}

static bool loom_index_shift_amount_is_valid(const loom_rewriter_t* rewriter,
                                             int64_t amount) {
  int32_t bitwidth = loom_index_rewriter_target_bitwidth(rewriter);
  return amount >= 0 && bitwidth > 0 && amount < bitwidth;
}

static bool loom_index_normalize_rotate_amount(const loom_rewriter_t* rewriter,
                                               int64_t amount,
                                               int64_t* out_amount) {
  int32_t bitwidth = loom_index_rewriter_target_bitwidth(rewriter);
  if (bitwidth <= 0) {
    return false;
  }
  *out_amount = amount % bitwidth;
  if (*out_amount < 0) {
    *out_amount += bitwidth;
  }
  return true;
}

static bool loom_index_match_mul_with_exact_positive_factor(
    loom_rewriter_t* rewriter, loom_op_t* mul_op, loom_value_id_t* out_value,
    int64_t* out_factor) {
  if (!mul_op || !loom_index_mul_isa(mul_op)) {
    return false;
  }

  loom_value_id_t lhs = loom_index_mul_lhs(mul_op);
  loom_value_id_t rhs = loom_index_mul_rhs(mul_op);
  int64_t lhs_factor = 0;
  if (loom_index_query_exact_i64(rewriter, lhs, &lhs_factor) &&
      lhs_factor > 0) {
    *out_value = rhs;
    *out_factor = lhs_factor;
    return true;
  }
  int64_t rhs_factor = 0;
  if (loom_index_query_exact_i64(rewriter, rhs, &rhs_factor) &&
      rhs_factor > 0) {
    *out_value = lhs;
    *out_factor = rhs_factor;
    return true;
  }
  return false;
}

typedef struct loom_index_scaled_value_t {
  loom_value_id_t value;
  int64_t factor;
  loom_value_id_t factor_value;
} loom_index_scaled_value_t;

static bool loom_index_match_scaled_value_with_exact_positive_factor(
    loom_rewriter_t* rewriter, loom_op_t* op,
    loom_index_scaled_value_t* out_scaled_value) {
  if (!op) {
    return false;
  }
  if (loom_index_mul_isa(op)) {
    loom_value_id_t scaled_value = LOOM_VALUE_ID_INVALID;
    int64_t factor = 0;
    if (!loom_index_match_mul_with_exact_positive_factor(
            rewriter, op, &scaled_value, &factor)) {
      return false;
    }
    loom_value_id_t lhs = loom_index_mul_lhs(op);
    loom_value_id_t rhs = loom_index_mul_rhs(op);
    out_scaled_value->value = scaled_value;
    out_scaled_value->factor = factor;
    out_scaled_value->factor_value = scaled_value == lhs ? rhs : lhs;
    return true;
  }
  if (loom_index_shli_isa(op)) {
    loom_value_id_t amount_value = loom_index_shli_rhs(op);
    int64_t amount = 0;
    if (!loom_index_query_exact_i64(rewriter, amount_value, &amount)) {
      return false;
    }
    if (!loom_index_shift_amount_is_valid(rewriter, amount) || amount >= 63) {
      return false;
    }
    out_scaled_value->value = loom_index_shli_lhs(op);
    out_scaled_value->factor = ((int64_t)1) << amount;
    out_scaled_value->factor_value = LOOM_VALUE_ID_INVALID;
    return true;
  }
  return false;
}

static bool loom_index_match_madd_with_exact_positive_factor(
    loom_rewriter_t* rewriter, loom_op_t* madd_op, loom_value_id_t* out_value,
    int64_t* out_factor, loom_value_id_t* out_addend,
    int64_t* out_addend_value) {
  if (!madd_op || !loom_index_madd_isa(madd_op)) {
    return false;
  }

  loom_value_id_t a = loom_index_madd_a(madd_op);
  loom_value_id_t b = loom_index_madd_b(madd_op);
  int64_t a_factor = 0;
  if (loom_index_query_exact_i64(rewriter, a, &a_factor) && a_factor > 0) {
    *out_value = b;
    *out_factor = a_factor;
  } else {
    int64_t b_factor = 0;
    if (!loom_index_query_exact_i64(rewriter, b, &b_factor) || b_factor <= 0) {
      return false;
    }
    *out_value = a;
    *out_factor = b_factor;
  }

  *out_addend = loom_index_madd_c(madd_op);
  return loom_index_query_exact_i64(rewriter, *out_addend, out_addend_value);
}

static bool loom_index_match_add_with_exact_offset(loom_rewriter_t* rewriter,
                                                   loom_op_t* add_op,
                                                   loom_value_id_t* out_value,
                                                   int64_t* out_offset) {
  if (!add_op || !loom_index_add_isa(add_op)) {
    return false;
  }

  loom_value_id_t lhs = loom_index_add_lhs(add_op);
  loom_value_id_t rhs = loom_index_add_rhs(add_op);
  int64_t lhs_offset = 0;
  if (loom_index_query_exact_i64(rewriter, lhs, &lhs_offset)) {
    *out_value = rhs;
    *out_offset = lhs_offset;
    return true;
  }
  int64_t rhs_offset = 0;
  if (loom_index_query_exact_i64(rewriter, rhs, &rhs_offset)) {
    *out_value = lhs;
    *out_offset = rhs_offset;
    return true;
  }
  return false;
}

// Combines one adjacent constant addition only when both original additions
// and the replacement fit the source domain and selected physical carrier.
// Root facts must prove both translations: domain-clamped intermediate facts
// can hide an overflowing endpoint and are not a proof for reassociation.
static bool loom_index_match_bounded_add_chain(loom_rewriter_t* rewriter,
                                               loom_value_id_t inner_value,
                                               int64_t outer_offset,
                                               loom_value_id_t* out_root,
                                               int64_t* out_combined_offset) {
  loom_value_id_t root = LOOM_VALUE_ID_INVALID;
  int64_t inner_offset = 0;
  if (!loom_index_match_add_with_exact_offset(
          rewriter, loom_rewriter_value_defining_op(rewriter, inner_value),
          &root, &inner_offset)) {
    return false;
  }

  loom_scalar_type_t scalar_type = loom_type_element_type(
      loom_module_value_type(rewriter->module, inner_value));
  int32_t bitwidth = loom_index_target_carrier_bitwidth(
      loom_index_rewriter_fact_context(rewriter), scalar_type);
  if (bitwidth <= 0) {
    return false;
  }
  // OFFSET has an unsigned carrier but retains its nonnegative i64 source
  // domain. INDEX also reserves the selected carrier's sign bit.
  const int32_t magnitude_bits =
      scalar_type == LOOM_SCALAR_TYPE_OFFSET ? bitwidth : bitwidth - 1;
  const int64_t maximum =
      magnitude_bits >= 63 ? INT64_MAX : (INT64_C(1) << magnitude_bits) - 1;
  const int64_t minimum =
      scalar_type == LOOM_SCALAR_TYPE_OFFSET ? 0 : -maximum - 1;
  loom_value_facts_t root_facts = loom_rewriter_value_facts(rewriter, root);
  if (root_facts.range_lo < minimum || root_facts.range_hi > maximum ||
      inner_offset < minimum || inner_offset > maximum ||
      outer_offset < minimum || outer_offset > maximum) {
    return false;
  }

  int64_t combined_offset = 0;
  if (!iree_checked_add_i64(inner_offset, outer_offset, &combined_offset) ||
      combined_offset < minimum || combined_offset > maximum) {
    return false;
  }
  int64_t inner_lo = 0;
  int64_t inner_hi = 0;
  int64_t result_lo = 0;
  int64_t result_hi = 0;
  if (!iree_checked_add_i64(root_facts.range_lo, inner_offset, &inner_lo) ||
      !iree_checked_add_i64(root_facts.range_hi, inner_offset, &inner_hi) ||
      inner_lo < minimum || inner_hi > maximum ||
      !iree_checked_add_i64(inner_lo, outer_offset, &result_lo) ||
      !iree_checked_add_i64(inner_hi, outer_offset, &result_hi) ||
      result_lo < minimum || result_hi > maximum) {
    return false;
  }
  *out_root = root;
  *out_combined_offset = combined_offset;
  return true;
}

typedef enum loom_index_radix_term_kind_e {
  LOOM_INDEX_RADIX_TERM_QUOTIENT,
  LOOM_INDEX_RADIX_TERM_REMAINDER,
} loom_index_radix_term_kind_t;

typedef struct loom_index_scaled_radix_term_t {
  // Whether this term is the quotient or remainder half of the reconstruction.
  loom_index_radix_term_kind_t kind;
  // Original value split by the radix operation.
  loom_value_id_t source;
  // Exact positive divisor or equivalent power-of-two radix.
  int64_t radix;
  // Exact positive scale applied to this term.
  int64_t scale;
  // Existing SSA value for the scale, when one can be reused.
  loom_value_id_t scale_value;
} loom_index_scaled_radix_term_t;

static bool loom_index_exact_positive_power_of_two_plus_one(
    int64_t mask, int64_t* out_radix) {
  if (mask <= 0 || mask == INT64_MAX) {
    return false;
  }
  int64_t radix = mask + 1;
  if (!iree_math_is_power_of_two_i64(radix)) {
    return false;
  }
  *out_radix = radix;
  return true;
}

static bool loom_index_exact_shift_radix(loom_rewriter_t* rewriter,
                                         loom_value_id_t shift_value,
                                         int64_t* out_radix) {
  int64_t shift = 0;
  if (!loom_index_query_exact_i64(rewriter, shift_value, &shift) || shift < 0 ||
      shift >= 62) {
    return false;
  }
  *out_radix = (int64_t)1 << shift;
  return *out_radix > 1;
}

static bool loom_index_match_scaled_term(loom_rewriter_t* rewriter,
                                         loom_value_id_t term,
                                         loom_value_id_t* out_value,
                                         int64_t* out_scale,
                                         loom_value_id_t* out_scale_value) {
  *out_value = term;
  *out_scale = 1;
  *out_scale_value = LOOM_VALUE_ID_INVALID;

  loom_op_t* term_def = loom_rewriter_value_defining_op(rewriter, term);
  if (!term_def) {
    return true;
  }

  if (loom_index_shli_isa(term_def)) {
    int64_t scale = 0;
    if (!loom_index_exact_shift_radix(rewriter, loom_index_shli_rhs(term_def),
                                      &scale)) {
      return false;
    }
    *out_value = loom_index_shli_lhs(term_def);
    *out_scale = scale;
    return true;
  }
  if (!loom_index_mul_isa(term_def)) {
    return true;
  }

  loom_value_id_t lhs = loom_index_mul_lhs(term_def);
  loom_value_id_t rhs = loom_index_mul_rhs(term_def);
  int64_t lhs_scale = 0;
  if (loom_index_query_exact_i64(rewriter, lhs, &lhs_scale) && lhs_scale > 0) {
    *out_value = rhs;
    *out_scale = lhs_scale;
    *out_scale_value = lhs;
    return true;
  }
  int64_t rhs_scale = 0;
  if (loom_index_query_exact_i64(rewriter, rhs, &rhs_scale) && rhs_scale > 0) {
    *out_value = lhs;
    *out_scale = rhs_scale;
    *out_scale_value = rhs;
    return true;
  }
  return false;
}

static bool loom_index_match_scaled_radix_term(
    loom_rewriter_t* rewriter, loom_value_id_t term,
    loom_index_scaled_radix_term_t* out_term) {
  *out_term = (loom_index_scaled_radix_term_t){
      .kind = LOOM_INDEX_RADIX_TERM_QUOTIENT,
      .source = LOOM_VALUE_ID_INVALID,
      .radix = 0,
      .scale = 1,
      .scale_value = LOOM_VALUE_ID_INVALID,
  };

  loom_value_id_t value = LOOM_VALUE_ID_INVALID;
  if (!loom_index_match_scaled_term(rewriter, term, &value, &out_term->scale,
                                    &out_term->scale_value)) {
    return false;
  }
  loom_op_t* value_def = loom_rewriter_value_defining_op(rewriter, value);
  if (value_def && loom_index_div_isa(value_def)) {
    int64_t divisor = 0;
    if (!loom_index_query_exact_i64(rewriter, loom_index_div_rhs(value_def),
                                    &divisor) ||
        divisor <= 1) {
      return false;
    }
    out_term->kind = LOOM_INDEX_RADIX_TERM_QUOTIENT;
    out_term->source = loom_index_div_lhs(value_def);
    out_term->radix = divisor;
    return true;
  }
  if (value_def && loom_index_rem_isa(value_def)) {
    int64_t divisor = 0;
    if (!loom_index_query_exact_i64(rewriter, loom_index_rem_rhs(value_def),
                                    &divisor) ||
        divisor <= 1) {
      return false;
    }
    out_term->kind = LOOM_INDEX_RADIX_TERM_REMAINDER;
    out_term->source = loom_index_rem_lhs(value_def);
    out_term->radix = divisor;
    return true;
  }
  if (value_def && loom_index_shrui_isa(value_def)) {
    int64_t radix = 0;
    if (!loom_index_exact_shift_radix(rewriter, loom_index_shrui_rhs(value_def),
                                      &radix)) {
      return false;
    }
    out_term->kind = LOOM_INDEX_RADIX_TERM_QUOTIENT;
    out_term->source = loom_index_shrui_lhs(value_def);
    out_term->radix = radix;
    return true;
  }
  if (value_def && loom_index_andi_isa(value_def)) {
    int64_t mask = 0;
    int64_t radix = 0;
    if (!loom_index_query_exact_i64(rewriter, loom_index_andi_rhs(value_def),
                                    &mask) ||
        !loom_index_exact_positive_power_of_two_plus_one(mask, &radix)) {
      return false;
    }
    out_term->kind = LOOM_INDEX_RADIX_TERM_REMAINDER;
    out_term->source = loom_index_andi_lhs(value_def);
    out_term->radix = radix;
    return true;
  }
  return false;
}

static bool loom_index_scaled_radix_terms_are_complementary(
    loom_rewriter_t* rewriter, const loom_index_scaled_radix_term_t* lhs,
    const loom_index_scaled_radix_term_t* rhs,
    const loom_index_scaled_radix_term_t** out_quotient,
    const loom_index_scaled_radix_term_t** out_remainder) {
  if (lhs->kind == rhs->kind) {
    return false;
  }
  const loom_index_scaled_radix_term_t* quotient =
      lhs->kind == LOOM_INDEX_RADIX_TERM_QUOTIENT ? lhs : rhs;
  const loom_index_scaled_radix_term_t* remainder =
      lhs->kind == LOOM_INDEX_RADIX_TERM_REMAINDER ? lhs : rhs;
  if (quotient->source != remainder->source) {
    return false;
  }
  if (quotient->radix != remainder->radix) {
    return false;
  }
  if (!loom_index_value_facts_are_non_negative(rewriter, quotient->source)) {
    return false;
  }
  int64_t expected_quotient_scale = 0;
  if (!iree_checked_mul_i64(remainder->scale, quotient->radix,
                            &expected_quotient_scale) ||
      quotient->scale != expected_quotient_scale) {
    return false;
  }
  *out_quotient = quotient;
  *out_remainder = remainder;
  return true;
}

static bool loom_index_integer_value_is_all_ones(
    const loom_rewriter_t* rewriter, int64_t value) {
  if (value == -1) {
    return true;
  }
  int32_t bitwidth = loom_index_rewriter_target_bitwidth(rewriter);
  if (bitwidth <= 0 || bitwidth >= 63) {
    return false;
  }
  return value == (((int64_t)1 << bitwidth) - 1);
}

static iree_status_t loom_index_replace_single_result_with_scaled_value(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t value,
    int64_t scale, loom_value_id_t reusable_constant) {
  if (scale == 1) {
    return loom_index_replace_single_result_with_value(op, rewriter, value);
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_value_id_t scale_value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_index_materialize_or_reuse_index_constant(
      op, rewriter, reusable_constant, scale, &scale_value));

  loom_op_t* replacement_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_mul_build(
      &rewriter->builder, value, scale_value, op->location, &replacement_op));
  loom_value_id_t replacement = loom_index_mul_result(replacement_op);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_index_replace_single_result_with_value(op, rewriter, replacement);
}

static iree_status_t loom_index_try_fold_scaled_radix_reconstruction(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t lhs,
    loom_value_id_t rhs, bool* out_folded) {
  *out_folded = false;
  loom_index_scaled_radix_term_t lhs_term;
  loom_index_scaled_radix_term_t rhs_term;
  if (!loom_index_match_scaled_radix_term(rewriter, lhs, &lhs_term) ||
      !loom_index_match_scaled_radix_term(rewriter, rhs, &rhs_term)) {
    return iree_ok_status();
  }
  const loom_index_scaled_radix_term_t* quotient = NULL;
  const loom_index_scaled_radix_term_t* remainder = NULL;
  if (!loom_index_scaled_radix_terms_are_complementary(
          rewriter, &lhs_term, &rhs_term, &quotient, &remainder)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_index_replace_single_result_with_scaled_value(
      op, rewriter, quotient->source, remainder->scale,
      remainder->scale_value));
  *out_folded = true;
  return iree_ok_status();
}

static iree_status_t loom_index_try_fold_floor_multiple_subtraction(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t lhs,
    loom_value_id_t rhs, bool* out_folded) {
  *out_folded = false;
  loom_index_scaled_radix_term_t rhs_term;
  if (!loom_index_match_scaled_radix_term(rewriter, rhs, &rhs_term) ||
      rhs_term.kind != LOOM_INDEX_RADIX_TERM_QUOTIENT ||
      rhs_term.scale != rhs_term.radix ||
      loom_rewriter_value_identity(rewriter, lhs) !=
          loom_rewriter_value_identity(rewriter, rhs_term.source) ||
      !loom_index_value_facts_are_non_negative(rewriter, rhs_term.source)) {
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(loom_index_replace_single_result_with_binary_constant_op(
      op, rewriter, LOOM_OP_INDEX_REM, rhs_term.source, rhs_term.radix,
      rhs_term.scale_value));
  *out_folded = true;
  return iree_ok_status();
}

static bool loom_index_match_scaled_radix_product(
    loom_rewriter_t* rewriter, loom_value_id_t value, loom_value_id_t scale,
    loom_index_scaled_radix_term_t* out_term) {
  int64_t scale_factor = 0;
  if (!loom_index_query_exact_i64(rewriter, scale, &scale_factor) ||
      scale_factor <= 0) {
    return false;
  }
  if (!loom_index_match_scaled_radix_term(rewriter, value, out_term)) {
    return false;
  }

  int64_t combined_scale = 0;
  if (!iree_checked_mul_i64(out_term->scale, scale_factor, &combined_scale)) {
    return false;
  }
  out_term->scale = combined_scale;
  out_term->scale_value = out_term->scale_value == LOOM_VALUE_ID_INVALID
                              ? scale
                              : LOOM_VALUE_ID_INVALID;
  return true;
}

static iree_status_t loom_index_try_fold_madd_scaled_radix_reconstruction(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t a,
    loom_value_id_t b, loom_value_id_t c, bool* out_folded) {
  *out_folded = false;
  loom_index_scaled_radix_term_t product_term;
  if (!loom_index_match_scaled_radix_product(rewriter, a, b, &product_term) &&
      !loom_index_match_scaled_radix_product(rewriter, b, a, &product_term)) {
    return iree_ok_status();
  }

  loom_index_scaled_radix_term_t addend_term;
  if (!loom_index_match_scaled_radix_term(rewriter, c, &addend_term)) {
    return iree_ok_status();
  }
  const loom_index_scaled_radix_term_t* quotient = NULL;
  const loom_index_scaled_radix_term_t* remainder = NULL;
  if (!loom_index_scaled_radix_terms_are_complementary(
          rewriter, &product_term, &addend_term, &quotient, &remainder)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_index_replace_single_result_with_scaled_value(
      op, rewriter, quotient->source, remainder->scale,
      remainder->scale_value));
  *out_folded = true;
  return iree_ok_status();
}

static iree_status_t loom_index_replace_single_result_with_scaled_add(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t value,
    int64_t scale, loom_value_id_t reusable_scale, int64_t addend,
    loom_value_id_t reusable_addend) {
  if (addend == 0) {
    return loom_index_replace_single_result_with_scaled_value(
        op, rewriter, value, scale, reusable_scale);
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_value_id_t addend_value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_index_materialize_or_reuse_index_constant(
      op, rewriter, reusable_addend, addend, &addend_value));

  loom_value_id_t replacement = LOOM_VALUE_ID_INVALID;
  if (scale == 1) {
    loom_op_t* replacement_op = NULL;
    IREE_RETURN_IF_ERROR(
        loom_index_add_build(&rewriter->builder, value, addend_value,
                             loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
                             op->location, &replacement_op));
    replacement = loom_index_add_result(replacement_op);
  } else {
    loom_value_id_t scale_value = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_index_materialize_or_reuse_index_constant(
        op, rewriter, reusable_scale, scale, &scale_value));
    loom_op_t* replacement_op = NULL;
    IREE_RETURN_IF_ERROR(loom_index_madd_build(&rewriter->builder, value,
                                               scale_value, addend_value,
                                               op->location, &replacement_op));
    replacement = loom_index_madd_result(replacement_op);
  }

  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_index_replace_single_result_with_value(op, rewriter, replacement);
}

//===----------------------------------------------------------------------===//
// Arithmetic
//===----------------------------------------------------------------------===//

static bool loom_index_madd_match_nested_scaled_factor(
    loom_rewriter_t* rewriter, loom_value_id_t nested_scaled_value,
    loom_value_id_t outer_factor_value,
    loom_index_scaled_value_t* out_scaled_value) {
  int64_t outer_factor = 0;
  if (!loom_index_query_exact_i64(rewriter, outer_factor_value,
                                  &outer_factor) ||
      outer_factor <= 0) {
    return false;
  }

  loom_op_t* nested_def =
      loom_rewriter_value_defining_op(rewriter, nested_scaled_value);
  loom_index_scaled_value_t nested_scaled;
  if (!loom_index_match_scaled_value_with_exact_positive_factor(
          rewriter, nested_def, &nested_scaled)) {
    return false;
  }

  int64_t combined_factor = 0;
  if (!iree_checked_mul_i64(nested_scaled.factor, outer_factor,
                            &combined_factor) ||
      combined_factor <= 0) {
    return false;
  }
  *out_scaled_value = (loom_index_scaled_value_t){
      .value = nested_scaled.value,
      .factor = combined_factor,
      .factor_value = LOOM_VALUE_ID_INVALID,
  };
  return true;
}

static iree_status_t loom_index_try_fold_madd_nested_scale(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t a,
    loom_value_id_t b, loom_value_id_t c, bool* out_folded) {
  *out_folded = false;

  loom_index_scaled_value_t scaled;
  if (!loom_index_madd_match_nested_scaled_factor(rewriter, a, b, &scaled) &&
      !loom_index_madd_match_nested_scaled_factor(rewriter, b, a, &scaled)) {
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(loom_index_replace_single_result_with_scaled_madd_op(
      op, rewriter, scaled.value, scaled.factor, scaled.factor_value, c));
  *out_folded = true;
  return iree_ok_status();
}

typedef enum loom_index_minmax_kind_e {
  LOOM_INDEX_MINMAX_MIN,
  LOOM_INDEX_MINMAX_MAX,
} loom_index_minmax_kind_t;

iree_status_t loom_index_add_canonicalize(loom_op_t* op,
                                          loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_index_add_lhs(op);
  loom_value_id_t rhs = loom_index_add_rhs(op);
  int64_t lhs_offset = 0;
  bool lhs_is_exact = loom_index_query_exact_i64(rewriter, lhs, &lhs_offset);
  if (lhs_is_exact && lhs_offset == 0) {
    return loom_index_replace_single_result_with_value(op, rewriter, rhs);
  }
  int64_t rhs_offset = 0;
  bool rhs_is_exact = loom_index_query_exact_i64(rewriter, rhs, &rhs_offset);
  if (rhs_is_exact && rhs_offset == 0) {
    return loom_index_replace_single_result_with_value(op, rewriter, lhs);
  }

  loom_value_id_t root = LOOM_VALUE_ID_INVALID;
  int64_t combined_offset = 0;
  if ((lhs_is_exact &&
       loom_index_match_bounded_add_chain(rewriter, rhs, lhs_offset, &root,
                                          &combined_offset)) ||
      (rhs_is_exact &&
       loom_index_match_bounded_add_chain(rewriter, lhs, rhs_offset, &root,
                                          &combined_offset))) {
    if (combined_offset == 0) {
      return loom_index_replace_single_result_with_value(op, rewriter, root);
    }
    return loom_index_replace_single_result_with_binary_constant_op(
        op, rewriter, LOOM_OP_INDEX_ADD, root, combined_offset,
        LOOM_VALUE_ID_INVALID);
  }

  loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_index_add_result(op));
  if (!loom_index_type_is_index(result_type)) {
    return iree_ok_status();
  }

  bool folded_scaled_radix = false;
  IREE_RETURN_IF_ERROR(loom_index_try_fold_scaled_radix_reconstruction(
      op, rewriter, lhs, rhs, &folded_scaled_radix));
  if (folded_scaled_radix) {
    return iree_ok_status();
  }

  loom_op_t* lhs_def = loom_rewriter_value_defining_op(rewriter, lhs);
  loom_index_scaled_value_t lhs_scaled;
  if (loom_index_match_scaled_value_with_exact_positive_factor(
          rewriter, lhs_def, &lhs_scaled) &&
      loom_value_has_single_use(loom_module_value(rewriter->module, lhs))) {
    if (lhs_scaled.factor == 1) {
      return iree_ok_status();
    }
    return loom_index_replace_single_result_with_scaled_madd_op(
        op, rewriter, lhs_scaled.value, lhs_scaled.factor,
        lhs_scaled.factor_value, rhs);
  }
  loom_op_t* rhs_def = loom_rewriter_value_defining_op(rewriter, rhs);
  loom_index_scaled_value_t rhs_scaled;
  if (loom_index_match_scaled_value_with_exact_positive_factor(
          rewriter, rhs_def, &rhs_scaled) &&
      loom_value_has_single_use(loom_module_value(rewriter->module, rhs))) {
    if (rhs_scaled.factor == 1) {
      return iree_ok_status();
    }
    return loom_index_replace_single_result_with_scaled_madd_op(
        op, rewriter, rhs_scaled.value, rhs_scaled.factor,
        rhs_scaled.factor_value, lhs);
  }
  return iree_ok_status();
}

iree_status_t loom_index_sub_canonicalize(loom_op_t* op,
                                          loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_index_sub_lhs(op);
  loom_value_id_t rhs = loom_index_sub_rhs(op);
  if (loom_index_value_facts_are_exact_i64(rewriter, rhs, 0)) {
    return loom_index_replace_single_result_with_value(op, rewriter, lhs);
  }
  if (loom_rewriter_values_equal(rewriter, lhs, rhs)) {
    loom_type_t result_type =
        loom_module_value_type(rewriter->module, loom_index_sub_result(op));
    return loom_index_replace_single_result_with_index_constant(op, rewriter,
                                                                result_type, 0);
  }

  loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_index_sub_result(op));
  if (!loom_index_type_is_index(result_type)) {
    return iree_ok_status();
  }

  bool folded_floor_multiple = false;
  IREE_RETURN_IF_ERROR(loom_index_try_fold_floor_multiple_subtraction(
      op, rewriter, lhs, rhs, &folded_floor_multiple));
  if (folded_floor_multiple) {
    return iree_ok_status();
  }
  return iree_ok_status();
}

iree_status_t loom_index_mul_canonicalize(loom_op_t* op,
                                          loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_index_mul_lhs(op);
  loom_value_id_t rhs = loom_index_mul_rhs(op);
  loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_index_mul_result(op));
  if (loom_index_value_facts_are_exact_i64(rewriter, lhs, 0) ||
      loom_index_value_facts_are_exact_i64(rewriter, rhs, 0)) {
    return loom_index_replace_single_result_with_index_constant(op, rewriter,
                                                                result_type, 0);
  }
  if (loom_index_value_facts_are_exact_i64(rewriter, lhs, 1)) {
    return loom_index_replace_single_result_with_value(op, rewriter, rhs);
  }
  if (loom_index_value_facts_are_exact_i64(rewriter, rhs, 1)) {
    return loom_index_replace_single_result_with_value(op, rewriter, lhs);
  }
  loom_index_scaled_value_t scaled;
  if (loom_index_match_scaled_value_with_exact_positive_factor(rewriter, op,
                                                               &scaled) &&
      scaled.factor > 1 && iree_math_is_power_of_two_i64(scaled.factor)) {
    int64_t amount = iree_math_floor_log2_u64(scaled.factor);
    if (loom_index_shift_amount_is_valid(rewriter, amount)) {
      return loom_index_replace_single_result_with_binary_constant_op(
          op, rewriter, LOOM_OP_INDEX_SHLI, scaled.value, amount,
          LOOM_VALUE_ID_INVALID);
    }
  }
  return iree_ok_status();
}

iree_status_t loom_index_scale_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  loom_value_id_t index = loom_index_scale_index(op);
  loom_value_id_t stride = loom_index_scale_stride(op);
  loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_index_scale_result(op));
  if (loom_index_value_facts_are_exact_i64(rewriter, index, 0) ||
      loom_index_value_facts_are_exact_i64(rewriter, stride, 0)) {
    return loom_index_replace_single_result_with_index_constant(op, rewriter,
                                                                result_type, 0);
  }
  if (loom_index_value_facts_are_exact_i64(rewriter, index, 1)) {
    return loom_index_replace_single_result_with_value(op, rewriter, stride);
  }
  return iree_ok_status();
}

iree_status_t loom_index_div_canonicalize(loom_op_t* op,
                                          loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_index_div_lhs(op);
  loom_value_id_t rhs = loom_index_div_rhs(op);
  if (loom_rewriter_values_equal(rewriter, lhs, rhs) &&
      (loom_index_value_facts_are_positive(rewriter, lhs) ||
       loom_index_value_facts_are_positive(rewriter, rhs))) {
    loom_type_t result_type =
        loom_module_value_type(rewriter->module, loom_index_div_result(op));
    return loom_index_replace_single_result_with_index_constant(op, rewriter,
                                                                result_type, 1);
  }
  if (loom_index_value_facts_are_exact_i64(rewriter, lhs, 0) &&
      loom_index_value_facts_are_positive(rewriter, rhs)) {
    loom_type_t result_type =
        loom_module_value_type(rewriter->module, loom_index_div_result(op));
    return loom_index_replace_single_result_with_index_constant(op, rewriter,
                                                                result_type, 0);
  }
  if (loom_index_value_facts_are_exact_i64(rewriter, loom_index_div_rhs(op),
                                           1)) {
    return loom_index_replace_single_result_with_value(op, rewriter,
                                                       loom_index_div_lhs(op));
  }

  int64_t divisor = 0;
  if (!loom_index_query_exact_i64(rewriter, rhs, &divisor) || divisor <= 0) {
    return iree_ok_status();
  }

  loom_op_t* lhs_def = loom_rewriter_value_defining_op(rewriter, lhs);
  loom_value_id_t scaled_value = LOOM_VALUE_ID_INVALID;
  int64_t scale = 0;
  if (loom_index_match_mul_with_exact_positive_factor(rewriter, lhs_def,
                                                      &scaled_value, &scale) &&
      loom_index_value_facts_are_non_negative(rewriter, lhs) &&
      loom_index_value_facts_are_non_negative(rewriter, scaled_value) &&
      scale % divisor == 0) {
    return loom_index_replace_single_result_with_scaled_value(
        op, rewriter, scaled_value, scale / divisor, rhs);
  }

  if (lhs_def && loom_index_madd_isa(lhs_def)) {
    loom_value_id_t addend_value = LOOM_VALUE_ID_INVALID;
    int64_t addend = 0;
    if (loom_index_match_madd_with_exact_positive_factor(
            rewriter, lhs_def, &scaled_value, &scale, &addend_value, &addend) &&
        addend >= 0 && addend % divisor == 0 &&
        loom_index_value_facts_are_non_negative(rewriter, lhs) &&
        loom_index_value_facts_are_non_negative(rewriter, scaled_value) &&
        scale % divisor == 0) {
      return loom_index_replace_single_result_with_scaled_add(
          op, rewriter, scaled_value, scale / divisor, rhs, addend / divisor,
          addend_value);
    }
  }
  if (iree_math_is_power_of_two_i64(divisor) &&
      loom_index_value_facts_are_non_negative_in_unsigned_target_carrier(
          rewriter, lhs)) {
    return loom_index_replace_single_result_with_binary_constant_op(
        op, rewriter, LOOM_OP_INDEX_SHRUI, lhs,
        iree_math_floor_log2_u64(divisor), rhs);
  }
  return iree_ok_status();
}

iree_status_t loom_index_divrem_canonicalize(loom_op_t* op,
                                             loom_rewriter_t* rewriter) {
  const loom_value_id_t* old_results = loom_op_const_results(op);
  const bool quotient_used =
      loom_module_value_has_uses(rewriter->module, old_results[0]);
  const bool remainder_used =
      loom_module_value_has_uses(rewriter->module, old_results[1]);
  int64_t exact_divisor = 0;
  if (quotient_used && remainder_used &&
      !loom_index_query_exact_i64(rewriter, loom_op_const_operands(op)[1],
                                  &exact_divisor)) {
    return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  const loom_value_id_t* operands = loom_op_const_operands(op);
  loom_value_id_t replacements[2] = {LOOM_VALUE_ID_INVALID,
                                     LOOM_VALUE_ID_INVALID};
  if (quotient_used) {
    loom_op_t* quotient_op = NULL;
    IREE_RETURN_IF_ERROR(loom_index_div_build(&rewriter->builder, operands[0],
                                              operands[1], op->location,
                                              &quotient_op));
    replacements[0] = loom_index_div_result(quotient_op);
  }
  if (remainder_used) {
    loom_op_t* remainder_op = NULL;
    IREE_RETURN_IF_ERROR(loom_index_rem_build(&rewriter->builder, operands[0],
                                              operands[1], op->location,
                                              &remainder_op));
    replacements[1] = loom_index_rem_result(remainder_op);
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, replacements, IREE_ARRAYSIZE(replacements),
      value_checkpoint));
  if (quotient_used) {
    IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_with(
        rewriter, old_results[0], replacements[0]));
  }
  if (remainder_used) {
    IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_with(
        rewriter, old_results[1], replacements[1]));
  }
  return loom_rewriter_erase(rewriter, op);
}

iree_status_t loom_index_rem_canonicalize(loom_op_t* op,
                                          loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_index_rem_lhs(op);
  loom_value_id_t rhs = loom_index_rem_rhs(op);
  loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_index_rem_result(op));
  if (loom_rewriter_values_equal(rewriter, lhs, rhs) &&
      (loom_index_value_facts_are_positive(rewriter, lhs) ||
       loom_index_value_facts_are_positive(rewriter, rhs))) {
    return loom_index_replace_single_result_with_index_constant(op, rewriter,
                                                                result_type, 0);
  }
  if (loom_index_value_facts_are_exact_i64(rewriter, lhs, 0) &&
      loom_index_value_facts_are_positive(rewriter, rhs)) {
    return loom_index_replace_single_result_with_index_constant(op, rewriter,
                                                                result_type, 0);
  }
  const loom_value_facts_t lhs_facts = loom_rewriter_value_facts(rewriter, lhs);
  const loom_value_facts_t rhs_facts = loom_rewriter_value_facts(rewriter, rhs);
  if (loom_value_facts_is_non_negative(lhs_facts) &&
      loom_value_facts_is_non_negative(rhs_facts) &&
      loom_value_facts_remui_is_identity(lhs_facts, rhs_facts, 64)) {
    return loom_index_replace_single_result_with_value(op, rewriter, lhs);
  }
  int64_t divisor = 0;
  if (loom_index_query_exact_i64(rewriter, rhs, &divisor) && divisor > 0) {
    if (!loom_value_facts_is_float(lhs_facts) &&
        loom_index_value_facts_are_non_negative(rewriter, lhs) &&
        loom_value_facts_divisible_by(lhs_facts, divisor)) {
      return loom_index_replace_single_result_with_index_constant(
          op, rewriter, result_type, 0);
    }

    loom_value_id_t offset_value = LOOM_VALUE_ID_INVALID;
    int64_t offset = 0;
    loom_op_t* lhs_def = loom_rewriter_value_defining_op(rewriter, lhs);
    if (loom_index_match_add_with_exact_offset(rewriter, lhs_def, &offset_value,
                                               &offset) &&
        offset >= 0) {
      const int64_t residual_offset = offset % divisor;
      loom_value_facts_t value_facts =
          loom_rewriter_value_facts(rewriter, offset_value);
      int64_t residual_range_hi = 0;
      if (!loom_value_facts_is_float(value_facts) &&
          loom_index_value_facts_are_non_negative(rewriter, offset_value) &&
          iree_checked_add_i64(value_facts.range_hi, residual_offset,
                               &residual_range_hi) &&
          residual_range_hi < divisor) {
        if (residual_offset == 0) {
          return loom_index_replace_single_result_with_value(op, rewriter,
                                                             offset_value);
        }
        return loom_index_replace_single_result_with_binary_constant_op(
            op, rewriter, LOOM_OP_INDEX_ADD, offset_value, residual_offset,
            LOOM_VALUE_ID_INVALID);
      }
    }
  }
  if (loom_index_value_facts_are_exact_i64(rewriter, loom_index_rem_rhs(op),
                                           1)) {
    return loom_index_replace_single_result_with_index_constant(op, rewriter,
                                                                result_type, 0);
  }
  if (loom_index_query_exact_i64(rewriter, rhs, &divisor) &&
      iree_math_is_power_of_two_i64(divisor) &&
      loom_index_value_facts_are_non_negative(rewriter, lhs)) {
    return loom_index_replace_single_result_with_binary_constant_op(
        op, rewriter, LOOM_OP_INDEX_ANDI, lhs, divisor - 1, rhs);
  }
  return iree_ok_status();
}

static iree_status_t loom_index_minmax_canonicalize(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t lhs,
    loom_value_id_t rhs, loom_index_minmax_kind_t kind) {
  if (lhs == rhs) {
    return loom_index_replace_single_result_with_value(op, rewriter, lhs);
  }

  loom_value_facts_t lhs_facts = loom_rewriter_value_facts(rewriter, lhs);
  loom_value_facts_t rhs_facts = loom_rewriter_value_facts(rewriter, rhs);
  loom_scalar_type_t operand_scalar_type =
      loom_type_element_type(loom_module_value_type(rewriter->module, lhs));
  // Equal endpoints allow either operand. Keep the index carrier proof for
  // both directions, even when the mathematical intervals are disjoint.
  const bool lhs_le_rhs = lhs_facts.range_hi <= rhs_facts.range_lo;
  if (!lhs_le_rhs && rhs_facts.range_hi > lhs_facts.range_lo) {
    return iree_ok_status();
  }
  const int32_t bitwidth = loom_index_cmp_value_carrier_bitwidth(
      loom_index_rewriter_fact_context(rewriter), rewriter->module,
      operand_scalar_type, lhs, &lhs_facts, rhs, &rhs_facts);
  if (!loom_index_cmp_facts_fit_carrier(bitwidth, LOOM_INDEX_CMP_PREDICATE_SLE,
                                        &lhs_facts, &rhs_facts)) {
    return iree_ok_status();
  }

  loom_value_id_t replacement = kind == LOOM_INDEX_MINMAX_MIN
                                    ? (lhs_le_rhs ? lhs : rhs)
                                    : (lhs_le_rhs ? rhs : lhs);
  return loom_index_replace_single_result_with_value(op, rewriter, replacement);
}

iree_status_t loom_index_min_canonicalize(loom_op_t* op,
                                          loom_rewriter_t* rewriter) {
  return loom_index_minmax_canonicalize(op, rewriter, loom_index_min_lhs(op),
                                        loom_index_min_rhs(op),
                                        LOOM_INDEX_MINMAX_MIN);
}

iree_status_t loom_index_max_canonicalize(loom_op_t* op,
                                          loom_rewriter_t* rewriter) {
  return loom_index_minmax_canonicalize(op, rewriter, loom_index_max_lhs(op),
                                        loom_index_max_rhs(op),
                                        LOOM_INDEX_MINMAX_MAX);
}

iree_status_t loom_index_madd_canonicalize(loom_op_t* op,
                                           loom_rewriter_t* rewriter) {
  loom_value_id_t a = loom_index_madd_a(op);
  loom_value_id_t b = loom_index_madd_b(op);
  loom_value_id_t c = loom_index_madd_c(op);
  int64_t a_constant = 0;
  int64_t b_constant = 0;
  bool a_is_exact = loom_index_query_exact_i64(rewriter, a, &a_constant);
  bool b_is_exact = loom_index_query_exact_i64(rewriter, b, &b_constant);
  if ((a_is_exact && a_constant == 0) || (b_is_exact && b_constant == 0)) {
    return loom_index_replace_single_result_with_value(op, rewriter, c);
  }
  if (loom_index_value_facts_are_exact_i64(rewriter, c, 0)) {
    return loom_index_replace_single_result_with_binary_op(
        op, rewriter, LOOM_OP_INDEX_MUL, a, b);
  }
  if (a_is_exact && a_constant == 1) {
    return loom_index_replace_single_result_with_binary_op(
        op, rewriter, LOOM_OP_INDEX_ADD, c, b);
  }
  if (b_is_exact && b_constant == 1) {
    return loom_index_replace_single_result_with_binary_op(
        op, rewriter, LOOM_OP_INDEX_ADD, c, a);
  }
  int64_t product = 0;
  if (a_is_exact && b_is_exact &&
      iree_checked_mul_i64(a_constant, b_constant, &product)) {
    return loom_index_replace_single_result_with_binary_constant_op(
        op, rewriter, LOOM_OP_INDEX_ADD, c, product, LOOM_VALUE_ID_INVALID);
  }

  loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_index_madd_result(op));
  if (!loom_index_type_is_index(result_type)) {
    return iree_ok_status();
  }

  bool folded_nested_scale = false;
  IREE_RETURN_IF_ERROR(loom_index_try_fold_madd_nested_scale(
      op, rewriter, a, b, c, &folded_nested_scale));
  if (folded_nested_scale) {
    return iree_ok_status();
  }

  bool folded_scaled_radix = false;
  IREE_RETURN_IF_ERROR(loom_index_try_fold_madd_scaled_radix_reconstruction(
      op, rewriter, a, b, c, &folded_scaled_radix));
  if (folded_scaled_radix) {
    return iree_ok_status();
  }

  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Bitwise
//===----------------------------------------------------------------------===//

// For a mask 2^k - 1, an aligned contribution cannot affect the observed low
// bits. The remaining addend is the result when its range fits [0, mask].
// Inspect only the immediate arithmetic producer and consume its operand facts;
// the existing worklist handles simplification of other operations.
static loom_value_id_t loom_index_low_mask_identity(loom_rewriter_t* rewriter,
                                                    loom_value_id_t value,
                                                    int64_t mask) {
  int64_t radix = 0;
  if (!loom_index_exact_positive_power_of_two_plus_one(mask, &radix)) {
    return LOOM_VALUE_ID_INVALID;
  }
  loom_value_facts_t facts = loom_rewriter_value_facts(rewriter, value);
  if (loom_value_facts_is_non_negative(facts) && facts.range_hi <= mask) {
    return value;
  }
  loom_op_t* producer = loom_rewriter_value_defining_op(rewriter, value);
  if (!producer) {
    return LOOM_VALUE_ID_INVALID;
  }
  loom_value_id_t candidate = LOOM_VALUE_ID_INVALID;
  if (loom_index_add_isa(producer)) {
    const loom_value_id_t lhs = loom_index_add_lhs(producer);
    const loom_value_id_t rhs = loom_index_add_rhs(producer);
    if (loom_value_facts_divisible_by(loom_rewriter_value_facts(rewriter, lhs),
                                      radix)) {
      candidate = rhs;
    } else if (loom_value_facts_divisible_by(
                   loom_rewriter_value_facts(rewriter, rhs), radix)) {
      candidate = lhs;
    }
  } else if (loom_index_madd_isa(producer)) {
    if (loom_value_facts_divisible_by(
            loom_rewriter_value_facts(rewriter, loom_index_madd_a(producer)),
            radix) ||
        loom_value_facts_divisible_by(
            loom_rewriter_value_facts(rewriter, loom_index_madd_b(producer)),
            radix)) {
      candidate = loom_index_madd_c(producer);
    }
  }
  if (candidate == LOOM_VALUE_ID_INVALID) {
    return LOOM_VALUE_ID_INVALID;
  }
  facts = loom_rewriter_value_facts(rewriter, candidate);
  return loom_value_facts_is_non_negative(facts) && facts.range_hi <= mask
             ? candidate
             : LOOM_VALUE_ID_INVALID;
}

iree_status_t loom_index_andi_canonicalize(loom_op_t* op,
                                           loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_index_andi_lhs(op);
  loom_value_id_t rhs = loom_index_andi_rhs(op);
  if (lhs == rhs) {
    return loom_index_replace_single_result_with_value(op, rewriter, lhs);
  }
  loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_index_andi_result(op));
  if (loom_index_value_facts_are_exact_i64(rewriter, lhs, 0) ||
      loom_index_value_facts_are_exact_i64(rewriter, rhs, 0)) {
    return loom_index_replace_single_result_with_index_constant(op, rewriter,
                                                                result_type, 0);
  }
  int64_t lhs_value = 0;
  if (loom_index_query_exact_i64(rewriter, lhs, &lhs_value)) {
    if (loom_index_integer_value_is_all_ones(rewriter, lhs_value)) {
      return loom_index_replace_single_result_with_value(op, rewriter, rhs);
    }
    const loom_value_id_t replacement =
        loom_index_low_mask_identity(rewriter, rhs, lhs_value);
    if (replacement != LOOM_VALUE_ID_INVALID) {
      return loom_index_replace_single_result_with_value(op, rewriter,
                                                         replacement);
    }
  }
  int64_t rhs_value = 0;
  if (loom_index_query_exact_i64(rewriter, rhs, &rhs_value)) {
    if (loom_index_integer_value_is_all_ones(rewriter, rhs_value)) {
      return loom_index_replace_single_result_with_value(op, rewriter, lhs);
    }
    const loom_value_id_t replacement =
        loom_index_low_mask_identity(rewriter, lhs, rhs_value);
    if (replacement != LOOM_VALUE_ID_INVALID) {
      return loom_index_replace_single_result_with_value(op, rewriter,
                                                         replacement);
    }
  }
  return iree_ok_status();
}

iree_status_t loom_index_ori_canonicalize(loom_op_t* op,
                                          loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_index_ori_lhs(op);
  loom_value_id_t rhs = loom_index_ori_rhs(op);
  if (lhs == rhs) {
    return loom_index_replace_single_result_with_value(op, rewriter, lhs);
  }
  if (loom_index_value_facts_are_exact_i64(rewriter, lhs, 0)) {
    return loom_index_replace_single_result_with_value(op, rewriter, rhs);
  }
  if (loom_index_value_facts_are_exact_i64(rewriter, rhs, 0)) {
    return loom_index_replace_single_result_with_value(op, rewriter, lhs);
  }
  int64_t lhs_value = 0;
  if (loom_index_query_exact_i64(rewriter, lhs, &lhs_value) &&
      loom_index_integer_value_is_all_ones(rewriter, lhs_value)) {
    return loom_index_replace_single_result_with_value(op, rewriter, lhs);
  }
  int64_t rhs_value = 0;
  if (loom_index_query_exact_i64(rewriter, rhs, &rhs_value) &&
      loom_index_integer_value_is_all_ones(rewriter, rhs_value)) {
    return loom_index_replace_single_result_with_value(op, rewriter, rhs);
  }
  return iree_ok_status();
}

iree_status_t loom_index_xori_canonicalize(loom_op_t* op,
                                           loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_index_xori_lhs(op);
  loom_value_id_t rhs = loom_index_xori_rhs(op);
  if (loom_rewriter_values_equal(rewriter, lhs, rhs)) {
    loom_type_t result_type =
        loom_module_value_type(rewriter->module, loom_index_xori_result(op));
    return loom_index_replace_single_result_with_index_constant(op, rewriter,
                                                                result_type, 0);
  }
  if (loom_index_value_facts_are_exact_i64(rewriter, lhs, 0)) {
    return loom_index_replace_single_result_with_value(op, rewriter, rhs);
  }
  if (loom_index_value_facts_are_exact_i64(rewriter, rhs, 0)) {
    return loom_index_replace_single_result_with_value(op, rewriter, lhs);
  }

  loom_op_t* lhs_def = loom_rewriter_value_defining_op(rewriter, lhs);
  if (lhs_def && loom_index_xori_isa(lhs_def)) {
    if (loom_rewriter_values_equal(rewriter, loom_index_xori_lhs(lhs_def),
                                   rhs)) {
      return loom_index_replace_single_result_with_value(
          op, rewriter, loom_index_xori_rhs(lhs_def));
    }
    if (loom_rewriter_values_equal(rewriter, loom_index_xori_rhs(lhs_def),
                                   rhs)) {
      return loom_index_replace_single_result_with_value(
          op, rewriter, loom_index_xori_lhs(lhs_def));
    }
  }
  loom_op_t* rhs_def = loom_rewriter_value_defining_op(rewriter, rhs);
  if (rhs_def && loom_index_xori_isa(rhs_def)) {
    if (loom_rewriter_values_equal(rewriter, loom_index_xori_lhs(rhs_def),
                                   lhs)) {
      return loom_index_replace_single_result_with_value(
          op, rewriter, loom_index_xori_rhs(rhs_def));
    }
    if (loom_rewriter_values_equal(rewriter, loom_index_xori_rhs(rhs_def),
                                   lhs)) {
      return loom_index_replace_single_result_with_value(
          op, rewriter, loom_index_xori_lhs(rhs_def));
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_index_shift_canonicalize(loom_op_t* op,
                                                   loom_rewriter_t* rewriter,
                                                   loom_op_kind_t kind,
                                                   loom_value_id_t lhs,
                                                   loom_value_id_t rhs) {
  loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_op_const_results(op)[0]);
  int64_t amount = 0;
  bool has_exact_amount = loom_index_query_exact_i64(rewriter, rhs, &amount);
  if (has_exact_amount) {
    if (amount == 0) {
      return loom_index_replace_single_result_with_value(op, rewriter, lhs);
    }
    if (loom_index_shift_amount_is_valid(rewriter, amount) &&
        loom_index_value_facts_are_exact_i64(rewriter, lhs, 0)) {
      return loom_index_replace_single_result_with_index_constant(
          op, rewriter, result_type, 0);
    }
  }

  if (!has_exact_amount) {
    return iree_ok_status();
  }
  loom_op_t* lhs_def = loom_rewriter_value_defining_op(rewriter, lhs);
  if (!lhs_def || lhs_def->kind != kind) {
    return iree_ok_status();
  }
  // Skip known sharing at either endpoint: reassociation can extend the
  // original input's lifetime while leaving the inner shift live.
  if (!loom_value_has_single_use(loom_module_value(rewriter->module, lhs)) ||
      !loom_value_has_single_use(loom_module_value(
          rewriter->module, loom_op_const_results(lhs_def)[0]))) {
    return iree_ok_status();
  }

  int64_t inner_amount = 0;
  if (!loom_index_query_exact_i64(rewriter, loom_op_const_operands(lhs_def)[1],
                                  &inner_amount)) {
    return iree_ok_status();
  }
  int64_t combined_amount = 0;
  if (!iree_checked_add_i64(inner_amount, amount, &combined_amount) ||
      !loom_index_shift_amount_is_valid(rewriter, combined_amount)) {
    return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t combined_amount_value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_index_materialize_or_reuse_index_constant(
      op, rewriter, rhs, combined_amount, &combined_amount_value));
  return loom_index_replace_single_result_with_binary_op(
      op, rewriter, kind, loom_op_const_operands(lhs_def)[0],
      combined_amount_value);
}

iree_status_t loom_index_shli_canonicalize(loom_op_t* op,
                                           loom_rewriter_t* rewriter) {
  return loom_index_shift_canonicalize(op, rewriter, LOOM_OP_INDEX_SHLI,
                                       loom_index_shli_lhs(op),
                                       loom_index_shli_rhs(op));
}

iree_status_t loom_index_shrsi_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_index_shrsi_lhs(op);
  loom_value_id_t rhs = loom_index_shrsi_rhs(op);
  if (loom_index_value_facts_are_exact_i64(rewriter, rhs, 0)) {
    return loom_index_replace_single_result_with_value(op, rewriter, lhs);
  }
  if (loom_index_value_facts_are_non_negative_in_signed_target_carrier(rewriter,
                                                                       lhs)) {
    return loom_index_replace_single_result_with_binary_op(
        op, rewriter, LOOM_OP_INDEX_SHRUI, lhs, rhs);
  }
  return loom_index_shift_canonicalize(op, rewriter, LOOM_OP_INDEX_SHRSI, lhs,
                                       rhs);
}

iree_status_t loom_index_shrui_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  return loom_index_shift_canonicalize(op, rewriter, LOOM_OP_INDEX_SHRUI,
                                       loom_index_shrui_lhs(op),
                                       loom_index_shrui_rhs(op));
}

static iree_status_t loom_index_rotation_canonicalize(loom_op_t* op,
                                                      loom_rewriter_t* rewriter,
                                                      loom_value_id_t lhs,
                                                      loom_value_id_t rhs) {
  int64_t amount = 0;
  if (!loom_index_query_exact_i64(rewriter, rhs, &amount)) {
    return iree_ok_status();
  }
  if (amount == 0) {
    return loom_index_replace_single_result_with_value(op, rewriter, lhs);
  }
  int64_t normalized_amount = 0;
  if (!loom_index_normalize_rotate_amount(rewriter, amount,
                                          &normalized_amount)) {
    return iree_ok_status();
  }
  if (normalized_amount == 0) {
    return loom_index_replace_single_result_with_value(op, rewriter, lhs);
  }
  if (normalized_amount == amount) {
    return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t normalized_value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_index_materialize_or_reuse_index_constant(
      op, rewriter, rhs, normalized_amount, &normalized_value));
  return loom_rewriter_set_operand(rewriter, op, /*operand_index=*/1,
                                   normalized_value);
}

iree_status_t loom_index_rotli_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  return loom_index_rotation_canonicalize(
      op, rewriter, loom_index_rotli_lhs(op), loom_index_rotli_rhs(op));
}

iree_status_t loom_index_rotri_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  return loom_index_rotation_canonicalize(
      op, rewriter, loom_index_rotri_lhs(op), loom_index_rotri_rhs(op));
}

//===----------------------------------------------------------------------===//
// Casts, comparisons, and selection
//===----------------------------------------------------------------------===//

static loom_value_id_t loom_index_cast_roundtrip_source(
    loom_op_t* op, loom_rewriter_t* rewriter) {
  const loom_value_id_t intermediate = loom_index_cast_input(op);
  loom_op_t* producer = loom_rewriter_value_defining_op(rewriter, intermediate);
  if (!producer || !loom_index_cast_isa(producer)) {
    return LOOM_VALUE_ID_INVALID;
  }

  const loom_value_id_t source = loom_index_cast_input(producer);
  const loom_type_t source_type =
      loom_module_value_type(rewriter->module, source);
  const loom_type_t intermediate_type =
      loom_module_value_type(rewriter->module, intermediate);
  const loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_index_cast_result(op));
  if (!loom_type_equal(source_type, result_type) ||
      !loom_type_is_scalar(source_type) ||
      !loom_type_is_scalar(intermediate_type)) {
    return LOOM_VALUE_ID_INVALID;
  }

  const loom_scalar_type_t address_type = loom_type_element_type(source_type);
  const loom_scalar_type_t payload_type =
      loom_type_element_type(intermediate_type);
  const loom_value_facts_t source_facts =
      loom_rewriter_value_facts(rewriter, source);
  return loom_index_cast_roundtrip_preserves_value(address_type, payload_type,
                                                   source_facts)
             ? source
             : LOOM_VALUE_ID_INVALID;
}

iree_status_t loom_index_cast_canonicalize(loom_op_t* op,
                                           loom_rewriter_t* rewriter) {
  loom_type_t input_type =
      loom_module_value_type(rewriter->module, loom_index_cast_input(op));
  loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_index_cast_result(op));
  if (!loom_type_equal(input_type, result_type)) {
    const loom_value_id_t roundtrip_source =
        loom_index_cast_roundtrip_source(op, rewriter);
    if (roundtrip_source == LOOM_VALUE_ID_INVALID) {
      return iree_ok_status();
    }
    return loom_index_replace_single_result_with_value(op, rewriter,
                                                       roundtrip_source);
  }
  return loom_index_replace_single_result_with_value(op, rewriter,
                                                     loom_index_cast_input(op));
}

iree_status_t loom_index_cmp_canonicalize(loom_op_t* op,
                                          loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_index_cmp_lhs(op);
  loom_value_id_t rhs = loom_index_cmp_rhs(op);
  uint8_t predicate = loom_index_cmp_predicate(op);
  bool result = false;
  loom_value_facts_t lhs_facts = loom_rewriter_value_facts(rewriter, lhs);
  loom_value_facts_t rhs_facts = loom_rewriter_value_facts(rewriter, rhs);
  loom_scalar_type_t operand_scalar_type =
      loom_type_element_type(loom_module_value_type(rewriter->module, lhs));
  if ((loom_rewriter_value_identity(rewriter, lhs) ==
           loom_rewriter_value_identity(rewriter, rhs) &&
       loom_index_cmp_same_value_result(predicate, &result)) ||
      loom_index_cmp_result_from_value_facts(
          loom_index_rewriter_fact_context(rewriter), rewriter->module,
          operand_scalar_type, predicate, lhs, &lhs_facts, rhs, &rhs_facts,
          &result)) {
    return loom_index_replace_single_result_with_i1_constant(op, rewriter,
                                                             result);
  }
  return iree_ok_status();
}
