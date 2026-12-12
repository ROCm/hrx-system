// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/scf/canonicalize.h"

#include <string.h>

#include "loom/analysis/motion_policy.h"
#include "loom/ir/attribute.h"
#include "loom/ir/context.h"
#include "loom/ir/facts.h"
#include "loom/ir/module.h"
#include "loom/ir/types.h"
#include "loom/ops/elementwise_fold.h"
#include "loom/ops/index/carrier.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scalar/canonicalize.h"
#include "loom/ops/scalar/compare.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/scf/selectify_facts.h"
#include "loom/rewrite/rewriter.h"
#include "loom/util/predicate_facts.h"

//===----------------------------------------------------------------------===//
// Utilities
//===----------------------------------------------------------------------===//

// Region yields transfer managed lifetimes along the chosen control-flow edge.
// Select and lookup instead choose among already available values; replacing a
// yield with either would leave the source owners' obligations behind. Keep
// ref/ptr results on control-flow edges until lifetime-aware lowering owns
// them.
static bool loom_scf_results_can_selectify(const loom_module_t* module,
                                           const loom_op_t* op) {
  const loom_value_id_t* results = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    if (loom_type_is_reference(loom_module_value_type(module, results[i]))) {
      return false;
    }
  }
  return true;
}

static bool loom_scf_value_facts_are_exact_i64(loom_rewriter_t* rewriter,
                                               loom_value_id_t value,
                                               int64_t* out_value) {
  return loom_value_facts_as_exact_i64(
      loom_rewriter_value_facts(rewriter, value), out_value);
}

static bool loom_scf_lookup_selected_row(loom_rewriter_t* rewriter,
                                         loom_op_t* op,
                                         iree_host_size_t* out_row_index) {
  int64_t selector = 0;
  if (!loom_scf_value_facts_are_exact_i64(
          rewriter, loom_scf_lookup_selector(op), &selector)) {
    return false;
  }
  loom_attribute_t case_keys = loom_scf_lookup_case_keys(op);
  for (uint16_t i = 0; i < case_keys.count; ++i) {
    if (case_keys.i64_array[i] == selector) {
      *out_row_index = i;
      return true;
    }
  }
  *out_row_index = case_keys.count;
  return true;
}

static bool loom_scf_lookup_has_well_formed_table_shape(loom_op_t* op) {
  if (op->result_count == 0) {
    return false;
  }
  loom_attribute_t case_keys = loom_scf_lookup_case_keys(op);
  if (case_keys.kind != LOOM_ATTR_I64_ARRAY ||
      (case_keys.count > 0 && !case_keys.i64_array)) {
    return false;
  }
  loom_value_slice_t values = loom_scf_lookup_values(op);
  iree_host_size_t row_count = (iree_host_size_t)case_keys.count + 1;
  return values.count == row_count * (iree_host_size_t)op->result_count;
}

static bool loom_scf_lookup_key_matches_selector_facts(
    loom_value_facts_t selector_facts, int64_t key) {
  if (loom_value_facts_is_float(selector_facts)) {
    return true;
  }
  if (key < selector_facts.range_lo || key > selector_facts.range_hi) {
    return false;
  }
  int64_t divisor = selector_facts.known_divisor;
  return divisor <= 1 || key % divisor == 0;
}

static bool loom_scf_lookup_key_is_explicit(loom_attribute_t case_keys,
                                            int64_t key) {
  for (uint16_t i = 0; i < case_keys.count; ++i) {
    if (case_keys.i64_array[i] == key) {
      return true;
    }
    if (case_keys.i64_array[i] > key) {
      return false;
    }
  }
  return false;
}

static bool loom_scf_lookup_default_row_may_match(
    loom_value_facts_t selector_facts, loom_attribute_t case_keys) {
  if (loom_value_facts_is_float(selector_facts)) {
    return true;
  }
  if (loom_value_facts_is_exact(selector_facts)) {
    return !loom_scf_lookup_key_is_explicit(case_keys, selector_facts.range_lo);
  }

  int64_t span = 0;
  if (!iree_checked_sub_i64(selector_facts.range_hi, selector_facts.range_lo,
                            &span) ||
      span < 0 || span > 4096) {
    return true;
  }

  for (int64_t offset = 0; offset <= span; ++offset) {
    int64_t candidate = selector_facts.range_lo + offset;
    if (!loom_scf_lookup_key_matches_selector_facts(selector_facts,
                                                    candidate)) {
      continue;
    }
    if (!loom_scf_lookup_key_is_explicit(case_keys, candidate)) {
      return true;
    }
  }
  return false;
}

static void loom_scf_lookup_mark_reachable_rows(
    loom_op_t* op, loom_value_facts_t selector_facts, bool* reachable_rows,
    iree_host_size_t* out_reachable_count,
    iree_host_size_t* out_reachable_explicit_count,
    iree_host_size_t* out_first_reachable_row) {
  loom_attribute_t case_keys = loom_scf_lookup_case_keys(op);
  iree_host_size_t row_count = (iree_host_size_t)case_keys.count + 1;
  for (iree_host_size_t i = 0; i < row_count; ++i) {
    reachable_rows[i] = false;
  }

  *out_reachable_count = 0;
  *out_reachable_explicit_count = 0;
  *out_first_reachable_row = row_count;
  for (uint16_t i = 0; i < case_keys.count; ++i) {
    if (!loom_scf_lookup_key_matches_selector_facts(selector_facts,
                                                    case_keys.i64_array[i])) {
      continue;
    }
    reachable_rows[i] = true;
    if (*out_reachable_count == 0) {
      *out_first_reachable_row = i;
    }
    ++*out_reachable_count;
    ++*out_reachable_explicit_count;
  }

  iree_host_size_t default_row = case_keys.count;
  if (loom_scf_lookup_default_row_may_match(selector_facts, case_keys)) {
    reachable_rows[default_row] = true;
    if (*out_reachable_count == 0) {
      *out_first_reachable_row = default_row;
    }
    ++*out_reachable_count;
  }
}

loom_op_t* loom_scf_region_terminator(loom_region_t* region) {
  if (!region || region->block_count != 1) {
    return NULL;
  }
  loom_block_t* block = loom_region_entry_block(region);
  if (!block || !block->last_op || !loom_scf_yield_isa(block->last_op)) {
    return NULL;
  }
  return block->last_op;
}

iree_status_t loom_scf_move_region_body_before_op(loom_rewriter_t* rewriter,
                                                  loom_region_t* region,
                                                  loom_op_t* old_yield,
                                                  loom_op_t* before_op) {
  loom_block_t* block = loom_region_entry_block(region);
  if (!block) {
    return iree_ok_status();
  }
  loom_op_t* child_op = block->first_op;
  while (child_op && child_op != old_yield) {
    loom_op_t* next_child_op = child_op->next_op;
    IREE_RETURN_IF_ERROR(
        loom_rewriter_move_before(rewriter, child_op, before_op));
    child_op = next_child_op;
  }
  return iree_ok_status();
}

iree_status_t loom_scf_replace_results_and_erase(
    loom_op_t* op, loom_rewriter_t* rewriter,
    const loom_value_id_t* replacements, uint16_t replacement_count) {
  if (replacement_count != op->result_count) {
    return iree_ok_status();
  }
  if (op->result_count == 0) {
    return loom_rewriter_erase(rewriter, op);
  }
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, replacements,
                                                  replacement_count);
}

static bool loom_scf_lookup_reachable_column_is_uniform(
    loom_op_t* op, loom_rewriter_t* rewriter, const bool* reachable_rows,
    uint16_t column, loom_value_id_t* out_value) {
  loom_attribute_t case_keys = loom_scf_lookup_case_keys(op);
  loom_value_slice_t values = loom_scf_lookup_values(op);
  uint16_t result_count = op->result_count;
  iree_host_size_t row_count = (iree_host_size_t)case_keys.count + 1;
  loom_value_id_t first_value = LOOM_VALUE_ID_INVALID;
  for (iree_host_size_t row = 0; row < row_count; ++row) {
    if (!reachable_rows[row]) {
      continue;
    }
    loom_value_id_t value = values.values[row * result_count + column];
    if (first_value == LOOM_VALUE_ID_INVALID) {
      first_value = value;
      continue;
    }
    if (!loom_rewriter_values_equal(rewriter, value, first_value)) {
      return false;
    }
  }
  if (first_value == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  *out_value = first_value;
  return true;
}

//===----------------------------------------------------------------------===//
// scf.select
//===----------------------------------------------------------------------===//

iree_status_t loom_scf_select_combine_integer_extremum(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_changed) {
  *out_changed = false;
  loom_op_t* comparison =
      loom_rewriter_value_defining_op(rewriter, loom_scf_select_condition(op));
  if (!comparison || !loom_scalar_cmpi_isa(comparison)) {
    return iree_ok_status();
  }

  loom_value_id_t lhs = loom_scalar_cmpi_lhs(comparison);
  loom_value_id_t rhs = loom_scalar_cmpi_rhs(comparison);
  loom_value_id_t true_value = loom_scf_select_true_value(op);
  loom_value_id_t false_value = loom_scf_select_false_value(op);
  loom_type_t type = loom_module_value_type(rewriter->module, true_value);
  if (!loom_type_equal(type, loom_module_value_type(rewriter->module, lhs))) {
    return iree_ok_status();
  }
  uint8_t predicate = loom_scalar_cmpi_predicate(comparison);
  if (loom_rewriter_values_equal(rewriter, true_value, rhs) &&
      loom_rewriter_values_equal(rewriter, false_value, lhs)) {
    predicate = loom_scalar_cmpi_swapped_predicate(predicate);
  } else if (!loom_rewriter_values_equal(rewriter, true_value, lhs) ||
             !loom_rewriter_values_equal(rewriter, false_value, rhs)) {
    return iree_ok_status();
  }

  // The comparison already observes both inputs. Strict and inclusive order
  // choose the same integer bits when they are equal, so neither changes the
  // extrema's definedness or requires a range proof.
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* extremum = NULL;
  switch ((loom_scalar_cmpi_predicate_t)predicate) {
    case LOOM_SCALAR_CMPI_PREDICATE_SLT:
    case LOOM_SCALAR_CMPI_PREDICATE_SLE: {
      IREE_RETURN_IF_ERROR(
          loom_scalar_minsi_build(&rewriter->builder, true_value, false_value,
                                  type, op->location, &extremum));
      break;
    }
    case LOOM_SCALAR_CMPI_PREDICATE_SGT:
    case LOOM_SCALAR_CMPI_PREDICATE_SGE: {
      IREE_RETURN_IF_ERROR(
          loom_scalar_maxsi_build(&rewriter->builder, true_value, false_value,
                                  type, op->location, &extremum));
      break;
    }
    case LOOM_SCALAR_CMPI_PREDICATE_ULT:
    case LOOM_SCALAR_CMPI_PREDICATE_ULE: {
      IREE_RETURN_IF_ERROR(
          loom_scalar_minui_build(&rewriter->builder, true_value, false_value,
                                  type, op->location, &extremum));
      break;
    }
    case LOOM_SCALAR_CMPI_PREDICATE_UGT:
    case LOOM_SCALAR_CMPI_PREDICATE_UGE: {
      IREE_RETURN_IF_ERROR(
          loom_scalar_maxui_build(&rewriter->builder, true_value, false_value,
                                  type, op->location, &extremum));
      break;
    }
    default:
      return iree_ok_status();
  }
  loom_value_id_t replacement = loom_op_results(extremum)[0];
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_scf_replace_results_and_erase(op, rewriter, &replacement, 1));
  *out_changed = true;
  return iree_ok_status();
}

static iree_status_t loom_scf_select_build_logic(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_op_kind_t kind,
    loom_value_id_t lhs, loom_value_id_t rhs, loom_value_id_t* out_value) {
  // SCF can be registered without scalar arithmetic.
  if (!loom_context_resolve_op(rewriter->module->context, kind)) {
    return iree_ok_status();
  }
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* replacement_op = NULL;
  IREE_RETURN_IF_ERROR(loom_builder_build_binary_op(
      &rewriter->builder, kind, /*instance_flags=*/0, lhs, rhs,
      loom_type_scalar(LOOM_SCALAR_TYPE_I1), op->location, &replacement_op));
  *out_value = loom_op_results(replacement_op)[0];
  return loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, out_value, 1, checkpoint);
}

// Both arms already dominate the select. Boolean selection and scalar logic
// are pure and propagate poison from any operand.
static iree_status_t loom_scf_select_build_boolean(loom_op_t* op,
                                                   loom_rewriter_t* rewriter,
                                                   loom_value_id_t* out_value) {
  const loom_value_id_t condition = loom_scf_select_condition(op);
  const loom_value_id_t true_value = loom_scf_select_true_value(op);
  const loom_value_id_t false_value = loom_scf_select_false_value(op);

  // An arm carrying the selector is exact on its own edge, even if the
  // selector is dynamic. Keep this truth local to the select.
  const loom_value_id_t selector =
      loom_rewriter_value_identity(rewriter, condition);
  bool true_arm = true;
  bool false_arm = false;
  const bool true_known =
      loom_rewriter_value_identity(rewriter, true_value) == selector ||
      loom_value_facts_as_exact_bool(
          loom_rewriter_value_facts(rewriter, true_value), &true_arm);
  const bool false_known =
      loom_rewriter_value_identity(rewriter, false_value) == selector ||
      loom_value_facts_as_exact_bool(
          loom_rewriter_value_facts(rewriter, false_value), &false_arm);
  if (true_known && false_known) {
    if (true_arm == false_arm) {
      // If both are true, the false arm is unconditionally true. If both
      // are false, the true arm is unconditionally false.
      *out_value = true_arm ? false_value : true_value;
      return iree_ok_status();
    }
    if (true_arm) {
      *out_value = condition;
      return iree_ok_status();
    }
    return loom_scf_select_build_logic(op, rewriter, LOOM_OP_SCALAR_XORI,
                                       condition, false_value, out_value);
  }

  // Complementary arms conditionally flip the false arm. Keep this form
  // even when one of the arms is the selector, so XOR can cancel it.
  if (loom_scalar_complement_mask(rewriter, true_value, false_value) !=
      LOOM_VALUE_ID_INVALID) {
    return loom_scf_select_build_logic(op, rewriter, LOOM_OP_SCALAR_XORI,
                                       condition, false_value, out_value);
  }
  if (true_known && true_arm) {
    return loom_scf_select_build_logic(op, rewriter, LOOM_OP_SCALAR_ORI,
                                       condition, false_value, out_value);
  }
  if (false_known && !false_arm) {
    return loom_scf_select_build_logic(op, rewriter, LOOM_OP_SCALAR_ANDI,
                                       condition, true_value, out_value);
  }
  // When an arm is the selector's complement, it supplies the opposite
  // guard directly. Neither polarity needs a new inversion.
  if (loom_scalar_complement_mask(rewriter, condition, true_value) !=
      LOOM_VALUE_ID_INVALID) {
    return loom_scf_select_build_logic(op, rewriter, LOOM_OP_SCALAR_ANDI,
                                       true_value, false_value, out_value);
  }
  if (loom_scalar_complement_mask(rewriter, condition, false_value) !=
      LOOM_VALUE_ID_INVALID) {
    return loom_scf_select_build_logic(op, rewriter, LOOM_OP_SCALAR_ORI,
                                       false_value, true_value, out_value);
  }
  return iree_ok_status();
}

// Both arm extensions must disappear when selection moves into the predicate
// domain. Attribute and type references retain values independently of
// operands.
static const loom_op_t* loom_scf_owned_boolean_extension(
    loom_rewriter_t* rewriter, loom_value_id_t value_id) {
  const loom_value_t* value = loom_module_value(rewriter->module, value_id);
  if (loom_value_is_block_arg(value)) {
    return NULL;
  }
  const loom_op_t* producer = loom_value_def_op(value);
  if (!loom_scalar_extui_isa(producer) && !loom_scalar_extsi_isa(producer)) {
    return NULL;
  }
  const loom_type_t input_type = loom_module_value_type(
      rewriter->module, loom_op_const_operands(producer)[0]);
  if (loom_type_element_type(input_type) != LOOM_SCALAR_TYPE_I1 ||
      !loom_value_has_single_use(value) ||
      loom_value_has_attribute_uses(value) ||
      loom_module_value_has_type_uses(rewriter->module, value_id)) {
    return NULL;
  }
  return producer;
}

static iree_status_t loom_scf_select_build_extended_inversion(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t* out_value) {
  const loom_op_t* true_extension = loom_scf_owned_boolean_extension(
      rewriter, loom_scf_select_true_value(op));
  if (!true_extension) {
    return iree_ok_status();
  }
  const loom_op_t* false_extension = loom_scf_owned_boolean_extension(
      rewriter, loom_scf_select_false_value(op));
  if (!false_extension || true_extension->kind != false_extension->kind) {
    return iree_ok_status();
  }
  const loom_value_id_t true_predicate =
      loom_op_const_operands(true_extension)[0];
  const loom_value_id_t false_predicate =
      loom_op_const_operands(false_extension)[0];
  if (loom_scalar_xori_complement_mask(
          rewriter, true_predicate, false_predicate) == LOOM_VALUE_ID_INVALID) {
    return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  const loom_type_t predicate_type = loom_type_scalar(LOOM_SCALAR_TYPE_I1);
  const loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_scf_select_result(op));
  loom_op_t* exclusive = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_xori_build(
      &rewriter->builder, loom_scf_select_condition(op), false_predicate,
      predicate_type, op->location, &exclusive));
  loom_op_t* extension = NULL;
  if (loom_scalar_extui_isa(true_extension)) {
    IREE_RETURN_IF_ERROR(loom_scalar_extui_build(
        &rewriter->builder, loom_scalar_xori_result(exclusive), predicate_type,
        result_type, op->location, &extension));
  } else {
    IREE_RETURN_IF_ERROR(loom_scalar_extsi_build(
        &rewriter->builder, loom_scalar_xori_result(exclusive), predicate_type,
        result_type, op->location, &extension));
  }
  *out_value = loom_op_results(extension)[0];
  return loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, out_value, 1, checkpoint);
}

iree_status_t loom_scf_select_build_value(loom_op_t* op,
                                          loom_rewriter_t* rewriter,
                                          loom_value_id_t* out_value) {
  *out_value = loom_select_forwarded_value(op, rewriter);
  if (*out_value != LOOM_VALUE_ID_INVALID) {
    return iree_ok_status();
  }

  loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_scf_select_result(op));
  if (!loom_type_is_scalar(result_type)) {
    return iree_ok_status();
  }
  if (loom_type_element_type(result_type) == LOOM_SCALAR_TYPE_I1) {
    return loom_scf_select_build_boolean(op, rewriter, out_value);
  }
  return loom_scf_select_build_extended_inversion(op, rewriter, out_value);
}

iree_status_t loom_scf_select_canonicalize(loom_op_t* op,
                                           loom_rewriter_t* rewriter) {
  loom_value_id_t value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scf_select_build_value(op, rewriter, &value));
  return value != LOOM_VALUE_ID_INVALID
             ? loom_scf_replace_results_and_erase(op, rewriter, &value, 1)
             : iree_ok_status();
}

//===----------------------------------------------------------------------===//
// scf.lookup
//===----------------------------------------------------------------------===//

static iree_status_t loom_scf_lookup_replace_with_row(
    loom_op_t* op, iree_host_size_t row_index, loom_rewriter_t* rewriter) {
  loom_value_slice_t values = loom_scf_lookup_values(op);
  loom_value_id_t* replacements = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(rewriter->arena, op->result_count,
                                sizeof(*replacements), (void**)&replacements));
  iree_host_size_t row_offset = row_index * op->result_count;
  for (uint16_t i = 0; i < op->result_count; ++i) {
    replacements[i] = values.values[row_offset + i];
  }
  return loom_scf_replace_results_and_erase(op, rewriter, replacements,
                                            op->result_count);
}

static iree_status_t loom_scf_lookup_compact_uniform_columns(
    loom_op_t* op, loom_rewriter_t* rewriter) {
  loom_attribute_t case_keys = loom_scf_lookup_case_keys(op);
  loom_value_slice_t old_values = loom_scf_lookup_values(op);
  const loom_value_id_t* old_results = loom_op_const_results(op);
  iree_host_size_t row_count = (iree_host_size_t)case_keys.count + 1;

  bool* reachable_rows = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(rewriter->arena, row_count,
                                                 sizeof(*reachable_rows),
                                                 (void**)&reachable_rows));
  loom_value_facts_t selector_facts =
      loom_rewriter_value_facts(rewriter, loom_scf_lookup_selector(op));
  iree_host_size_t reachable_count = 0;
  iree_host_size_t reachable_explicit_count = 0;
  iree_host_size_t first_reachable_row = row_count;
  loom_scf_lookup_mark_reachable_rows(
      op, selector_facts, reachable_rows, &reachable_count,
      &reachable_explicit_count, &first_reachable_row);
  if (reachable_count == 0) {
    return iree_ok_status();
  }

  bool* forwarded_results = NULL;
  loom_value_id_t* replacements = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      rewriter->arena, op->result_count, sizeof(*forwarded_results),
      (void**)&forwarded_results));
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(rewriter->arena, op->result_count,
                                sizeof(*replacements), (void**)&replacements));

  uint16_t forwarded_count = 0;
  for (uint16_t i = 0; i < op->result_count; ++i) {
    forwarded_results[i] = loom_scf_lookup_reachable_column_is_uniform(
        op, rewriter, reachable_rows, i, &replacements[i]);
    if (forwarded_results[i]) {
      ++forwarded_count;
    }
  }
  bool default_reachable = reachable_rows[case_keys.count];
  bool default_row_matches_dead_source = true;
  if (!default_reachable) {
    for (uint16_t i = 0; i < op->result_count; ++i) {
      if (forwarded_results[i]) {
        continue;
      }
      loom_value_id_t default_value =
          old_values.values[case_keys.count * op->result_count + i];
      loom_value_id_t source_value =
          old_values.values[first_reachable_row * op->result_count + i];
      if (!loom_rewriter_values_equal(rewriter, default_value, source_value)) {
        default_row_matches_dead_source = false;
        break;
      }
    }
  }
  if (forwarded_count == 0 && reachable_explicit_count == case_keys.count &&
      (default_reachable || default_row_matches_dead_source)) {
    return iree_ok_status();
  }
  if (forwarded_count == op->result_count) {
    return loom_scf_replace_results_and_erase(op, rewriter, replacements,
                                              op->result_count);
  }

  uint16_t kept_count = (uint16_t)(op->result_count - forwarded_count);
  int64_t* kept_case_keys = NULL;
  loom_type_t* kept_result_types = NULL;
  loom_value_id_t* kept_values = NULL;
  if (reachable_explicit_count > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        rewriter->arena, reachable_explicit_count, sizeof(*kept_case_keys),
        (void**)&kept_case_keys));
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(rewriter->arena, kept_count,
                                                 sizeof(*kept_result_types),
                                                 (void**)&kept_result_types));
  iree_host_size_t kept_row_count = reachable_explicit_count + 1;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(rewriter->arena, kept_row_count * kept_count,
                                sizeof(*kept_values), (void**)&kept_values));

  uint16_t kept_ordinal = 0;
  for (uint16_t i = 0; i < op->result_count; ++i) {
    if (forwarded_results[i]) {
      continue;
    }
    kept_result_types[kept_ordinal] =
        loom_module_value_type(rewriter->module, old_results[i]);
    ++kept_ordinal;
  }

  iree_host_size_t new_row = 0;
  for (uint16_t row = 0; row < case_keys.count; ++row) {
    if (!reachable_rows[row]) {
      continue;
    }
    kept_case_keys[new_row] = case_keys.i64_array[row];
    kept_ordinal = 0;
    for (uint16_t column = 0; column < op->result_count; ++column) {
      if (forwarded_results[column]) {
        continue;
      }
      kept_values[new_row * kept_count + kept_ordinal] =
          old_values.values[row * op->result_count + column];
      ++kept_ordinal;
    }
    ++new_row;
  }

  iree_host_size_t default_source_row =
      reachable_rows[case_keys.count] ? case_keys.count : first_reachable_row;
  kept_ordinal = 0;
  for (uint16_t column = 0; column < op->result_count; ++column) {
    if (forwarded_results[column]) {
      continue;
    }
    kept_values[new_row * kept_count + kept_ordinal] =
        old_values.values[default_source_row * op->result_count + column];
    ++kept_ordinal;
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* new_lookup = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_lookup_build(
      &rewriter->builder, loom_scf_lookup_selector(op), kept_case_keys,
      reachable_explicit_count, kept_values, kept_row_count * kept_count,
      kept_result_types, kept_count, /*tied_results=*/NULL,
      /*tied_result_count=*/0, op->location, &new_lookup));

  kept_ordinal = 0;
  loom_value_slice_t new_results = loom_scf_lookup_results(new_lookup);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    if (!forwarded_results[i]) {
      replacements[i] = new_results.values[kept_ordinal++];
    }
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, replacements, op->result_count, value_checkpoint));
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, replacements,
                                                  op->result_count);
}

iree_status_t loom_scf_lookup_canonicalize(loom_op_t* op,
                                           loom_rewriter_t* rewriter) {
  if (op->tied_result_count != 0 ||
      !loom_scf_lookup_has_well_formed_table_shape(op)) {
    return iree_ok_status();
  }

  iree_host_size_t selected_row = 0;
  if (loom_scf_lookup_selected_row(rewriter, op, &selected_row)) {
    return loom_scf_lookup_replace_with_row(op, selected_row, rewriter);
  }
  return loom_scf_lookup_compact_uniform_columns(op, rewriter);
}

//===----------------------------------------------------------------------===//
// RegionBranch tail factoring
//===----------------------------------------------------------------------===//

static loom_op_t* loom_scf_region_branch_tail_op_from_yielded_value(
    const loom_module_t* module, loom_block_t* block, loom_op_t* yield_op,
    loom_value_id_t yielded_value) {
  if (yielded_value == LOOM_VALUE_ID_INVALID ||
      yielded_value >= module->values.count) {
    return NULL;
  }
  const loom_value_t* value = loom_module_value(module, yielded_value);
  if (loom_value_is_block_arg(value) || loom_value_def_index(value) != 0) {
    return NULL;
  }
  loom_op_t* tail_op = loom_value_def_op(value);
  if (!tail_op || tail_op->parent_block != block ||
      tail_op->next_op != yield_op) {
    return NULL;
  }
  return tail_op;
}

static bool loom_scf_region_branch_tail_result_has_single_yield_use(
    const loom_module_t* module, const loom_op_t* tail_op) {
  loom_value_id_t result = loom_op_const_results(tail_op)[0];
  if (result == LOOM_VALUE_ID_INVALID || result >= module->values.count) {
    return false;
  }
  const loom_value_t* value = loom_module_value(module, result);
  return loom_value_has_single_use(value) &&
         !loom_module_value_has_type_uses(module, result);
}

static bool loom_scf_region_branch_tail_attrs_match(const loom_op_t* lhs,
                                                    const loom_op_t* rhs) {
  if (lhs->attribute_count != rhs->attribute_count) {
    return false;
  }
  const loom_attribute_t* lhs_attrs = loom_op_const_attrs(lhs);
  const loom_attribute_t* rhs_attrs = loom_op_const_attrs(rhs);
  for (uint8_t i = 0; i < lhs->attribute_count; ++i) {
    if (!loom_attribute_equal(&lhs_attrs[i], &rhs_attrs[i])) {
      return false;
    }
  }
  return true;
}

static bool loom_scf_region_branch_tail_op_can_factor(
    const loom_module_t* module, const loom_op_t* op) {
  // Common-tail factoring is not speculation: exactly one matching tail already
  // executed on every branch path, and branch-local work remains before the new
  // yield. Result-producing side-effecting tails are therefore legal here, but
  // convergent tails must retain the dynamic participant set of their source
  // region. Pending source expansion also needs each branch's applicability
  // facts.
  return op && !iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD) &&
         op->result_count == 1 && op->region_count == 0 &&
         op->tied_result_count == 0 &&
         !loom_traits_are_convergent(op->traits) &&
         !loom_op_requires_source_context(module, op);
}

static bool loom_scf_type_is_storage_root_or_projection(loom_type_t type) {
  switch (loom_type_kind(type)) {
    case LOOM_TYPE_VIEW:
    case LOOM_TYPE_BUFFER:
    case LOOM_TYPE_STORAGE:
      return true;
    default:
      return false;
  }
}

static bool loom_scf_region_branch_tail_ops_match(
    loom_rewriter_t* rewriter, const loom_op_t* branch_op,
    const loom_op_t* reference_tail, const loom_op_t* candidate_tail) {
  if (reference_tail->kind != candidate_tail->kind ||
      reference_tail->instance_flags != candidate_tail->instance_flags ||
      reference_tail->operand_count != candidate_tail->operand_count ||
      !loom_scf_region_branch_tail_op_can_factor(rewriter->module,
                                                 reference_tail) ||
      !loom_scf_region_branch_tail_op_can_factor(rewriter->module,
                                                 candidate_tail)) {
    return false;
  }
  const loom_op_vtable_t* tail_vtable =
      loom_op_vtable(rewriter->module, reference_tail);
  const uint8_t operand_segment_count =
      loom_op_vtable_operand_segment_count(tail_vtable);
  if (operand_segment_count > 0 &&
      memcmp(loom_op_const_operand_segment_counts(reference_tail),
             loom_op_const_operand_segment_counts(candidate_tail),
             (iree_host_size_t)operand_segment_count * sizeof(uint16_t)) != 0) {
    return false;
  }
  if (!loom_scf_region_branch_tail_result_has_single_yield_use(
          rewriter->module, reference_tail) ||
      !loom_scf_region_branch_tail_result_has_single_yield_use(
          rewriter->module, candidate_tail)) {
    return false;
  }
  if (!loom_scf_region_branch_tail_attrs_match(reference_tail,
                                               candidate_tail)) {
    return false;
  }

  loom_value_id_t branch_result = loom_op_const_results(branch_op)[0];
  if (branch_result == LOOM_VALUE_ID_INVALID ||
      branch_result >= rewriter->module->values.count) {
    return false;
  }
  loom_type_t result_type =
      loom_module_value_type(rewriter->module, branch_result);
  if (!loom_type_equal(
          result_type,
          loom_module_value_type(rewriter->module,
                                 loom_op_const_results(reference_tail)[0])) ||
      !loom_type_equal(
          result_type,
          loom_module_value_type(rewriter->module,
                                 loom_op_const_results(candidate_tail)[0]))) {
    return false;
  }

  const loom_value_id_t* reference_operands =
      loom_op_const_operands(reference_tail);
  const loom_value_id_t* candidate_operands =
      loom_op_const_operands(candidate_tail);
  const bool has_access_path = iree_any_bit_set(
      tail_vtable->operand_role_mask, LOOM_OPERAND_ROLE_MASK_ACCESS_PATH);
  for (uint16_t i = 0; i < reference_tail->operand_count; ++i) {
    if (reference_operands[i] == LOOM_VALUE_ID_INVALID ||
        reference_operands[i] >= rewriter->module->values.count ||
        candidate_operands[i] == LOOM_VALUE_ID_INVALID ||
        candidate_operands[i] >= rewriter->module->values.count) {
      return false;
    }
    loom_type_t reference_type =
        loom_module_value_type(rewriter->module, reference_operands[i]);
    // Factoring would yield this operand through a new region result. A
    // managed operand may only be borrowed by the original tail (ref.borrow,
    // for example); introducing that result would consume its source owner.
    // Operand equality does not establish a lifetime-preserving transfer.
    if (loom_type_is_reference(reference_type)) {
      return false;
    }
    if (!loom_type_equal(
            reference_type,
            loom_module_value_type(rewriter->module, candidate_operands[i]))) {
      return false;
    }
    // Selecting between distinct storage roots erases the single-root facts
    // needed by later memory lowering. Selecting an aggregate/root or
    // coordinate on an access path similarly hides the branch-local relation
    // that can make a projection static after specialization or unrolling.
    // Keep both forms branch-local unless the relevant operand is already
    // common to every branch.
    if (reference_operands[i] != candidate_operands[i] &&
        (loom_scf_type_is_storage_root_or_projection(reference_type) ||
         (has_access_path &&
          loom_op_operand_role_at(tail_vtable, reference_tail, i) ==
              LOOM_OPERAND_ROLE_ACCESS_PATH))) {
      return false;
    }
  }
  // Attributes and operand types are identical across every exhaustive branch.
  // Any SSA value embedded in those shared payloads must therefore dominate
  // the branch op: a value defined inside one mutually exclusive region cannot
  // be referenced from another. Verification establishes that invariant at the
  // public IR boundary, so factoring consumes it without rebuilding dominance.
  return true;
}

static iree_status_t loom_scf_region_branch_build_empty_clone(
    loom_rewriter_t* rewriter, const loom_op_t* branch_op,
    const loom_type_t* result_types, uint16_t result_count,
    loom_op_t** out_new_branch) {
  IREE_RETURN_IF_ERROR(loom_builder_allocate_op(
      &rewriter->builder, branch_op->kind, branch_op->operand_count,
      result_count, branch_op->region_count, /*tied_result_count=*/0,
      branch_op->attribute_count, branch_op->location, out_new_branch));
  (*out_new_branch)->instance_flags = branch_op->instance_flags;
  (*out_new_branch)->traits = branch_op->traits;
  (*out_new_branch)->intrinsic_read_spaces = branch_op->intrinsic_read_spaces;
  (*out_new_branch)->intrinsic_write_spaces = branch_op->intrinsic_write_spaces;

  if (branch_op->operand_count > 0) {
    memcpy(
        loom_op_operands(*out_new_branch), loom_op_const_operands(branch_op),
        (iree_host_size_t)branch_op->operand_count * sizeof(loom_value_id_t));
  }
  if (branch_op->attribute_count > 0) {
    memcpy(loom_op_attrs(*out_new_branch), loom_op_const_attrs(branch_op),
           (iree_host_size_t)branch_op->attribute_count *
               sizeof(loom_attribute_t));
  }

  for (uint8_t i = 0; i < branch_op->region_count; ++i) {
    loom_region_t* new_region = NULL;
    IREE_RETURN_IF_ERROR(
        loom_module_allocate_region(rewriter->module, 1, &new_region));
    loom_op_set_region(*out_new_branch, i, new_region);
  }

  loom_value_id_t* new_results = loom_op_results(*out_new_branch);
  for (uint16_t i = 0; i < result_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_builder_define_value(
        &rewriter->builder, result_types[i], &new_results[i]));
  }
  return loom_builder_finalize_op(&rewriter->builder, *out_new_branch);
}

static iree_status_t loom_scf_region_branch_build_operand_yield(
    loom_rewriter_t* rewriter, loom_region_branch_t branch,
    uint8_t region_index, const loom_value_id_t* values, uint16_t count,
    loom_location_id_t location, loom_op_t** out_yield) {
  loom_region_t* region =
      loom_region_branch_region(rewriter->module, branch, region_index);
  if (!region) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "region branch operand yield has no region");
  }
  loom_builder_ip_t saved_ip =
      loom_builder_enter_region(&rewriter->builder, branch.op, region);
  iree_status_t status = loom_region_branch_build_region_terminator(
      &rewriter->builder, rewriter->module, branch, region_index, values, count,
      location, out_yield);
  loom_builder_restore(&rewriter->builder, saved_ip);
  return status;
}

static iree_status_t loom_scf_region_branch_clone_tail_after_branch(
    loom_rewriter_t* rewriter, const loom_op_t* branch_op,
    const loom_op_t* tail_op, loom_op_t* new_branch, loom_type_t result_type,
    loom_op_t** out_cloned_tail) {
  loom_builder_set_after(&rewriter->builder, new_branch);
  const loom_op_vtable_t* tail_vtable =
      loom_op_vtable(rewriter->module, tail_op);
  const uint8_t operand_segment_count =
      loom_op_vtable_operand_segment_count(tail_vtable);
  if (operand_segment_count > 0) {
    IREE_RETURN_IF_ERROR(loom_builder_allocate_segmented_op(
        &rewriter->builder, tail_op->kind, tail_op->operand_count,
        loom_op_const_operand_segment_counts(tail_op), operand_segment_count,
        tail_op->result_count, /*region_count=*/0, /*tied_result_count=*/0,
        tail_op->attribute_count, tail_op->location, out_cloned_tail));
  } else {
    IREE_RETURN_IF_ERROR(loom_builder_allocate_op(
        &rewriter->builder, tail_op->kind, tail_op->operand_count,
        tail_op->result_count, /*region_count=*/0, /*tied_result_count=*/0,
        tail_op->attribute_count, tail_op->location, out_cloned_tail));
  }
  (*out_cloned_tail)->instance_flags = tail_op->instance_flags;
  (*out_cloned_tail)->traits = tail_op->traits;
  (*out_cloned_tail)->intrinsic_read_spaces = tail_op->intrinsic_read_spaces;
  (*out_cloned_tail)->intrinsic_write_spaces = tail_op->intrinsic_write_spaces;

  loom_value_slice_t new_branch_results = {
      .values = loom_op_results(new_branch),
      .count = new_branch->result_count,
  };
  if (tail_op->operand_count > 0) {
    memcpy(loom_op_operands(*out_cloned_tail), new_branch_results.values,
           (iree_host_size_t)tail_op->operand_count * sizeof(loom_value_id_t));
  }
  loom_value_id_t result = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_builder_define_value(&rewriter->builder, result_type, &result));
  loom_op_results(*out_cloned_tail)[0] = result;
  if (tail_op->attribute_count > 0) {
    memcpy(
        loom_op_attrs(*out_cloned_tail), loom_op_const_attrs(tail_op),
        (iree_host_size_t)tail_op->attribute_count * sizeof(loom_attribute_t));
  }
  return loom_builder_finalize_op(&rewriter->builder, *out_cloned_tail);
}

static iree_status_t loom_scf_region_branch_factor_common_tail(
    loom_op_t* op, loom_rewriter_t* rewriter) {
  if (op->result_count != 1 || op->tied_result_count != 0) {
    return iree_ok_status();
  }
  loom_region_branch_t branch = loom_region_branch_cast(rewriter->module, op);
  if (!loom_region_branch_isa(branch) || op->region_count == 0) {
    return iree_ok_status();
  }

  loom_op_t** tail_ops = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      rewriter->arena, op->region_count, sizeof(*tail_ops), (void**)&tail_ops));

  for (uint8_t i = 0; i < op->region_count; ++i) {
    loom_region_t* region =
        loom_region_branch_region(rewriter->module, branch, i);
    if (!region || region->block_count != 1) {
      return iree_ok_status();
    }
    loom_block_t* block = loom_region_entry_block(region);
    loom_op_t* terminator =
        loom_region_branch_region_terminator(rewriter->module, branch, i);
    if (!block || !terminator || terminator->operand_count != 1) {
      return iree_ok_status();
    }
    tail_ops[i] = loom_scf_region_branch_tail_op_from_yielded_value(
        rewriter->module, block, terminator, loom_op_operands(terminator)[0]);
    if (!tail_ops[i]) {
      return iree_ok_status();
    }
  }

  loom_op_t* reference_tail = tail_ops[0];
  for (uint8_t i = 0; i < op->region_count; ++i) {
    if (!loom_scf_region_branch_tail_ops_match(rewriter, op, reference_tail,
                                               tail_ops[i])) {
      return iree_ok_status();
    }
  }

  loom_type_t* operand_types = NULL;
  const loom_value_id_t* reference_tail_operands =
      loom_op_const_operands(reference_tail);
  if (reference_tail->operand_count > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        rewriter->arena, reference_tail->operand_count, sizeof(*operand_types),
        (void**)&operand_types));
    for (uint16_t i = 0; i < reference_tail->operand_count; ++i) {
      operand_types[i] =
          loom_module_value_type(rewriter->module, reference_tail_operands[i]);
    }
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* new_branch_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_region_branch_build_empty_clone(
      rewriter, op, operand_types, reference_tail->operand_count,
      &new_branch_op));
  loom_region_branch_t new_branch =
      loom_region_branch_cast(rewriter->module, new_branch_op);

  for (uint8_t i = 0; i < op->region_count; ++i) {
    loom_op_t* new_terminator = NULL;
    IREE_RETURN_IF_ERROR(loom_scf_region_branch_build_operand_yield(
        rewriter, new_branch, i, loom_op_const_operands(tail_ops[i]),
        reference_tail->operand_count, op->location, &new_terminator));
    if (!new_terminator) {
      return iree_ok_status();
    }
    loom_region_t* old_region =
        loom_region_branch_region(rewriter->module, branch, i);
    IREE_RETURN_IF_ERROR(loom_scf_move_region_body_before_op(
        rewriter, old_region, tail_ops[i], new_terminator));
  }

  loom_type_t old_result_type =
      loom_module_value_type(rewriter->module, loom_op_const_results(op)[0]);
  loom_op_t* cloned_tail = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_region_branch_clone_tail_after_branch(
      rewriter, op, reference_tail, new_branch_op, old_result_type,
      &cloned_tail));

  loom_value_id_t replacement = loom_op_results(cloned_tail)[0];
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement,
                                                  1);
}

//===----------------------------------------------------------------------===//
// scf.switch
//===----------------------------------------------------------------------===//

static bool loom_scf_switch_selected_region(loom_rewriter_t* rewriter,
                                            loom_op_t* op,
                                            loom_region_t** out_region,
                                            uint8_t* out_region_index) {
  *out_region = NULL;
  *out_region_index = UINT8_MAX;
  int64_t selector = 0;
  if (!loom_scf_value_facts_are_exact_i64(
          rewriter, loom_scf_switch_selector(op), &selector)) {
    return false;
  }

  loom_attribute_t case_keys = loom_scf_switch_case_keys(op);
  if (case_keys.kind != LOOM_ATTR_I64_ARRAY ||
      (case_keys.count > 0 && !case_keys.i64_array)) {
    return false;
  }
  loom_region_slice_t case_regions = loom_scf_switch_case_regions(op);
  if (case_regions.count != case_keys.count) {
    return false;
  }

  for (uint16_t i = 0; i < case_keys.count; ++i) {
    if (case_keys.i64_array[i] == selector) {
      *out_region = case_regions.regions[i];
      *out_region_index = (uint8_t)(i + 1);
      return true;
    }
  }
  *out_region = loom_scf_switch_default_region(op);
  *out_region_index = 0;
  return true;
}

static bool loom_scf_switch_yielded_value_types_match_results(
    const loom_module_t* module, const loom_op_t* op,
    loom_value_slice_t yielded_values) {
  const loom_value_id_t* results = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    if (results[i] == LOOM_VALUE_ID_INVALID ||
        results[i] >= module->values.count) {
      return false;
    }
    loom_value_id_t yielded_value = yielded_values.values[i];
    if (yielded_value == LOOM_VALUE_ID_INVALID ||
        yielded_value >= module->values.count) {
      return false;
    }
    loom_type_t result_type = loom_module_value_type(module, results[i]);
    loom_type_t yielded_type = loom_module_value_type(module, yielded_value);
    if (!loom_type_equal(result_type, yielded_type)) {
      return false;
    }
  }
  return true;
}

static iree_status_t loom_scf_switch_selectify_yield_only(
    loom_op_t* op, loom_rewriter_t* rewriter) {
  if (op->result_count == 0 || op->tied_result_count != 0 ||
      !loom_scf_results_can_selectify(rewriter->module, op)) {
    return iree_ok_status();
  }
  loom_region_branch_t branch = loom_region_branch_cast(rewriter->module, op);
  if (!loom_region_branch_isa(branch)) {
    return iree_ok_status();
  }

  loom_attribute_t case_keys = loom_scf_switch_case_keys(op);
  if (case_keys.kind != LOOM_ATTR_I64_ARRAY ||
      (case_keys.count > 0 && !case_keys.i64_array)) {
    return iree_ok_status();
  }
  loom_region_slice_t case_regions = loom_scf_switch_case_regions(op);
  if (case_regions.count != case_keys.count) {
    return iree_ok_status();
  }

  iree_host_size_t row_count = (iree_host_size_t)case_keys.count + 1;
  iree_host_size_t value_count = 0;
  if (!iree_host_size_checked_mul(row_count, op->result_count, &value_count)) {
    return iree_ok_status();
  }
  if (value_count > UINT16_MAX - 1) {
    return iree_ok_status();
  }

  loom_value_slice_t yielded_values = {0};
  for (uint16_t row = 0; row < case_regions.count; ++row) {
    if (!loom_region_branch_region_yield_only_operands(
            rewriter->module, branch, (uint8_t)(row + 1), op->result_count,
            &yielded_values) ||
        !loom_scf_switch_yielded_value_types_match_results(rewriter->module, op,
                                                           yielded_values)) {
      return iree_ok_status();
    }
  }

  if (!loom_region_branch_region_yield_only_operands(
          rewriter->module, branch, /*region_index=*/0, op->result_count,
          &yielded_values) ||
      !loom_scf_switch_yielded_value_types_match_results(rewriter->module, op,
                                                         yielded_values)) {
    return iree_ok_status();
  }

  loom_value_id_t* lookup_values = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(rewriter->arena, value_count,
                                                 sizeof(*lookup_values),
                                                 (void**)&lookup_values));
  for (uint16_t row = 0; row < case_regions.count; ++row) {
    if (!loom_region_branch_region_yield_only_operands(
            rewriter->module, branch, (uint8_t)(row + 1), op->result_count,
            &yielded_values)) {
      return iree_ok_status();
    }
    memcpy(lookup_values + (iree_host_size_t)row * op->result_count,
           yielded_values.values,
           (iree_host_size_t)op->result_count * sizeof(*lookup_values));
  }
  if (!loom_region_branch_region_yield_only_operands(
          rewriter->module, branch, /*region_index=*/0, op->result_count,
          &yielded_values)) {
    return iree_ok_status();
  }
  memcpy(lookup_values + (iree_host_size_t)case_keys.count * op->result_count,
         yielded_values.values,
         (iree_host_size_t)op->result_count * sizeof(*lookup_values));

  loom_type_t* result_types = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(rewriter->arena, op->result_count,
                                sizeof(*result_types), (void**)&result_types));
  const loom_value_id_t* old_results = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    if (old_results[i] == LOOM_VALUE_ID_INVALID ||
        old_results[i] >= rewriter->module->values.count) {
      return iree_ok_status();
    }
    result_types[i] = loom_module_value_type(rewriter->module, old_results[i]);
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* lookup_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_lookup_build(
      &rewriter->builder, loom_scf_switch_selector(op), case_keys.i64_array,
      case_keys.count, lookup_values, value_count, result_types,
      op->result_count, /*tied_results=*/NULL, /*tied_result_count=*/0,
      op->location, &lookup_op));

  loom_value_slice_t replacements = loom_scf_lookup_results(lookup_op);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, replacements.values, replacements.count, value_checkpoint));
  return loom_rewriter_replace_all_uses_and_erase(
      rewriter, op, replacements.values, replacements.count);
}

iree_status_t loom_scf_switch_canonicalize(loom_op_t* op,
                                           loom_rewriter_t* rewriter) {
  loom_region_t* selected_region = NULL;
  uint8_t selected_region_index = UINT8_MAX;
  if (!loom_scf_switch_selected_region(rewriter, op, &selected_region,
                                       &selected_region_index)) {
    IREE_RETURN_IF_ERROR(
        loom_scf_region_branch_factor_common_tail(op, rewriter));
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
      return iree_ok_status();
    }
    return loom_scf_switch_selectify_yield_only(op, rewriter);
  }

  loom_region_branch_t branch = loom_region_branch_cast(rewriter->module, op);
  loom_op_t* yield = loom_region_branch_region_terminator(
      rewriter->module, branch, selected_region_index);
  if (!yield) {
    return iree_ok_status();
  }

  loom_value_slice_t yielded_values = {
      .values = loom_op_operands(yield),
      .count = yield->operand_count,
  };
  if (yielded_values.count != op->result_count) {
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(loom_scf_move_region_body_before_op(
      rewriter, selected_region, yield, op));

  return loom_scf_replace_results_and_erase(op, rewriter, yielded_values.values,
                                            yielded_values.count);
}

//===----------------------------------------------------------------------===//
// scf.if
//===----------------------------------------------------------------------===//

enum {
  // Maximum non-fact execution cost per arm that if-conversion may execute
  // eagerly.
  LOOM_SCF_IF_SELECTIFY_MAX_EAGER_EXECUTION_COST = 4,
};

static bool loom_scf_if_regions_are_discardable(const loom_op_t* op) {
  // Read-only branch work with no yielded observer is dead. Writes,
  // independently observable execution, convergence, and hints are retained
  // because they affect memory, runtime behavior, participant-set semantics,
  // or requested code-generation shape.
  if (loom_op_regions_have_write_effects(op)) {
    return false;
  }
  if (loom_op_regions_have_convergent_effects(op)) {
    return false;
  }
  if (loom_op_regions_have_observable_effects(op)) {
    return false;
  }
  return !loom_op_regions_have_hints(op);
}

static iree_status_t loom_scf_if_fold_exact_boolean_yields(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_folded) {
  *out_folded = false;
  if (op->result_count != 1 || op->tied_result_count != 0) {
    return iree_ok_status();
  }
  if (!loom_scf_if_regions_are_discardable(op)) {
    return iree_ok_status();
  }

  loom_value_id_t result = loom_op_const_results(op)[0];
  loom_type_t result_type = loom_module_value_type(rewriter->module, result);
  if (!loom_type_is_scalar(result_type) ||
      loom_type_element_type(result_type) != LOOM_SCALAR_TYPE_I1) {
    return iree_ok_status();
  }

  loom_op_t* then_yield =
      loom_scf_region_terminator(loom_scf_if_then_region(op));
  loom_region_t* else_region = loom_scf_if_else_region(op);
  if (!else_region) {
    return iree_ok_status();
  }
  loom_op_t* else_yield = loom_scf_region_terminator(else_region);
  if (!then_yield || !else_yield) {
    return iree_ok_status();
  }

  loom_value_slice_t then_values = loom_scf_yield_values(then_yield);
  loom_value_slice_t else_values = loom_scf_yield_values(else_yield);
  if (then_values.count != 1 || else_values.count != 1) {
    return iree_ok_status();
  }

  bool then_value = false;
  bool else_value = false;
  if (!loom_value_facts_as_exact_bool(
          loom_rewriter_value_facts(rewriter, then_values.values[0]),
          &then_value) ||
      !loom_value_facts_as_exact_bool(
          loom_rewriter_value_facts(rewriter, else_values.values[0]),
          &else_value)) {
    return iree_ok_status();
  }

  loom_value_id_t replacement = LOOM_VALUE_ID_INVALID;
  if (then_value && !else_value) {
    replacement = loom_scf_if_condition(op);
  } else if (then_value == else_value) {
    loom_builder_set_before(&rewriter->builder, op);
    loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
    IREE_RETURN_IF_ERROR(loom_rewriter_build_constant(
        rewriter, loom_value_facts_exact_i64(then_value ? 1 : 0), result_type,
        op->location, &replacement));
    IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
        rewriter, op, &replacement, 1, value_checkpoint));
  } else {
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  *out_folded = true;
  return iree_ok_status();
}

static bool loom_scf_value_has_no_uses(const loom_module_t* module,
                                       loom_value_id_t value_id) {
  if (value_id == LOOM_VALUE_ID_INVALID || value_id >= module->values.count) {
    return false;
  }
  const loom_value_t* value = loom_module_value(module, value_id);
  return loom_value_has_no_uses(value) &&
         !loom_value_has_attribute_uses(value) &&
         !loom_module_value_has_type_uses(module, value_id);
}

static iree_status_t loom_scf_if_erase_if_effect_free_resultless(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_erased) {
  *out_erased = false;
  if (op->result_count != 0) {
    return iree_ok_status();
  }
  if (!loom_scf_if_regions_are_discardable(op)) {
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, op));
  *out_erased = true;
  return iree_ok_status();
}

static iree_status_t loom_scf_if_compact_results(loom_op_t* op,
                                                 loom_rewriter_t* rewriter) {
  if (op->result_count == 0 || op->tied_result_count != 0) {
    return iree_ok_status();
  }

  loom_op_t* then_yield =
      loom_scf_region_terminator(loom_scf_if_then_region(op));
  loom_region_t* else_region = loom_scf_if_else_region(op);
  if (!else_region) {
    return iree_ok_status();
  }
  loom_op_t* else_yield = loom_scf_region_terminator(else_region);
  if (!then_yield || !else_yield) {
    return iree_ok_status();
  }

  loom_value_slice_t then_values = loom_scf_yield_values(then_yield);
  loom_value_slice_t else_values = loom_scf_yield_values(else_yield);
  if (then_values.count != op->result_count ||
      else_values.count != op->result_count) {
    return iree_ok_status();
  }

  const loom_value_id_t* old_results = loom_op_const_results(op);
  bool* forwarded_results = NULL;
  bool* dropped_results = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      rewriter->arena, op->result_count, sizeof(*forwarded_results),
      (void**)&forwarded_results));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      rewriter->arena, op->result_count, sizeof(*dropped_results),
      (void**)&dropped_results));
  uint16_t dropped_count = 0;
  for (uint16_t i = 0; i < op->result_count; ++i) {
    forwarded_results[i] = then_values.values[i] == else_values.values[i];
    dropped_results[i] =
        forwarded_results[i] ||
        loom_scf_value_has_no_uses(rewriter->module, old_results[i]);
    if (dropped_results[i]) {
      ++dropped_count;
    }
  }
  if (dropped_count == 0) {
    return iree_ok_status();
  }

  loom_value_id_t* replacements = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(rewriter->arena, op->result_count,
                                sizeof(*replacements), (void**)&replacements));

  if (dropped_count == op->result_count &&
      loom_scf_if_regions_are_discardable(op)) {
    for (uint16_t i = 0; i < op->result_count; ++i) {
      replacements[i] =
          forwarded_results[i] ? then_values.values[i] : old_results[i];
    }
    IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_and_erase(
        rewriter, op, replacements, op->result_count));
    return iree_ok_status();
  }

  uint16_t kept_count = (uint16_t)(op->result_count - dropped_count);
  loom_type_t* kept_result_types = NULL;
  loom_value_id_t* kept_then_values = NULL;
  loom_value_id_t* kept_else_values = NULL;
  if (kept_count > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(rewriter->arena, kept_count,
                                                   sizeof(*kept_result_types),
                                                   (void**)&kept_result_types));
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(rewriter->arena, kept_count,
                                                   sizeof(*kept_then_values),
                                                   (void**)&kept_then_values));
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(rewriter->arena, kept_count,
                                                   sizeof(*kept_else_values),
                                                   (void**)&kept_else_values));
  }

  uint16_t kept_ordinal = 0;
  for (uint16_t i = 0; i < op->result_count; ++i) {
    if (dropped_results[i]) {
      continue;
    }
    kept_result_types[kept_ordinal] =
        loom_module_value_type(rewriter->module, old_results[i]);
    kept_then_values[kept_ordinal] = then_values.values[i];
    kept_else_values[kept_ordinal] = else_values.values[i];
    ++kept_ordinal;
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* new_if = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_if_build(
      &rewriter->builder, LOOM_SCF_IF_BUILD_FLAG_HAS_ELSE_REGION,
      loom_scf_if_condition(op), kept_result_types, kept_count,
      /*tied_results=*/NULL, /*tied_result_count=*/0, op->location, &new_if));

  loom_region_t* new_then_region = loom_scf_if_then_region(new_if);
  loom_builder_ip_t saved_ip =
      loom_builder_enter_region(&rewriter->builder, new_if, new_then_region);
  loom_op_t* new_then_yield = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&rewriter->builder,
                                            kept_then_values, kept_count,
                                            op->location, &new_then_yield));
  loom_builder_restore(&rewriter->builder, saved_ip);

  loom_region_t* new_else_region = loom_scf_if_else_region(new_if);
  saved_ip =
      loom_builder_enter_region(&rewriter->builder, new_if, new_else_region);
  loom_op_t* new_else_yield = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&rewriter->builder,
                                            kept_else_values, kept_count,
                                            op->location, &new_else_yield));
  loom_builder_restore(&rewriter->builder, saved_ip);

  IREE_RETURN_IF_ERROR(loom_scf_move_region_body_before_op(
      rewriter, loom_scf_if_then_region(op), then_yield, new_then_yield));
  IREE_RETURN_IF_ERROR(loom_scf_move_region_body_before_op(
      rewriter, else_region, else_yield, new_else_yield));

  kept_ordinal = 0;
  loom_value_slice_t new_results = loom_scf_if_results(new_if);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    if (!dropped_results[i]) {
      replacements[i] = new_results.values[kept_ordinal++];
    } else if (forwarded_results[i]) {
      replacements[i] = then_values.values[i];
    } else {
      replacements[i] = old_results[i];
    }
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, replacements, op->result_count, value_checkpoint));
  IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_and_erase(
      rewriter, op, replacements, op->result_count));
  return iree_ok_status();
}

static iree_status_t loom_scf_if_build_select(loom_op_t* op, loom_type_t type,
                                              loom_value_id_t true_value,
                                              loom_value_id_t false_value,
                                              loom_rewriter_t* rewriter,
                                              loom_value_id_t* out_result) {
  loom_op_t* select_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_select_build(
      &rewriter->builder, loom_scf_if_condition(op), true_value, false_value,
      type, op->location, &select_op));
  *out_result = loom_scf_select_result(select_op);
  return iree_ok_status();
}

static bool loom_scf_if_block_can_selectify(
    const loom_module_t* module, const loom_block_t* block,
    const loom_op_t* yield, bool* out_has_fact_identities,
    bool* out_requires_execution_proof) {
  *out_has_fact_identities = false;
  *out_requires_execution_proof = false;
  if (!block || block->arg_count != 0 || !yield) {
    return false;
  }
  uint16_t eager_execution_cost = 0;
  for (const loom_op_t* child_op = block->first_op; child_op != yield;
       child_op = child_op->next_op) {
    if (!child_op || iree_any_bit_set(child_op->flags, LOOM_OP_FLAG_DEAD)) {
      return false;
    }
    const loom_trait_flags_t traits =
        loom_op_effective_traits(module, child_op);
    if (loom_scf_if_op_is_strippable_fact_identity(module, child_op, traits)) {
      *out_has_fact_identities = true;
    } else {
      const loom_op_semantics_t semantics = loom_op_semantics(module, child_op);
      if (child_op->region_count != 0 ||
          !loom_motion_op_is_speculation_compatible_with_traits(
              module, child_op, traits)) {
        return false;
      }
      if (!loom_traits_are_safe_to_speculate(traits)) {
        if (semantics.execution_condition == LOOM_EXECUTION_CONDITION_NONE) {
          return false;
        }
        *out_requires_execution_proof = true;
      }
      const uint8_t op_cost = semantics.eager_execution_cost;
      if (op_cost == 0 ||
          op_cost > LOOM_SCF_IF_SELECTIFY_MAX_EAGER_EXECUTION_COST -
                        eager_execution_cost) {
        return false;
      }
      eager_execution_cost += op_cost;
    }
  }
  return true;
}

static iree_status_t loom_scf_if_strip_branch_fact_identities(
    loom_rewriter_t* rewriter, loom_block_t* block, const loom_op_t* yield) {
  loom_op_t* child_op = block->first_op;
  while (child_op && child_op != yield) {
    loom_op_t* next_child_op = child_op->next_op;
    loom_trait_flags_t traits =
        loom_op_effective_traits(rewriter->module, child_op);
    if (loom_scf_if_op_is_strippable_fact_identity(rewriter->module, child_op,
                                                   traits)) {
      loom_value_id_t replacement = loom_op_operands(child_op)[0];
      IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_and_erase(
          rewriter, child_op, &replacement, 1));
    }
    child_op = next_child_op;
  }
  return iree_ok_status();
}

static iree_status_t loom_scf_if_selectify_yield_only(
    loom_op_t* op, loom_rewriter_t* rewriter) {
  if (op->result_count == 0 || op->tied_result_count != 0) {
    return iree_ok_status();
  }

  loom_region_t* then_region = loom_scf_if_then_region(op);
  loom_region_t* else_region = loom_scf_if_else_region(op);
  if (!else_region) {
    return iree_ok_status();
  }
  loom_op_t* then_yield = loom_scf_region_terminator(then_region);
  loom_op_t* else_yield = loom_scf_region_terminator(else_region);
  if (!then_yield || !else_yield) {
    return iree_ok_status();
  }

  loom_block_t* then_block = loom_region_entry_block(then_region);
  loom_block_t* else_block = loom_region_entry_block(else_region);
  if (then_block->first_op != then_yield ||
      else_block->first_op != else_yield) {
    return iree_ok_status();
  }

  loom_value_slice_t then_values = loom_scf_yield_values(then_yield);
  loom_value_slice_t else_values = loom_scf_yield_values(else_yield);
  if (then_values.count != op->result_count ||
      else_values.count != op->result_count) {
    return iree_ok_status();
  }

  const loom_value_id_t* old_results = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    loom_type_t result_type =
        loom_module_value_type(rewriter->module, old_results[i]);
    if (!loom_type_equal(
            result_type,
            loom_module_value_type(rewriter->module, then_values.values[i])) ||
        !loom_type_equal(
            result_type,
            loom_module_value_type(rewriter->module, else_values.values[i]))) {
      return iree_ok_status();
    }
  }

  loom_value_id_t* replacements = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(rewriter->arena, op->result_count,
                                sizeof(*replacements), (void**)&replacements));
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    loom_type_t result_type =
        loom_module_value_type(rewriter->module, old_results[i]);
    IREE_RETURN_IF_ERROR(loom_scf_if_build_select(
        op, result_type, then_values.values[i], else_values.values[i], rewriter,
        &replacements[i]));
  }

  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, replacements, op->result_count, value_checkpoint));
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, replacements,
                                                  op->result_count);
}

static bool loom_scf_if_type_has_materializable_integer_facts(
    loom_type_t type) {
  if (!loom_type_is_scalar(type)) {
    return false;
  }
  const loom_scalar_type_t scalar_type = loom_type_element_type(type);
  return loom_scalar_type_is_integer(scalar_type) ||
         scalar_type == LOOM_SCALAR_TYPE_INDEX ||
         scalar_type == LOOM_SCALAR_TYPE_OFFSET;
}

static bool loom_scf_if_has_structured_integer_refinements(
    loom_op_t* op, loom_rewriter_t* rewriter) {
  IREE_ASSERT(rewriter->fact_table);
  const loom_value_id_t* results = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    const loom_type_t type =
        loom_module_value_type(rewriter->module, results[i]);
    if (!loom_scf_if_type_has_materializable_integer_facts(type)) {
      continue;
    }
    const loom_value_facts_t carrier_facts =
        loom_index_integer_carrier_domain_facts(&rewriter->fact_table->context,
                                                loom_type_element_type(type));
    const loom_value_facts_t structured_facts =
        loom_value_fact_table_lookup(rewriter->fact_table, results[i]);
    loom_predicate_t predicates[LOOM_VALUE_FACT_INTEGER_REFINEMENT_CAPACITY];
    if (loom_value_facts_export_integer_refinements(
            results[i], carrier_facts, structured_facts, predicates,
            IREE_ARRAYSIZE(predicates)) != 0) {
      return true;
    }
  }
  return false;
}

static iree_status_t loom_scf_if_apply_selectification(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_region_t* then_region,
    loom_block_t* then_block, loom_op_t* then_yield, loom_region_t* else_region,
    loom_block_t* else_block, loom_op_t* else_yield,
    const loom_scf_if_selectification_facts_t* result_facts) {
  IREE_RETURN_IF_ERROR(loom_scf_if_strip_branch_fact_identities(
      rewriter, then_block, then_yield));
  IREE_RETURN_IF_ERROR(loom_scf_if_strip_branch_fact_identities(
      rewriter, else_block, else_yield));

  IREE_RETURN_IF_ERROR(loom_scf_move_region_body_before_op(
      rewriter, then_region, then_yield, op));
  IREE_RETURN_IF_ERROR(loom_scf_move_region_body_before_op(
      rewriter, else_region, else_yield, op));

  const loom_value_slice_t then_values = loom_scf_yield_values(then_yield);
  const loom_value_slice_t else_values = loom_scf_yield_values(else_yield);
  loom_value_id_t* replacements = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(rewriter->arena, op->result_count,
                                sizeof(*replacements), (void**)&replacements));
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  const loom_value_id_t* old_results = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    const loom_type_t result_type =
        loom_module_value_type(rewriter->module, old_results[i]);
    IREE_RETURN_IF_ERROR(loom_scf_if_build_select(
        op, result_type, then_values.values[i], else_values.values[i], rewriter,
        &replacements[i]));
  }
  if (result_facts) {
    IREE_RETURN_IF_ERROR(loom_scf_if_materialize_preserved_result_facts(
        op, rewriter, result_facts, replacements));
  }

  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, replacements, op->result_count, value_checkpoint));
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, replacements,
                                                  op->result_count);
}

static iree_status_t loom_scf_if_selectify_speculatable_values(
    loom_op_t* op, loom_rewriter_t* rewriter) {
  if (op->result_count == 0 || op->tied_result_count != 0) {
    return iree_ok_status();
  }

  loom_region_t* then_region = loom_scf_if_then_region(op);
  loom_region_t* else_region = loom_scf_if_else_region(op);
  if (!else_region) {
    return iree_ok_status();
  }
  loom_op_t* then_yield = loom_scf_region_terminator(then_region);
  loom_op_t* else_yield = loom_scf_region_terminator(else_region);
  if (!then_yield || !else_yield) {
    return iree_ok_status();
  }

  loom_block_t* then_block = loom_region_entry_block(then_region);
  loom_block_t* else_block = loom_region_entry_block(else_region);
  bool then_has_fact_identities = false;
  bool else_has_fact_identities = false;
  bool then_requires_execution_proof = false;
  bool else_requires_execution_proof = false;
  if (!loom_scf_if_block_can_selectify(rewriter->module, then_block, then_yield,
                                       &then_has_fact_identities,
                                       &then_requires_execution_proof) ||
      !loom_scf_if_block_can_selectify(rewriter->module, else_block, else_yield,
                                       &else_has_fact_identities,
                                       &else_requires_execution_proof)) {
    return iree_ok_status();
  }

  loom_value_slice_t then_values = loom_scf_yield_values(then_yield);
  loom_value_slice_t else_values = loom_scf_yield_values(else_yield);
  if (then_values.count != op->result_count ||
      else_values.count != op->result_count) {
    return iree_ok_status();
  }

  const loom_value_id_t* old_results = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    loom_type_t result_type =
        loom_module_value_type(rewriter->module, old_results[i]);
    if (loom_scf_type_is_storage_root_or_projection(result_type) ||
        !loom_type_equal(
            result_type,
            loom_module_value_type(rewriter->module, then_values.values[i])) ||
        !loom_type_equal(
            result_type,
            loom_module_value_type(rewriter->module, else_values.values[i]))) {
      return iree_ok_status();
    }
  }

  const bool requires_execution_proof =
      then_requires_execution_proof || else_requires_execution_proof;
  if (requires_execution_proof && !rewriter->fact_table) {
    return iree_ok_status();
  }
  const bool strips_fact_identities =
      then_has_fact_identities || else_has_fact_identities;
  const bool has_structured_integer_refinements =
      rewriter->fact_table &&
      loom_scf_if_has_structured_integer_refinements(op, rewriter);
  const bool needs_preview =
      rewriter->fact_table &&
      (requires_execution_proof || strips_fact_identities ||
       has_structured_integer_refinements);
  if (!needs_preview) {
    return loom_scf_if_apply_selectification(
        op, rewriter, then_region, then_block, then_yield, else_region,
        else_block, else_yield, /*result_facts=*/NULL);
  }

  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(rewriter->arena->block_pool, &scratch_arena);
  loom_scf_if_selectification_facts_t* result_facts = NULL;
  iree_status_t status =
      iree_arena_allocate_array(&scratch_arena, op->result_count,
                                sizeof(*result_facts), (void**)&result_facts);
  bool can_selectify = false;
  if (iree_status_is_ok(status)) {
    status = loom_scf_if_preview_selectification(
        op, rewriter, then_block, then_yield, else_block, else_yield,
        strips_fact_identities, &scratch_arena, result_facts, &can_selectify);
  }
  if (iree_status_is_ok(status) && can_selectify) {
    status = loom_scf_if_apply_selectification(
        op, rewriter, then_region, then_block, then_yield, else_region,
        else_block, else_yield, result_facts);
  }
  iree_arena_deinitialize(&scratch_arena);
  return status;
}

// A resultless conditional with no true-arm work is a guard on the opposite
// condition. Preserve the false-arm effects in one region and remove the
// empty branch instead of exposing an asymmetric diamond to CFG consumers.
static iree_status_t loom_scf_if_normalize_empty_then(
    loom_op_t* op, loom_rewriter_t* rewriter) {
  if (!loom_scf_if_else_region(op)) {
    return iree_ok_status();
  }
  loom_block_t* then_block =
      loom_region_entry_block(loom_scf_if_then_region(op));
  if (then_block->first_op != then_block->last_op) {
    return iree_ok_status();
  }
  if (!loom_context_resolve_op(rewriter->module->context,
                               LOOM_OP_SCALAR_XORI)) {
    return iree_ok_status();
  }
  loom_region_t* else_region = loom_scf_if_else_region(op);
  loom_op_t* else_yield = loom_region_entry_block(else_region)->last_op;
  loom_builder_set_before(&rewriter->builder, op);
  loom_type_t boolean_type = loom_type_scalar(LOOM_SCALAR_TYPE_I1);
  loom_value_id_t true_value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_rewriter_build_constant(rewriter, loom_value_facts_exact_i64(1),
                                   boolean_type, op->location, &true_value));
  loom_op_t* inverse = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scalar_xori_build(&rewriter->builder, loom_scf_if_condition(op),
                             true_value, boolean_type, op->location, &inverse));
  loom_op_t* replacement = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_if_build(&rewriter->builder, 0,
                                         loom_op_results(inverse)[0], NULL, 0,
                                         NULL, 0, op->location, &replacement));
  loom_builder_ip_t saved = loom_builder_enter_region(
      &rewriter->builder, replacement, loom_scf_if_then_region(replacement));
  loom_op_t* yield = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(&rewriter->builder, NULL, 0,
                                            else_yield->location, &yield));
  loom_builder_restore(&rewriter->builder, saved);
  IREE_RETURN_IF_ERROR(loom_scf_move_region_body_before_op(
      rewriter, else_region, else_yield, yield));
  return loom_rewriter_erase(rewriter, op);
}

iree_status_t loom_scf_if_canonicalize(loom_op_t* op,
                                       loom_rewriter_t* rewriter) {
  bool condition = false;
  if (!loom_value_facts_as_exact_bool(
          loom_rewriter_value_facts(rewriter, loom_scf_if_condition(op)),
          &condition)) {
    bool erased = false;
    IREE_RETURN_IF_ERROR(
        loom_scf_if_erase_if_effect_free_resultless(op, rewriter, &erased));
    if (erased) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_scf_if_compact_results(op, rewriter));
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
      return iree_ok_status();
    }
    if (loom_scf_if_else_region(op)) {
      IREE_RETURN_IF_ERROR(
          loom_scf_region_branch_factor_common_tail(op, rewriter));
      if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
        return iree_ok_status();
      }
    }
    bool exact_boolean_folded = false;
    IREE_RETURN_IF_ERROR(loom_scf_if_fold_exact_boolean_yields(
        op, rewriter, &exact_boolean_folded));
    if (exact_boolean_folded) {
      return iree_ok_status();
    }
    if (!loom_scf_results_can_selectify(rewriter->module, op)) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_scf_if_selectify_yield_only(op, rewriter));
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
      return iree_ok_status();
    }
    if (op->result_count == 0) {
      return loom_scf_if_normalize_empty_then(op, rewriter);
    }
    return loom_scf_if_selectify_speculatable_values(op, rewriter);
  }

  loom_region_t* selected_region =
      condition ? loom_scf_if_then_region(op) : loom_scf_if_else_region(op);
  if (!selected_region) {
    if (op->result_count == 0) {
      return loom_rewriter_erase(rewriter, op);
    }
    return iree_ok_status();
  }
  loom_op_t* yield = loom_scf_region_terminator(selected_region);
  if (!yield) {
    return iree_ok_status();
  }

  loom_value_slice_t yielded_values = loom_scf_yield_values(yield);
  if (yielded_values.count != op->result_count) {
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(loom_scf_move_region_body_before_op(
      rewriter, selected_region, yield, op));

  return loom_scf_replace_results_and_erase(op, rewriter, yielded_values.values,
                                            yielded_values.count);
}
