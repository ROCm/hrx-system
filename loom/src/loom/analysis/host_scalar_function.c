// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/host_scalar_function.h"

#include <inttypes.h>

#include "iree/base/internal/arena.h"
#include "loom/decision/predicate.h"
#include "loom/ir/facts.h"
#include "loom/ir/float_facts.h"
#include "loom/ir/types.h"
#include "loom/ops/func/ops.h"

loom_host_scalar_function_t loom_host_scalar_function_bind(
    const loom_module_t* module, loom_func_like_t function) {
  const loom_symbol_ref_t symbol_ref = loom_func_like_callee(function);
  const loom_symbol_t* symbol = &module->symbols.entries[symbol_ref.symbol_id];
  const loom_block_t* block =
      loom_region_const_entry_block(loom_func_like_body(function));
  const loom_value_slice_t results = loom_func_return_operands(block->last_op);
  uint16_t argument_count = 0;
  const loom_value_id_t* argument_ids =
      loom_func_like_arg_ids(function, &argument_count);
  return (loom_host_scalar_function_t){
      .function = function,
      .name = loom_string_table_get(&module->strings, symbol->name_id),
      .argument_ids = argument_ids,
      .result_ids = results.values,
      .argument_count = argument_count,
      .result_count = results.count,
  };
}

static bool loom_host_scalar_function_argument_facts(
    loom_scalar_type_t scalar_type, uint64_t bits,
    loom_value_facts_t* out_facts) {
  switch (scalar_type) {
    case LOOM_SCALAR_TYPE_INDEX:
    case LOOM_SCALAR_TYPE_I64:
      *out_facts = loom_value_facts_make_signed_raw_bits(bits, 64);
      return true;
    case LOOM_SCALAR_TYPE_OFFSET:
      return loom_value_facts_make_unsigned_raw_bits(bits, 64, out_facts);
    case LOOM_SCALAR_TYPE_I1:
      *out_facts = loom_value_facts_exact_i64((bits & 1) != 0 ? 1 : 0);
      return true;
    case LOOM_SCALAR_TYPE_I8:
    case LOOM_SCALAR_TYPE_I16:
    case LOOM_SCALAR_TYPE_I32:
      *out_facts = loom_value_facts_make_signed_raw_bits(
          bits, loom_scalar_type_bitwidth(scalar_type));
      return true;
    case LOOM_SCALAR_TYPE_F8E4M3:
    case LOOM_SCALAR_TYPE_F8E5M2:
    case LOOM_SCALAR_TYPE_F16:
    case LOOM_SCALAR_TYPE_BF16:
    case LOOM_SCALAR_TYPE_F32:
    case LOOM_SCALAR_TYPE_F64:
      return loom_value_facts_from_float_bits(scalar_type, bits, out_facts);
    default:
      return false;
  }
}

// An integer argument must be one exact value before the function's
// predicates can be decided.
static iree_status_t loom_host_scalar_function_check_exact_argument(
    const loom_module_t* module, const loom_host_scalar_function_t* function,
    uint16_t argument_ordinal, loom_value_facts_t facts) {
  const loom_type_t type =
      loom_module_value_type(module, function->argument_ids[argument_ordinal]);
  if (loom_scalar_type_is_float(loom_type_element_type(type))) {
    return iree_ok_status();
  }
  int64_t exact_value = 0;
  if (!loom_value_facts_as_exact_i64(facts, &exact_value)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "host function '@%.*s' argument %u is outside the "
                            "exact fact domain",
                            (int)function->name.size, function->name.data,
                            (unsigned)argument_ordinal);
  }
  return iree_ok_status();
}

// Returns the facts of |value| if it is one of the function's arguments.
static loom_value_facts_t loom_host_scalar_function_operand_facts(
    const loom_host_scalar_function_t* function,
    const loom_value_facts_t* argument_facts, loom_value_id_t value) {
  for (uint16_t i = 0; i < function->argument_count; ++i) {
    if (function->argument_ids[i] == value) {
      return argument_facts[i];
    }
  }
  return loom_value_facts_unknown();
}

// Checks every function predicate once all arguments are known, so a
// predicate relating two arguments (for example `lt(%m, %n)`) sees both values.
static iree_status_t loom_host_scalar_function_check_predicates(
    const loom_module_t* module, const loom_host_scalar_function_t* function,
    const loom_value_facts_t* argument_facts) {
  uint16_t predicate_count = 0;
  const loom_predicate_t* predicates =
      loom_func_like_predicates(function->function, &predicate_count);
  for (uint16_t i = 0; i < predicate_count; ++i) {
    const loom_predicate_t* predicate = &predicates[i];
    // Floating-point arguments carry exact facts from their bits, so
    // predicates such as `finite` are decided like integer ones. A predicate
    // the facts cannot decide rejects the arguments.
    loom_decision_predicate_operand_t operands[3] = {0};
    for (uint8_t j = 0; j < predicate->arg_count; ++j) {
      if (predicate->arg_tags[j] == LOOM_PRED_ARG_CONST) {
        operands[j].facts = loom_value_facts_exact_i64(predicate->args[j]);
        operands[j].identity = LOOM_DECISION_OPERAND_IDENTITY_NONE;
      } else {
        const loom_value_id_t value = (loom_value_id_t)predicate->args[j];
        operands[j].facts = loom_host_scalar_function_operand_facts(
            function, argument_facts, value);
        operands[j].identity = value;
      }
    }
    if (loom_decision_predicate_evaluate(predicate->kind, operands) !=
        LOOM_DECISION_TRUTH_TRUE) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "host function '@%.*s' arguments violate constraint '%s'",
          (int)function->name.size, function->name.data,
          loom_predicate_kind_name(predicate->kind));
    }
  }
  return iree_ok_status();
}

// Seeds |fact_table| with exact argument facts held in |inputs|. The fact
// table borrows |inputs| until its owner is invalidated, so |inputs| must
// outlive the evaluation.
static iree_status_t loom_host_scalar_function_seed_arguments(
    const loom_module_t* module, const loom_host_scalar_function_t* function,
    const uint64_t* argument_bits, loom_value_fact_table_t* inputs,
    loom_value_fact_table_t* fact_table) {
  loom_value_facts_t* argument_facts = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(fact_table->transient_arena,
                          function->argument_count * sizeof(*argument_facts),
                          (void**)&argument_facts));
  for (uint16_t i = 0; i < function->argument_count; ++i) {
    const loom_type_t type =
        loom_module_value_type(module, function->argument_ids[i]);
    argument_facts[i] = loom_value_facts_unknown();
    if (!loom_host_scalar_function_argument_facts(loom_type_element_type(type),
                                                  argument_bits[i],
                                                  &argument_facts[i])) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "host function '@%.*s' argument %u bit pattern "
                              "cannot be represented as exact facts",
                              (int)function->name.size, function->name.data,
                              (unsigned)i);
    }
    IREE_RETURN_IF_ERROR(loom_host_scalar_function_check_exact_argument(
        module, function, i, argument_facts[i]));
  }
  IREE_RETURN_IF_ERROR(loom_host_scalar_function_check_predicates(
      module, function, argument_facts));

  // Arguments stay separate from inferred domains.
  IREE_RETURN_IF_ERROR(
      loom_value_fact_table_initialize(inputs, fact_table->transient_arena, 0));
  for (uint16_t i = 0; i < function->argument_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_value_fact_table_define(
        inputs, function->argument_ids[i], argument_facts[i]));
  }
  return loom_value_fact_table_seed_values(
      fact_table,
      (loom_value_fact_table_view_t){inputs, function->argument_ids,
                                     function->argument_count},
      module);
}

static iree_status_t loom_host_scalar_function_read_results(
    const loom_host_scalar_function_t* function,
    const loom_value_fact_table_t* fact_table, int64_t* out_results) {
  for (uint16_t i = 0; i < function->result_count; ++i) {
    const loom_value_facts_t facts =
        loom_value_fact_table_lookup(fact_table, function->result_ids[i]);
    if (!loom_value_facts_as_exact_i64(facts, &out_results[i])) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "host function '@%.*s' result %u is not exact",
                              (int)function->name.size, function->name.data,
                              (unsigned)i);
    }
  }
  return iree_ok_status();
}

iree_status_t loom_host_scalar_function_evaluate(
    const loom_module_t* module, const loom_host_scalar_function_t* function,
    const uint64_t* argument_bits, iree_host_size_t argument_count,
    loom_pass_value_fact_owner_t* fact_owner, int64_t* out_results) {
  if (argument_count != function->argument_count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "host function '@%.*s' expects %u arguments but received %" PRIhsz,
        (int)function->name.size, function->name.data,
        (unsigned)function->argument_count, argument_count);
  }

  loom_value_fact_table_t* fact_table = NULL;
  iree_status_t status = loom_pass_value_fact_owner_prepare(
      fact_owner, module,
      loom_pass_value_fact_scope_function(function->function), &fact_table);
  // Argument facts are borrowed by |fact_table| until the terminal owner
  // invalidation below, before this frame returns.
  loom_value_fact_table_t inputs = {0};
  if (iree_status_is_ok(status)) {
    status = loom_host_scalar_function_seed_arguments(
        module, function, argument_bits, &inputs, fact_table);
  }
  if (iree_status_is_ok(status)) {
    status =
        loom_value_fact_table_compute(fact_table, module, function->function);
  }
  if (iree_status_is_ok(status)) {
    status = loom_host_scalar_function_read_results(function, fact_table,
                                                    out_results);
  }
  loom_pass_value_fact_owner_invalidate(fact_owner);
  return status;
}
