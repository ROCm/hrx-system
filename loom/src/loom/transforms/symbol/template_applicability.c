// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/symbol/template_applicability.h"

#include <stdint.h>

#include "loom/analysis/integer_relation.h"
#include "loom/decision/predicate.h"
#include "loom/ops/encoding/facts.h"
#include "loom/ops/func_symbol_facts.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/template/ops.h"

static loom_value_slice_t loom_template_applicability_application_operands(
    const loom_op_t* application_op) {
  if (loom_template_apply_isa(application_op)) {
    return loom_template_apply_operands(application_op);
  }
  IREE_ASSERT(loom_template_call_isa(application_op));
  return loom_template_call_operands(application_op);
}

static loom_value_slice_t loom_template_applicability_application_results(
    const loom_op_t* application_op) {
  if (loom_template_apply_isa(application_op)) {
    return loom_template_apply_results(application_op);
  }
  IREE_ASSERT(loom_template_call_isa(application_op));
  return loom_template_call_results(application_op);
}

loom_template_applicability_contract_t
loom_template_applicability_provider_contract(
    const loom_template_provider_summary_t* provider) {
  return (loom_template_applicability_contract_t){
      .module = provider->module,
      .target_symbol = provider->target_symbol,
      .target_facts = provider->target_facts,
      .argument_ids =
          (provider->source_function ? provider->source_function->argument_ids
                                     : NULL),
      .result_ids =
          (provider->source_function ? provider->source_function->result_ids
                                     : NULL),
      .input_contract = provider->input_contract,
      .predicates = provider->predicates,
      .target_conditions = provider->target_conditions,
      .argument_count = provider->argument_count,
      .result_count = provider->result_count,
      .predicate_count = provider->predicate_count,
      .target_condition_count = provider->target_condition_count,
      .has_target_requirement = provider->has_target_requirement,
      .predicates_use_ordinals = provider->predicates_use_ordinals,
  };
}

loom_template_provider_feasibility_t
loom_template_applicability_evaluate_target_requirement(
    const loom_module_t* application_module,
    const loom_module_t* requirement_module, loom_symbol_ref_t target_symbol,
    const loom_target_facts_t* target_facts,
    const loom_template_applicability_target_t* application_target) {
  if (requirement_module == application_module &&
      loom_symbol_ref_is_valid(application_target->witness) &&
      target_symbol.module_id == application_target->witness.module_id &&
      target_symbol.symbol_id == application_target->witness.symbol_id) {
    return LOOM_TEMPLATE_PROVIDER_MATCH;
  }
  if (application_target->facts == NULL) {
    return LOOM_TEMPLATE_PROVIDER_MAYBE;
  }
  if (target_facts == NULL) {
    return LOOM_TEMPLATE_PROVIDER_MAYBE;
  }
  return loom_target_facts_satisfy_identity_requirement(
             application_target->facts, target_facts)
             ? LOOM_TEMPLATE_PROVIDER_MATCH
             : LOOM_TEMPLATE_PROVIDER_REJECT;
}

static bool loom_template_applicability_remap_contract_value(
    const loom_op_t* application_op,
    const loom_template_applicability_contract_t* contract,
    loom_value_id_t contract_value_id,
    loom_value_id_t* out_application_value_id) {
  loom_value_slice_t operands =
      loom_template_applicability_application_operands(application_op);
  loom_value_slice_t results =
      loom_template_applicability_application_results(application_op);
  if (contract->predicates_use_ordinals) {
    *out_application_value_id =
        contract_value_id < contract->argument_count
            ? operands.values[contract_value_id]
            : results.values[contract_value_id - contract->argument_count];
    return true;
  }
  for (uint16_t i = 0; i < contract->argument_count && i < operands.count;
       ++i) {
    if (contract->argument_ids[i] == contract_value_id) {
      *out_application_value_id = operands.values[i];
      return true;
    }
  }

  for (uint16_t i = 0; i < contract->result_count && i < results.count; ++i) {
    if (contract->result_ids[i] == contract_value_id) {
      *out_application_value_id = results.values[i];
      return true;
    }
  }

  return false;
}

static void loom_template_predicate_arg_initialize(
    loom_decision_predicate_operand_t* out_arg) {
  *out_arg = (loom_decision_predicate_operand_t){
      .facts = loom_value_facts_unknown(),
      .identity = LOOM_DECISION_OPERAND_IDENTITY_NONE,
  };
}

static bool loom_template_applicability_resolve_application_value_arg(
    const loom_module_t* application_module,
    const loom_template_applicability_facts_t* application_facts,
    loom_value_id_t value_id, loom_decision_predicate_operand_t* out_arg) {
  if (value_id >= application_module->values.count) {
    return false;
  }
  out_arg->identity =
      loom_value_fact_table_query_identity(application_facts->values, value_id);
  if (application_facts->values) {
    out_arg->facts =
        loom_value_fact_table_lookup(application_facts->values, value_id);
    (void)loom_condition_fact_scope_apply_to_value_facts(
        application_facts->path, application_facts->values, value_id,
        &out_arg->facts);
  }
  const loom_type_t type = loom_module_value_type(application_module, value_id);
  if (loom_type_is_scalar(type) &&
      loom_scalar_type_is_float(loom_type_element_type(type))) {
    out_arg->facts.flags |= LOOM_VALUE_FACT_FLOAT;
  }
  return true;
}

static bool loom_template_applicability_resolve_contract_predicate_arg(
    const loom_module_t* application_module, const loom_op_t* application_op,
    const loom_template_applicability_contract_t* contract,
    const loom_template_applicability_facts_t* application_facts,
    const loom_predicate_t* predicate, uint8_t argument_index,
    loom_decision_predicate_operand_t* out_arg) {
  loom_template_predicate_arg_initialize(out_arg);
  if (argument_index >= predicate->arg_count) {
    return false;
  }

  switch ((loom_predicate_arg_tag_t)predicate->arg_tags[argument_index]) {
    case LOOM_PRED_ARG_CONST:
    case LOOM_PRED_ARG_F64:
      out_arg->facts = loom_value_facts_predicate_literal(
          predicate->arg_tags[argument_index], predicate->args[argument_index]);
      return true;
    case LOOM_PRED_ARG_VALUE: {
      int64_t raw_value_id = predicate->args[argument_index];
      if (raw_value_id < 0 || raw_value_id > UINT32_MAX) {
        return false;
      }
      loom_value_id_t contract_value_id = (loom_value_id_t)raw_value_id;
      loom_value_id_t application_value_id = LOOM_VALUE_ID_INVALID;
      if (!loom_template_applicability_remap_contract_value(
              application_op, contract, contract_value_id,
              &application_value_id)) {
        return false;
      }
      return loom_template_applicability_resolve_application_value_arg(
          application_module, application_facts, application_value_id, out_arg);
    }
    case LOOM_PRED_ARG_NONE:
    default:
      return false;
  }
}

static bool loom_template_applicability_resolve_application_predicate_arg(
    const loom_module_t* application_module,
    const loom_template_applicability_facts_t* application_facts,
    const loom_predicate_t* predicate, uint8_t argument_index,
    loom_decision_predicate_operand_t* out_arg) {
  loom_template_predicate_arg_initialize(out_arg);
  if (argument_index >= predicate->arg_count) {
    return false;
  }

  switch ((loom_predicate_arg_tag_t)predicate->arg_tags[argument_index]) {
    case LOOM_PRED_ARG_CONST:
    case LOOM_PRED_ARG_F64:
      out_arg->facts = loom_value_facts_predicate_literal(
          predicate->arg_tags[argument_index], predicate->args[argument_index]);
      return true;
    case LOOM_PRED_ARG_VALUE: {
      const int64_t raw_value_id = predicate->args[argument_index];
      if (raw_value_id < 0 || raw_value_id > UINT32_MAX) {
        return false;
      }
      return loom_template_applicability_resolve_application_value_arg(
          application_module, application_facts, (loom_value_id_t)raw_value_id,
          out_arg);
    }
    case LOOM_PRED_ARG_NONE:
    default:
      return false;
  }
}

static loom_template_provider_feasibility_t
loom_template_applicability_feasibility_from_truth(
    loom_decision_truth_t truth) {
  switch (truth) {
    case LOOM_DECISION_TRUTH_FALSE:
      return LOOM_TEMPLATE_PROVIDER_REJECT;
    case LOOM_DECISION_TRUTH_TRUE:
      return LOOM_TEMPLATE_PROVIDER_MATCH;
    case LOOM_DECISION_TRUTH_UNKNOWN:
      return LOOM_TEMPLATE_PROVIDER_MAYBE;
  }
  IREE_ASSERT_UNREACHABLE("invalid decision truth value");
  IREE_BUILTIN_UNREACHABLE();
}

static loom_decision_truth_t loom_template_applicability_truth_from_feasibility(
    loom_template_provider_feasibility_t feasibility) {
  switch (feasibility) {
    case LOOM_TEMPLATE_PROVIDER_REJECT:
      return LOOM_DECISION_TRUTH_FALSE;
    case LOOM_TEMPLATE_PROVIDER_MATCH:
      return LOOM_DECISION_TRUTH_TRUE;
    case LOOM_TEMPLATE_PROVIDER_MAYBE:
      return LOOM_DECISION_TRUTH_UNKNOWN;
  }
  IREE_ASSERT_UNREACHABLE("invalid template provider feasibility");
  IREE_BUILTIN_UNREACHABLE();
}

static bool loom_template_predicate_arg_as_condition_operand(
    const loom_decision_predicate_operand_t* arg,
    loom_condition_integer_operand_t* out_operand) {
  *out_operand = (loom_condition_integer_operand_t){0};
  if (loom_value_facts_is_float(arg->facts)) {
    return false;
  }
  if (arg->identity != LOOM_DECISION_OPERAND_IDENTITY_NONE) {
    out_operand->kind = LOOM_CONDITION_INTEGER_OPERAND_VALUE;
    out_operand->value_id = arg->identity;
    return true;
  }
  int64_t constant = 0;
  if (!loom_value_facts_as_exact_i64(arg->facts, &constant)) {
    return false;
  }
  out_operand->kind = LOOM_CONDITION_INTEGER_OPERAND_CONSTANT;
  out_operand->constant = constant;
  return true;
}

static loom_template_provider_feasibility_t
loom_template_applicability_evaluate_relation(
    const loom_decision_predicate_operand_t* lhs,
    const loom_decision_predicate_operand_t* rhs, uint8_t predicate_kind,
    const loom_template_applicability_facts_t* application_facts) {
  loom_condition_integer_relation_t queried_relation = {0};
  if (loom_symbolic_integer_relation_from_predicate_kind(
          predicate_kind, &queried_relation.relation) &&
      loom_template_predicate_arg_as_condition_operand(
          lhs, &queried_relation.left) &&
      loom_template_predicate_arg_as_condition_operand(
          rhs, &queried_relation.right)) {
    bool relation_result = false;
    if (loom_condition_fact_scope_proves_integer_relation(
            application_facts->path, application_facts->values,
            &queried_relation, &relation_result)) {
      return relation_result ? LOOM_TEMPLATE_PROVIDER_MATCH
                             : LOOM_TEMPLATE_PROVIDER_REJECT;
    }
  }

  const loom_decision_predicate_operand_t operands[3] = {*lhs, *rhs};
  return loom_template_applicability_feasibility_from_truth(
      loom_decision_predicate_evaluate(predicate_kind, operands));
}

static loom_template_provider_feasibility_t
loom_template_applicability_evaluate_resolved_predicate(
    const loom_template_applicability_facts_t* application_facts,
    uint8_t predicate_kind, loom_decision_predicate_operand_t args[3]) {
  switch ((loom_predicate_kind_t)predicate_kind) {
    case LOOM_PREDICATE_EQ:
    case LOOM_PREDICATE_NE:
    case LOOM_PREDICATE_LT:
    case LOOM_PREDICATE_LE:
    case LOOM_PREDICATE_GT:
    case LOOM_PREDICATE_GE:
    case LOOM_PREDICATE_ULT:
    case LOOM_PREDICATE_ULE:
    case LOOM_PREDICATE_UGT:
    case LOOM_PREDICATE_UGE:
      return loom_template_applicability_evaluate_relation(
          &args[0], &args[1], predicate_kind, application_facts);
    case LOOM_PREDICATE_MULTIPLE_OF:
    case LOOM_PREDICATE_POWER_OF_TWO:
    case LOOM_PREDICATE_RANGE:
    case LOOM_PREDICATE_NOT_NAN:
    case LOOM_PREDICATE_NOT_INF:
    case LOOM_PREDICATE_FINITE:
      return loom_template_applicability_feasibility_from_truth(
          loom_decision_predicate_evaluate(predicate_kind, args));
    case LOOM_PREDICATE_COUNT_:
      IREE_ASSERT_UNREACHABLE("invalid template predicate kind");
      IREE_BUILTIN_UNREACHABLE();
  }
  IREE_ASSERT_UNREACHABLE("invalid template predicate kind");
  IREE_BUILTIN_UNREACHABLE();
}

loom_decision_truth_t loom_template_applicability_refine_predicate(
    const loom_template_applicability_facts_t* application_facts,
    uint8_t predicate_kind,
    const loom_decision_predicate_operand_t operands[3]) {
  const uint8_t operand_count =
      loom_predicate_kind_argument_count(predicate_kind);
  loom_decision_predicate_operand_t refined_operands[3];
  for (uint8_t i = 0; i < operand_count; ++i) {
    refined_operands[i] = operands[i];
    if (refined_operands[i].identity == LOOM_DECISION_OPERAND_IDENTITY_NONE) {
      continue;
    }
    (void)loom_condition_fact_scope_apply_to_value_facts(
        application_facts->path, application_facts->values,
        refined_operands[i].identity, &refined_operands[i].facts);
  }
  return loom_template_applicability_truth_from_feasibility(
      loom_template_applicability_evaluate_resolved_predicate(
          application_facts, predicate_kind, refined_operands));
}

static loom_decision_truth_t loom_template_input_encoding_truth(
    loom_encoding_match_result_t result) {
  switch (result) {
    case LOOM_ENCODING_MATCH_RESULT_FALSE:
      return LOOM_DECISION_TRUTH_FALSE;
    case LOOM_ENCODING_MATCH_RESULT_TRUE:
      return LOOM_DECISION_TRUTH_TRUE;
    case LOOM_ENCODING_MATCH_RESULT_UNKNOWN:
      return LOOM_DECISION_TRUTH_UNKNOWN;
  }
  IREE_ASSERT_UNREACHABLE("invalid encoding match result");
  IREE_BUILTIN_UNREACHABLE();
}

// Complete identity is available from retained value facts; matching never
// walks encoding.define or reconstructs a static specification.
static bool loom_template_input_encoding_summary(
    const loom_template_applicability_facts_t* facts, loom_value_id_t value,
    loom_value_fact_encoding_summary_t* out_summary) {
  return facts->values &&
         loom_value_facts_query_encoding_summary(
             &facts->values->context,
             loom_value_fact_table_lookup(facts->values, value), out_summary);
}

static loom_decision_truth_t loom_template_input_match_encoding(
    const loom_module_t* module, uint32_t actual, bool actual_is_value,
    uint32_t expected, bool expected_is_value,
    const loom_template_applicability_facts_t* facts) {
  if (actual_is_value == expected_is_value && actual == expected) {
    return LOOM_DECISION_TRUTH_TRUE;
  }
  if (!actual_is_value && !expected_is_value) {
    if (actual && expected) {
      return LOOM_DECISION_TRUTH_FALSE;
    }
    const loom_value_fact_encoding_summary_t summary = {
        .static_spec_encoding_id = actual ? actual : expected,
    };
    return loom_template_input_encoding_truth(
        loom_encoding_match_spec(module, summary, 0));
  }
  if (!actual_is_value) {
    const uint32_t temporary = actual;
    actual = expected;
    expected = temporary;
    expected_is_value = false;
  }
  if (expected_is_value && facts->values &&
      loom_value_fact_table_query_identity(facts->values, actual) ==
          loom_value_fact_table_query_identity(facts->values, expected)) {
    return LOOM_DECISION_TRUTH_TRUE;
  }
  loom_value_fact_encoding_summary_t actual_summary = {0};
  if (!loom_template_input_encoding_summary(facts, actual, &actual_summary)) {
    return LOOM_DECISION_TRUTH_UNKNOWN;
  }
  if (!expected_is_value) {
    return loom_template_input_encoding_truth(
        loom_encoding_match_spec(module, actual_summary, expected));
  }
  loom_value_fact_encoding_summary_t expected_summary = {0};
  if (!loom_template_input_encoding_summary(facts, expected,
                                            &expected_summary)) {
    return LOOM_DECISION_TRUTH_UNKNOWN;
  }
  if (expected_summary.static_spec_encoding_id) {
    return loom_template_input_encoding_truth(loom_encoding_match_spec(
        module, actual_summary, expected_summary.static_spec_encoding_id));
  }
  if (actual_summary.static_spec_encoding_id) {
    return loom_template_input_encoding_truth(loom_encoding_match_spec(
        module, expected_summary, actual_summary.static_spec_encoding_id));
  }
  return actual_summary.family_id && expected_summary.family_id &&
                 actual_summary.family_id != expected_summary.family_id
             ? LOOM_DECISION_TRUTH_FALSE
             : LOOM_DECISION_TRUTH_UNKNOWN;
}

loom_decision_truth_t loom_template_applicability_evaluate_input(
    const loom_module_t* module, const loom_value_id_t* arguments,
    const loom_input_requirement_t* requirement,
    const loom_template_applicability_facts_t* facts) {
  const loom_type_t type =
      loom_module_value_type(module, arguments[requirement->argument]);
  if (requirement->axis == UINT8_MAX) {
    const uint32_t expected = requirement->expected_is_argument
                                  ? arguments[requirement->expected]
                                  : (uint16_t)requirement->expected;
    return loom_template_input_match_encoding(
        module, type.encoding_id, loom_type_has_ssa_encoding(type), expected,
        requirement->expected_is_argument, facts);
  }
  const loom_predicate_t predicate = loom_input_requirement_dimension_predicate(
      module, arguments, requirement);
  loom_decision_predicate_operand_t operands[3];
  for (uint8_t i = 0; i < 2; ++i) {
    loom_template_predicate_arg_initialize(&operands[i]);
    if (predicate.arg_tags[i] == LOOM_PRED_ARG_VALUE) {
      loom_template_applicability_resolve_application_value_arg(
          module, facts, (loom_value_id_t)predicate.args[i], &operands[i]);
    } else if (predicate.arg_tags[i] == LOOM_PRED_ARG_CONST) {
      operands[i].facts = loom_value_facts_exact_i64(predicate.args[i]);
    }
  }
  return loom_template_applicability_refine_predicate(facts, LOOM_PREDICATE_EQ,
                                                      operands);
}

static bool loom_template_applicability_predicate_arity_is_valid(
    const loom_predicate_t* predicate) {
  const uint8_t expected_argument_count =
      loom_predicate_kind_argument_count(predicate->kind);
  return expected_argument_count != UINT8_MAX &&
         predicate->arg_count == expected_argument_count &&
         predicate->arg_count <= IREE_ARRAYSIZE(predicate->args);
}

static loom_template_provider_feasibility_t
loom_template_applicability_evaluate_contract_predicate(
    const loom_module_t* application_module, const loom_op_t* application_op,
    const loom_template_applicability_contract_t* contract,
    const loom_template_applicability_facts_t* application_facts,
    const loom_predicate_t* predicate) {
  if (!loom_template_applicability_predicate_arity_is_valid(predicate)) {
    return LOOM_TEMPLATE_PROVIDER_MAYBE;
  }

  loom_decision_predicate_operand_t args[3];
  for (uint8_t i = 0; i < predicate->arg_count; ++i) {
    if (!loom_template_applicability_resolve_contract_predicate_arg(
            application_module, application_op, contract, application_facts,
            predicate, i, &args[i])) {
      return LOOM_TEMPLATE_PROVIDER_MAYBE;
    }
  }
  return loom_template_applicability_evaluate_resolved_predicate(
      application_facts, predicate->kind, args);
}

static loom_template_provider_feasibility_t
loom_template_applicability_evaluate_application_predicate(
    const loom_module_t* application_module,
    const loom_template_applicability_facts_t* application_facts,
    const loom_predicate_t* predicate) {
  if (!loom_template_applicability_predicate_arity_is_valid(predicate)) {
    return LOOM_TEMPLATE_PROVIDER_MAYBE;
  }

  loom_decision_predicate_operand_t args[3];
  for (uint8_t i = 0; i < predicate->arg_count; ++i) {
    if (!loom_template_applicability_resolve_application_predicate_arg(
            application_module, application_facts, predicate, i, &args[i])) {
      return LOOM_TEMPLATE_PROVIDER_MAYBE;
    }
  }
  return loom_template_applicability_evaluate_resolved_predicate(
      application_facts, predicate->kind, args);
}

static loom_template_provider_feasibility_t
loom_template_applicability_evaluate_predicates(
    const loom_module_t* application_module, const loom_op_t* application_op,
    const loom_template_applicability_contract_t* contract,
    const loom_template_applicability_facts_t* application_facts) {
  loom_template_provider_feasibility_t feasibility =
      LOOM_TEMPLATE_PROVIDER_MATCH;
  for (uint16_t i = 0; i < contract->predicate_count; ++i) {
    const loom_template_provider_feasibility_t predicate_feasibility =
        loom_template_applicability_evaluate_contract_predicate(
            application_module, application_op, contract, application_facts,
            &contract->predicates[i]);
    if (predicate_feasibility == LOOM_TEMPLATE_PROVIDER_REJECT) {
      return LOOM_TEMPLATE_PROVIDER_REJECT;
    }
    if (predicate_feasibility == LOOM_TEMPLATE_PROVIDER_MAYBE) {
      feasibility = LOOM_TEMPLATE_PROVIDER_MAYBE;
    }
  }
  return feasibility;
}

static bool loom_template_applicability_application_has_ancestor(
    const loom_op_t* application_op, loom_op_kind_t ancestor_kind) {
  for (const loom_op_t* ancestor = application_op->parent_op; ancestor;
       ancestor = ancestor->parent_op) {
    if (ancestor->kind == ancestor_kind) {
      return true;
    }
  }
  return false;
}

static loom_template_provider_feasibility_t
loom_template_applicability_evaluate_target_condition_query_value(
    const loom_module_t* application_module,
    const loom_target_condition_t* condition,
    const loom_template_applicability_facts_t* application_facts,
    loom_value_id_t value_id) {
  if (application_facts->values == NULL ||
      condition->descriptor->project_query_predicate == NULL) {
    return LOOM_TEMPLATE_PROVIDER_MAYBE;
  }
  loom_value_fact_contextual_query_origin_t origin = {0};
  if (!loom_value_fact_table_query_contextual_query_origin(
          application_facts->values, application_module, value_id, &origin) ||
      origin.family_kind != loom_attr_as_parameterized_kind(condition->value)) {
    return LOOM_TEMPLATE_PROVIDER_MAYBE;
  }

  loom_predicate_t predicate = {0};
  if (!condition->descriptor->project_query_predicate(
          condition->value, origin.key, value_id, &predicate)) {
    return LOOM_TEMPLATE_PROVIDER_MAYBE;
  }
  return loom_template_applicability_evaluate_application_predicate(
      application_module, application_facts, &predicate);
}

typedef struct loom_template_target_condition_query_state_t {
  // Module containing contextual query values.
  const loom_module_t* application_module;

  // Static condition being evaluated.
  const loom_target_condition_t* condition;

  // Function and lexical facts at the application site.
  const loom_template_applicability_facts_t* application_facts;

  // True when one relevant query proves the condition.
  bool has_match;

  // True when one relevant query disproves the condition.
  bool has_reject;
} loom_template_target_condition_query_state_t;

static bool loom_template_applicability_evaluate_contextual_query_relation(
    void* user_data, const loom_condition_integer_relation_t* relation) {
  loom_template_target_condition_query_state_t* state =
      (loom_template_target_condition_query_state_t*)user_data;
  for (uint8_t operand_index = 0; operand_index < 2; ++operand_index) {
    const loom_condition_integer_operand_t operand =
        operand_index == 0 ? relation->left : relation->right;
    if (operand.kind != LOOM_CONDITION_INTEGER_OPERAND_VALUE) {
      continue;
    }
    const loom_template_provider_feasibility_t feasibility =
        loom_template_applicability_evaluate_target_condition_query_value(
            state->application_module, state->condition,
            state->application_facts, operand.value_id);
    state->has_match |= feasibility == LOOM_TEMPLATE_PROVIDER_MATCH;
    state->has_reject |= feasibility == LOOM_TEMPLATE_PROVIDER_REJECT;
  }
  return !(state->has_match && state->has_reject);
}

static loom_template_provider_feasibility_t
loom_template_applicability_evaluate_target_condition_queries(
    const loom_module_t* application_module,
    const loom_target_condition_t* condition,
    const loom_template_applicability_facts_t* application_facts) {
  loom_template_target_condition_query_state_t state = {
      .application_module = application_module,
      .condition = condition,
      .application_facts = application_facts,
  };
  const loom_value_id_t* query_values = NULL;
  iree_host_size_t query_value_count = 0;
  loom_value_fact_table_contextual_query_values(
      application_facts->values, &query_values, &query_value_count);
  (void)loom_condition_fact_scope_for_each_value_anchored_while(
      application_facts->path, application_facts->values, query_values,
      query_value_count,
      loom_template_applicability_evaluate_contextual_query_relation, &state);
  if (state.has_match && state.has_reject) {
    return LOOM_TEMPLATE_PROVIDER_MAYBE;
  }
  if (state.has_match) {
    return LOOM_TEMPLATE_PROVIDER_MATCH;
  }
  if (state.has_reject) {
    return LOOM_TEMPLATE_PROVIDER_REJECT;
  }
  return LOOM_TEMPLATE_PROVIDER_MAYBE;
}

loom_template_provider_feasibility_t
loom_template_applicability_evaluate_target_condition(
    const loom_module_t* application_module,
    const loom_target_condition_t* condition,
    const loom_target_facts_t* application_target_facts,
    const loom_template_applicability_facts_t* application_facts) {
  const loom_target_condition_outcome_t outcome =
      loom_target_condition_evaluate(condition->descriptor, condition->value,
                                     application_target_facts);
  switch (outcome) {
    case LOOM_TARGET_CONDITION_MATCH:
      return LOOM_TEMPLATE_PROVIDER_MATCH;
    case LOOM_TARGET_CONDITION_UNKNOWN:
    case LOOM_TARGET_CONDITION_UNBOUND:
      return loom_template_applicability_evaluate_target_condition_queries(
          application_module, condition, application_facts);
    case LOOM_TARGET_CONDITION_REJECT:
      return LOOM_TEMPLATE_PROVIDER_REJECT;
    default:
      IREE_ASSERT_UNREACHABLE("target condition returned an invalid outcome");
      IREE_BUILTIN_UNREACHABLE();
  }
}

static loom_template_provider_feasibility_t
loom_template_applicability_evaluate_target_conditions(
    const loom_module_t* application_module,
    const loom_template_applicability_contract_t* contract,
    const loom_target_facts_t* target_facts,
    const loom_template_applicability_facts_t* application_facts,
    const loom_target_condition_t** out_unresolved_condition) {
  *out_unresolved_condition = NULL;
  loom_template_provider_feasibility_t feasibility =
      LOOM_TEMPLATE_PROVIDER_MATCH;
  for (uint16_t i = 0; i < contract->target_condition_count; ++i) {
    const loom_target_condition_t* condition = &contract->target_conditions[i];
    const loom_template_provider_feasibility_t condition_feasibility =
        loom_template_applicability_evaluate_target_condition(
            application_module, condition, target_facts, application_facts);
    if (condition_feasibility == LOOM_TEMPLATE_PROVIDER_REJECT) {
      return LOOM_TEMPLATE_PROVIDER_REJECT;
    }
    if (condition_feasibility == LOOM_TEMPLATE_PROVIDER_MAYBE) {
      feasibility = LOOM_TEMPLATE_PROVIDER_MAYBE;
      if (*out_unresolved_condition == NULL) {
        *out_unresolved_condition = condition;
      }
    }
  }
  return feasibility;
}

static void loom_template_applicability_classify_constraints(
    const loom_module_t* application_module, const loom_op_t* application_op,
    const loom_template_applicability_contract_t* contract,
    const loom_template_applicability_target_t* application_target,
    const loom_template_applicability_facts_t* application_facts,
    loom_template_provider_classification_t* classification) {
  const loom_target_condition_t* unresolved_target_condition = NULL;
  const loom_template_provider_feasibility_t target_condition_feasibility =
      loom_template_applicability_evaluate_target_conditions(
          application_module, contract, application_target->facts,
          application_facts, &unresolved_target_condition);
  if (target_condition_feasibility == LOOM_TEMPLATE_PROVIDER_REJECT) {
    return;
  }

  loom_template_provider_feasibility_t predicate_feasibility =
      LOOM_TEMPLATE_PROVIDER_MATCH;
  if (contract->predicate_count > 0 || contract->input_contract) {
    predicate_feasibility = loom_template_applicability_evaluate_predicates(
        application_module, application_op, contract, application_facts);
    if (predicate_feasibility == LOOM_TEMPLATE_PROVIDER_REJECT) {
      return;
    }
  }

  loom_decision_truth_t input_truth = LOOM_DECISION_TRUTH_TRUE;
  if (contract->input_contract) {
    const loom_value_slice_t arguments =
        loom_template_applicability_application_operands(application_op);
    for (uint32_t i = 0; i < contract->input_contract->count; ++i) {
      const loom_decision_truth_t truth =
          loom_template_applicability_evaluate_input(
              application_module, arguments.values,
              &contract->input_contract->values[i], application_facts);
      if (truth == LOOM_DECISION_TRUTH_FALSE) {
        return;
      }
      if (truth == LOOM_DECISION_TRUTH_UNKNOWN) {
        input_truth = truth;
      }
    }
  }
  classification->feasibility =
      input_truth == LOOM_DECISION_TRUTH_UNKNOWN ||
              classification->target_feasibility ==
                  LOOM_TEMPLATE_PROVIDER_MAYBE ||
              target_condition_feasibility == LOOM_TEMPLATE_PROVIDER_MAYBE ||
              predicate_feasibility == LOOM_TEMPLATE_PROVIDER_MAYBE
          ? LOOM_TEMPLATE_PROVIDER_MAYBE
          : LOOM_TEMPLATE_PROVIDER_MATCH;
  if (classification->target_feasibility == LOOM_TEMPLATE_PROVIDER_MAYBE) {
    classification->unresolved_reason =
        LOOM_TEMPLATE_PROVIDER_UNRESOLVED_TARGET_IDENTITY;
  } else if (target_condition_feasibility == LOOM_TEMPLATE_PROVIDER_MAYBE) {
    classification->unresolved_reason =
        LOOM_TEMPLATE_PROVIDER_UNRESOLVED_TARGET_CONDITION;
    classification->unresolved_target_condition = unresolved_target_condition;
  } else if (predicate_feasibility == LOOM_TEMPLATE_PROVIDER_MAYBE) {
    classification->unresolved_reason =
        LOOM_TEMPLATE_PROVIDER_UNRESOLVED_VALUE_PREDICATE;
  } else if (input_truth == LOOM_DECISION_TRUTH_UNKNOWN) {
    classification->unresolved_reason = LOOM_TEMPLATE_PROVIDER_UNRESOLVED_INPUT;
  }
}

void loom_template_applicability_classify_provider(
    const loom_module_t* application_module, const loom_op_t* application_op,
    const loom_template_provider_summary_t* provider,
    const loom_template_applicability_target_t* application_target,
    const loom_template_applicability_facts_t* application_facts,
    loom_template_provider_classification_t* out_classification) {
  const loom_template_applicability_contract_t contract =
      loom_template_applicability_provider_contract(provider);
  loom_template_applicability_classify_contract(
      application_module, application_op, &contract, application_target,
      application_facts, out_classification);
}

void loom_template_applicability_classify_contract(
    const loom_module_t* application_module, const loom_op_t* application_op,
    const loom_template_applicability_contract_t* contract,
    const loom_template_applicability_target_t* application_target,
    const loom_template_applicability_facts_t* application_facts,
    loom_template_provider_classification_t* out_classification) {
  *out_classification = (loom_template_provider_classification_t){
      .feasibility = LOOM_TEMPLATE_PROVIDER_REJECT,
      .target_feasibility = LOOM_TEMPLATE_PROVIDER_REJECT,
  };
  out_classification->target_feasibility =
      contract->has_target_requirement
          ? loom_template_applicability_evaluate_target_requirement(
                application_module, contract->module, contract->target_symbol,
                contract->target_facts, application_target)
          : LOOM_TEMPLATE_PROVIDER_MATCH;
  if (out_classification->target_feasibility == LOOM_TEMPLATE_PROVIDER_REJECT) {
    return;
  }
  loom_template_applicability_classify_constraints(
      application_module, application_op, contract, application_target,
      application_facts, out_classification);
}

bool loom_template_applicability_requires_application_facts(
    const loom_op_t* application_op,
    const loom_template_applicability_contract_t* contract,
    const loom_target_facts_t* target_facts) {
  if (contract->predicate_count > 0 || contract->input_contract) {
    return true;
  }
  if (!loom_template_applicability_application_has_ancestor(application_op,
                                                            LOOM_OP_SCF_IF)) {
    return false;
  }
  for (uint16_t i = 0; i < contract->target_condition_count; ++i) {
    const loom_target_condition_t* condition = &contract->target_conditions[i];
    if (condition->descriptor->project_query_predicate == NULL) {
      continue;
    }
    const loom_target_condition_outcome_t outcome =
        loom_target_condition_evaluate(condition->descriptor, condition->value,
                                       target_facts);
    if (outcome == LOOM_TARGET_CONDITION_UNKNOWN ||
        outcome == LOOM_TARGET_CONDITION_UNBOUND) {
      return true;
    }
  }
  return false;
}
