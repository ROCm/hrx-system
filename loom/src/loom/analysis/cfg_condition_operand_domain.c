// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/cfg_condition_operand_domain.h"

#include "loom/ir/module.h"

const loom_op_t* loom_cfg_condition_private_selector(
    const loom_module_t* module, const loom_cfg_edge_info_t* edge) {
  const loom_value_id_t id = edge->selector_value_id;
  const loom_value_t* value = loom_module_value(module, id);
  if (loom_value_is_block_arg(value) || !loom_value_has_single_use(value) ||
      loom_value_has_attribute_uses(value) ||
      loom_module_value_has_type_uses(module, id)) {
    return NULL;
  }
  const loom_op_t* selector = loom_value_def_op(value);
  return selector && selector->parent_block == edge->terminator->parent_block
             ? selector
             : NULL;
}

static uint8_t loom_cfg_condition_operand_flags(
    const loom_cfg_condition_operand_domain_t* operands,
    const uint8_t* value_flags, loom_condition_integer_operand_t operand) {
  if (operand.kind == LOOM_CONDITION_INTEGER_OPERAND_CONSTANT) {
    return LOOM_CFG_CONDITION_OPERAND_VALUE_FLAG_LITERAL;
  }
  const loom_value_id_t canonical = loom_cfg_value_identity_table_lookup(
      operands->identities, operand.value_id);
  return value_flags[loom_local_value_domain_ordinal(operands->value_domain,
                                                     canonical)];
}

static bool loom_cfg_condition_operand_observed(
    const loom_local_value_domain_t* domain, uint8_t flags,
    const loom_cfg_dominance_t* dominance, const loom_cfg_edge_info_t* edge,
    const loom_op_t* selector, loom_condition_integer_operand_t operand) {
  if (operand.kind == LOOM_CONDITION_INTEGER_OPERAND_CONSTANT) {
    return false;
  }
  const loom_value_id_t id = operand.value_id;
  const loom_value_t* value = loom_module_value(domain->module, id);
  if (loom_value_is_block_arg(value)) {
    return true;
  }
  if (iree_any_bit_set(flags, LOOM_CFG_CONDITION_OPERAND_VALUE_FLAG_LITERAL)) {
    return false;
  }
  if (loom_value_has_attribute_uses(value) ||
      loom_module_value_has_type_uses(domain->module, id)) {
    return true;
  }
  const loom_block_t* source = selector->parent_block;
  const loom_op_t* definition = loom_value_def_op(value);
  if (!definition || definition->parent_block != source) {
    return true;
  }

  // A use dominated by the opposite alternative requires re-entering the
  // source and redefining this local result. Keep uses at joins, in nested
  // regions, or behind parallel edges to the same successor.
  const uint16_t other =
      loom_op_const_successors(edge->terminator)[1 - edge->successor_index]
          ->region_index;
  const loom_use_t* use = NULL;
  loom_value_for_each_use(value, use) {
    const loom_op_t* user = loom_use_user_op(*use);
    if (user == selector) {
      continue;
    }
    const loom_block_t* block = user->parent_block;
    if (block->parent_region != source->parent_region ||
        other == edge->target_block_index ||
        dominance->entry_predecessors[other] != edge->source_block_index ||
        !loom_cfg_dominance_block_dominates(dominance, other,
                                            block->region_index)) {
      return true;
    }
  }
  return false;
}

bool loom_cfg_condition_project_private_relation(
    const loom_cfg_condition_operand_domain_t* operands,
    const uint8_t* value_flags, const loom_value_fact_table_t* fact_table,
    const loom_cfg_dominance_t* dominance, const loom_cfg_edge_info_t* edge,
    const loom_op_t* selector, loom_condition_integer_relation_t* relation) {
  const uint8_t left_flags =
      loom_cfg_condition_operand_flags(operands, value_flags, relation->left);
  const uint8_t right_flags =
      loom_cfg_condition_operand_flags(operands, value_flags, relation->right);
  // A memory proof through another identity can need both authored operands.
  if (iree_any_bit_set(left_flags | right_flags,
                       LOOM_CFG_CONDITION_OPERAND_VALUE_FLAG_DERIVED_ANCHOR)) {
    return true;
  }
  const loom_local_value_domain_t* domain = operands->value_domain;
  const bool left_observed = loom_cfg_condition_operand_observed(
      domain, left_flags, dominance, edge, selector, relation->left);
  const bool right_observed = loom_cfg_condition_operand_observed(
      domain, right_flags, dominance, edge, selector, relation->right);
  if (left_observed == right_observed) {
    return left_observed;
  }

  // Without a use of the other identity, its ambient numeric facts are all
  // that can refine the observed operand. Preserve literals and narrower
  // facts, including divisibility and nonzero guarantees.
  loom_condition_integer_operand_t* other =
      left_observed ? &relation->right : &relation->left;
  if (!fact_table ||
      iree_any_bit_set(left_observed ? right_flags : left_flags,
                       LOOM_CFG_CONDITION_OPERAND_VALUE_FLAG_LITERAL)) {
    return true;
  }
  const loom_value_id_t observed =
      left_observed ? relation->left.value_id : relation->right.value_id;
  const loom_type_t type = loom_module_value_type(domain->module, observed);
  int64_t lo = 0;
  int64_t hi = 0;
  if (!loom_type_is_scalar(type) ||
      !loom_type_equal(
          type, loom_module_value_type(domain->module, other->value_id)) ||
      !loom_value_facts_scalar_type_domain(loom_type_element_type(type), &lo,
                                           &hi) ||
      !loom_value_facts_equal(
          loom_value_fact_table_lookup(fact_table, other->value_id),
          loom_value_facts_make(lo, hi, 1))) {
    return true;
  }

  // If x can be any value of y's type, x < y excludes only y's minimum.
  // The opposite strict order excludes the maximum. Equality, inequality,
  // and non-strict order leave every value of y possible.
  const loom_symbolic_integer_relation_t order =
      left_observed ? loom_symbolic_integer_relation_swap(relation->relation)
                    : relation->relation;
  if (order != LOOM_SYMBOLIC_INTEGER_RELATION_LT &&
      order != LOOM_SYMBOLIC_INTEGER_RELATION_GT) {
    return false;
  }
  *other = (loom_condition_integer_operand_t){
      .kind = LOOM_CONDITION_INTEGER_OPERAND_CONSTANT,
      .constant = order == LOOM_SYMBOLIC_INTEGER_RELATION_LT ? lo : hi,
  };
  return true;
}

uint32_t loom_cfg_condition_operand_domain_size(
    const loom_cfg_condition_operand_domain_t* domain) {
  return domain->value_count + domain->constant_count;
}

loom_cfg_condition_operand_t loom_cfg_condition_operand_domain_value(
    const loom_cfg_condition_operand_domain_t* domain,
    loom_value_id_t value_id) {
  const loom_value_id_t canonical =
      loom_cfg_value_identity_table_lookup(domain->identities, value_id);
  const loom_value_ordinal_t ordinal =
      loom_local_value_domain_try_ordinal(domain->value_domain, canonical);
  if (ordinal == LOOM_VALUE_ORDINAL_INVALID) {
    return LOOM_CFG_CONDITION_OPERAND_INVALID;
  }
  uint32_t begin = 0;
  uint32_t end = domain->value_count;
  while (begin < end) {
    const uint32_t middle = begin + (end - begin) / 2;
    const loom_value_ordinal_t middle_ordinal = loom_local_value_domain_ordinal(
        domain->value_domain, domain->values[middle]);
    if (middle_ordinal < ordinal) {
      begin = middle + 1;
    } else {
      end = middle;
    }
  }
  return begin < domain->value_count && domain->values[begin] == canonical
             ? begin
             : LOOM_CFG_CONDITION_OPERAND_INVALID;
}

loom_cfg_condition_operand_t loom_cfg_condition_operand_domain_constant(
    const loom_cfg_condition_operand_domain_t* domain, int64_t constant) {
  uint32_t begin = 0;
  uint32_t end = domain->constant_count;
  while (begin < end) {
    const uint32_t middle = begin + (end - begin) / 2;
    if (domain->constants[middle] < constant) {
      begin = middle + 1;
    } else {
      end = middle;
    }
  }
  return begin < domain->constant_count && domain->constants[begin] == constant
             ? domain->value_count + begin
             : LOOM_CFG_CONDITION_OPERAND_INVALID;
}

loom_cfg_condition_operand_t loom_cfg_condition_operand_domain_lookup(
    const loom_cfg_condition_operand_domain_t* domain,
    loom_condition_integer_operand_t operand) {
  return operand.kind == LOOM_CONDITION_INTEGER_OPERAND_VALUE
             ? loom_cfg_condition_operand_domain_value(domain, operand.value_id)
             : loom_cfg_condition_operand_domain_constant(domain,
                                                          operand.constant);
}

void loom_cfg_condition_operand_domain_variants(
    const loom_cfg_condition_operand_domain_t* domain,
    const loom_value_fact_table_t* fact_table,
    loom_condition_integer_operand_t operand,
    loom_cfg_condition_operand_t out_operands[2]) {
  out_operands[0] = loom_cfg_condition_operand_domain_lookup(domain, operand);
  out_operands[1] = LOOM_CFG_CONDITION_OPERAND_INVALID;
  if (operand.kind != LOOM_CONDITION_INTEGER_OPERAND_VALUE ||
      fact_table == NULL) {
    return;
  }
  int64_t exact_value = 0;
  if (!loom_value_facts_as_exact_i64(
          loom_value_fact_table_lookup(fact_table, operand.value_id),
          &exact_value)) {
    return;
  }
  const loom_cfg_condition_operand_t constant =
      loom_cfg_condition_operand_domain_constant(domain, exact_value);
  if (constant != out_operands[0]) {
    out_operands[1] = constant;
  }
}

loom_condition_integer_operand_t loom_cfg_condition_operand_domain_expand(
    const loom_cfg_condition_operand_domain_t* domain,
    loom_cfg_condition_operand_t operand) {
  if (operand < domain->value_count) {
    return (loom_condition_integer_operand_t){
        .kind = LOOM_CONDITION_INTEGER_OPERAND_VALUE,
        .value_id = domain->values[operand],
    };
  }
  return (loom_condition_integer_operand_t){
      .kind = LOOM_CONDITION_INTEGER_OPERAND_CONSTANT,
      .value_id = LOOM_VALUE_ID_INVALID,
      .constant = domain->constants[operand - domain->value_count],
  };
}
