// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/cmd/lower/launch_count_values.h"

#include "loom/ir/intern_table.h"
#include "loom/ir/structural_hash.h"
#include "loom/ops/op_defs.h"
#include "loom/transforms/cleanup/expression_scope.h"

typedef struct loom_cmd_launch_count_literal_t {
  // Module owning the source types.
  const loom_module_t* module;
  // Exact facts used to materialize the producer's constants.
  const loom_value_fact_table_t* facts;
  // Scalar type of the current constant.
  loom_type_t type;
  // Exact integer value or encoded floating-point endpoint.
  int64_t bits;
} loom_cmd_launch_count_literal_t;

static bool loom_cmd_launch_count_literal_equal(const void* user_data,
                                                uint32_t value) {
  const loom_cmd_launch_count_literal_t* literal = user_data;
  return loom_type_equal(literal->type,
                         loom_module_value_type(literal->module, value)) &&
         literal->bits ==
             loom_value_fact_table_lookup(literal->facts, value).range_lo;
}

typedef struct loom_cmd_launch_count_expression_t {
  // Module owning the captured operations and their result types.
  const loom_module_t* module;
  // Source operations in the order their dependencies were captured.
  loom_op_t* const* operations;
  // Source operation whose results are being numbered.
  const loom_op_t* operation;
  // Representatives established for preceding operands.
  loom_cmd_launch_count_values_t* values;
} loom_cmd_launch_count_expression_t;

static loom_value_id_t loom_cmd_launch_count_operand_identity(
    void* user_data, loom_value_id_t operand) {
  return loom_cmd_launch_count_value_identity(user_data, operand);
}

static bool loom_cmd_launch_count_expression_equal(const void* user_data,
                                                   uint32_t ordinal) {
  const loom_cmd_launch_count_expression_t* expression = user_data;
  return loom_expression_equal_with_value_identity(
      expression->module, expression->operation,
      expression->operations[ordinal], loom_cmd_launch_count_operand_identity,
      expression->values);
}

iree_status_t loom_cmd_launch_count_values_build(
    loom_module_t* module, const loom_value_fact_table_t* facts,
    const loom_value_id_t* constants, iree_host_size_t constant_count,
    loom_op_t* const* operations, iree_host_size_t operation_count,
    iree_arena_allocator_t* arena, loom_cmd_launch_count_values_t* out_values) {
  out_values->one = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_ir_remap_initialize(
      module, module, arena, /*options=*/NULL, &out_values->equivalents));
  loom_intern_table_t literals;
  IREE_RETURN_IF_ERROR(loom_intern_table_initialize(arena, 0, &literals));
  for (iree_host_size_t i = 0; i < constant_count; ++i) {
    const loom_value_id_t value = constants[i];
    const loom_cmd_launch_count_literal_t literal = {
        .module = module,
        .facts = facts,
        .type = loom_module_value_type(module, value),
        .bits = loom_value_fact_table_lookup(facts, value).range_lo,
    };
    const uint32_t hash =
        loom_structural_hash_finalize(loom_structural_hash_mix_u64(
            loom_type_hash(literal.type), (uint64_t)literal.bits));
    loom_intern_probe_t probe = loom_intern_table_probe(
        &literals, hash, loom_cmd_launch_count_literal_equal, &literal);
    if (probe.index != UINT32_MAX) {
      IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(&out_values->equivalents,
                                                   value, probe.index));
    } else {
      IREE_RETURN_IF_ERROR(loom_intern_table_reserve_insert(
          arena, &literals, hash, 1, &probe.slot));
      loom_intern_table_insert(&literals, probe.slot, hash, value);
      if (literal.bits == 1 &&
          loom_type_element_type(literal.type) == LOOM_SCALAR_TYPE_INDEX) {
        out_values->one = value;
      }
    }
  }

  loom_intern_table_t expressions;
  IREE_RETURN_IF_ERROR(loom_intern_table_initialize(arena, 0, &expressions));
  loom_expression_hash_cache_t hash_cache;
  loom_expression_hash_cache_initialize(&hash_cache);
  for (iree_host_size_t i = 0; i < operation_count; ++i) {
    const loom_op_t* operation = operations[i];
    const loom_trait_flags_t traits =
        loom_op_effective_traits(module, operation);
    if (!iree_any_bit_set(traits, LOOM_TRAIT_PURE) ||
        iree_any_bit_set(traits, LOOM_TRAIT_READS_MEMORY) ||
        !loom_expression_op_is_reusable(module, operation, traits) ||
        loom_op_requires_source_context(module, operation)) {
      continue;
    }
    const uint32_t hash = loom_expression_hash_with_value_identity(
        module, operation, loom_cmd_launch_count_operand_identity, out_values,
        &hash_cache);
    const loom_cmd_launch_count_expression_t expression = {
        .module = module,
        .operations = operations,
        .operation = operation,
        .values = out_values,
    };
    loom_intern_probe_t probe = loom_intern_table_probe(
        &expressions, hash, loom_cmd_launch_count_expression_equal,
        &expression);
    if (probe.index == UINT32_MAX) {
      IREE_RETURN_IF_ERROR(loom_intern_table_reserve_insert(
          arena, &expressions, hash, 1, &probe.slot));
      // Each captured operation defines at least one distinct source value.
      loom_intern_table_insert(&expressions, probe.slot, hash, (uint32_t)i);
      continue;
    }
    const loom_value_id_t* results = loom_op_const_results(operation);
    const loom_value_id_t* canonical =
        loom_op_const_results(operations[probe.index]);
    for (uint16_t j = 0; j < operation->result_count; ++j) {
      if (results[j] != LOOM_VALUE_ID_INVALID &&
          canonical[j] != LOOM_VALUE_ID_INVALID) {
        IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(&out_values->equivalents,
                                                     results[j], canonical[j]));
      }
    }
  }
  return iree_ok_status();
}
