// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/cmd/lower/issue_program.h"

#include <string.h>

#include "loom/ir/context.h"
#include "loom/ir/ir.h"
#include "loom/ir/value_refs.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/special_values.h"
#include "loom/rewrite/materialize.h"
#include "loom/rewrite/remap.h"
#include "loom/rewrite/rewriter.h"

// Classification of one module value for issue-time host evaluation.
typedef enum loom_cmd_issue_value_state_e {
  LOOM_CMD_ISSUE_VALUE_UNSEEN = 0,
  LOOM_CMD_ISSUE_VALUE_VISITING = 1,
  // Exact under the root facts; materialized as a constant.
  LOOM_CMD_ISSUE_VALUE_CONSTANT = 2,
  // A root scalar specialization argument.
  LOOM_CMD_ISSUE_VALUE_ARGUMENT = 3,
  // Computed by a pure region-free operation from issue values.
  LOOM_CMD_ISSUE_VALUE_COMPUTED = 4,
  // Not evaluable on the host before issue.
  LOOM_CMD_ISSUE_VALUE_REJECTED = 5,
} loom_cmd_issue_value_state_t;

void loom_cmd_issue_analysis_initialize(
    const loom_module_t* module, loom_func_like_t root,
    const loom_value_fact_table_t* facts, iree_arena_allocator_t* arena,
    loom_cmd_issue_analysis_t* out_analysis) {
  *out_analysis = (loom_cmd_issue_analysis_t){
      .module = module,
      .root = root,
      .facts = facts,
      .arena = arena,
  };
}

static bool loom_cmd_issue_is_specialization_argument(
    const loom_cmd_issue_analysis_t* analysis, loom_value_id_t value) {
  uint16_t argument_count = 0;
  const loom_value_id_t* arguments =
      loom_func_like_arg_ids(analysis->root, &argument_count);
  const int64_t specialization_count =
      loom_func_like_specialization_count(analysis->root);
  for (int64_t i = 0; i < specialization_count && i < argument_count; ++i) {
    if (arguments[i] == value) {
      return true;
    }
  }
  return false;
}

static bool loom_cmd_issue_is_integer_scalar(loom_type_t type) {
  if (!loom_type_is_scalar(type)) {
    return false;
  }
  const loom_scalar_type_t scalar_type = loom_type_element_type(type);
  return !loom_scalar_type_is_float(scalar_type);
}

// Smallest carrier width a target may select for index or offset values.
// Values in [0, 2^31) are represented and compared identically by every
// supported carrier.
#define LOOM_CMD_ISSUE_PORTABLE_UNSIGNED_LIMIT INT64_C(0x7FFFFFFF)

static bool loom_cmd_issue_type_is_offset(loom_type_t type) {
  return loom_type_element_type(type) == LOOM_SCALAR_TYPE_OFFSET;
}

// Returns true when the root-domain facts of |value| lie in [|lo|, |hi|].
static bool loom_cmd_issue_value_in_range(
    const loom_cmd_issue_analysis_t* analysis, loom_value_id_t value,
    int64_t lo, int64_t hi) {
  const loom_value_facts_t facts =
      loom_value_fact_table_lookup(analysis->facts, value);
  return !loom_value_facts_is_float(facts) && facts.range_lo >= lo &&
         facts.range_hi <= hi;
}

static bool loom_cmd_issue_value_is_portable_unsigned(
    const loom_cmd_issue_analysis_t* analysis, loom_value_id_t value) {
  return loom_cmd_issue_value_in_range(analysis, value, 0,
                                       LOOM_CMD_ISSUE_PORTABLE_UNSIGNED_LIMIT);
}

// Returns true when |operation| computes the same result under every target
// carrier width over the root's domain. Host issue functions are evaluated
// without a target, so only such operations may move from a target's
// arithmetic to the host. Fixed-width integer operations qualify. Index
// operations qualify when their result does not depend on the carrier, which
// for some requires the domain to avoid negative or wrapping values. Offset
// arithmetic wraps modulo the target carrier, so its result must stay in the
// range every carrier represents. Floating-point values, calls, and other
// operations stay on the target path. A compile-time query, such as
// scalar.constexpr, requires its value during specialization, so it is never
// evaluated per issue; once resolved it is an ordinary constant.
static bool loom_cmd_issue_operation_is_portable(
    const loom_cmd_issue_analysis_t* analysis, const loom_op_t* operation) {
  const loom_module_t* module = analysis->module;
  if (loom_op_semantics(module, operation).phase ==
      LOOM_OP_PHASE_COMPILE_TIME_QUERY) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(operation);
  for (uint16_t i = 0; i < operation->operand_count; ++i) {
    if (!loom_cmd_issue_is_integer_scalar(
            loom_module_value_type(module, operands[i]))) {
      return false;
    }
  }
  const loom_value_id_t* results = loom_op_const_results(operation);
  for (uint16_t i = 0; i < operation->result_count; ++i) {
    if (!loom_cmd_issue_is_integer_scalar(
            loom_module_value_type(module, results[i]))) {
      return false;
    }
  }
  switch (loom_op_dialect_id(operation->kind)) {
    case LOOM_DIALECT_SCALAR:
      return true;
    case LOOM_DIALECT_SCF:
      return loom_scf_select_isa(operation);
    case LOOM_DIALECT_INDEX:
      break;
    default:
      return false;
  }
  const bool offset_result =
      operation->result_count != 0 &&
      loom_cmd_issue_type_is_offset(loom_module_value_type(module, results[0]));
  switch (operation->kind) {
    case LOOM_OP_INDEX_CONSTANT:
    case LOOM_OP_INDEX_ASSUME:
    case LOOM_OP_INDEX_DIV:
    case LOOM_OP_INDEX_REM:
    case LOOM_OP_INDEX_DIVREM:
    case LOOM_OP_INDEX_MIN:
    case LOOM_OP_INDEX_MAX:
    case LOOM_OP_INDEX_ANDI:
    case LOOM_OP_INDEX_ORI:
    case LOOM_OP_INDEX_XORI:
      return true;
    case LOOM_OP_INDEX_ADD:
    case LOOM_OP_INDEX_SUB:
    case LOOM_OP_INDEX_MUL:
    case LOOM_OP_INDEX_SCALE:
    case LOOM_OP_INDEX_MADD:
    case LOOM_OP_INDEX_SHLI:
      // Index overflow has no defined result; offset arithmetic wraps.
      return !offset_result ||
             loom_cmd_issue_value_is_portable_unsigned(analysis, results[0]);
    case LOOM_OP_INDEX_SHRSI:
      return loom_cmd_issue_value_in_range(analysis, operands[1], 0, 31);
    case LOOM_OP_INDEX_SHRUI:
      return loom_cmd_issue_value_in_range(analysis, operands[1], 0, 31) &&
             loom_cmd_issue_value_in_range(analysis, operands[0], 0, INT64_MAX);
    case LOOM_OP_INDEX_CMP:
      switch (loom_index_cmp_predicate(operation)) {
        case LOOM_INDEX_CMP_PREDICATE_ULT:
        case LOOM_INDEX_CMP_PREDICATE_ULE:
        case LOOM_INDEX_CMP_PREDICATE_UGT:
        case LOOM_INDEX_CMP_PREDICATE_UGE:
          return loom_cmd_issue_value_is_portable_unsigned(analysis,
                                                           operands[0]) &&
                 loom_cmd_issue_value_is_portable_unsigned(analysis,
                                                           operands[1]);
        default:
          return true;
      }
    case LOOM_OP_INDEX_CAST: {
      // Entering or leaving offset depends on the offset carrier unless the
      // value fits every carrier.
      const bool offset_input = loom_cmd_issue_type_is_offset(
          loom_module_value_type(module, operands[0]));
      return (!offset_input && !offset_result) ||
             loom_cmd_issue_value_is_portable_unsigned(analysis, operands[0]);
    }
    default:
      // Rotations and bit counts depend on the carrier width.
      return false;
  }
}

// SSA values one operation references, in walk order. Values may repeat.
typedef struct loom_cmd_issue_references_t {
  // Arena owning |values|.
  iree_arena_allocator_t* arena;
  // Referenced values.
  loom_value_id_t* values;
  // Number of populated entries in |values|.
  iree_host_size_t count;
  // Number of allocated entries in |values|.
  iree_host_size_t capacity;
} loom_cmd_issue_references_t;

static iree_status_t loom_cmd_issue_append_reference(
    loom_value_id_t provider, loom_value_id_t type_carrier, void* user_data) {
  loom_cmd_issue_references_t* references = user_data;
  if (references->count == references->capacity) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        references->arena, references->count, references->count + 1,
        sizeof(*references->values), &references->capacity,
        (void**)&references->values));
  }
  references->values[references->count++] = provider;
  return iree_ok_status();
}

// Collects every SSA value |operation| depends on: ordinary operands and the
// values its types and attributes reference, such as predicate operands.
static iree_status_t loom_cmd_issue_collect_references(
    loom_cmd_issue_analysis_t* analysis, const loom_op_t* operation,
    loom_cmd_issue_references_t* out_references) {
  *out_references = (loom_cmd_issue_references_t){.arena = analysis->arena};
  return loom_op_walk_subtree_value_refs(analysis->module, operation,
                                         loom_cmd_issue_append_reference,
                                         out_references);
}

// Iterative post-order classification. Recursion depth would otherwise follow
// the length of authored scalar arithmetic chains.
static iree_status_t loom_cmd_issue_classify(
    loom_cmd_issue_analysis_t* analysis, loom_value_id_t root_value) {
  typedef struct frame_t {
    loom_value_id_t value;
    loom_cmd_issue_references_t references;
    iree_host_size_t next_reference;
    bool started;
  } frame_t;
  frame_t* stack = NULL;
  iree_host_size_t stack_count = 0;
  iree_host_size_t stack_capacity = 0;
  const loom_module_t* module = analysis->module;

  IREE_RETURN_IF_ERROR(iree_arena_grow_array(analysis->arena, stack_count,
                                             stack_count + 1, sizeof(*stack),
                                             &stack_capacity, (void**)&stack));
  stack[stack_count++] = (frame_t){.value = root_value};
  analysis->states[root_value] = LOOM_CMD_ISSUE_VALUE_VISITING;

  while (stack_count != 0) {
    frame_t* frame = &stack[stack_count - 1];
    const loom_value_id_t value_id = frame->value;
    const loom_value_t* value = loom_module_value(module, value_id);
    const loom_type_t type = loom_module_value_type(module, value_id);
    uint8_t* state = &analysis->states[value_id];

    if (!frame->started) {
      frame->started = true;
      // First visit: classify leaves directly.
      if (loom_value_facts_is_exact(
              loom_value_fact_table_lookup(analysis->facts, value_id)) &&
          loom_value_facts_can_materialize_constant(
              loom_value_fact_table_lookup(analysis->facts, value_id), type)) {
        *state = LOOM_CMD_ISSUE_VALUE_CONSTANT;
        --stack_count;
        continue;
      }
      if (loom_value_is_block_arg(value)) {
        *state = loom_cmd_issue_is_integer_scalar(type) &&
                         loom_cmd_issue_is_specialization_argument(analysis,
                                                                   value_id)
                     ? LOOM_CMD_ISSUE_VALUE_ARGUMENT
                     : LOOM_CMD_ISSUE_VALUE_REJECTED;
        --stack_count;
        continue;
      }
      const loom_op_t* operation = loom_value_def_op(value);
      const loom_trait_flags_t traits =
          operation ? loom_op_effective_traits(module, operation) : 0;
      // A pure operation without operands and without exact facts queries
      // state outside the issue scalars, such as the target.
      if (operation == NULL || operation->region_count != 0 ||
          operation->operand_count == 0 ||
          !iree_all_bits_set(traits, LOOM_TRAIT_PURE) ||
          !loom_type_is_scalar(type) ||
          !loom_cmd_issue_operation_is_portable(analysis, operation)) {
        *state = LOOM_CMD_ISSUE_VALUE_REJECTED;
        --stack_count;
        continue;
      }
      IREE_RETURN_IF_ERROR(loom_cmd_issue_collect_references(
          analysis, operation, &frame->references));
    }

    bool pushed = false;
    // A reference is consumed only once its final state is known, so a parent
    // resuming after a pushed reference re-reads that reference's result.
    while (frame->next_reference < frame->references.count) {
      const loom_value_id_t operand =
          frame->references.values[frame->next_reference];
      const uint8_t operand_state = analysis->states[operand];
      if (operand_state == LOOM_CMD_ISSUE_VALUE_VISITING) {
        return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                "issue dataflow contains a cycle");
      }
      if (operand_state == LOOM_CMD_ISSUE_VALUE_REJECTED) {
        *state = LOOM_CMD_ISSUE_VALUE_REJECTED;
        break;
      }
      if (operand_state == LOOM_CMD_ISSUE_VALUE_UNSEEN) {
        IREE_RETURN_IF_ERROR(iree_arena_grow_array(
            analysis->arena, stack_count, stack_count + 1, sizeof(*stack),
            &stack_capacity, (void**)&stack));
        frame = &stack[stack_count - 1];
        stack[stack_count++] = (frame_t){.value = operand};
        analysis->states[operand] = LOOM_CMD_ISSUE_VALUE_VISITING;
        pushed = true;
        break;
      }
      ++frame->next_reference;
    }
    if (pushed) {
      continue;
    }
    if (*state == LOOM_CMD_ISSUE_VALUE_VISITING) {
      *state = LOOM_CMD_ISSUE_VALUE_COMPUTED;
    }
    --stack_count;
  }
  return iree_ok_status();
}

iree_status_t loom_cmd_issue_analysis_is_issue_value(
    loom_cmd_issue_analysis_t* analysis, loom_value_id_t value,
    bool* out_is_issue_value) {
  *out_is_issue_value = false;
  if (analysis->states == NULL) {
    analysis->state_count = analysis->module->values.count;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        analysis->arena, analysis->state_count, sizeof(*analysis->states),
        (void**)&analysis->states));
    memset(analysis->states, 0,
           analysis->state_count * sizeof(*analysis->states));
  }
  IREE_ASSERT_LT(value, analysis->state_count);
  if (analysis->states[value] == LOOM_CMD_ISSUE_VALUE_UNSEEN) {
    IREE_RETURN_IF_ERROR(loom_cmd_issue_classify(analysis, value));
  }
  const uint8_t state = analysis->states[value];
  *out_is_issue_value = state == LOOM_CMD_ISSUE_VALUE_ARGUMENT ||
                        state == LOOM_CMD_ISSUE_VALUE_COMPUTED;
  return iree_ok_status();
}

// Marks every result of |operation| so a multi-result producer is cloned once.
static void loom_cmd_issue_mark_results_emitted(const loom_op_t* operation,
                                                uint8_t* emitted) {
  const loom_value_id_t* results = loom_op_const_results(operation);
  for (uint16_t i = 0; i < operation->result_count; ++i) {
    emitted[results[i]] = 1;
  }
}

// Appends the computed operations needed by |value| in dependency order.
static iree_status_t loom_cmd_issue_collect_operations(
    loom_cmd_issue_analysis_t* analysis, loom_value_id_t root_value,
    uint8_t* emitted, const loom_op_t*** operations,
    iree_host_size_t* operation_count, iree_host_size_t* operation_capacity) {
  typedef struct frame_t {
    const loom_op_t* operation;
    loom_cmd_issue_references_t references;
    iree_host_size_t next_reference;
  } frame_t;
  const loom_module_t* module = analysis->module;
  if (analysis->states[root_value] != LOOM_CMD_ISSUE_VALUE_COMPUTED ||
      emitted[root_value]) {
    return iree_ok_status();
  }
  frame_t* stack = NULL;
  iree_host_size_t stack_count = 0;
  iree_host_size_t stack_capacity = 0;
  IREE_RETURN_IF_ERROR(iree_arena_grow_array(
      analysis->arena, 0, 1, sizeof(*stack), &stack_capacity, (void**)&stack));
  const loom_op_t* root_operation =
      loom_value_def_op(loom_module_value(module, root_value));
  stack[stack_count] = (frame_t){.operation = root_operation};
  IREE_RETURN_IF_ERROR(loom_cmd_issue_collect_references(
      analysis, root_operation, &stack[stack_count].references));
  ++stack_count;
  loom_cmd_issue_mark_results_emitted(root_operation, emitted);
  while (stack_count != 0) {
    frame_t* frame = &stack[stack_count - 1];
    bool pushed = false;
    while (frame->next_reference < frame->references.count) {
      const loom_value_id_t operand =
          frame->references.values[frame->next_reference++];
      if (analysis->states[operand] != LOOM_CMD_ISSUE_VALUE_COMPUTED ||
          emitted[operand]) {
        continue;
      }
      const loom_op_t* producer =
          loom_value_def_op(loom_module_value(module, operand));
      loom_cmd_issue_mark_results_emitted(producer, emitted);
      IREE_RETURN_IF_ERROR(iree_arena_grow_array(
          analysis->arena, stack_count, stack_count + 1, sizeof(*stack),
          &stack_capacity, (void**)&stack));
      stack[stack_count] = (frame_t){.operation = producer};
      IREE_RETURN_IF_ERROR(loom_cmd_issue_collect_references(
          analysis, producer, &stack[stack_count].references));
      ++stack_count;
      pushed = true;
      break;
    }
    if (pushed) {
      continue;
    }
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        analysis->arena, *operation_count, *operation_count + 1,
        sizeof(**operations), operation_capacity, (void**)operations));
    (*operations)[(*operation_count)++] = stack[stack_count - 1].operation;
    --stack_count;
  }
  return iree_ok_status();
}

static iree_status_t loom_cmd_issue_copy_value_name(
    const loom_module_t* source_module, loom_module_t* target_module,
    loom_ir_remap_t* remap, loom_value_id_t source_value,
    loom_value_id_t target_value) {
  const loom_string_id_t source_name =
      loom_module_value(source_module, source_value)->name_id;
  if (source_name == LOOM_STRING_ID_INVALID) {
    return iree_ok_status();
  }
  loom_string_id_t target_name = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_ir_remap_string_id(
      remap, source_name, /*allow_invalid=*/false, &target_name));
  return loom_module_set_value_name(target_module, target_value, target_name);
}

// Copies root predicates that constrain only specialization arguments.
static iree_status_t loom_cmd_issue_copy_predicates(
    loom_func_like_t root, loom_ir_remap_t* remap,
    iree_arena_allocator_t* arena, loom_op_t* function_op) {
  uint16_t source_count = 0;
  const loom_predicate_t* source =
      loom_func_like_predicates(root, &source_count);
  if (source_count == 0) {
    return iree_ok_status();
  }
  loom_predicate_t* selected = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, source_count, sizeof(*selected), (void**)&selected));
  uint16_t selected_count = 0;
  for (uint16_t i = 0; i < source_count; ++i) {
    bool mapped = true;
    for (uint8_t j = 0; j < source[i].arg_count; ++j) {
      if (source[i].arg_tags[j] != LOOM_PRED_ARG_VALUE) {
        continue;
      }
      loom_value_id_t ignored = LOOM_VALUE_ID_INVALID;
      mapped &= loom_ir_remap_try_lookup_value(
          remap, (loom_value_id_t)source[i].args[j], &ignored);
    }
    if (mapped) {
      selected[selected_count++] = source[i];
    }
  }
  if (selected_count == 0) {
    return iree_ok_status();
  }
  loom_predicate_t* target = NULL;
  IREE_RETURN_IF_ERROR(
      loom_ir_remap_predicate_list(remap, selected, selected_count, &target));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, remap->target_module, arena);
  const iree_status_t status = loom_func_def_rewrite_predicates(
      &rewriter, function_op, loom_attr_predicate_list(target, selected_count));
  loom_rewriter_deinitialize(&rewriter);
  return status;
}

iree_status_t loom_cmd_issue_program_initialize(
    loom_cmd_issue_analysis_t* analysis, iree_arena_block_pool_t* block_pool,
    iree_allocator_t host_allocator, loom_cmd_issue_program_t* out_program) {
  IREE_ASSERT_ARGUMENT(analysis);
  IREE_ASSERT_ARGUMENT(out_program);
  *out_program = (loom_cmd_issue_program_t){0};
  const loom_module_t* source_module = analysis->module;
  uint16_t argument_count = 0;
  const loom_value_id_t* arguments =
      loom_func_like_arg_ids(analysis->root, &argument_count);
  const int64_t specialization_count_i64 =
      loom_func_like_specialization_count(analysis->root);
  IREE_ASSERT_GE(specialization_count_i64, 0);
  IREE_ASSERT_LE(specialization_count_i64, argument_count);
  const uint16_t specialization_count = (uint16_t)specialization_count_i64;

  loom_cmd_issue_program_t program = {
      .scalar_count = specialization_count,
  };
  iree_status_t status = iree_ok_status();
  // Every specialization argument is passed to the issue functions. Only
  // integer ones can become issue values; floating-point arguments are
  // accepted so the signature matches the root, but values derived from them
  // are never evaluated at issue.
  for (uint16_t i = 0; i < specialization_count; ++i) {
    const loom_type_t type =
        loom_module_value_type(source_module, arguments[i]);
    if (!loom_type_is_scalar(type)) {
      status =
          iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                           "issue scalar %u must be a scalar", (unsigned)i);
      break;
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_module_allocate(
        source_module->context, IREE_SV("command_issue"), block_pool,
        /*hints=*/NULL, host_allocator, &program.module);
  }
  if (iree_status_is_ok(status)) {
    *out_program = program;
  } else {
    loom_cmd_issue_program_deinitialize(&program);
  }
  return status;
}

static iree_status_t loom_cmd_issue_program_validate_results(
    loom_cmd_issue_analysis_t* analysis, const loom_value_id_t* results,
    iree_host_size_t result_count) {
  if (result_count == 0 || result_count > UINT16_MAX) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "issue function result count %" PRIhsz
                            " is outside [1, 65535]",
                            result_count);
  }
  for (iree_host_size_t i = 0; i < result_count; ++i) {
    if (results[i] == LOOM_VALUE_ID_INVALID) {
      continue;
    }
    bool is_issue_value = false;
    IREE_RETURN_IF_ERROR(loom_cmd_issue_analysis_is_issue_value(
        analysis, results[i], &is_issue_value));
    if (!is_issue_value &&
        analysis->states[results[i]] != LOOM_CMD_ISSUE_VALUE_CONSTANT) {
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "issue function result %" PRIhsz " is not evaluable before issue", i);
    }
  }
  return iree_ok_status();
}

// Builds the signature of one public pure host function taking every
// specialization argument of the root and returning |result_count| indices.
static iree_status_t loom_cmd_issue_program_build_signature(
    loom_cmd_issue_analysis_t* analysis, loom_ir_remap_t* remap,
    loom_builder_t* builder, iree_string_view_t name,
    iree_host_size_t result_count, loom_location_id_t location,
    loom_op_t** out_function_op) {
  const loom_module_t* source_module = analysis->module;
  loom_module_t* target_module = builder->module;
  uint16_t argument_count = 0;
  const loom_value_id_t* arguments =
      loom_func_like_arg_ids(analysis->root, &argument_count);
  const uint16_t specialization_count =
      (uint16_t)loom_func_like_specialization_count(analysis->root);

  loom_string_id_t name_id = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_module_intern_string(target_module, name, &name_id));
  uint16_t symbol_id = LOOM_SYMBOL_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_module_add_symbol(target_module, name_id, &symbol_id));

  loom_type_t* argument_types = NULL;
  if (specialization_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        analysis->arena, specialization_count, sizeof(*argument_types),
        (void**)&argument_types));
  }
  for (uint16_t i = 0; i < specialization_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_ir_remap_type(
        remap, loom_module_value_type(source_module, arguments[i]),
        &argument_types[i]));
  }
  loom_type_t* result_types = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(analysis->arena, result_count,
                                                 sizeof(*result_types),
                                                 (void**)&result_types));
  for (iree_host_size_t i = 0; i < result_count; ++i) {
    result_types[i] = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  }
  return loom_func_def_build(
      builder,
      LOOM_FUNC_DEF_BUILD_FLAG_HAS_VISIBILITY |
          LOOM_FUNC_DEF_BUILD_FLAG_HAS_EFFECT_CONTRACT,
      LOOM_FUNC_VISIBILITY_PUBLIC, /*linkage=*/0, /*retain=*/0, /*cc=*/0,
      LOOM_CALLABLE_EFFECT_CONTRACT_PURE, /*temperature=*/0,
      /*inline_policy=*/0, loom_symbol_ref_null(),
      /*source_signature=*/loom_attr_absent(), /*abi=*/0,
      loom_named_attr_slice_empty(), LOOM_STRING_ID_INVALID,
      loom_named_attr_slice_empty(),
      (loom_symbol_ref_t){.module_id = 0, .symbol_id = symbol_id},
      argument_types, specialization_count,
      /*signature_flags=*/iree_const_byte_span_empty(), result_types,
      result_count, /*tied_results=*/NULL, /*tied_result_count=*/0,
      loom_parameterized_attr_array_empty(), /*predicates=*/NULL,
      /*predicates_count=*/0, location, out_function_op);
}

// Clones the dependency-ordered |operations| into the current builder block.
// Exact referenced values become constants; everything else is cloned once.
static iree_status_t loom_cmd_issue_program_clone_operations(
    loom_cmd_issue_analysis_t* analysis, loom_ir_remap_t* remap,
    loom_builder_t* builder, const loom_op_t** operations,
    iree_host_size_t operation_count, loom_location_id_t location) {
  const loom_module_t* source_module = analysis->module;
  for (iree_host_size_t i = 0; i < operation_count; ++i) {
    const loom_op_t* operation = operations[i];
    loom_cmd_issue_references_t references;
    IREE_RETURN_IF_ERROR(
        loom_cmd_issue_collect_references(analysis, operation, &references));
    for (iree_host_size_t j = 0; j < references.count; ++j) {
      const loom_value_id_t operand = references.values[j];
      loom_value_id_t ignored = LOOM_VALUE_ID_INVALID;
      if (analysis->states[operand] != LOOM_CMD_ISSUE_VALUE_CONSTANT ||
          loom_ir_remap_try_lookup_value(remap, operand, &ignored)) {
        continue;
      }
      loom_type_t target_type = {0};
      IREE_RETURN_IF_ERROR(loom_ir_remap_type(
          remap, loom_module_value_type(source_module, operand), &target_type));
      loom_value_id_t constant = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_constant_build(
          builder, loom_value_fact_table_lookup(analysis->facts, operand),
          target_type, location, &constant));
      IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(remap, operand, constant));
    }
    loom_op_t* cloned = NULL;
    IREE_RETURN_IF_ERROR(loom_ir_clone_op(builder, operation, remap, &cloned));
  }
  return iree_ok_status();
}

// Resolves |source| in the cloned body as an index value. Narrower integers
// are extended; LOOM_VALUE_ID_INVALID is the constant one.
static iree_status_t loom_cmd_issue_program_resolve_result(
    loom_cmd_issue_analysis_t* analysis, loom_ir_remap_t* remap,
    loom_builder_t* builder, loom_value_id_t source,
    loom_location_id_t location, loom_value_id_t* out_value) {
  const loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  if (source == LOOM_VALUE_ID_INVALID) {
    return loom_constant_build(builder, loom_value_facts_exact_i64(1),
                               index_type, location, out_value);
  }
  if (analysis->states[source] == LOOM_CMD_ISSUE_VALUE_CONSTANT) {
    return loom_constant_build(
        builder, loom_value_fact_table_lookup(analysis->facts, source),
        index_type, location, out_value);
  }
  IREE_RETURN_IF_ERROR(loom_ir_remap_resolve_value(remap, source, out_value));
  const loom_type_t source_type =
      loom_module_value_type(analysis->module, source);
  if (loom_type_element_type(source_type) == LOOM_SCALAR_TYPE_INDEX) {
    return iree_ok_status();
  }
  loom_type_t target_type = {0};
  IREE_RETURN_IF_ERROR(loom_ir_remap_type(remap, source_type, &target_type));
  loom_op_t* cast = NULL;
  IREE_RETURN_IF_ERROR(loom_index_cast_build(builder, *out_value, target_type,
                                             index_type, location, &cast));
  *out_value = loom_index_cast_result(cast);
  return iree_ok_status();
}

iree_status_t loom_cmd_issue_program_add_function(
    loom_cmd_issue_program_t* program, loom_cmd_issue_analysis_t* analysis,
    iree_string_view_t name, const loom_value_id_t* results,
    iree_host_size_t result_count) {
  IREE_ASSERT_ARGUMENT(program);
  IREE_ASSERT_ARGUMENT(program->module);
  IREE_ASSERT_ARGUMENT(analysis);
  IREE_RETURN_IF_ERROR(
      loom_cmd_issue_program_validate_results(analysis, results, result_count));
  const loom_module_t* source_module = analysis->module;
  loom_module_t* target_module = program->module;
  const loom_func_like_t root = analysis->root;

  // Dependency-ordered operations shared by all results.
  const loom_op_t** operations = NULL;
  iree_host_size_t operation_count = 0;
  iree_host_size_t operation_capacity = 0;
  uint8_t* emitted = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(analysis->arena, analysis->state_count,
                                sizeof(*emitted), (void**)&emitted));
  memset(emitted, 0, analysis->state_count * sizeof(*emitted));
  for (iree_host_size_t i = 0; i < result_count; ++i) {
    if (results[i] == LOOM_VALUE_ID_INVALID) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_cmd_issue_collect_operations(
        analysis, results[i], emitted, &operations, &operation_count,
        &operation_capacity));
  }

  // Each function has its own value mapping; module-level types and strings
  // are shared through the target module.
  loom_ir_remap_t remap = {0};
  IREE_RETURN_IF_ERROR(loom_ir_remap_initialize(
      source_module, target_module, analysis->arena, /*options=*/NULL, &remap));
  loom_location_id_t location = LOOM_LOCATION_UNKNOWN;
  IREE_RETURN_IF_ERROR(
      loom_ir_remap_location_id(&remap, root.op->location, &location));
  loom_builder_t builder;
  loom_builder_initialize(target_module, &target_module->arena,
                          loom_module_block(target_module), &builder);
  loom_op_t* function_op = NULL;
  IREE_RETURN_IF_ERROR(loom_cmd_issue_program_build_signature(
      analysis, &remap, &builder, name, result_count, location, &function_op));
  const loom_func_like_t function =
      loom_func_like_cast(target_module, function_op);
  uint16_t argument_count = 0;
  const loom_value_id_t* arguments =
      loom_func_like_arg_ids(root, &argument_count);
  uint16_t target_argument_count = 0;
  const loom_value_id_t* target_arguments =
      loom_func_like_arg_ids(function, &target_argument_count);
  IREE_ASSERT_EQ(target_argument_count, program->scalar_count);
  IREE_RETURN_IF_ERROR(loom_ir_remap_map_values(
      &remap, arguments, target_arguments, target_argument_count));
  for (uint16_t i = 0; i < target_argument_count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_cmd_issue_copy_value_name(source_module, target_module, &remap,
                                       arguments[i], target_arguments[i]));
  }
  IREE_RETURN_IF_ERROR(loom_cmd_issue_copy_predicates(
      root, &remap, analysis->arena, function_op));

  loom_builder_enter_region(&builder, function_op,
                            loom_func_like_body(function));
  IREE_RETURN_IF_ERROR(loom_cmd_issue_program_clone_operations(
      analysis, &remap, &builder, operations, operation_count, location));
  loom_value_id_t* return_values = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(analysis->arena, result_count,
                                                 sizeof(*return_values),
                                                 (void**)&return_values));
  for (iree_host_size_t i = 0; i < result_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_cmd_issue_program_resolve_result(
        analysis, &remap, &builder, results[i], location, &return_values[i]));
  }
  loom_op_t* return_op = NULL;
  return loom_func_return_build(&builder, return_values, result_count, location,
                                &return_op);
}

bool loom_cmd_issue_program_function_is_public(loom_func_like_t function) {
  return loom_func_like_visibility(function) == LOOM_FUNC_VISIBILITY_PUBLIC;
}

iree_status_t loom_cmd_issue_program_check_function(const loom_module_t* module,
                                                    loom_func_like_t function,
                                                    bool is_launch_counts) {
  if (!loom_func_def_isa(function.op) ||
      loom_func_like_effect_contract(function) !=
          LOOM_CALLABLE_EFFECT_CONTRACT_PURE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "issue function must be a pure func.def");
  }
  const uint8_t calling_convention = loom_func_like_cc(function);
  if (calling_convention != 0 && calling_convention != LOOM_FUNC_CC_HOST) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "issue function must use the host calling convention");
  }
  uint16_t argument_count = 0;
  const loom_value_id_t* argument_ids =
      loom_func_like_arg_ids(function, &argument_count);
  for (uint16_t i = 0; i < argument_count; ++i) {
    if (!loom_type_is_scalar(loom_module_value_type(module, argument_ids[i]))) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "issue function arguments must be scalars");
    }
  }
  loom_region_t* body = loom_func_like_body(function);
  if (body == NULL || body->block_count != 1 ||
      iree_any_bit_set(body->flags, LOOM_REGION_INSTANCE_FLAG_CFG)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "issue function must have one non-CFG entry block");
  }
  const loom_block_t* block = loom_region_const_entry_block(body);
  if (block->last_op == NULL || !loom_func_return_isa(block->last_op)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "issue function must end in func.return");
  }
  const loom_value_slice_t results = loom_func_return_operands(block->last_op);
  if (results.count == 0 ||
      (is_launch_counts &&
       results.count % LOOM_CMD_ISSUE_PROGRAM_SLOT_RANK != 0)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "issue function must return whole workgroup-count slots");
  }
  for (uint16_t i = 0; i < results.count; ++i) {
    const loom_type_t type = loom_module_value_type(module, results.values[i]);
    if (!loom_type_is_scalar(type) ||
        loom_type_element_type(type) != LOOM_SCALAR_TYPE_INDEX) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "issue function results must be index values");
    }
  }
  return iree_ok_status();
}

void loom_cmd_issue_program_deinitialize(loom_cmd_issue_program_t* program) {
  if (program == NULL) {
    return;
  }
  if (program->module) {
    loom_module_free(program->module);
  }
  *program = (loom_cmd_issue_program_t){0};
}
