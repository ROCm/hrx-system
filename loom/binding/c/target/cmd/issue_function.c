// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Loading and evaluation of command-root host issue functions.

#include <string.h>

#include "iree/base/internal/arena.h"
#include "iree/base/internal/atomics.h"
#include "loom/analysis/host_scalar_function.h"
#include "loom/binding/c/src/context.h"
#include "loom/format/bytecode/reader.h"
#include "loom/ir/module.h"
#include "loom/pass/value_facts.h"
#include "loom/target/arch/cmd/lower/issue_program.h"
#include "loom/verify/verify.h"
#include "loomc/iree.h"
#include "loomc/target/cmd/program.h"

enum {
  // Issue functions are small; one conventional workspace block holds the
  // decoded module and the per-evaluation fact tables.
  LOOMC_CMD_ISSUE_FUNCTION_BLOCK_SIZE = 32 * 1024,
};

struct loomc_cmd_issue_function_t {
  // Atomic reference count for retained handle ownership.
  iree_atomic_ref_count_t ref_count;

  // Allocator used for the handle and result scratch.
  loomc_allocator_t allocator;

  // Language context retained by the decoded module.
  loomc_context_t* context;

  // Block pool owning decoded module IR.
  iree_arena_block_pool_t module_block_pool;

  // Block pool used by evaluation fact tables.
  iree_arena_block_pool_t evaluation_block_pool;

  // Reusable call-local value-fact state.
  loom_pass_value_fact_owner_t fact_owner;

  // Verified immutable host module containing the public issue functions.
  loom_module_t* module;

  // Bound launch-count function; result_count is zero when absent.
  loom_host_scalar_function_t launch_counts;

  // Bound scalar-argument function; result_count is zero when absent.
  loom_host_scalar_function_t arguments;

  // Number of issue scalars accepted by every present function.
  uint16_t scalar_count;

  // Signed result scratch: launch counts, then scalar arguments.
  int64_t* results;
};

static void loomc_cmd_issue_function_destroy(
    loomc_cmd_issue_function_t* function) {
  loomc_allocator_t allocator = function->allocator;
  loomc_allocator_free(allocator, function->results);
  loom_pass_value_fact_owner_deinitialize(&function->fact_owner);
  loom_module_free(function->module);
  iree_arena_block_pool_deinitialize(&function->evaluation_block_pool);
  iree_arena_block_pool_deinitialize(&function->module_block_pool);
  loomc_context_release(function->context);
  loomc_allocator_free(allocator, function);
}

static loomc_status_t loomc_cmd_issue_function_validate_artifact(
    const loomc_artifact_t* artifact) {
  if (artifact == NULL || artifact->contents == NULL) {
    return loomc_make_status(LOOMC_STATUS_INVALID_ARGUMENT,
                             "issue artifact and its contents are required");
  }
  if (artifact->kind != LOOMC_ARTIFACT_KIND_MODULE ||
      !loomc_string_view_equal(
          artifact->format,
          loomc_make_cstring_view(LOOMC_ARTIFACT_FORMAT_LOOM_BYTECODE))) {
    return loomc_make_status(LOOMC_STATUS_INVALID_ARGUMENT,
                             "issue artifact must be a Loom bytecode module");
  }
  return loomc_ok_status();
}

static loomc_status_t loomc_cmd_issue_function_check_same_scalars(
    const loom_module_t* module, const loom_host_scalar_function_t* a,
    const loom_host_scalar_function_t* b) {
  if (a->argument_count != b->argument_count) {
    return loomc_make_status(LOOMC_STATUS_INVALID_ARGUMENT,
                             "issue functions disagree on their issue scalars");
  }
  for (uint16_t i = 0; i < a->argument_count; ++i) {
    if (!loom_type_equal(loom_module_value_type(module, a->argument_ids[i]),
                         loom_module_value_type(module, b->argument_ids[i]))) {
      return loomc_make_status(
          LOOMC_STATUS_INVALID_ARGUMENT,
          "issue functions disagree on the types of their issue scalars");
    }
  }
  return loomc_ok_status();
}

// Binds the named public functions. Every public function must be one of the
// two issue functions, at least one must be present, and both must take the
// same issue scalars.
static loomc_status_t loomc_cmd_issue_function_bind_all(
    loomc_cmd_issue_function_t* function) {
  const loom_module_t* module = function->module;
  const loom_host_scalar_function_t* first = NULL;
  for (iree_host_size_t i = 0; i < module->symbols.count; ++i) {
    const loom_symbol_t* symbol = &module->symbols.entries[i];
    if (!loom_symbol_implements(symbol, LOOM_SYMBOL_INTERFACE_FUNC_LIKE)) {
      continue;
    }
    const loom_func_like_t host_function =
        loom_func_like_cast(module, symbol->defining_op);
    if (!loom_cmd_issue_program_function_is_public(host_function)) {
      continue;
    }
    const iree_string_view_t name =
        loom_string_table_get(&module->strings, symbol->name_id);
    loom_host_scalar_function_t* target = NULL;
    bool is_launch_counts = false;
    if (iree_string_view_equal(
            name, IREE_SV(LOOM_CMD_ISSUE_PROGRAM_LAUNCH_COUNTS_FUNCTION))) {
      target = &function->launch_counts;
      is_launch_counts = true;
    } else if (iree_string_view_equal(
                   name, IREE_SV(LOOM_CMD_ISSUE_PROGRAM_ARGUMENTS_FUNCTION))) {
      target = &function->arguments;
    } else {
      return loomc_make_status(LOOMC_STATUS_INVALID_ARGUMENT,
                               "issue artifact has an unknown public function");
    }
    if (target->result_count != 0) {
      return loomc_make_status(LOOMC_STATUS_INVALID_ARGUMENT,
                               "issue artifact repeats a public function");
    }
    LOOMC_RETURN_IF_ERROR(
        loomc_status_from_iree(loom_cmd_issue_program_check_function(
            module, host_function, is_launch_counts)));
    *target = loom_host_scalar_function_bind(module, host_function);
    if (first != NULL) {
      // Callers pass one issue scalar per argument to both functions, so the
      // signatures must agree in count and in every argument's type.
      LOOMC_RETURN_IF_ERROR(
          loomc_cmd_issue_function_check_same_scalars(module, first, target));
    }
    function->scalar_count = target->argument_count;
    first = target;
  }
  if (first == NULL) {
    return loomc_make_status(LOOMC_STATUS_INVALID_ARGUMENT,
                             "issue artifact contains no issue function");
  }
  return loomc_ok_status();
}

static loomc_status_t loomc_cmd_issue_function_decode(
    loomc_cmd_issue_function_t* function, loomc_byte_span_t contents) {
  loom_bytecode_read_options_t read_options = {0};
  loom_bytecode_read_result_t read_result = {0};
  LOOMC_RETURN_IF_ERROR(loomc_status_from_iree(loom_bytecode_read_module(
      iree_make_const_byte_span(contents.data, contents.data_length),
      IREE_SV("issue.loombc"), loomc_context_loom_context(function->context),
      &function->module_block_pool, &read_options,
      iree_allocator_from_loomc(function->allocator), &read_result,
      &function->module)));
  if (read_result.error_count != 0 || function->module == NULL) {
    return loomc_make_status(LOOMC_STATUS_INVALID_ARGUMENT,
                             "issue artifact is not valid Loom bytecode");
  }
  const loom_verify_options_t verify_options = {
      .max_errors = 1,
  };
  loom_verify_result_t verify_result = {0};
  LOOMC_RETURN_IF_ERROR(loomc_status_from_iree(
      loom_verify_module(function->module, &verify_options, &verify_result)));
  if (verify_result.error_count != 0) {
    return loomc_make_status(LOOMC_STATUS_INVALID_ARGUMENT,
                             "issue artifact contains invalid Loom IR");
  }

  LOOMC_RETURN_IF_ERROR(loomc_cmd_issue_function_bind_all(function));
  const iree_host_size_t result_count =
      (iree_host_size_t)function->launch_counts.result_count +
      function->arguments.result_count;
  return loomc_allocator_malloc(function->allocator,
                                result_count * sizeof(*function->results),
                                (void**)&function->results);
}

loomc_status_t loomc_cmd_issue_function_load(
    const loomc_artifact_t* artifact, loomc_allocator_t allocator,
    loomc_cmd_issue_function_t** out_function) {
  if (out_function == NULL) {
    return loomc_make_status(LOOMC_STATUS_INVALID_ARGUMENT,
                             "out_function must not be NULL");
  }
  *out_function = NULL;
  LOOMC_RETURN_IF_ERROR(loomc_cmd_issue_function_validate_artifact(artifact));

  loomc_byte_span_t contents = loomc_byte_span_empty();
  bool owns_contents = false;
  loomc_status_t status = loomc_ok_status();
  if (!loomc_byte_sequence_try_get_contiguous_span(artifact->contents,
                                                   &contents)) {
    status =
        loomc_byte_sequence_clone(artifact->contents, allocator, &contents);
    owns_contents = loomc_status_is_ok(status);
  }

  loomc_cmd_issue_function_t* function = NULL;
  if (loomc_status_is_ok(status)) {
    status =
        loomc_allocator_malloc(allocator, sizeof(*function), (void**)&function);
  }
  if (loomc_status_is_ok(status)) {
    memset(function, 0, sizeof(*function));
    iree_atomic_ref_count_init(&function->ref_count);
    function->allocator = allocator;
    iree_arena_block_pool_initialize(LOOMC_CMD_ISSUE_FUNCTION_BLOCK_SIZE,
                                     iree_allocator_from_loomc(allocator),
                                     &function->module_block_pool);
    iree_arena_block_pool_initialize(LOOMC_CMD_ISSUE_FUNCTION_BLOCK_SIZE,
                                     iree_allocator_from_loomc(allocator),
                                     &function->evaluation_block_pool);
    loom_pass_value_fact_owner_initialize(&function->evaluation_block_pool,
                                          &function->fact_owner);
    status =
        loomc_context_create(/*options=*/NULL, allocator, &function->context);
  }
  if (loomc_status_is_ok(status)) {
    status = loomc_cmd_issue_function_decode(function, contents);
  }
  if (loomc_status_is_ok(status)) {
    *out_function = function;
  } else if (function != NULL) {
    loomc_cmd_issue_function_destroy(function);
  }
  if (owns_contents) {
    loomc_allocator_free(allocator, (void*)contents.data);
  }
  return status;
}

void loomc_cmd_issue_function_retain(loomc_cmd_issue_function_t* function) {
  if (function == NULL) {
    return;
  }
  iree_atomic_ref_count_inc(&function->ref_count);
}

void loomc_cmd_issue_function_release(loomc_cmd_issue_function_t* function) {
  if (function == NULL) {
    return;
  }
  if (iree_atomic_ref_count_dec(&function->ref_count) == 1) {
    loomc_cmd_issue_function_destroy(function);
  }
}

loomc_host_size_t loomc_cmd_issue_function_scalar_count(
    const loomc_cmd_issue_function_t* function) {
  return function ? function->scalar_count : 0;
}

loomc_host_size_t loomc_cmd_issue_function_launch_count_size(
    const loomc_cmd_issue_function_t* function) {
  return function ? function->launch_counts.result_count : 0;
}

loomc_host_size_t loomc_cmd_issue_function_argument_count(
    const loomc_cmd_issue_function_t* function) {
  return function ? function->arguments.result_count : 0;
}

// Evaluates |host_function| into |results|.
static loomc_status_t loomc_cmd_issue_function_evaluate_one(
    loomc_cmd_issue_function_t* function,
    const loom_host_scalar_function_t* host_function,
    const uint64_t* scalar_bits, loomc_host_size_t scalar_count,
    int64_t* results) {
  if (host_function->result_count == 0) {
    return loomc_ok_status();
  }
  return loomc_status_from_iree(loom_host_scalar_function_evaluate(
      function->module, host_function, scalar_bits, scalar_count,
      &function->fact_owner, results));
}

loomc_status_t loomc_cmd_issue_function_evaluate(
    loomc_cmd_issue_function_t* function, const uint64_t* scalar_bits,
    loomc_host_size_t scalar_count, loomc_host_size_t launch_count_capacity,
    loomc_host_size_t argument_capacity, uint32_t* out_launch_counts,
    uint64_t* out_arguments) {
  if (function == NULL) {
    return loomc_make_status(LOOMC_STATUS_INVALID_ARGUMENT,
                             "issue function must not be NULL");
  }
  if (scalar_count != function->scalar_count ||
      (scalar_count != 0 && scalar_bits == NULL)) {
    return loomc_make_status(LOOMC_STATUS_INVALID_ARGUMENT,
                             "issue scalars do not match the function");
  }
  const uint16_t launch_count_size = function->launch_counts.result_count;
  const uint16_t argument_count = function->arguments.result_count;
  if ((launch_count_size != 0 && (out_launch_counts == NULL ||
                                  launch_count_capacity < launch_count_size)) ||
      (argument_count != 0 &&
       (out_arguments == NULL || argument_capacity < argument_count))) {
    return loomc_make_status(LOOMC_STATUS_INVALID_ARGUMENT,
                             "issue function output is too small");
  }

  int64_t* counts = function->results;
  int64_t* arguments = function->results + launch_count_size;
  LOOMC_RETURN_IF_ERROR(loomc_cmd_issue_function_evaluate_one(
      function, &function->launch_counts, scalar_bits, scalar_count, counts));
  LOOMC_RETURN_IF_ERROR(loomc_cmd_issue_function_evaluate_one(
      function, &function->arguments, scalar_bits, scalar_count, arguments));
  for (uint16_t i = 0; i < launch_count_size; ++i) {
    if (counts[i] < 0 || counts[i] > UINT32_MAX) {
      return loomc_make_status(LOOMC_STATUS_OUT_OF_RANGE,
                               "issue workgroup count is outside the u32 "
                               "domain");
    }
  }

  // Outputs are written only after every function succeeds.
  for (uint16_t i = 0; i < launch_count_size; ++i) {
    out_launch_counts[i] = (uint32_t)counts[i];
  }
  for (uint16_t i = 0; i < argument_count; ++i) {
    // Index results; the program's issue-argument kind selects the width.
    out_arguments[i] = (uint64_t)arguments[i];
  }
  return loomc_ok_status();
}
