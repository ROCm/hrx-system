// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Host evaluation of command values derived from issue scalars.
//
// A command program may leave bounded scalar specialization arguments open
// until issue instead of specializing on every value. Workgroup counts that
// depend only on those arguments and exact constants are evaluated before issue
// by one pure host function per command root. The program then dispatches
// those kernels indirectly from its host launch-count table; the issuer
// evaluates the function and supplies the table or launches the tuples
// directly. Counts that read memory keep device realization.

#ifndef LOOM_TARGET_ARCH_CMD_LOWER_ISSUE_PROGRAM_H_
#define LOOM_TARGET_ARCH_CMD_LOWER_ISSUE_PROGRAM_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/ir/module.h"
#include "loom/util/fact_table.h"

#ifdef __cplusplus
extern "C" {
#endif

// Memoized classification of root-local values that the host can evaluate from
// the root's scalar specialization arguments.
typedef struct loom_cmd_issue_analysis_t {
  // Source module containing the command root.
  const loom_module_t* module;
  // Normalized command root.
  loom_func_like_t root;
  // Facts computed for the root before command lowering.
  const loom_value_fact_table_t* facts;
  // Classification by module value ID; allocated on first query.
  uint8_t* states;
  // Number of entries in |states|.
  iree_host_size_t state_count;
  // Arena owning |states|.
  iree_arena_allocator_t* arena;
} loom_cmd_issue_analysis_t;

// Initializes |out_analysis| for |root|. No storage is allocated until the
// first query.
void loom_cmd_issue_analysis_initialize(
    const loom_module_t* module, loom_func_like_t root,
    const loom_value_fact_table_t* facts, iree_arena_allocator_t* arena,
    loom_cmd_issue_analysis_t* out_analysis);

// Sets |out_is_host| when |value| is an exact constant, one of the root's
// scalar specialization arguments, or the result of pure region-free scalar
// operations whose operands satisfy the same rule. Exact values report false:
// they need no issue-time evaluation.
iree_status_t loom_cmd_issue_analysis_is_issue_value(
    loom_cmd_issue_analysis_t* analysis, loom_value_id_t value,
    bool* out_is_issue_value);

// Function computing the root's host launch-count table: three index counts
// (X, Y, Z) per host slot.
#define LOOM_CMD_ISSUE_PROGRAM_LAUNCH_COUNTS_FUNCTION "launch_counts"

// Workgroup counts per host launch-count slot (X, Y, Z).
#define LOOM_CMD_ISSUE_PROGRAM_SLOT_RANK 3

// Function computing the root's issue-time scalar kernel arguments, one index
// result per dense issue value ordinal.
#define LOOM_CMD_ISSUE_PROGRAM_ARGUMENTS_FUNCTION "arguments"

// One command root's host issue functions and their declared inputs.
//
// The module holds up to two pure public functions, named by the constants
// above. Both take every root specialization argument, in order, and keep the
// root's argument predicates, so issuers pass one issue scalar per argument
// and evaluation rejects values outside the compiled domain.
typedef struct loom_cmd_issue_program_t {
  // Module containing the host functions; owned by the program. NULL when the
  // root needs no issue-time evaluation.
  loom_module_t* module;
  // Number of issue scalars: the root's specialization arguments. Only integer
  // and index arguments contribute to issue values.
  iree_host_size_t scalar_count;
} loom_cmd_issue_program_t;

// Creates an empty issue program for the analyzed root. Every specialization
// argument must be a scalar.
iree_status_t loom_cmd_issue_program_initialize(
    loom_cmd_issue_analysis_t* analysis, iree_arena_block_pool_t* block_pool,
    iree_allocator_t host_allocator, loom_cmd_issue_program_t* out_program);

// Adds `func.def @|name|(specialization args...) -> (index x |result_count|)`
// evaluating |results| exactly as the root does.
//
// Every result must satisfy loom_cmd_issue_analysis_is_issue_value or be
// exact; LOOM_VALUE_ID_INVALID denotes the constant one (an omitted count
// dimension). Narrower integer results are sign-extended to index.
iree_status_t loom_cmd_issue_program_add_function(
    loom_cmd_issue_program_t* program, loom_cmd_issue_analysis_t* analysis,
    iree_string_view_t name, const loom_value_id_t* results,
    iree_host_size_t result_count);

// Releases storage owned by |program|.
// Returns true when |function| is one of the public functions an issue module
// exports; other functions are private helpers.
bool loom_cmd_issue_program_function_is_public(loom_func_like_t function);

// Checks that |function| has the shape of an issue function, which
// loom_host_scalar_function_bind requires: a pure host func.def with one
// non-CFG block ending in func.return, scalar arguments and index results.
// Launch-count functions return whole (X, Y, Z) slots. Returns
// IREE_STATUS_INVALID_ARGUMENT otherwise.
iree_status_t loom_cmd_issue_program_check_function(const loom_module_t* module,
                                                    loom_func_like_t function,
                                                    bool is_launch_counts);

void loom_cmd_issue_program_deinitialize(loom_cmd_issue_program_t* program);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_CMD_LOWER_ISSUE_PROGRAM_H_
