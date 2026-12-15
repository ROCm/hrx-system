// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Exact evaluation of compiler-produced pure host functions.
//
// Compiler products such as launch configurations and command issue functions
// are pure single-block host functions over scalar arguments. Evaluation seeds
// each argument as an exact value, checks it against the function's declared
// argument predicates, propagates value facts through the body, and reads the
// returned values. Every result must fold to an exact integer.

#ifndef LOOM_ANALYSIS_HOST_SCALAR_FUNCTION_H_
#define LOOM_ANALYSIS_HOST_SCALAR_FUNCTION_H_

#include <stdint.h>

#include "iree/base/api.h"
#include "loom/ir/module.h"
#include "loom/pass/value_facts.h"

#ifdef __cplusplus
extern "C" {
#endif

// Bound pure host function ready for repeated exact evaluation.
//
// Construction is infallible for verified single-block functions ending in
// func.return. Public artifact loaders validate the function shape first.
typedef struct loom_host_scalar_function_t {
  // Pure host function body.
  loom_func_like_t function;

  // Function symbol name borrowed from the module string table.
  iree_string_view_t name;

  // Positional argument value IDs borrowed from |function|.
  const loom_value_id_t* argument_ids;

  // Positional result value IDs borrowed from the terminating func.return.
  const loom_value_id_t* result_ids;

  // Number of entries in |argument_ids|.
  uint16_t argument_count;

  // Number of entries in |result_ids|.
  uint16_t result_count;
} loom_host_scalar_function_t;

// Binds a verified single-block host function for repeated evaluation.
loom_host_scalar_function_t loom_host_scalar_function_bind(
    const loom_module_t* module, loom_func_like_t function);

// Evaluates |function| for raw argument bit patterns.
//
// Arguments must satisfy the function's argument predicates; violations
// return IREE_STATUS_INVALID_ARGUMENT. Every result must be an exact integer
// and is written to |out_results|, which holds |function->result_count| values.
// |fact_owner| is reusable caller-owned scratch. Evaluation invalidates its
// active scope before returning while retaining allocated table capacity.
iree_status_t loom_host_scalar_function_evaluate(
    const loom_module_t* module, const loom_host_scalar_function_t* function,
    const uint64_t* argument_bits, iree_host_size_t argument_count,
    loom_pass_value_fact_owner_t* fact_owner, int64_t* out_results);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_ANALYSIS_HOST_SCALAR_FUNCTION_H_
