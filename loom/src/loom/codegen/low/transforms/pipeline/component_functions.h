// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Private scalar computations requested by native elementwise lowering plans.

#ifndef LOOM_CODEGEN_LOW_TRANSFORMS_PIPELINE_COMPONENT_FUNCTIONS_H_
#define LOOM_CODEGEN_LOW_TRANSFORMS_PIPELINE_COMPONENT_FUNCTIONS_H_

#include "loom/codegen/low/lower/source_selection.h"
#include "loom/ir/intern_table.h"
#include "loom/pass/types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_low_component_function_t loom_low_component_function_t;

// Lives only for the source-to-Low planning transaction. Targets that select
// native instructions without a scalar computation allocate no entries.
typedef struct loom_low_component_functions_t {
  // Owns stable rows and their symbol references through emission.
  iree_arena_allocator_t* arena;
  // Function whose native instruction plans are currently being selected.
  const loom_low_source_selection_t* caller;
  // Structural key to function ordinal.
  loom_intern_table_t index;
  // Definitions in first-use order.
  loom_low_component_function_t** functions;
  // Number of available function slots.
  iree_host_size_t capacity;
} loom_low_component_functions_t;

// Records one specialization without changing the source module.
iree_status_t loom_low_component_functions_request(
    void* user_data, loom_low_lower_context_t* context, const loom_op_t* op,
    const loom_symbol_ref_t** out_symbol);

// Creates and lowers only the requested scalar definitions. All callers
// remain in source form until the complete set of definitions succeeds.
iree_status_t loom_low_component_functions_materialize(
    loom_low_component_functions_t* functions, loom_pass_t* pass,
    loom_module_t* module, const loom_low_lower_options_t* options,
    bool* out_rejected);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_TRANSFORMS_PIPELINE_COMPONENT_FUNCTIONS_H_
