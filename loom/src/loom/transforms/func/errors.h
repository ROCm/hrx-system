// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_FUNC_ERRORS_H_
#define LOOM_TRANSFORMS_FUNC_ERRORS_H_

#include "loom/ir/ir.h"
#include "loom/pass/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// Removes unreachable and forwarding catches. Sequences a finally after the
// body when neither a raise nor an early return can bypass it.
const loom_pass_info_t* loom_simplify_errors_pass_info(void);
iree_status_t loom_simplify_errors_run(loom_pass_t* pass,
                                       loom_module_t* module);

// Reports a control flow operation or callable contract the pass cannot lower.
iree_status_t loom_diagnose_exceptional_exit(loom_pass_t* pass,
                                             const loom_module_t* module,
                                             const loom_op_t* exit);

// Diagnoses the first surviving scope or throw before a lowering that only
// admits normal control flow. Leaves the input intact on failure.
iree_status_t loom_require_normal_exits(loom_pass_t* pass,
                                        loom_module_t* module,
                                        loom_region_t* region);

// Tests the module type interner, including declaration-only arguments.
bool loom_module_contains_error_type(const loom_module_t* module);

// Projects errors to codes in callable versions marked in |selected|, an
// array of module->symbols.count booleans indexed by symbol. NULL selects
// all source callables.
iree_status_t loom_project_error_values(loom_pass_t* pass,
                                        loom_module_t* module,
                                        const bool* selected);

// Selects i32 as the representation of error values throughout an executable
// module. Zero is empty. Messages and diagnostic origins have no runtime
// representation under this policy.
const loom_pass_info_t* loom_lower_error_codes_pass_info(void);
iree_status_t loom_lower_error_codes_run(loom_pass_t* pass,
                                         loom_module_t* module);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_FUNC_ERRORS_H_
