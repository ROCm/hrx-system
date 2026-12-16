// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Pass descriptor entry points for target-aware source legalization.

#ifndef LOOM_CODEGEN_LOW_TRANSFORMS_TARGET_LEGALIZE_H_
#define LOOM_CODEGEN_LOW_TRANSFORMS_TARGET_LEGALIZE_H_

#include "iree/base/api.h"
#include "loom/ir/ir.h"
#include "loom/pass/types.h"

#ifdef __cplusplus
extern "C" {
#endif

const loom_pass_info_t* loom_low_target_legalize_pass_info(void);

iree_status_t loom_low_target_legalize_create(loom_pass_t* pass,
                                              iree_string_view_t options);

// Legalizes target-bound functions using the pass-owned value-fact workspace.
// Rewrites borrow and incrementally maintain the selected function's facts;
// changes invalidate that scope before any final source-legality query.
// When a compile report is attached, each operation present at pass entry has
// at most one retained intervention decision for this invocation. Greedy
// revisits replace pending decisions; generated operations and candidates that
// become dead or natively legal contribute no pending decision. Successful
// rewrites remain visible after their source operations are erased. Separate
// pass invocations report their own decisions.
iree_status_t loom_low_target_legalize_run(loom_pass_t* pass,
                                           loom_module_t* module);

struct loom_low_source_selection_t;
struct loom_low_lower_options_t;

// Runs complete target legalization on a newly constructed private scalar
// function. Its lowering plan owns final legality and diagnostic reporting.
iree_status_t loom_low_target_legalize_private_function(
    loom_pass_t* pass, loom_module_t* module,
    const struct loom_low_source_selection_t* selection,
    const struct loom_low_lower_options_t* options,
    iree_arena_allocator_t* arena, bool* out_rejected);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_TRANSFORMS_TARGET_LEGALIZE_H_
