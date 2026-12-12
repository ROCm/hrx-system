// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_MATH_SOURCE_FUNCTIONS_H_
#define LOOM_TRANSFORMS_MATH_SOURCE_FUNCTIONS_H_

#include "loom/pass/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// Materializes target-selected math functions after source specialization and
// template expansion, while their bodies can still introduce source storage.
const loom_pass_info_t* loom_materialize_math_functions_pass_info(void);
iree_status_t loom_materialize_math_functions_run(loom_pass_t* pass,
                                                  loom_module_t* module);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_MATH_SOURCE_FUNCTIONS_H_
