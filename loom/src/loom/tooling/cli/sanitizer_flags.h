// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TOOLING_CLI_SANITIZER_FLAGS_H_
#define LOOM_TOOLING_CLI_SANITIZER_FLAGS_H_

#include "loom/sanitizer/options.h"
#include "loomc/sanitizer.h"

#ifdef __cplusplus
extern "C" {
#endif

// Decodes --sanitizer and --sanitizer-reporting for tools retaining a policy.
iree_status_t loom_tooling_cli_sanitizer_options_from_flags(
    loom_sanitizer_options_t* out_options);

// Produces the same policy as a single LoomC extension. |out_options| borrows
// |storage| or is NULL for the default policy and on failure.
iree_status_t loom_tooling_cli_loomc_sanitizer_options_from_flags(
    loomc_sanitizer_options_t* storage,
    const loomc_sanitizer_options_t** out_options);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TOOLING_CLI_SANITIZER_FLAGS_H_
