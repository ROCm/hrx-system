// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_VERIFY_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_VERIFY_H_

#include "loom/codegen/low/verify.h"

#ifdef __cplusplus
extern "C" {
#endif

// Verifies the optional binding description of an authored array entry.
iree_status_t loom_xdna_array_verify_abi_layout(
    loom_low_verify_context_t* context, bool* out_valid);

// Array entries receive their bindings through the image, with no register
// arguments or results.
iree_status_t loom_xdna_array_verify_empty_signature(
    loom_low_verify_context_t* context, iree_string_view_t emitter_key);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_VERIFY_H_
