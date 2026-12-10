// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_OPS_SCALAR_CANONICALIZE_H_
#define LOOM_OPS_SCALAR_CANONICALIZE_H_

#include "loom/ops/op_defs.h"

#ifdef __cplusplus
extern "C" {
#endif

// Builds the canonical subtraction or forwards its proven operand identity.
iree_status_t loom_scalar_subi_build_value(loom_op_t* op,
                                           loom_rewriter_t* rewriter,
                                           loom_value_id_t* out_value);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_OPS_SCALAR_CANONICALIZE_H_
