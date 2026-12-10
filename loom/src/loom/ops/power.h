// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_OPS_POWER_H_
#define LOOM_OPS_POWER_H_

#include "loom/rewrite/rewriter.h"

#ifdef __cplusplus
extern "C" {
#endif

// Rewrites scalar and lanewise powers with exact unit identities or a common
// small integer or dyadic exponent. Multiple roundings require AFN permission.
iree_status_t loom_powf_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_OPS_POWER_H_
