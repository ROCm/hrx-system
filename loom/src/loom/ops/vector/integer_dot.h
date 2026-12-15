// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_OPS_VECTOR_INTEGER_DOT_H_
#define LOOM_OPS_VECTOR_INTEGER_DOT_H_

#include "loom/ops/vector/ops.h"

#ifdef __cplusplus
extern "C" {
#endif

// For both verified kinds, bits 0 and 1 select unsigned interpretation of
// the left and right fields respectively. Storage alone carries no sign.
static_assert(LOOM_VECTOR_DOT4I_KIND_S8S8 == 0 &&
                  LOOM_VECTOR_DOT4I_KIND_U8S8 == 1 &&
                  LOOM_VECTOR_DOT4I_KIND_S8U8 == 2 &&
                  LOOM_VECTOR_DOT4I_KIND_U8U8 == 3 &&
                  LOOM_VECTOR_DOT8I4_KIND_S4S4 == 0 &&
                  LOOM_VECTOR_DOT8I4_KIND_U4S4 == 1 &&
                  LOOM_VECTOR_DOT8I4_KIND_S4U4 == 2 &&
                  LOOM_VECTOR_DOT8I4_KIND_U4U4 == 3 &&
                  LOOM_VECTOR_DOT4I_KIND_COUNT_ == 4 &&
                  LOOM_VECTOR_DOT8I4_KIND_COUNT_ == 4,
              "packed integer dot kinds must encode both input signs");

static inline bool loom_vector_integer_dot_lhs_is_signed(uint8_t kind) {
  return (kind & 1) == 0;
}

static inline bool loom_vector_integer_dot_rhs_is_signed(uint8_t kind) {
  return (kind & 2) == 0;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_OPS_VECTOR_INTEGER_DOT_H_
