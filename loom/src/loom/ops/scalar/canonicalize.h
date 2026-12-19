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

// Returns the surviving operand slot when an unflagged scalar.addi, subi or
// xori cancels a producer in the same block. A miss returns NULL. A prepared
// action may borrow the slot until the preceding producer is rewritten.
const loom_value_id_t* loom_scalar_match_local_inverse(
    const loom_rewriter_t* rewriter, const loom_op_t* op);

// Build a canonical sum or forward a proven operand identity. The original
// operation and its uses remain live. A miss returns LOOM_VALUE_ID_INVALID.
iree_status_t loom_scalar_addi_build_value(loom_op_t* op,
                                           loom_rewriter_t* rewriter,
                                           loom_value_id_t* out_value);
iree_status_t loom_scalar_subi_build_value(loom_op_t* op,
                                           loom_rewriter_t* rewriter,
                                           loom_value_id_t* out_value);

// Returns the surviving value of a scalar bitwise OR, or LOOM_VALUE_ID_INVALID.
loom_value_id_t loom_scalar_ori_forwarded_value(
    const loom_op_t* op, const loom_rewriter_t* rewriter);

// Returns the original value through an identity or inverse conversion, or
// LOOM_VALUE_ID_INVALID when the conversion must be retained.
loom_value_id_t loom_scalar_conversion_forwarded_value(
    const loom_op_t* op, const loom_rewriter_t* rewriter);

// Returns the all-ones mask if |value| is a scalar.xori complement of
// |input|, or LOOM_VALUE_ID_INVALID otherwise. The input may have a retained
// alias on either side of the XOR. Only the actual producer of |value| can
// supply the mask.
loom_value_id_t loom_scalar_xori_complement_mask(
    const loom_rewriter_t* rewriter, loom_value_id_t value,
    loom_value_id_t input);

// Matches a complement on either side of a pair of scalar integers.
static inline loom_value_id_t loom_scalar_complement_mask(
    const loom_rewriter_t* rewriter, loom_value_id_t lhs, loom_value_id_t rhs) {
  const loom_value_id_t mask =
      loom_scalar_xori_complement_mask(rewriter, lhs, rhs);
  return mask != LOOM_VALUE_ID_INVALID
             ? mask
             : loom_scalar_xori_complement_mask(rewriter, rhs, lhs);
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_OPS_SCALAR_CANONICALIZE_H_
