// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_IR_FLOAT_FORMAT_H_
#define LOOM_IR_FLOAT_FORMAT_H_

#include "loom/ir/attribute.h"
#include "loom/ir/scalar_type.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_float_format_t {
  // Number of significand bits, including the implicit leading bit.
  uint8_t precision;
  // Unbiased exponent of the format's smallest normal value.
  int16_t minimum_normal_exponent;
  // Largest finite magnitude represented by the format.
  double maximum_finite_value;
} loom_float_format_t;

// Returns the precision and finite limits of a supported floating scalar.
const loom_float_format_t* loom_float_format(loom_scalar_type_t type);

// Decodes a verified bit pattern at its source width, independently of the
// host floating-point environment.
double loom_float_format_decode(loom_scalar_type_t type, uint64_t bits);

// Projects a literal onto the representable values of |type|. Equality and
// inequality return the exact matching value. An ordering returns the first
// or last admissible value as an inclusive bound. The output is its native
// encoding. False means no value can match the equality or satisfy the
// ordering. NaN never satisfies either.
bool loom_float_predicate_literal_bound(loom_scalar_type_t type,
                                        loom_predicate_kind_t relation,
                                        loom_predicate_arg_tag_t tag,
                                        int64_t payload, uint64_t* out_bits);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_IR_FLOAT_FORMAT_H_
