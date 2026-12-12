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

// A short integer power followed by zero, one, or two square roots.
typedef struct loom_power_degree_t {
  // Signed numerator of the reduced dyadic exponent.
  int8_t numerator;
  // Base-two logarithm of the denominator.
  uint8_t root_count;
  // One-based rounding interval for magnitudes greater than one.
  uint8_t interval;
} loom_power_degree_t;

// Queries the scalar or uniform exponent through value facts. Expansion uses
// at most four products for the numerator and two roots for the denominator.
bool loom_powf_query_degree(const loom_op_t* op, loom_rewriter_t* rewriter,
                            loom_power_degree_t* out_degree);

// First and last positive inputs whose power rounds to a finite nonzero
// binary32 or binary64 result. Requires a degree with a rounding interval.
void loom_powf_degree_interval(loom_power_degree_t degree,
                               loom_scalar_type_t element_type,
                               double* out_first, double* out_last);

// Builds or forwards the specialized value while its source remains connected.
iree_status_t loom_powf_build_value(loom_op_t* op, loom_rewriter_t* rewriter,
                                    loom_value_id_t* out_value);

// Rewrites scalar and lanewise powers with unit identities, small roots,
// or a short product chain permitted by the source math flags.
iree_status_t loom_powf_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_OPS_POWER_H_
