// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Shared row-major vector.transpose semantics.

#ifndef LOOM_OPS_VECTOR_TRANSPOSE_H_
#define LOOM_OPS_VECTOR_TRANSPOSE_H_

#include <stdint.h>

#include "loom/ir/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// [batch, row, column, cell] -> [batch, column, row, cell]. Each dimension
// can contain a run of consecutive source axes.
typedef struct loom_vector_transpose_matrix_t {
  // Independent matrices in the unchanged major dimensions.
  uint64_t batch_count;
  // Rows of the source matrix.
  uint64_t row_count;
  // Columns of the source matrix.
  uint64_t column_count;
  // Consecutive lanes moving together in the unchanged minor dimensions.
  uint64_t cell_lane_count;
} loom_vector_transpose_matrix_t;

// Recognizes a single exchange of adjacent groups of axes in a verified,
// nonempty static vector. Singleton dimensions can occur anywhere. An identity
// has one row and one column. Returns false for more general permutations.
bool loom_vector_transpose_as_matrix(
    loom_type_t source_type, const int64_t* permutation,
    loom_vector_transpose_matrix_t* out_matrix);

// Returns the source lane selected for one row-major result lane. The source
// and result must be verified all-static transpose types, |permutation| must
// map each result axis to its source axis, and |result_lane| must be in range.
uint64_t loom_vector_transpose_source_lane(loom_type_t source_type,
                                           loom_type_t result_type,
                                           const int64_t* permutation,
                                           uint64_t result_lane);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_OPS_VECTOR_TRANSPOSE_H_
