// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/vector/transpose.h"

bool loom_vector_transpose_as_matrix(
    loom_type_t source_type, const int64_t* permutation,
    loom_vector_transpose_matrix_t* out_matrix) {
  const uint8_t rank = loom_type_rank(source_type);
  uint64_t strides[LOOM_TYPE_MAX_RANK];
  uint64_t lane_count = 1;
  for (uint8_t i = rank; i > 0; --i) {
    strides[i - 1] = lane_count;
    lane_count *= (uint64_t)loom_type_dim_static_size_at(source_type, i - 1);
  }

  // Visit result axes from minor to major. Fuse consecutive axes whenever
  // their source strides describe one contiguous run. A matrix transpose
  // has at most four runs: cell, row, column, batch.
  uint64_t counts[4];
  uint8_t run_count = 0;
  uint64_t next_stride = 0;
  bool has_cell = false;
  for (uint8_t i = rank; i > 0; --i) {
    const uint8_t axis = (uint8_t)permutation[i - 1];
    const uint64_t count =
        (uint64_t)loom_type_dim_static_size_at(source_type, axis);
    if (count == 1) {
      continue;
    }
    if (strides[axis] != next_stride) {
      if (run_count == IREE_ARRAYSIZE(counts)) {
        return false;
      }
      if (run_count == 0) {
        has_cell = strides[axis] == 1;
      }
      counts[run_count++] = 1;
    }
    counts[run_count - 1] *= count;
    next_stride = strides[axis] * count;
  }
  if (run_count <= 1) {
    *out_matrix =
        (loom_vector_transpose_matrix_t){.batch_count = 1,
                                         .row_count = 1,
                                         .column_count = 1,
                                         .cell_lane_count = lane_count};
    return true;
  }
  // After removing the unchanged prefix and suffix, two disjoint runs
  // covering all remaining axes must have exchanged places.
  const bool has_batch = next_stride == lane_count;
  if (run_count != 2 + has_cell + has_batch) {
    return false;
  }
  *out_matrix = (loom_vector_transpose_matrix_t){
      .batch_count = has_batch ? counts[run_count - 1] : 1,
      .row_count = counts[has_cell],
      .column_count = counts[has_cell + 1],
      .cell_lane_count = has_cell ? counts[0] : 1,
  };
  return true;
}

uint64_t loom_vector_transpose_source_lane(loom_type_t source_type,
                                           loom_type_t result_type,
                                           const int64_t* permutation,
                                           uint64_t result_lane) {
  const uint8_t rank = loom_type_rank(source_type);
  int64_t source_indices[LOOM_TYPE_MAX_RANK] = {0};
  uint64_t remaining = result_lane;
  for (uint8_t reverse_axis = rank; reverse_axis > 0; --reverse_axis) {
    const uint8_t result_axis = reverse_axis - 1;
    const uint64_t dimension_size =
        (uint64_t)loom_type_dim_static_size_at(result_type, result_axis);
    const uint8_t source_axis = (uint8_t)permutation[result_axis];
    source_indices[source_axis] = (int64_t)(remaining % dimension_size);
    remaining /= dimension_size;
  }

  uint64_t source_lane = 0;
  for (uint8_t source_axis = 0; source_axis < rank; ++source_axis) {
    source_lane = source_lane * (uint64_t)loom_type_dim_static_size_at(
                                    source_type, source_axis) +
                  (uint64_t)source_indices[source_axis];
  }
  return source_lane;
}
