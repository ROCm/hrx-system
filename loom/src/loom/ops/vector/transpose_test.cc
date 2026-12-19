// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/vector/transpose.h"

#include <algorithm>
#include <array>

#include "iree/testing/gtest.h"

namespace loom {
namespace {

TEST(TransposeTest, ExchangesAdjacentGroupsAcrossSingletons) {
  const loom_overflow_dim_t dimensions[] = {2, 3, 1, 2, 4};
  constexpr uint8_t rank = IREE_ARRAYSIZE(dimensions);
  const loom_type_t source = {
      .header = loom_type_make_header(LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_I8,
                                      rank, LOOM_TYPE_FLAG_ALL_STATIC),
      .dims = {reinterpret_cast<uintptr_t>(dimensions)},
  };

  // All rotations of an axis interval exchange two adjacent groups. Check
  // the resulting matrix coordinates against the general lane projection.
  const std::array<int64_t, rank> identity = {0, 1, 2, 3, 4};
  for (uint8_t first = 0; first < rank; ++first) {
    for (uint8_t end = first + 1; end <= rank; ++end) {
      for (uint8_t split = first; split < end; ++split) {
        auto order = identity;
        std::rotate(order.begin() + first, order.begin() + split,
                    order.begin() + end);
        loom_overflow_dim_t transposed[rank];
        for (uint8_t i = 0; i < rank; ++i) {
          transposed[i] = dimensions[order[i]];
        }
        loom_type_t result = source;
        result.dims[0] = reinterpret_cast<uintptr_t>(transposed);
        loom_vector_transpose_matrix_t matrix;
        ASSERT_TRUE(
            loom_vector_transpose_as_matrix(source, order.data(), &matrix));
        const uint64_t rows = matrix.row_count;
        const uint64_t columns = matrix.column_count;
        const uint64_t cell = matrix.cell_lane_count;
        ASSERT_EQ(matrix.batch_count * rows * columns * cell, 48u);
        for (uint64_t i = 0; i < 48; ++i) {
          const uint64_t row = i / cell % rows;
          const uint64_t column = i / cell / rows % columns;
          const uint64_t batch = i / cell / rows / columns;
          EXPECT_EQ(
              loom_vector_transpose_source_lane(source, result, order.data(),
                                                i),
              ((batch * rows + row) * columns + column) * cell + i % cell);
        }
      }
    }
  }
  loom_vector_transpose_matrix_t matrix;
  const int64_t reverse[] = {4, 3, 2, 1, 0};
  EXPECT_FALSE(loom_vector_transpose_as_matrix(source, reverse, &matrix));
  const int64_t independent_exchanges[] = {1, 0, 2, 4, 3};
  EXPECT_FALSE(
      loom_vector_transpose_as_matrix(source, independent_exchanges, &matrix));
}

}  // namespace
}  // namespace loom
