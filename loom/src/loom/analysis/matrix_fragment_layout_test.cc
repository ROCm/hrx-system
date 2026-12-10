// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/matrix_fragment_layout.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

class MatrixFragmentDistributedLayoutTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool_);
    iree_arena_initialize(&pool_, &arena_);
  }

  void TearDown() override {
    iree_arena_deinitialize(&arena_);
    iree_arena_block_pool_deinitialize(&pool_);
  }

  const loom_matrix_fragment_layout_t* Create(
      const loom_matrix_fragment_distributed_request_t& request) {
    const loom_matrix_fragment_layout_t* layout = nullptr;
    IREE_EXPECT_OK(loom_matrix_fragment_distributed_layout_allocate(
        &arena_, &request, &layout));
    return layout;
  }

  std::array<uint32_t, LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT> Forward(
      const loom_matrix_fragment_role_layout_t* role, uint32_t participant,
      uint32_t value) {
    std::array<uint32_t, LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT>
        source = {};
    source[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_PARTICIPANT] = participant;
    source[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_VALUE] = value;
    std::array<uint32_t, LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT>
        result;
    const loom_matrix_fragment_coordinate_projection_plan_t* plan =
        role->coordinate_projection_plan;
    loom_matrix_fragment_apply_coordinate_projection(
        plan->terms, plan->forward_term_count, source.data(), result.data());
    return result;
  }

  std::array<uint32_t, LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT> Inverse(
      const loom_matrix_fragment_role_layout_t* role,
      const std::array<uint32_t,
                       LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT>&
          coordinates) {
    std::array<uint32_t, LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT>
        result;
    const loom_matrix_fragment_coordinate_projection_plan_t* plan =
        role->coordinate_projection_plan;
    loom_matrix_fragment_apply_coordinate_projection(
        plan->terms + plan->forward_term_count, plan->inverse_term_count,
        coordinates.data(), result.data());
    return result;
  }

  void ExpectCompleteRole(
      const loom_matrix_fragment_role_layout_t* role, uint16_t subgroup_size,
      std::array<loom_matrix_fragment_coordinate_dimension_t, 3> dimensions,
      std::array<uint16_t, 3> extents) {
    ASSERT_NE(role, nullptr);
    const uint32_t logical_element_count =
        (uint32_t)extents[0] * extents[1] * extents[2];
    ASSERT_EQ(logical_element_count,
              (uint32_t)subgroup_size * role->payload_element_count);
    std::vector<bool> covered(logical_element_count, false);
    for (uint32_t participant = 0; participant < subgroup_size; ++participant) {
      for (uint32_t value = 0; value < role->payload_element_count; ++value) {
        const auto coordinates = Forward(role, participant, value);
        uint32_t ordinal = 0;
        for (size_t i = 0; i < dimensions.size(); ++i) {
          ASSERT_LT(coordinates[dimensions[i]], extents[i]);
          ordinal = ordinal * extents[i] + coordinates[dimensions[i]];
        }
        ASSERT_LT(ordinal, covered.size());
        EXPECT_FALSE(covered[ordinal]);
        covered[ordinal] = true;
        const auto owner = Inverse(role, coordinates);
        EXPECT_EQ(owner[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_PARTICIPANT],
                  participant);
        EXPECT_EQ(owner[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_VALUE],
                  value);
      }
    }
    EXPECT_TRUE(std::all_of(covered.begin(), covered.end(),
                            [](bool present) { return present; }));
  }

  iree_arena_block_pool_t pool_;
  iree_arena_allocator_t arena_;
};

TEST(MatrixFragmentLayoutTest, AppliesCoordinateTerms) {
  const loom_matrix_fragment_coordinate_projection_term_t terms[] = {
      {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_VALUE,
       LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW, 1, 2, 1},
      {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_VALUE,
       LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN, 2, 3, 1},
  };
  uint32_t source_terms[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT] = {};
  source_terms[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_VALUE] = 5;
  uint32_t result_terms[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COUNT];
  loom_matrix_fragment_apply_coordinate_projection(terms, IREE_ARRAYSIZE(terms),
                                                   source_terms, result_terms);
  EXPECT_EQ(result_terms[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW], 1);
  EXPECT_EQ(result_terms[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN], 2);
}

TEST(MatrixFragmentLayoutTest, MapsAxesToCoordinateDimensions) {
  for (int axis = 0; axis < LOOM_MATRIX_FRAGMENT_AXIS_COUNT; ++axis) {
    const auto axis_value = (loom_matrix_fragment_axis_t)axis;
    EXPECT_EQ(loom_matrix_fragment_coordinate_dimension_axis(
                  loom_matrix_fragment_axis_coordinate_dimension(axis_value)),
              axis_value);
  }
  EXPECT_EQ(loom_matrix_fragment_coordinate_dimension_axis(
                LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_PARTICIPANT),
            LOOM_MATRIX_FRAGMENT_AXIS_COUNT);
}

TEST(MatrixFragmentLayoutTest, SelectsRoleLayouts) {
  const loom_matrix_fragment_role_layout_t lhs = {};
  const loom_matrix_fragment_role_layout_t rhs = {};
  const loom_matrix_fragment_role_layout_t accumulator = {};
  const loom_matrix_fragment_role_layout_t result = {};
  const loom_matrix_fragment_layout_t layout = {
      .lhs = &lhs,
      .rhs = &rhs,
      .accumulator = &accumulator,
      .result = &result,
  };
  EXPECT_EQ(
      loom_matrix_fragment_role_layout(&layout, LOOM_CONTRACT_OPERAND_ROLE_LHS),
      &lhs);
  EXPECT_EQ(
      loom_matrix_fragment_role_layout(&layout, LOOM_CONTRACT_OPERAND_ROLE_RHS),
      &rhs);
  EXPECT_EQ(loom_matrix_fragment_role_layout(
                &layout, LOOM_CONTRACT_OPERAND_ROLE_ACCUMULATOR),
            &accumulator);
  EXPECT_EQ(loom_matrix_fragment_role_layout(&layout,
                                             LOOM_CONTRACT_OPERAND_ROLE_RESULT),
            &result);
  EXPECT_EQ(loom_matrix_fragment_role_layout(
                &layout, LOOM_CONTRACT_OPERAND_ROLE_UNKNOWN),
            nullptr);
  EXPECT_EQ(
      loom_matrix_fragment_role_layout(nullptr, LOOM_CONTRACT_OPERAND_ROLE_LHS),
      nullptr);
}

TEST(MatrixFragmentLayoutTest, ValidatesEveryDistributedRoleTopology) {
  const loom_matrix_fragment_distributed_role_t wave32_carrier = {
      .element_bit_count = 32,
      .payload_element_count = 8,
  };
  for (loom_contract_operand_role_t role : {
           LOOM_CONTRACT_OPERAND_ROLE_LHS,
           LOOM_CONTRACT_OPERAND_ROLE_RHS,
           LOOM_CONTRACT_OPERAND_ROLE_ACCUMULATOR,
           LOOM_CONTRACT_OPERAND_ROLE_RESULT,
       }) {
    EXPECT_TRUE(loom_matrix_fragment_distributed_role_is_supported(
        32, role, 1, 16, 16, wave32_carrier));
    EXPECT_FALSE(loom_matrix_fragment_distributed_role_is_supported(
        64, role, 1, 16, 16, wave32_carrier));
  }
  EXPECT_FALSE(loom_matrix_fragment_distributed_role_is_supported(
      32, LOOM_CONTRACT_OPERAND_ROLE_UNKNOWN, 1, 16, 16, wave32_carrier));
}

TEST_F(MatrixFragmentDistributedLayoutTest, MapsWave32SixteenBySixteenTile) {
  const loom_matrix_fragment_distributed_request_t request = {
      .subgroup_size = 32,
      .tile_shape =
          {
              .block_count = 1,
              .result_row_count = 16,
              .result_column_count = 16,
              .reduction_count = 16,
          },
      .lhs = {.element_bit_count = 16, .payload_element_count = 8},
      .rhs = {.element_bit_count = 16, .payload_element_count = 8},
      .accumulator = {.element_bit_count = 32, .payload_element_count = 8},
      .result = {.element_bit_count = 32, .payload_element_count = 8},
  };
  const loom_matrix_fragment_layout_t* layout = Create(request);
  ASSERT_NE(layout, nullptr);
  EXPECT_EQ(layout->kind, 0);
  EXPECT_EQ(layout->wave_size, 32);
  EXPECT_EQ(layout->accumulator, layout->result);
  ASSERT_NE(layout->distributed_facts, nullptr);
  EXPECT_EQ(layout->distributed_facts->lhs_source_transport,
            LOOM_MATRIX_FRAGMENT_DISTRIBUTED_SOURCE_TRANSPORT_ELEMENT);
  EXPECT_EQ(layout->distributed_facts->rhs_source_transport,
            LOOM_MATRIX_FRAGMENT_DISTRIBUTED_SOURCE_TRANSPORT_ELEMENT);
  EXPECT_EQ(layout->lhs->register_count, 4);
  EXPECT_EQ(layout->rhs->register_count, 4);
  EXPECT_EQ(layout->result->register_count, 8);

  for (uint32_t participant = 0; participant < 32; ++participant) {
    for (uint32_t value = 0; value < 8; ++value) {
      const auto lhs = Forward(layout->lhs, participant, value);
      EXPECT_EQ(lhs[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK], 0);
      EXPECT_EQ(lhs[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW],
                participant / 2);
      EXPECT_EQ(lhs[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION],
                (participant % 2) * 8 + value);
      const auto rhs = Forward(layout->rhs, participant, value);
      EXPECT_EQ(rhs[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK], 0);
      EXPECT_EQ(rhs[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION],
                participant / 2);
      EXPECT_EQ(rhs[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN],
                (participant % 2) * 8 + value);
      const auto result = Forward(layout->result, participant, value);
      EXPECT_EQ(result[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK], 0);
      EXPECT_EQ(result[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW],
                participant / 2);
      EXPECT_EQ(result[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN],
                (participant % 2) * 8 + value);
    }
  }
  ExpectCompleteRole(layout->lhs, request.subgroup_size,
                     {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK,
                      LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW,
                      LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION},
                     {1, 16, 16});
  ExpectCompleteRole(layout->rhs, request.subgroup_size,
                     {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK,
                      LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION,
                      LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN},
                     {1, 16, 16});
  ExpectCompleteRole(layout->result, request.subgroup_size,
                     {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK,
                      LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW,
                      LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN},
                     {1, 16, 16});
}

TEST_F(MatrixFragmentDistributedLayoutTest, MapsWave64SixteenBySixteenTile) {
  const loom_matrix_fragment_distributed_request_t request = {
      .subgroup_size = 64,
      .tile_shape =
          {
              .block_count = 1,
              .result_row_count = 16,
              .result_column_count = 16,
              .reduction_count = 16,
          },
      .lhs = {.element_bit_count = 16, .payload_element_count = 4},
      .rhs = {.element_bit_count = 16, .payload_element_count = 4},
      .accumulator = {.element_bit_count = 32, .payload_element_count = 4},
      .result = {.element_bit_count = 32, .payload_element_count = 4},
  };
  const loom_matrix_fragment_layout_t* layout = Create(request);
  ASSERT_NE(layout, nullptr);
  EXPECT_EQ(layout->wave_size, 64);
  ASSERT_NE(layout->distributed_facts, nullptr);
  EXPECT_EQ(layout->distributed_facts->lhs_source_transport,
            LOOM_MATRIX_FRAGMENT_DISTRIBUTED_SOURCE_TRANSPORT_ELEMENT);
  EXPECT_EQ(layout->distributed_facts->rhs_source_transport,
            LOOM_MATRIX_FRAGMENT_DISTRIBUTED_SOURCE_TRANSPORT_ELEMENT);
  for (uint32_t participant = 0; participant < 64; ++participant) {
    for (uint32_t value = 0; value < 4; ++value) {
      const auto result = Forward(layout->result, participant, value);
      EXPECT_EQ(result[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW],
                participant / 4);
      EXPECT_EQ(result[LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN],
                (participant % 4) * 4 + value);
    }
  }
  ExpectCompleteRole(layout->lhs, request.subgroup_size,
                     {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK,
                      LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW,
                      LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION},
                     {1, 16, 16});
  ExpectCompleteRole(layout->rhs, request.subgroup_size,
                     {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK,
                      LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION,
                      LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN},
                     {1, 16, 16});
  ExpectCompleteRole(layout->result, request.subgroup_size,
                     {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK,
                      LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW,
                      LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN},
                     {1, 16, 16});
}

TEST_F(MatrixFragmentDistributedLayoutTest,
       UsesPayloadTransportWhenSourceIndicesDiffer) {
  const loom_matrix_fragment_distributed_request_t request = {
      .subgroup_size = 32,
      .tile_shape =
          {
              .block_count = 1,
              .result_row_count = 4,
              .result_column_count = 8,
              .reduction_count = 8,
          },
      .lhs = {.element_bit_count = 16, .payload_element_count = 1},
      .rhs = {.element_bit_count = 16, .payload_element_count = 2},
      .accumulator = {.element_bit_count = 32, .payload_element_count = 1},
      .result = {.element_bit_count = 32, .payload_element_count = 1},
  };
  const loom_matrix_fragment_layout_t* layout = Create(request);
  ASSERT_NE(layout, nullptr);
  ASSERT_NE(layout->distributed_facts, nullptr);
  EXPECT_EQ(layout->distributed_facts->lhs_source_transport,
            LOOM_MATRIX_FRAGMENT_DISTRIBUTED_SOURCE_TRANSPORT_ELEMENT);
  EXPECT_EQ(layout->distributed_facts->rhs_source_transport,
            LOOM_MATRIX_FRAGMENT_DISTRIBUTED_SOURCE_TRANSPORT_PAYLOAD);
}

TEST_F(MatrixFragmentDistributedLayoutTest,
       CoversCompatiblePowerOfTwoTopologies) {
  constexpr std::array<uint16_t, 2> kSubgroupSizes = {32, 64};
  constexpr std::array<uint16_t, 3> kBlockCounts = {1, 2, 4};
  constexpr std::array<uint16_t, 3> kAxisExtents = {4, 8, 16};
  for (uint16_t subgroup_size : kSubgroupSizes) {
    for (uint16_t block_count : kBlockCounts) {
      for (uint16_t row_count : kAxisExtents) {
        for (uint16_t column_count : kAxisExtents) {
          for (uint16_t reduction_count : kAxisExtents) {
            const uint32_t lhs_element_count =
                (uint32_t)block_count * row_count * reduction_count;
            const uint32_t rhs_element_count =
                (uint32_t)block_count * reduction_count * column_count;
            const uint32_t result_element_count =
                (uint32_t)block_count * row_count * column_count;
            if (lhs_element_count % subgroup_size != 0 ||
                rhs_element_count % subgroup_size != 0 ||
                result_element_count % subgroup_size != 0) {
              continue;
            }
            const loom_matrix_fragment_distributed_request_t request = {
                .subgroup_size = subgroup_size,
                .tile_shape =
                    {
                        .block_count = block_count,
                        .result_row_count = row_count,
                        .result_column_count = column_count,
                        .reduction_count = reduction_count,
                    },
                .lhs =
                    {
                        .element_bit_count = 16,
                        .payload_element_count =
                            (uint16_t)(lhs_element_count / subgroup_size),
                    },
                .rhs =
                    {
                        .element_bit_count = 16,
                        .payload_element_count =
                            (uint16_t)(rhs_element_count / subgroup_size),
                    },
                .accumulator =
                    {
                        .element_bit_count = 32,
                        .payload_element_count =
                            (uint16_t)(result_element_count / subgroup_size),
                    },
                .result =
                    {
                        .element_bit_count = 32,
                        .payload_element_count =
                            (uint16_t)(result_element_count / subgroup_size),
                    },
            };
            const loom_matrix_fragment_layout_t* layout = Create(request);
            ASSERT_NE(layout, nullptr)
                << "subgroup=" << subgroup_size << " blocks=" << block_count
                << " rows=" << row_count << " columns=" << column_count
                << " reduction=" << reduction_count;
            ExpectCompleteRole(
                layout->lhs, subgroup_size,
                {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK,
                 LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW,
                 LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION},
                {block_count, row_count, reduction_count});
            ExpectCompleteRole(
                layout->rhs, subgroup_size,
                {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK,
                 LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION,
                 LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN},
                {block_count, reduction_count, column_count});
            ExpectCompleteRole(
                layout->result, subgroup_size,
                {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK,
                 LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW,
                 LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN},
                {block_count, row_count, column_count});
          }
        }
      }
    }
  }
}

TEST_F(MatrixFragmentDistributedLayoutTest,
       ResultOnlyLayoutMatchesContractionLayout) {
  const loom_matrix_fragment_distributed_request_t request = {
      .subgroup_size = 32,
      .tile_shape =
          {
              .block_count = 1,
              .result_row_count = 16,
              .result_column_count = 16,
              .reduction_count = 16,
          },
      .lhs = {.element_bit_count = 16, .payload_element_count = 8},
      .rhs = {.element_bit_count = 16, .payload_element_count = 8},
      .accumulator = {.element_bit_count = 32, .payload_element_count = 8},
      .result = {.element_bit_count = 32, .payload_element_count = 8},
  };
  const loom_matrix_fragment_layout_t* contraction_layout = Create(request);
  ASSERT_NE(contraction_layout, nullptr);
  const loom_matrix_fragment_layout_t* result_layout = nullptr;
  IREE_ASSERT_OK(loom_matrix_fragment_distributed_result_layout_allocate(
      &arena_, request.subgroup_size, request.tile_shape.block_count,
      request.tile_shape.result_row_count,
      request.tile_shape.result_column_count, request.result, &result_layout));
  ASSERT_NE(result_layout, nullptr);
  EXPECT_EQ(result_layout->lhs, nullptr);
  EXPECT_EQ(result_layout->rhs, nullptr);
  EXPECT_EQ(result_layout->accumulator, nullptr);
  for (uint32_t participant = 0; participant < request.subgroup_size;
       ++participant) {
    for (uint32_t value = 0; value < request.result.payload_element_count;
         ++value) {
      EXPECT_EQ(Forward(result_layout->result, participant, value),
                Forward(contraction_layout->result, participant, value));
    }
  }
}

TEST_F(MatrixFragmentDistributedLayoutTest,
       RoleOnlyLayoutsPreserveSubgroupTopology) {
  for (uint16_t subgroup_size : {uint16_t{32}, uint16_t{64}}) {
    const loom_matrix_fragment_distributed_role_t carrier = {
        .element_bit_count = 16,
        .payload_element_count = static_cast<uint16_t>(256 / subgroup_size),
    };
    for (loom_contract_operand_role_t role : {
             LOOM_CONTRACT_OPERAND_ROLE_LHS,
             LOOM_CONTRACT_OPERAND_ROLE_RHS,
             LOOM_CONTRACT_OPERAND_ROLE_ACCUMULATOR,
             LOOM_CONTRACT_OPERAND_ROLE_RESULT,
         }) {
      const loom_matrix_fragment_layout_t* layout = nullptr;
      IREE_ASSERT_OK(loom_matrix_fragment_distributed_role_layout_allocate(
          &arena_, subgroup_size, role, /*block_count=*/1,
          /*row_count=*/16, /*column_count=*/16, carrier, &layout));
      ASSERT_NE(layout, nullptr);
      EXPECT_EQ(layout->wave_size, subgroup_size);
      const loom_matrix_fragment_role_layout_t* role_layout =
          loom_matrix_fragment_role_layout(layout, role);
      ASSERT_NE(role_layout, nullptr);
      EXPECT_EQ(layout->lhs != nullptr, role == LOOM_CONTRACT_OPERAND_ROLE_LHS);
      EXPECT_EQ(layout->rhs != nullptr, role == LOOM_CONTRACT_OPERAND_ROLE_RHS);
      EXPECT_EQ(layout->accumulator != nullptr,
                role == LOOM_CONTRACT_OPERAND_ROLE_ACCUMULATOR);
      EXPECT_EQ(layout->result != nullptr,
                role == LOOM_CONTRACT_OPERAND_ROLE_RESULT);

      const bool reduction_role = role == LOOM_CONTRACT_OPERAND_ROLE_LHS ||
                                  role == LOOM_CONTRACT_OPERAND_ROLE_RHS;
      const auto middle_dimension =
          role == LOOM_CONTRACT_OPERAND_ROLE_RHS
              ? LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION
              : LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_ROW;
      const auto trailing_dimension =
          role == LOOM_CONTRACT_OPERAND_ROLE_LHS
              ? LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_REDUCTION
              : LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_COLUMN;
      ExpectCompleteRole(role_layout, subgroup_size,
                         {LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_BLOCK,
                          middle_dimension, trailing_dimension},
                         {1, 16, 16});
      EXPECT_EQ(layout->tile_shape.reduction_count != 0, reduction_role);
    }
  }
}

TEST_F(MatrixFragmentDistributedLayoutTest, RejectsIncompleteCoverage) {
  loom_matrix_fragment_distributed_request_t request = {
      .subgroup_size = 32,
      .tile_shape =
          {
              .block_count = 1,
              .result_row_count = 16,
              .result_column_count = 16,
              .reduction_count = 16,
          },
      .lhs = {.element_bit_count = 16, .payload_element_count = 7},
      .rhs = {.element_bit_count = 16, .payload_element_count = 8},
      .accumulator = {.element_bit_count = 32, .payload_element_count = 8},
      .result = {.element_bit_count = 32, .payload_element_count = 8},
  };
  EXPECT_EQ(Create(request), nullptr);

  request.lhs.payload_element_count = 8;
  request.result.payload_element_count = 4;
  EXPECT_EQ(Create(request), nullptr);
}

TEST_F(MatrixFragmentDistributedLayoutTest,
       RejectsUnrepresentableRegisterCount) {
  const loom_matrix_fragment_layout_t* layout = nullptr;
  IREE_ASSERT_OK(loom_matrix_fragment_distributed_result_layout_allocate(
      &arena_, /*subgroup_size=*/1, /*block_count=*/UINT16_MAX,
      /*row_count=*/1, /*column_count=*/1,
      {.element_bit_count = UINT16_MAX, .payload_element_count = UINT16_MAX},
      &layout));
  EXPECT_EQ(layout, nullptr);
}

}  // namespace
