// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/residency.h"

#include <cstdint>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace loom {
namespace {

static const iree_string_view_t kDirectResourceNames[] = {
    IREE_SVL("vector"),
    IREE_SVL("scalar"),
};

static const loom_target_residency_cliff_t kDirectResourceCliffs[] = {
    {
        .resource_id = 0,
        .cliff_units = 5,
        .tier_before = 4,
        .tier_after = 2,
    },
    {
        .resource_id = 0,
        .cliff_units = 9,
        .tier_before = 2,
        .tier_after = 1,
    },
    {
        .resource_id = 1,
        .cliff_units = 3,
        .tier_before = 4,
        .tier_after = 3,
    },
    {
        .resource_id = 1,
        .cliff_units = 7,
        .tier_before = 3,
        .tier_after = 2,
    },
    {
        .resource_id = 1,
        .cliff_units = 11,
        .tier_before = 2,
        .tier_after = 0,
    },
};

static const loom_target_residency_cliff_range_t kDirectResourceCliffRanges[] =
    {
        {.start = 0, .count = 2},
        {.start = 2, .count = 3},
};

static const loom_target_residency_derived_member_t kDerivedMembers[] = {
    {
        .resource_id = 0,
        .direct_resource_id = 0,
        .contribution_granularity = 4,
    },
    {
        .resource_id = 0,
        .direct_resource_id = 1,
        .contribution_granularity = 2,
    },
};

static const loom_target_residency_cliff_t kDerivedResourceCliffs[] = {
    {
        .resource_id = 0,
        .cliff_units = 9,
        .tier_before = 4,
        .tier_after = 2,
    },
    {
        .resource_id = 0,
        .cliff_units = 17,
        .tier_before = 2,
        .tier_after = 1,
    },
};

static const loom_target_residency_derived_resource_t kDerivedResources[] = {
    {
        .name = IREE_SVL("shared_register_file"),
        .pool_units = 64,
        .allocation_granularity = 1,
        .member_start = 0,
        .member_count = 2,
        .cliff_start = 0,
        .cliff_count = 2,
    },
};

static const uint16_t kMemberIndicesByDirectResource[] = {0, 1};

static const loom_target_residency_derived_member_range_t
    kMemberRangesByDirectResource[] = {
        {.start = 0, .count = 1},
        {.start = 1, .count = 1},
};

static const loom_target_residency_model_t kModel = {
    .best_tier = 4,
    .direct_resources =
        {
            .names = kDirectResourceNames,
            .cliffs = kDirectResourceCliffs,
            .cliff_count = IREE_ARRAYSIZE(kDirectResourceCliffs),
            .cliff_ranges = kDirectResourceCliffRanges,
            .resource_count = IREE_ARRAYSIZE(kDirectResourceNames),
        },
    .derived_resources =
        {
            .resources = kDerivedResources,
            .resource_count = IREE_ARRAYSIZE(kDerivedResources),
            .members = kDerivedMembers,
            .member_count = IREE_ARRAYSIZE(kDerivedMembers),
            .cliffs = kDerivedResourceCliffs,
            .cliff_count = IREE_ARRAYSIZE(kDerivedResourceCliffs),
            .member_indices_by_direct_resource = kMemberIndicesByDirectResource,
            .member_ranges_by_direct_resource = kMemberRangesByDirectResource,
        },
};

class ResidencyTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &block_pool_);
    iree_arena_initialize(&block_pool_, &arena_);
  }

  void TearDown() override {
    iree_arena_deinitialize(&arena_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  loom_target_residency_query_t Query(uint64_t vector_units,
                                      uint64_t scalar_units) {
    const uint64_t direct_units[] = {vector_units, scalar_units};
    loom_target_residency_query_t query;
    IREE_EXPECT_OK(loom_target_residency_query(
        &kModel, direct_units, IREE_ARRAYSIZE(direct_units), &arena_, &query));
    return query;
  }

  iree_arena_block_pool_t block_pool_;
  iree_arena_allocator_t arena_;
};

TEST_F(ResidencyTest, CliffEvaluationUsesExactBoundaries) {
  loom_target_residency_cliff_evaluation_t evaluation;
  loom_target_residency_evaluate_cliffs(kDirectResourceCliffs, 2, 4, 4,
                                        &evaluation);
  EXPECT_EQ(evaluation.tier, 4u);
  EXPECT_EQ(evaluation.worse_tier, 2u);
  EXPECT_EQ(evaluation.additional_units_to_worse_tier, 1u);

  loom_target_residency_evaluate_cliffs(kDirectResourceCliffs, 2, 4, 5,
                                        &evaluation);
  EXPECT_EQ(evaluation.tier, 2u);
  EXPECT_EQ(evaluation.better_tier, 4u);
  EXPECT_EQ(evaluation.reduction_units_to_better_tier, 1u);
  EXPECT_EQ(evaluation.worse_tier, 1u);
  EXPECT_EQ(evaluation.additional_units_to_worse_tier, 4u);

  loom_target_residency_evaluate_cliffs(kDirectResourceCliffs, 2, 4, 9,
                                        &evaluation);
  EXPECT_EQ(evaluation.tier, 1u);
  EXPECT_EQ(evaluation.better_tier, 2u);
  EXPECT_EQ(evaluation.reduction_units_to_better_tier, 1u);
  EXPECT_FALSE(iree_any_bit_set(
      evaluation.flags,
      LOOM_TARGET_RESIDENCY_CLIFF_EVALUATION_FLAG_HAS_WORSE_TIER));
}

TEST_F(ResidencyTest, DirectResourceOverrideEvaluatesWholeModelTier) {
  const uint32_t direct_units[] = {4, 2};
  const auto view = loom_target_residency_view(&kModel, UINT32_MAX);
  EXPECT_EQ(loom_target_residency_evaluate_tier_with_direct_resource_override(
                view, direct_units, /*direct_resource_id=*/0,
                /*override_units=*/4),
            4u);
  EXPECT_EQ(loom_target_residency_evaluate_tier_with_direct_resource_override(
                view, direct_units, /*direct_resource_id=*/0,
                /*override_units=*/5),
            2u);

  // The scalar resource remains at tier 3, but its rounded contribution makes
  // the derived shared register file the tier-2 limiter.
  EXPECT_EQ(loom_target_residency_evaluate_tier_with_direct_resource_override(
                view, direct_units, /*direct_resource_id=*/1,
                /*override_units=*/5),
            2u);
}

TEST_F(ResidencyTest, ViewPreservesUnavailableAndZeroLimits) {
  const auto unavailable =
      loom_target_residency_view_with_bounds(nullptr, 3, 2);
  EXPECT_EQ(unavailable.model, nullptr);
  EXPECT_EQ(unavailable.tier_limit, 0u);
  EXPECT_EQ(unavailable.required_tier, 0u);
  const auto full = loom_target_residency_view(&kModel, UINT32_MAX);
  EXPECT_EQ(full.model, &kModel);
  EXPECT_EQ(full.tier_limit, kModel.best_tier);
  const auto zero = loom_target_residency_view(&kModel, 0);
  EXPECT_EQ(zero.model, &kModel);
  EXPECT_EQ(zero.tier_limit, 0u);
}

TEST_F(ResidencyTest, ViewRetainsIndivisibleLaunchRequirement) {
  const auto view = loom_target_residency_view_with_bounds(&kModel, 2, 3);
  EXPECT_EQ(view.required_tier, 3u);
  EXPECT_FALSE(loom_target_residency_view_meets_required_tier(view, 2));
  EXPECT_TRUE(loom_target_residency_view_meets_required_tier(view, 3));

  const auto unconstrained = loom_target_residency_view(&kModel, 2);
  EXPECT_TRUE(loom_target_residency_view_meets_required_tier(unconstrained, 0));
}

TEST_F(ResidencyTest, RoundedRequirementProvesOnlyCertainSingleUnitTiers) {
  loom_target_residency_model_t model = {.best_tier = UINT32_MAX};
  auto single = [&](uint32_t required, uint32_t tier) {
    return loom_target_residency_view_proves_single_unit(
        loom_target_residency_view_with_bounds(&model, UINT32_MAX, required),
        tier);
  };
  EXPECT_FALSE(single(0, 4));
  EXPECT_FALSE(single(1, 1));
  EXPECT_FALSE(single(5, 4));
  EXPECT_TRUE(single(5, 5));
  EXPECT_TRUE(single(5, 8));
  // With four partitions, 18 and 20 slots both round to 5. At tier 9
  // two 18-slot units fit, but two 20-slot units do not.
  EXPECT_FALSE(single(5, 9));
  EXPECT_TRUE(single(UINT32_MAX, UINT32_MAX));
  for (uint32_t partitions : {1u, 2u, 4u, 8u}) {
    for (uint32_t slots = 1; slots <= 64; ++slots) {
      const uint32_t required = (slots + partitions - 1) / partitions;
      for (uint32_t tier = 1; tier <= 16; ++tier) {
        if (single(required, tier)) {
          EXPECT_EQ(tier * partitions / slots, 1u);
        }
      }
    }
  }
}

TEST_F(ResidencyTest, WholeModelTierUsesDirectAndDerivedResources) {
  const auto view = loom_target_residency_view(&kModel, 3);
  const uint32_t direct_units[] = {4, 5};
  // Each direct resource independently admits tier three. Rounded
  // contributions consume ten shared units and make the derived resource the
  // tier-two limiter.
  EXPECT_EQ(loom_target_residency_evaluate_tier(view, direct_units,
                                                IREE_ARRAYSIZE(direct_units)),
            2u);
}

TEST_F(ResidencyTest, MultipleOverridesShareDerivedResourceAccounting) {
  const auto view = loom_target_residency_view(&kModel, UINT32_MAX);
  const uint32_t direct_units[] = {0, 0};
  const loom_target_residency_direct_resource_override_t overrides[] = {
      {.resource_id = 0, .units = 4},
      {.resource_id = 1, .units = 5},
  };
  // Neither replacement reaches tier two alone. Together their rounded
  // contributions consume ten derived units and select tier two.
  EXPECT_EQ(loom_target_residency_evaluate_tier_with_direct_resource_overrides(
                view, direct_units, IREE_ARRAYSIZE(direct_units), overrides,
                IREE_ARRAYSIZE(overrides)),
            2u);
}

TEST_F(ResidencyTest, ResourceTierComparisonIgnoresCliffsAboveCeiling) {
  const auto view = loom_target_residency_view(&kModel, 2);
  const uint32_t baseline[] = {0, 0};
  const uint32_t same_capped_tier[] = {5, 0};
  EXPECT_FALSE(loom_target_residency_any_resource_tier_decreases(
      view, baseline, same_capped_tier, IREE_ARRAYSIZE(baseline)));

  const uint32_t lower_tier[] = {9, 0};
  EXPECT_TRUE(loom_target_residency_any_resource_tier_decreases(
      view, baseline, lower_tier, IREE_ARRAYSIZE(baseline)));

  const auto derived_view = loom_target_residency_view(&kModel, 3);
  const uint32_t derived_lower_tier[] = {4, 5};
  EXPECT_TRUE(loom_target_residency_any_resource_tier_decreases(
      derived_view, baseline, derived_lower_tier, IREE_ARRAYSIZE(baseline)));
}

TEST_F(ResidencyTest, CeilingSkipsUnattainableCliffsAndCutsTierJumps) {
  const auto first_actionable_cliff =
      loom_target_residency_cliff_start_below_tier(kDirectResourceCliffs, 2, 2);
  ASSERT_EQ(first_actionable_cliff, 1u);
  loom_target_residency_cliff_evaluation_t evaluation;
  loom_target_residency_evaluate_cliffs(
      kDirectResourceCliffs + first_actionable_cliff,
      2 - first_actionable_cliff, 2, 6, &evaluation);
  EXPECT_EQ(evaluation.tier, 2u);
  EXPECT_EQ(evaluation.flags,
            LOOM_TARGET_RESIDENCY_CLIFF_EVALUATION_FLAG_HAS_WORSE_TIER);
  EXPECT_EQ(evaluation.worse_tier, 1u);
  EXPECT_EQ(evaluation.additional_units_to_worse_tier, 3u);

  // The raw first cliff jumps from four to two, but only tier three can be
  // recovered under this ceiling.
  loom_target_residency_evaluate_cliffs(kDirectResourceCliffs, 2, 3, 5,
                                        &evaluation);
  EXPECT_EQ(evaluation.tier, 2u);
  EXPECT_EQ(evaluation.better_tier, 3u);
  EXPECT_EQ(evaluation.reduction_units_to_better_tier, 1u);
  EXPECT_EQ(evaluation.worse_tier, 1u);

  const auto empty_suffix =
      loom_target_residency_cliff_start_below_tier(kDirectResourceCliffs, 2, 0);
  ASSERT_EQ(empty_suffix, 2u);
  loom_target_residency_evaluate_cliffs(kDirectResourceCliffs + empty_suffix,
                                        2 - empty_suffix, 0, UINT64_MAX,
                                        &evaluation);
  EXPECT_EQ(evaluation.tier, 0u);
  EXPECT_EQ(evaluation.flags, 0u);
}

TEST_F(ResidencyTest, CappedOverridesRespectAllDirectAndDerivedLimits) {
  for (uint32_t limit = 0; limit <= 5; ++limit) {
    SCOPED_TRACE(limit);
    const auto view = loom_target_residency_view(&kModel, limit);
    for (uint32_t vector_units = 0; vector_units <= 18; ++vector_units) {
      SCOPED_TRACE(vector_units);
      for (uint32_t scalar_units = 0; scalar_units <= 12; ++scalar_units) {
        SCOPED_TRACE(scalar_units);
        const uint32_t vector_tier =
            vector_units < 5 ? 4 : (vector_units < 9 ? 2 : 1);
        const uint32_t scalar_tier = scalar_units < 3    ? 4
                                     : scalar_units < 7  ? 3
                                     : scalar_units < 11 ? 2
                                                         : 0;
        const uint32_t combined_units =
            ((vector_units + 3) / 4) * 4 + ((scalar_units + 1) / 2) * 2;
        const uint32_t combined_tier =
            combined_units < 9 ? 4 : (combined_units < 17 ? 2 : 1);
        const uint32_t expected = iree_min(
            limit, iree_min(combined_tier, iree_min(vector_tier, scalar_tier)));
        const uint32_t direct_units[] = {0, scalar_units};
        EXPECT_EQ(
            loom_target_residency_evaluate_tier_with_direct_resource_override(
                view, direct_units, 0, vector_units),
            expected);
      }
    }
  }
}

TEST_F(ResidencyTest, CliffFreeMemberStillContributesToItsSharedPool) {
  const loom_target_residency_cliff_range_t ranges[] = {
      {.start = 0, .count = 0}, {.start = 0, .count = 3}};
  auto model = kModel;
  model.direct_resources.cliffs = &kDirectResourceCliffs[2];
  model.direct_resources.cliff_count = 3;
  model.direct_resources.cliff_ranges = ranges;
  const auto view = loom_target_residency_view(&model, 3);
  const uint32_t empty[] = {0, 0};
  const uint32_t used[] = {10, 0};
  EXPECT_EQ(loom_target_residency_evaluate_tier_with_direct_resource_override(
                view, empty, /*direct_resource_id=*/0, /*override_units=*/10),
            2u);
  EXPECT_TRUE(loom_target_residency_any_resource_tier_decreases(
      view, empty, used, IREE_ARRAYSIZE(used)));

  auto pool = kDerivedResources[0];
  pool.cliff_count = 0;
  auto model_without_pool_cliffs = model;
  model_without_pool_cliffs.derived_resources.resources = &pool;
  model_without_pool_cliffs.derived_resources.cliff_count = 0;
  model_without_pool_cliffs.derived_resources.cliffs = nullptr;
  const auto direct_only =
      loom_target_residency_view(&model_without_pool_cliffs, 3);
  EXPECT_EQ(loom_target_residency_evaluate_tier(direct_only, used,
                                                IREE_ARRAYSIZE(used)),
            3u);
  EXPECT_FALSE(loom_target_residency_any_resource_tier_decreases(
      direct_only, empty, used, IREE_ARRAYSIZE(used)));
  EXPECT_EQ(
      loom_target_residency_evaluate_tier_with_direct_resource_override(
          direct_only, empty, /*direct_resource_id=*/1, /*override_units=*/11),
      0u);
  const uint64_t report_units[] = {10, 0};
  loom_target_residency_query_t query;
  IREE_ASSERT_OK(loom_target_residency_query(
      &model_without_pool_cliffs, report_units, IREE_ARRAYSIZE(report_units),
      &arena_, &query));
  EXPECT_EQ(query.resources[2].units, 12u);
}

TEST_F(ResidencyTest, UnavailableModelIsExplicit) {
  loom_target_residency_query_t query;
  IREE_ASSERT_OK(
      loom_target_residency_query(nullptr, nullptr, 0, nullptr, &query));
  EXPECT_FALSE(query.model_available);
  EXPECT_EQ(query.resource_count, 0u);
  EXPECT_EQ(query.tier, 0u);
}

TEST_F(ResidencyTest, AvailableCliffFreeModelKeepsBestTier) {
  const loom_target_residency_model_t empty_model = {
      .best_tier = 7,
  };
  loom_target_residency_query_t query;
  IREE_ASSERT_OK(
      loom_target_residency_query(&empty_model, nullptr, 0, nullptr, &query));
  EXPECT_TRUE(query.model_available);
  EXPECT_EQ(query.best_tier, 7u);
  EXPECT_EQ(query.tier, 7u);
  EXPECT_FALSE(query.has_next_better_tier);
  EXPECT_EQ(query.resource_count, 0u);
}

TEST_F(ResidencyTest, BestTierReportsPerResourceHeadroom) {
  const loom_target_residency_query_t query = Query(0, 0);
  ASSERT_TRUE(query.model_available);
  ASSERT_EQ(query.resource_count, 3u);
  EXPECT_EQ(query.tier, 4u);
  EXPECT_EQ(query.limiting_resource_count, 0u);
  EXPECT_FALSE(query.has_next_better_tier);

  EXPECT_EQ(query.resources[0].additional_units_to_next_worse_tier, 5u);
  EXPECT_EQ(query.resources[0].next_worse_tier, 2u);
  EXPECT_EQ(query.resources[1].additional_units_to_next_worse_tier, 3u);
  EXPECT_EQ(query.resources[1].next_worse_tier, 3u);
  EXPECT_EQ(query.resources[2].units, 0u);
  EXPECT_EQ(query.resources[2].additional_units_to_next_worse_tier, 9u);
  EXPECT_EQ(query.resources[2].next_worse_tier, 2u);
}

TEST_F(ResidencyTest, AllLimitersShareOneRecoveryTarget) {
  const loom_target_residency_query_t query = Query(5, 7);
  ASSERT_EQ(query.resource_count, 3u);
  EXPECT_EQ(query.tier, 2u);
  EXPECT_EQ(query.limiting_resource_count, 3u);
  EXPECT_TRUE(query.has_next_better_tier);
  EXPECT_EQ(query.next_better_tier, 3u);

  EXPECT_EQ(query.resources[0].units, 5u);
  EXPECT_EQ(query.resources[0].tier, 2u);
  EXPECT_EQ(query.resources[0].reduction_units_to_next_better_tier, 1u);
  EXPECT_EQ(query.resources[0].additional_units_to_next_worse_tier, 4u);
  EXPECT_EQ(query.resources[0].next_worse_tier, 1u);

  EXPECT_EQ(query.resources[1].units, 7u);
  EXPECT_EQ(query.resources[1].tier, 2u);
  EXPECT_EQ(query.resources[1].reduction_units_to_next_better_tier, 1u);
  EXPECT_EQ(query.resources[1].additional_units_to_next_worse_tier, 4u);
  EXPECT_EQ(query.resources[1].next_worse_tier, 0u);

  EXPECT_EQ(query.resources[2].units, 16u);
  EXPECT_EQ(query.resources[2].tier, 2u);
  EXPECT_EQ(query.resources[2].reduction_units_to_next_better_tier, 8u);
  EXPECT_EQ(query.resources[2].additional_units_to_next_worse_tier, 1u);
  EXPECT_EQ(query.resources[2].next_worse_tier, 1u);
}

TEST_F(ResidencyTest, SaturatingDerivedUnitsPreserveWorstTier) {
  const loom_target_residency_query_t query = Query(UINT64_MAX, UINT64_MAX);
  ASSERT_EQ(query.resource_count, 3u);
  EXPECT_EQ(query.resources[2].units, UINT64_MAX);
  EXPECT_EQ(query.tier, 0u);
  EXPECT_EQ(query.limiting_resource_count, 1u);
  EXPECT_EQ(query.next_better_tier, 1u);
  EXPECT_EQ(query.resources[0].reduction_units_to_next_better_tier, 0u);
  EXPECT_EQ(query.resources[1].reduction_units_to_next_better_tier,
            UINT64_MAX - 10u);
  EXPECT_EQ(query.resources[2].reduction_units_to_next_better_tier, 0u);
}

TEST_F(ResidencyTest, DirectResourceVectorMustMatchModel) {
  const uint64_t direct_units[] = {1};
  loom_target_residency_query_t query;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_target_residency_query(
                            &kModel, direct_units, IREE_ARRAYSIZE(direct_units),
                            &arena_, &query));
}

}  // namespace
}  // namespace loom
