// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/scheduling_quantum.h"

#include "iree/testing/gtest.h"

namespace {

class SchedulingQuantumTest : public ::testing::Test {
 protected:
  void Initialize(iree_duration_t target = 4000) {
    loom_serve_text_scheduling_quantum_initialize(target, 11, &policy_);
  }

  loom_serve_text_scheduling_quantum_selection_t Select(
      bool contended, iree_host_size_t minimum, iree_host_size_t maximum,
      iree_host_size_t device_epochs = 1) {
    const loom_serve_text_scheduling_quantum_demand_t demand = {
        contended, minimum, maximum, device_epochs};
    return loom_serve_text_scheduling_quantum_select(&policy_, &demand);
  }

  void Observe(const loom_serve_text_scheduling_quantum_selection_t& selection,
               iree_duration_t duration, iree_host_size_t scheduled = 0,
               iree_host_size_t prefill = 1, iree_host_size_t minimum = 1,
               iree_host_size_t maximum = 100,
               iree_host_size_t device_epochs = 1, bool contended = true) {
    const loom_serve_text_scheduling_quantum_observation_t observation = {
        .contended = contended,
        .state = selection.state,
        .minimum_token_count = minimum,
        .maximum_token_count = maximum,
        .requested_token_limit = selection.requested_token_limit,
        .token_limit = selection.token_limit,
        .scheduled_token_count = scheduled ? scheduled : selection.token_limit,
        .prefill_token_count = prefill,
        .device_epoch_count = device_epochs,
        .growth_eligible = selection.growth_eligible,
        .duration = duration,
    };
    loom_serve_text_scheduling_quantum_observe(&policy_, &observation);
  }

  loom_serve_text_scheduling_quantum_t policy_ = {};
};

TEST_F(SchedulingQuantumTest, DisabledAlwaysSelectsExactWideDemand) {
  Initialize(0);
  const auto selection = Select(true, 7, 123, 2);
  EXPECT_EQ(selection.state, LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_DISABLED);
  EXPECT_EQ(selection.requested_token_limit, 123u);
  EXPECT_EQ(selection.token_limit, 123u);
  EXPECT_FALSE(selection.growth_eligible);
}

TEST_F(SchedulingQuantumTest, FirstContendedDemandSearchesWideWithoutSeed) {
  Initialize();
  const auto selection = Select(true, 7, 123, 2);
  EXPECT_EQ(selection.state, LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_SEARCH);
  EXPECT_EQ(selection.requested_token_limit, 123u);
  EXPECT_EQ(selection.token_limit, 123u);
  EXPECT_TRUE(selection.growth_eligible);
}

TEST_F(SchedulingQuantumTest, WideObservationSeedsExactAndFallbackTopology) {
  Initialize();
  const auto wide = Select(false, 4, 200, 2);
  Observe(wide, 8000, 200, 180, 4, 200, 2, false);

  const auto seeded = Select(true, 5, 200, 2);
  EXPECT_EQ(seeded.state, LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_SEARCH);
  EXPECT_EQ(seeded.requested_token_limit, 100u);
  EXPECT_EQ(seeded.token_limit, 100u);
  EXPECT_TRUE(seeded.growth_eligible);

  const auto fallback = Select(true, 5, 200, 1);
  EXPECT_EQ(fallback.requested_token_limit, 100u);
}

TEST_F(SchedulingQuantumTest, WideSeedRequiresOptionalSaturatedPrefill) {
  Initialize();
  const auto wide = Select(false, 4, 200);
  Observe(wide, 8000, 199, 180, 4, 200, 1, false);
  EXPECT_EQ(Select(true, 1, 200).requested_token_limit, 200u);

  Observe(wide, 8000, 200, 0, 4, 200, 1, false);
  EXPECT_EQ(Select(true, 1, 200).requested_token_limit, 200u);

  const auto indivisible = Select(false, 200, 200);
  Observe(indivisible, 8000, 200, 200, 200, 200, 1, false);
  EXPECT_EQ(Select(true, 1, 200).requested_token_limit, 200u);
}

TEST_F(SchedulingQuantumTest, SmallerWideTailDoesNotReplaceCalibration) {
  Initialize();
  auto wide = Select(false, 1, 200);
  Observe(wide, 8000, 200, 200, 1, 200, 1, false);
  wide = Select(false, 1, 5);
  Observe(wide, 1000, 5, 5, 1, 5, 1, false);

  EXPECT_EQ(Select(true, 1, 200).requested_token_limit, 100u);
}

TEST_F(SchedulingQuantumTest, EqualWideDemandRefreshesDuration) {
  Initialize();
  auto wide = Select(false, 1, 200);
  Observe(wide, 8000, 200, 200, 1, 200, 1, false);
  wide = Select(false, 1, 200);
  Observe(wide, 4000, 200, 200, 1, 200, 1, false);

  EXPECT_EQ(Select(true, 1, 200).requested_token_limit, 200u);
}

TEST_F(SchedulingQuantumTest, WideCalibrationIsRetainedPerDeviceTopology) {
  Initialize();
  auto wide = Select(false, 1, 200, 1);
  Observe(wide, 8000, 200, 200, 1, 200, 1, false);
  wide = Select(false, 1, 300, 2);
  Observe(wide, 6000, 300, 300, 1, 300, 2, false);

  EXPECT_EQ(Select(true, 1, 200, 1).requested_token_limit, 100u);
  EXPECT_EQ(Select(true, 1, 300, 2).requested_token_limit, 200u);
}

TEST_F(SchedulingQuantumTest, DemandBoundsRetainRequestAttribution) {
  Initialize();
  auto search = Select(true, 1, 100);
  Observe(search, 8000);
  EXPECT_EQ(policy_.desired_token_limit, 50u);

  const auto floor = Select(true, 70, 100);
  EXPECT_EQ(floor.state, LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_FLOOR);
  EXPECT_EQ(floor.requested_token_limit, 50u);
  EXPECT_EQ(floor.token_limit, 70u);
  EXPECT_FALSE(floor.growth_eligible);

  const auto maximum = Select(true, 1, 40);
  EXPECT_EQ(maximum.state, LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_TRACK);
  EXPECT_EQ(maximum.requested_token_limit, 50u);
  EXPECT_EQ(maximum.token_limit, 40u);
  EXPECT_FALSE(maximum.growth_eligible);
}

TEST_F(SchedulingQuantumTest, HighObservationReducesImmediately) {
  Initialize();
  const auto search = Select(true, 1, 100);
  Observe(search, 5000);
  EXPECT_EQ(Select(true, 1, 100).token_limit, 80u);
}

TEST_F(SchedulingQuantumTest, LegalFloorNeverRaisesDesiredLimit) {
  Initialize();
  auto search = Select(true, 1, 100);
  Observe(search, 8000);
  ASSERT_EQ(policy_.desired_token_limit, 50u);

  const auto floor = Select(true, 80, 100);
  Observe(floor, 6000, 80, 60, 80, 100);
  EXPECT_EQ(policy_.desired_token_limit, 50u);
}

TEST_F(SchedulingQuantumTest, DeadbandEdgesAreInclusive) {
  for (const iree_duration_t duration :
       {iree_duration_t{3500}, iree_duration_t{4500}}) {
    Initialize();
    const auto search = Select(true, 1, 100);
    Observe(search, duration);
    EXPECT_EQ(Select(true, 1, 200).token_limit, 100u);
  }
}

TEST_F(SchedulingQuantumTest, FractionalDeadbandEdgesAreExact) {
  Initialize(9);
  auto search = Select(true, 1, 100);
  Observe(search, 7);
  EXPECT_TRUE(policy_.low.pending);

  Initialize(9);
  search = Select(true, 1, 100);
  Observe(search, 8);
  EXPECT_FALSE(policy_.low.pending);
  EXPECT_EQ(Select(true, 1, 200).token_limit, 100u);

  Initialize(9);
  search = Select(true, 1, 100);
  Observe(search, 10);
  EXPECT_FALSE(policy_.low.pending);
  EXPECT_EQ(Select(true, 1, 200).token_limit, 100u);

  Initialize(9);
  search = Select(true, 1, 100);
  Observe(search, 11);
  EXPECT_EQ(Select(true, 1, 200).token_limit, 82u);
}

TEST_F(SchedulingQuantumTest, LowGrowthRequiresTwoCompatibleSaturatedGroups) {
  Initialize();
  auto selection = Select(true, 1, 100);
  Observe(selection, 3000);
  EXPECT_EQ(Select(true, 1, 200).token_limit, 100u);

  selection = Select(true, 1, 200);
  Observe(selection, 3000, 99);
  EXPECT_EQ(Select(true, 1, 200).token_limit, 100u);

  selection = Select(true, 1, 200);
  Observe(selection, 3000, 100, 1, 1, 200);
  EXPECT_EQ(Select(true, 1, 200).token_limit, 100u);
  selection = Select(true, 1, 200);
  Observe(selection, 3000, 100, 1, 1, 200);
  EXPECT_EQ(Select(true, 1, 200).token_limit, 133u);
}

TEST_F(SchedulingQuantumTest, LowConfirmationRequiresDeviceEpochTopology) {
  Initialize();
  auto selection = Select(true, 1, 100, 1);
  Observe(selection, 3000, 100, 100, 1, 200, 1);

  selection = Select(true, 1, 200, 2);
  Observe(selection, 3000, 100, 100, 1, 200, 2);
  EXPECT_EQ(Select(true, 1, 200, 2).token_limit, 100u);

  selection = Select(true, 1, 200, 2);
  Observe(selection, 3000, 100, 100, 1, 200, 2);
  EXPECT_EQ(Select(true, 1, 200, 2).token_limit, 133u);
}

TEST_F(SchedulingQuantumTest, BoundClampedLowResultsCannotConfirmGrowth) {
  Initialize();
  auto selection = Select(true, 1, 100);
  Observe(selection, 4000);
  ASSERT_EQ(policy_.desired_token_limit, 100u);

  for (int i = 0; i < 2; ++i) {
    selection = Select(true, 1, 80);
    ASSERT_FALSE(selection.growth_eligible);
    Observe(selection, 1000, 80, 80, 1, 80);
  }
  EXPECT_FALSE(policy_.low.pending);
  EXPECT_EQ(Select(true, 1, 200).token_limit, 100u);
}

TEST_F(SchedulingQuantumTest, WideTransitionClearsLowConfirmation) {
  Initialize();
  auto selection = Select(true, 1, 100);
  Observe(selection, 3000);
  ASSERT_TRUE(policy_.low.pending);

  EXPECT_EQ(Select(false, 1, 200).token_limit, 200u);
  EXPECT_FALSE(policy_.low.pending);
  selection = Select(true, 1, 200);
  Observe(selection, 3000, 100, 100, 1, 200);
  EXPECT_EQ(Select(true, 1, 200).token_limit, 100u);
}

TEST_F(SchedulingQuantumTest, ZeroDurationGrowthUsesTwoTimesCap) {
  Initialize();
  auto selection = Select(true, 1, 100);
  Observe(selection, 0, 100, 100, 1, 100);
  selection = Select(true, 1, 500);
  Observe(selection, 0, 100, 100, 1, 500);
  EXPECT_EQ(Select(true, 1, 500).token_limit, 200u);
}

TEST_F(SchedulingQuantumTest, GrowthStopsAtCurrentWideMaximum) {
  Initialize();
  auto selection = Select(true, 1, 100);
  Observe(selection, 3000, 100, 100, 1, 120);
  selection = Select(true, 1, 120);
  Observe(selection, 3000, 100, 100, 1, 120);
  EXPECT_EQ(Select(true, 1, 500).token_limit, 120u);
}

TEST_F(SchedulingQuantumTest,
       UncontendedSelectionIsImmediatelyWideAndRetainsLearning) {
  Initialize();
  auto selection = Select(true, 1, 100);
  Observe(selection, 8000);
  ASSERT_EQ(Select(true, 1, 100).token_limit, 50u);

  const auto wide = Select(false, 1, 321);
  EXPECT_EQ(wide.state, LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_WIDE);
  EXPECT_EQ(wide.token_limit, 321u);
  EXPECT_EQ(Select(true, 1, 100).token_limit, 50u);
}

TEST_F(SchedulingQuantumTest, ExecutionIdentityChangeAloneResetsLearning) {
  Initialize();
  auto selection = Select(true, 1, 100);
  Observe(selection, 8000);
  ASSERT_EQ(Select(true, 1, 100).token_limit, 50u);

  loom_serve_text_scheduling_quantum_set_execution_variant(&policy_, 11);
  EXPECT_EQ(Select(true, 1, 100).token_limit, 50u);
  loom_serve_text_scheduling_quantum_set_execution_variant(&policy_, 12);
  const auto reset = Select(true, 1, 100);
  EXPECT_EQ(reset.state, LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_SEARCH);
  EXPECT_EQ(reset.token_limit, 100u);
}

TEST_F(SchedulingQuantumTest,
       ProportionalArithmeticSaturatesRepresentableLimit) {
  Initialize(IREE_TIME_INFINITE_FUTURE - 1);
  const auto wide = Select(false, 1, IREE_HOST_SIZE_MAX);
  Observe(wide, 1, IREE_HOST_SIZE_MAX, IREE_HOST_SIZE_MAX - 1, 1,
          IREE_HOST_SIZE_MAX, 1, false);
  const auto selection = Select(true, 1, IREE_HOST_SIZE_MAX);
  EXPECT_EQ(selection.requested_token_limit, IREE_HOST_SIZE_MAX);
  EXPECT_EQ(selection.token_limit, IREE_HOST_SIZE_MAX);
}

TEST_F(SchedulingQuantumTest, LargestFiniteTargetHasSaturatedUpperDeadband) {
  Initialize(IREE_TIME_INFINITE_FUTURE - 1);
  const auto selection = Select(true, 1, 100);
  Observe(selection, IREE_TIME_INFINITE_FUTURE - 1);
  EXPECT_EQ(Select(true, 1, 100).token_limit, 100u);
}

}  // namespace
