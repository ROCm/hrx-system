// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/eviction.h"

#include <cstring>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

constexpr iree_time_t kSecond = 1000000000;
constexpr iree_time_t kNow = 100 * kSecond;
constexpr iree_host_size_t kCapacity = 4;

class EvictionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(loom_serve_text_eviction_initialize(
        nullptr, nullptr, kCapacity, iree_allocator_system(), &eviction_));
  }

  void TearDown() override {
    loom_serve_text_eviction_deinitialize(&eviction_);
  }

  void Describe(iree_host_size_t index, uint64_t bytes, iree_time_t last_active,
                bool pinned = false, iree_time_t admitted = 0) {
    eviction_.entries[index] = {
        .id = index,
        .bytes = bytes,
        .tokens = bytes,
        .tier = LOOM_RUNTIME_SPILL_TIER_DEVICE_IDLE,
        .last_active_ns = last_active,
        .last_admitted_ns = admitted,
        .pinned = pinned,
    };
  }

  loom_runtime_spill_room_t Select(iree_host_size_t count, uint64_t need_bytes,
                                   uint64_t free_bytes,
                                   std::vector<uint64_t>* out_victims) {
    const loom_serve_text_eviction_demand_t demand = {
        .need_bytes = need_bytes,
        .free_bytes = free_bytes,
        .capacity_bytes = 1000,
    };
    iree_host_size_t victim_count = 0;
    const loom_runtime_spill_room_t room = loom_serve_text_eviction_select(
        &eviction_, count, &demand, kNow, &victim_count);
    out_victims->clear();
    for (iree_host_size_t i = 0; i < victim_count; ++i) {
      out_victims->push_back(eviction_.entries[eviction_.victims[i]].id);
    }
    return room;
  }

  loom_serve_text_eviction_t eviction_;
};

TEST_F(EvictionTest, ChoosesLeastRecentlyActiveFirst) {
  Describe(0, 100, 50 * kSecond);
  Describe(1, 100, 10 * kSecond);
  Describe(2, 100, 30 * kSecond);
  std::vector<uint64_t> victims;
  ASSERT_EQ(Select(3, 200, 0, &victims), LOOM_RUNTIME_SPILL_ROOM_EVICT);
  EXPECT_EQ(victims, (std::vector<uint64_t>{1, 2}));
}

TEST_F(EvictionTest, ColdLargeEntryCoversWithoutDisturbingWarmOnes) {
  Describe(0, 40, 99 * kSecond);
  Describe(1, 40, 99 * kSecond);
  Describe(2, 100, 1 * kSecond);
  std::vector<uint64_t> victims;
  ASSERT_EQ(Select(3, 100, 0, &victims), LOOM_RUNTIME_SPILL_ROOM_EVICT);
  EXPECT_EQ(victims, (std::vector<uint64_t>{2}));
}

TEST_F(EvictionTest, PinnedEntriesAreNeverChosen) {
  Describe(0, 100, 1 * kSecond, /*pinned=*/true);
  Describe(1, 100, 50 * kSecond);
  std::vector<uint64_t> victims;
  ASSERT_EQ(Select(2, 100, 0, &victims), LOOM_RUNTIME_SPILL_ROOM_EVICT);
  EXPECT_EQ(victims, (std::vector<uint64_t>{1}));
}

TEST_F(EvictionTest, RecentlyAdmittedEntriesAreNeverChosen) {
  Describe(0, 100, 1 * kSecond, false, kNow - kSecond);
  Describe(1, 100, 50 * kSecond, false, kNow - 3 * kSecond);
  std::vector<uint64_t> victims;
  ASSERT_EQ(Select(2, 100, 0, &victims), LOOM_RUNTIME_SPILL_ROOM_EVICT);
  EXPECT_EQ(victims, (std::vector<uint64_t>{1}));
}

TEST_F(EvictionTest, InsufficientSelectsNothingAndLeavesEntriesUntouched) {
  Describe(0, 100, 1 * kSecond, /*pinned=*/true);
  Describe(1, 30, 50 * kSecond);
  Describe(2, 30, 60 * kSecond, false, kNow);
  const std::vector<loom_runtime_spill_entry_t> before(eviction_.entries,
                                                       eviction_.entries + 3);
  std::vector<uint64_t> victims;
  ASSERT_EQ(Select(3, 100, 0, &victims), LOOM_RUNTIME_SPILL_ROOM_INSUFFICIENT);
  EXPECT_TRUE(victims.empty());
  EXPECT_EQ(std::memcmp(before.data(), eviction_.entries,
                        before.size() * sizeof(before[0])),
            0);
  EXPECT_EQ(eviction_.parking_count, 0u);
}

TEST_F(EvictionTest, NothingIsChosenWhenTheRoomIsFree) {
  Describe(0, 100, 1 * kSecond);
  std::vector<uint64_t> victims;
  EXPECT_EQ(Select(1, 100, 100, &victims), LOOM_RUNTIME_SPILL_ROOM_AVAILABLE);
  EXPECT_TRUE(victims.empty());
}

TEST_F(EvictionTest, NeedBeyondTheWholePoolSelectsNothing) {
  Describe(0, 100, 1 * kSecond);
  std::vector<uint64_t> victims;
  EXPECT_EQ(Select(1, 1001, 0, &victims),
            LOOM_RUNTIME_SPILL_ROOM_EXCEEDS_CAPACITY);
  EXPECT_TRUE(victims.empty());
}

loom_serve_text_pool_usage_t Pool() {
  return {
      .block_size = 4,
      .page_bytes = 1000,
      .capacity = 64,
      .available = 8,
  };
}

TEST(EvictionDemandTest, DenseStorageNeedsNothing) {
  loom_serve_text_pool_usage_t pool = {};
  const auto demand = loom_serve_text_eviction_demand(
      &pool, LOOM_SERVE_TEXT_RESERVE_FRESH, 100, 0, 0);
  EXPECT_EQ(demand.need_bytes, 0u);
  EXPECT_EQ(demand.free_bytes, 0u);
  EXPECT_EQ(demand.capacity_bytes, 0u);
}

TEST(EvictionDemandTest, ContinuationReusesThePagesItsRowHolds) {
  const auto pool = Pool();
  const auto demand = loom_serve_text_eviction_demand(
      &pool, LOOM_SERVE_TEXT_RESERVE_CONTINUE, 20, 12, 12);
  EXPECT_EQ(demand.need_bytes, 2000u);
  EXPECT_EQ(demand.free_bytes, 2000u);
  EXPECT_EQ(demand.capacity_bytes, 16000u);
}

TEST(EvictionDemandTest, ReplacementReturnsTheRowsOwnPagesToTheFreeRoom) {
  const auto pool = Pool();
  const auto demand = loom_serve_text_eviction_demand(
      &pool, LOOM_SERVE_TEXT_RESERVE_FRESH, 20, 12, 12);
  EXPECT_EQ(demand.need_bytes, 5000u);
  EXPECT_EQ(demand.free_bytes, 5000u);
}

TEST(EvictionDemandTest, ContinuationNeverNeedsNegativeRoom) {
  const auto pool = Pool();
  const auto demand = loom_serve_text_eviction_demand(
      &pool, LOOM_SERVE_TEXT_RESERVE_CONTINUE, 8, 12, 12);
  EXPECT_EQ(demand.need_bytes, 0u);
}

TEST_F(EvictionTest, WakeWinsUntilRecomputeIsStrictlyCheaper) {
  // One gigabyte from RAM at the default estimates restores in 0.10005 seconds,
  // and 500 tokens recompute in 0.1 seconds at the default 5000 per second.
  constexpr uint64_t kBytes = 1000000000;
  EXPECT_TRUE(loom_serve_text_eviction_recomputes(&eviction_, kBytes, 500,
                                                  LOOM_RUNTIME_SPILL_TIER_RAM));
  EXPECT_FALSE(loom_serve_text_eviction_recomputes(
      &eviction_, kBytes, 501, LOOM_RUNTIME_SPILL_TIER_RAM));
}

TEST_F(EvictionTest, SlowerDiskTierFlipsTheDecisionAtFewerTokens) {
  constexpr uint64_t kBytes = 1000000000;
  EXPECT_FALSE(loom_serve_text_eviction_recomputes(
      &eviction_, kBytes, 5000, LOOM_RUNTIME_SPILL_TIER_RAM));
  EXPECT_TRUE(loom_serve_text_eviction_recomputes(
      &eviction_, kBytes, 5000, LOOM_RUNTIME_SPILL_TIER_DISK));
}

TEST_F(EvictionTest, DeviceResidentHistoryAlwaysWakes) {
  EXPECT_FALSE(loom_serve_text_eviction_recomputes(
      &eviction_, 1000000000, 1, LOOM_RUNTIME_SPILL_TIER_DEVICE_IDLE));
}

TEST_F(EvictionTest, MeasuredPrefillRateFlipsTheDecision) {
  constexpr uint64_t kBytes = 1000000000;
  ASSERT_FALSE(loom_serve_text_eviction_recomputes(
      &eviction_, kBytes, 501, LOOM_RUNTIME_SPILL_TIER_RAM));
  loom_serve_text_eviction_observe_prefill(&eviction_, 1000000, kSecond);
  EXPECT_TRUE(loom_serve_text_eviction_recomputes(&eviction_, kBytes, 501,
                                                  LOOM_RUNTIME_SPILL_TIER_RAM));
}

TEST_F(EvictionTest, NonPositivePrefillMeasurementsAreIgnored) {
  const double before = eviction_.estimates.prefill_tokens_per_second;
  loom_serve_text_eviction_observe_prefill(&eviction_, 0, kSecond);
  loom_serve_text_eviction_observe_prefill(&eviction_, 100, 0);
  EXPECT_EQ(eviction_.estimates.prefill_tokens_per_second, before);
}

TEST(EvictionOptionsTest, AuthoredTunablesReplaceTheDefaults) {
  loom_runtime_spill_policy_options_t policy =
      loom_runtime_spill_policy_default_options();
  policy.min_residency_ns = 7 * kSecond;
  loom_runtime_spill_estimates_t estimates =
      loom_runtime_spill_default_estimates();
  estimates.prefill_tokens_per_second = 123.0;
  loom_serve_text_eviction_t eviction;
  IREE_ASSERT_OK(loom_serve_text_eviction_initialize(
      &policy, &estimates, 0, iree_allocator_system(), &eviction));
  EXPECT_EQ(eviction.policy.min_residency_ns, 7 * kSecond);
  EXPECT_EQ(eviction.estimates.prefill_tokens_per_second, 123.0);
  EXPECT_EQ(eviction.capacity, 0u);
  loom_serve_text_eviction_deinitialize(&eviction);
}

}  // namespace
