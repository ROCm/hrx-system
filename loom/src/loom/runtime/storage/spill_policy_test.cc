// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/spill_policy.h"

#include <cstdint>
#include <vector>

#include "iree/testing/gtest.h"

namespace {

constexpr int64_t kSecond = 1000000000;
constexpr size_t kUntouched = 0xDEADBEEF;

loom_runtime_spill_entry_t Entry(uint64_t id, uint64_t bytes,
                                 loom_runtime_spill_tier_t tier,
                                 uint64_t park_seq = 0,
                                 int64_t last_active_ns = 0) {
  loom_runtime_spill_entry_t entry = {};
  entry.id = id;
  entry.bytes = bytes;
  entry.tier = tier;
  entry.park_seq = park_seq;
  entry.last_active_ns = last_active_ns;
  return entry;
}

loom_runtime_spill_entry_t Ram(uint64_t id, uint64_t bytes, uint64_t park_seq) {
  return Entry(id, bytes, LOOM_RUNTIME_SPILL_TIER_RAM, park_seq);
}

loom_runtime_spill_entry_t Idle(uint64_t id, uint64_t bytes,
                                int64_t last_active_ns) {
  return Entry(id, bytes, LOOM_RUNTIME_SPILL_TIER_DEVICE_IDLE, 0,
               last_active_ns);
}

struct RamEvictionCase {
  const char* name;
  std::vector<loom_runtime_spill_entry_t> entries;
  uint64_t budget;
  size_t incoming;
  std::vector<size_t> expected;
};

class SpillRamEvictionTest : public ::testing::TestWithParam<RamEvictionCase> {
};

TEST_P(SpillRamEvictionTest, SelectsVictims) {
  const RamEvictionCase& test = GetParam();
  std::vector<size_t> victims(test.entries.size(), kUntouched);
  const size_t count = loom_runtime_spill_select_ram_evictions(
      test.entries.data(), test.entries.size(), test.budget, test.incoming,
      victims.data());
  victims.resize(count);
  EXPECT_EQ(victims, test.expected);
}

loom_runtime_spill_entry_t Pinned(loom_runtime_spill_entry_t entry) {
  entry.pinned = true;
  return entry;
}

INSTANTIATE_TEST_SUITE_P(
    Policy, SpillRamEvictionTest,
    ::testing::Values(
        RamEvictionCase{"WithinBudgetEvictsNothing",
                        {Ram(1, 30, 1), Ram(2, 30, 2)},
                        60,
                        1,
                        {}},
        RamEvictionCase{
            "OldestParkEvictedFirstAcrossMixedSizes",
            {Ram(1, 30, 1), Ram(2, 10, 2), Ram(3, 50, 3), Ram(4, 20, 4)},
            60,
            3,
            {0, 1, 2}},
        RamEvictionCase{"OrderFollowsParkSequenceNotArrayOrder",
                        {Ram(1, 40, 9), Ram(2, 40, 3), Ram(3, 40, 6)},
                        80,
                        0,
                        {1}},
        RamEvictionCase{"StopsAsSoonAsBudgetFits",
                        {Ram(1, 40, 1), Ram(2, 40, 2), Ram(3, 40, 3)},
                        80,
                        2,
                        {0}},
        RamEvictionCase{"OversizeIncomingGoesStraightToDisk",
                        {Ram(1, 20, 1), Ram(2, 200, 2)},
                        100,
                        1,
                        {1}},
        RamEvictionCase{"PinnedEntriesAreNeverVictims",
                        {Pinned(Ram(1, 60, 1)), Ram(2, 60, 2), Ram(3, 60, 3)},
                        100,
                        2,
                        {1, 2}},
        RamEvictionCase{"AllPinnedLeavesBudgetExceeded",
                        {Pinned(Ram(1, 60, 1)), Pinned(Ram(2, 60, 2))},
                        100,
                        1,
                        {}},
        RamEvictionCase{
            "DiskEntriesDoNotCountAgainstRam",
            {Entry(1, 500, LOOM_RUNTIME_SPILL_TIER_DISK, 1), Ram(2, 40, 2)},
            100,
            1,
            {}},
        RamEvictionCase{"ZeroBudgetEvictsEverything",
                        {Ram(1, 10, 1), Ram(2, 10, 2)},
                        0,
                        1,
                        {1, 0}},
        RamEvictionCase{"EqualParkSequenceBreaksTieByLowestId",
                        {Ram(8, 40, 5), Ram(2, 40, 5)},
                        40,
                        0,
                        {1}}),
    [](const ::testing::TestParamInfo<RamEvictionCase>& info) {
      return info.param.name;
    });

class SpillDeviceVictimTest : public ::testing::Test {
 protected:
  void Select(const std::vector<loom_runtime_spill_entry_t>& entries,
              uint64_t need, uint64_t free, uint64_t capacity, int64_t now) {
    victims_.assign(entries.size(), kUntouched);
    order_.assign(entries.size(), 0);
    loom_runtime_spill_select_device_victims(
        &options_, entries.data(), entries.size(), need, free, capacity, now,
        victims_.data(), order_.data(), &result_);
  }

  std::vector<size_t> Victims() const {
    return std::vector<size_t>(victims_.begin(),
                               victims_.begin() + result_.victim_count);
  }

  loom_runtime_spill_policy_options_t options_ =
      loom_runtime_spill_policy_default_options();
  std::vector<size_t> victims_;
  std::vector<size_t> order_;
  loom_runtime_spill_room_result_t result_ = {};
};

TEST_F(SpillDeviceVictimTest, DefaultOptionsMatchDocumentedValues) {
  EXPECT_EQ(options_.recency_weight, 4.0);
  EXPECT_EQ(options_.min_residency_ns, 2 * kSecond);
  EXPECT_EQ(options_.estimate_alpha, 0.2);
}

TEST_F(SpillDeviceVictimTest, EnoughFreeBytesEvictsNothing) {
  Select({Idle(1, 100, 0)}, 50, 50, 1000, 100 * kSecond);
  EXPECT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_AVAILABLE);
  EXPECT_EQ(result_.victim_count, 0u);
  EXPECT_EQ(victims_[0], kUntouched);
}

TEST_F(SpillDeviceVictimTest, NeedBeyondDeviceCapacityIsReported) {
  Select({Idle(1, 100, 0)}, 2000, 0, 1000, 100 * kSecond);
  EXPECT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_EXCEEDS_CAPACITY);
  EXPECT_EQ(result_.victim_count, 0u);
}

TEST_F(SpillDeviceVictimTest, InsufficientCandidatesLeaveEverythingUntouched) {
  Select({Idle(1, 30, 0), Idle(2, 30, kSecond)}, 100, 10, 1000, 100 * kSecond);
  EXPECT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_INSUFFICIENT);
  EXPECT_EQ(result_.deficit_bytes, 90u);
  EXPECT_EQ(result_.victim_count, 0u);
  EXPECT_EQ(victims_[0], kUntouched);
  EXPECT_EQ(victims_[1], kUntouched);
}

TEST_F(SpillDeviceVictimTest, PruneDropsRedundantVictims) {
  Select({Idle(1, 10, 1 * kSecond), Idle(2, 10, 2 * kSecond),
          Idle(3, 100, 3 * kSecond)},
         105, 0, 1000, 100 * kSecond);
  ASSERT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_EVICT);
  EXPECT_EQ(Victims(), (std::vector<size_t>{0, 2}));
  EXPECT_FALSE(result_.single_cover);
}

TEST_F(SpillDeviceVictimTest, ShortestPrefixIsLeastRecentlyUsedFirst) {
  Select({Idle(1, 40, 30 * kSecond), Idle(2, 40, 10 * kSecond),
          Idle(3, 40, 20 * kSecond)},
         70, 0, 1000, 100 * kSecond);
  ASSERT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_EVICT);
  EXPECT_EQ(Victims(), (std::vector<size_t>{1, 2}));
}

TEST_F(SpillDeviceVictimTest, ColdSingleCoverBeatsManySmallEntries) {
  Select({Idle(1, 40, 0), Idle(2, 40, 1 * kSecond), Idle(3, 40, 2 * kSecond),
          Idle(4, 100, 3 * kSecond)},
         100, 0, 1000, 100 * kSecond);
  ASSERT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_EVICT);
  EXPECT_TRUE(result_.single_cover);
  EXPECT_EQ(Victims(), (std::vector<size_t>{3}));
  EXPECT_LT(result_.single_cost, result_.multi_cost);
  EXPECT_EQ(result_.cost, result_.single_cost);
}

TEST_F(SpillDeviceVictimTest, HotSingleCoverLosesToManyColdEntries) {
  Select({Idle(1, 40, 0), Idle(2, 40, 1 * kSecond), Idle(3, 40, 2 * kSecond),
          Idle(4, 100, 100 * kSecond)},
         100, 0, 1000, 100 * kSecond);
  ASSERT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_EVICT);
  EXPECT_FALSE(result_.single_cover);
  EXPECT_EQ(Victims(), (std::vector<size_t>{0, 1, 2}));
  EXPECT_GT(result_.single_cost, result_.multi_cost);
}

TEST_F(SpillDeviceVictimTest, PinnedAndRecentlyAdmittedEntriesAreNeverChosen) {
  loom_runtime_spill_entry_t pinned = Idle(1, 100, 0);
  pinned.pinned = true;
  loom_runtime_spill_entry_t recent = Idle(2, 100, 0);
  recent.last_admitted_ns = 99 * kSecond;
  const loom_runtime_spill_entry_t ram = Ram(3, 100, 1);
  Select({pinned, recent, ram, Idle(4, 100, 5 * kSecond)}, 100, 0, 1000,
         100 * kSecond);
  ASSERT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_EVICT);
  EXPECT_EQ(Victims(), (std::vector<size_t>{3}));
}

TEST_F(SpillDeviceVictimTest,
       MinResidencyBoundaryAdmitsEntryAtExactlyTheLimit) {
  loom_runtime_spill_entry_t entry = Idle(1, 100, 0);
  entry.last_admitted_ns = 98 * kSecond;
  Select({entry}, 100, 0, 1000, 100 * kSecond);
  EXPECT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_EVICT);
  entry.last_admitted_ns = 98 * kSecond + 1;
  Select({entry}, 100, 0, 1000, 100 * kSecond);
  EXPECT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_INSUFFICIENT);
}

TEST_F(SpillDeviceVictimTest, EqualCostsResolveToLowestId) {
  Select({Idle(7, 50, 5 * kSecond), Idle(3, 50, 5 * kSecond)}, 40, 0, 1000,
         100 * kSecond);
  ASSERT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_EVICT);
  EXPECT_EQ(Victims(), (std::vector<size_t>{1}));
}

TEST_F(SpillDeviceVictimTest, SelectionIsRepeatable) {
  const std::vector<loom_runtime_spill_entry_t> entries = {
      Idle(1, 40, 0), Idle(2, 40, 1 * kSecond), Idle(3, 70, 2 * kSecond)};
  Select(entries, 100, 0, 1000, 100 * kSecond);
  const std::vector<size_t> first = Victims();
  Select(entries, 100, 0, 1000, 100 * kSecond);
  EXPECT_EQ(Victims(), first);
}

struct ReturnCase {
  const char* name;
  loom_runtime_spill_tier_t tier;
  uint64_t bytes;
  uint64_t tokens;
  loom_runtime_spill_return_action_t expected;
};

class SpillReturnTest : public ::testing::TestWithParam<ReturnCase> {};

TEST_P(SpillReturnTest, FlipsAtTheComputedThreshold) {
  const ReturnCase& test = GetParam();
  loom_runtime_spill_estimates_t estimates = {};
  estimates.ram_bytes_per_second = 1e9;
  estimates.ram_latency_seconds = 0.5;
  estimates.disk_bytes_per_second = 5e8;
  estimates.disk_latency_seconds = 0.0;
  estimates.prefill_tokens_per_second = 1000.0;
  loom_runtime_spill_entry_t entry = Entry(1, test.bytes, test.tier, 1, 0);
  entry.tokens = test.tokens;
  const loom_runtime_spill_return_result_t result =
      loom_runtime_spill_decide_return(&estimates, &entry);
  EXPECT_EQ(result.action, test.expected);
}

INSTANTIATE_TEST_SUITE_P(
    Policy, SpillReturnTest,
    ::testing::Values(
        ReturnCase{"RamRecomputeJustCheaperDrops", LOOM_RUNTIME_SPILL_TIER_RAM,
                   1000000000, 1499,
                   LOOM_RUNTIME_SPILL_RETURN_DROP_AND_RECOMPUTE},
        ReturnCase{"RamTieRestores", LOOM_RUNTIME_SPILL_TIER_RAM, 1000000000,
                   1500, LOOM_RUNTIME_SPILL_RETURN_RESTORE},
        ReturnCase{"RamRecomputeCostlierRestores", LOOM_RUNTIME_SPILL_TIER_RAM,
                   1000000000, 1501, LOOM_RUNTIME_SPILL_RETURN_RESTORE},
        ReturnCase{"DiskUsesDiskBandwidthAndDrops",
                   LOOM_RUNTIME_SPILL_TIER_DISK, 1000000000, 1999,
                   LOOM_RUNTIME_SPILL_RETURN_DROP_AND_RECOMPUTE},
        ReturnCase{"DiskTieRestores", LOOM_RUNTIME_SPILL_TIER_DISK, 1000000000,
                   2000, LOOM_RUNTIME_SPILL_RETURN_RESTORE},
        ReturnCase{"DeviceIdleAlwaysRestores",
                   LOOM_RUNTIME_SPILL_TIER_DEVICE_IDLE, 1000000000, 0,
                   LOOM_RUNTIME_SPILL_RETURN_RESTORE}),
    [](const ::testing::TestParamInfo<ReturnCase>& info) {
      return info.param.name;
    });

TEST(SpillEstimatesTest, ReportsBothCostsForLogging) {
  loom_runtime_spill_estimates_t estimates = {};
  estimates.ram_bytes_per_second = 100.0;
  estimates.ram_latency_seconds = 1.0;
  estimates.prefill_tokens_per_second = 10.0;
  loom_runtime_spill_entry_t entry =
      Entry(1, 500, LOOM_RUNTIME_SPILL_TIER_RAM, 1);
  entry.tokens = 20;
  const loom_runtime_spill_return_result_t result =
      loom_runtime_spill_decide_return(&estimates, &entry);
  EXPECT_DOUBLE_EQ(result.restore_seconds, 6.0);
  EXPECT_DOUBLE_EQ(result.recompute_seconds, 2.0);
  EXPECT_EQ(result.action, LOOM_RUNTIME_SPILL_RETURN_DROP_AND_RECOMPUTE);
}

TEST(SpillEstimatesTest, DefaultsAreTheDocumentedAssumptions) {
  const loom_runtime_spill_estimates_t estimates =
      loom_runtime_spill_default_estimates();
  EXPECT_EQ(estimates.ram_bytes_per_second, 10e9);
  EXPECT_EQ(estimates.disk_bytes_per_second, 1e9);
  EXPECT_EQ(estimates.prefill_tokens_per_second, 5000.0);
}

TEST(SpillEstimatesTest, MeasurementsBlendByAlpha) {
  const loom_runtime_spill_policy_options_t options =
      loom_runtime_spill_policy_default_options();
  loom_runtime_spill_estimates_t estimates = {};
  estimates.ram_bytes_per_second = 100.0;
  estimates.disk_bytes_per_second = 100.0;
  estimates.prefill_tokens_per_second = 100.0;
  loom_runtime_spill_estimates_observe_restore(
      &options, &estimates, LOOM_RUNTIME_SPILL_TIER_RAM, 2000, 10.0);
  EXPECT_DOUBLE_EQ(estimates.ram_bytes_per_second, 120.0);
  EXPECT_DOUBLE_EQ(estimates.disk_bytes_per_second, 100.0);
  loom_runtime_spill_estimates_observe_restore(
      &options, &estimates, LOOM_RUNTIME_SPILL_TIER_DISK, 500, 10.0);
  EXPECT_DOUBLE_EQ(estimates.disk_bytes_per_second, 90.0);
  loom_runtime_spill_estimates_observe_prefill(&options, &estimates, 1000,
                                               10.0);
  EXPECT_DOUBLE_EQ(estimates.prefill_tokens_per_second, 100.0);
  loom_runtime_spill_estimates_observe_prefill(&options, &estimates, 600, 1.0);
  EXPECT_DOUBLE_EQ(estimates.prefill_tokens_per_second, 200.0);
}

TEST(SpillEstimatesTest, DegenerateMeasurementsAreIgnored) {
  const loom_runtime_spill_policy_options_t options =
      loom_runtime_spill_policy_default_options();
  loom_runtime_spill_estimates_t estimates =
      loom_runtime_spill_default_estimates();
  const loom_runtime_spill_estimates_t before = estimates;
  loom_runtime_spill_estimates_observe_restore(
      &options, &estimates, LOOM_RUNTIME_SPILL_TIER_RAM, 0, 1.0);
  loom_runtime_spill_estimates_observe_restore(
      &options, &estimates, LOOM_RUNTIME_SPILL_TIER_RAM, 100, 0.0);
  loom_runtime_spill_estimates_observe_prefill(&options, &estimates, 0, 1.0);
  loom_runtime_spill_estimates_observe_prefill(&options, &estimates, 10, -1.0);
  EXPECT_EQ(estimates.ram_bytes_per_second, before.ram_bytes_per_second);
  EXPECT_EQ(estimates.prefill_tokens_per_second,
            before.prefill_tokens_per_second);
}

}  // namespace
