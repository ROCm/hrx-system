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
              uint64_t need, uint64_t free, uint64_t capacity) {
    victims_.assign(entries.size(), kUntouched);
    loom_runtime_spill_select_device_victims(entries.data(), entries.size(),
                                             need, free, capacity,
                                             victims_.data(), &result_);
  }

  std::vector<size_t> Victims() const {
    return std::vector<size_t>(victims_.begin(),
                               victims_.begin() + result_.victim_count);
  }

  std::vector<size_t> victims_;
  loom_runtime_spill_room_result_t result_ = {};
};

TEST_F(SpillDeviceVictimTest, EnoughFreeBytesEvictsNothing) {
  Select({Idle(1, 100, 0)}, 50, 50, 1000);
  EXPECT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_AVAILABLE);
  EXPECT_EQ(result_.victim_count, 0u);
  EXPECT_EQ(victims_[0], kUntouched);
}

TEST_F(SpillDeviceVictimTest, NeedBeyondDeviceCapacityIsReported) {
  Select({Idle(1, 100, 0)}, 2000, 0, 1000);
  EXPECT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_EXCEEDS_CAPACITY);
  EXPECT_EQ(result_.victim_count, 0u);
}

TEST_F(SpillDeviceVictimTest, InsufficientCandidatesLeaveEverythingUntouched) {
  Select({Idle(1, 30, 0), Idle(2, 30, kSecond)}, 100, 10, 1000);
  EXPECT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_INSUFFICIENT);
  EXPECT_EQ(result_.deficit_bytes, 90u);
  EXPECT_EQ(result_.victim_count, 0u);
  EXPECT_EQ(victims_[0], kUntouched);
  EXPECT_EQ(victims_[1], kUntouched);
}

TEST_F(SpillDeviceVictimTest, OldestIdleIsParkedFirstRegardlessOfSize) {
  Select({Idle(1, 10, 1 * kSecond), Idle(2, 500, 3 * kSecond),
          Idle(3, 100, 2 * kSecond)},
         100, 0, 1000);
  ASSERT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_EVICT);
  EXPECT_EQ(Victims(), (std::vector<size_t>{0, 2}));
}

TEST_F(SpillDeviceVictimTest, ParksInAgeOrderUntilTheDeficitIsCovered) {
  Select({Idle(1, 40, 30 * kSecond), Idle(2, 40, 10 * kSecond),
          Idle(3, 40, 20 * kSecond)},
         70, 0, 1000);
  ASSERT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_EVICT);
  EXPECT_EQ(Victims(), (std::vector<size_t>{1, 2}));
}

TEST_F(SpillDeviceVictimTest, AHistoryJustFinishedIsACandidate) {
  Select({Idle(1, 100, 100 * kSecond)}, 100, 0, 1000);
  ASSERT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_EVICT);
  EXPECT_EQ(Victims(), (std::vector<size_t>{0}));
}

TEST_F(SpillDeviceVictimTest, PinnedAndParkedEntriesAreNeverChosen) {
  loom_runtime_spill_entry_t pinned = Idle(1, 100, 0);
  pinned.pinned = true;
  const loom_runtime_spill_entry_t ram = Ram(3, 100, 1);
  Select({pinned, ram, Idle(4, 100, 5 * kSecond)}, 100, 0, 1000);
  ASSERT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_EVICT);
  EXPECT_EQ(Victims(), (std::vector<size_t>{2}));
}

TEST_F(SpillDeviceVictimTest, EqualAgesResolveToLowestId) {
  Select({Idle(7, 50, 5 * kSecond), Idle(3, 50, 5 * kSecond)}, 40, 0, 1000);
  ASSERT_EQ(result_.room, LOOM_RUNTIME_SPILL_ROOM_EVICT);
  EXPECT_EQ(Victims(), (std::vector<size_t>{1}));
}

TEST_F(SpillDeviceVictimTest, SelectionIsRepeatable) {
  const std::vector<loom_runtime_spill_entry_t> entries = {
      Idle(1, 40, 0), Idle(2, 40, 1 * kSecond), Idle(3, 70, 2 * kSecond)};
  Select(entries, 100, 0, 1000);
  const std::vector<size_t> first = Victims();
  Select(entries, 100, 0, 1000);
  EXPECT_EQ(Victims(), first);
}

}  // namespace
