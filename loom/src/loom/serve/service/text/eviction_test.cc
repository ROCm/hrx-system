// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/eviction.h"

#include <cstring>
#include <string>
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
        kCapacity, iree_allocator_system(), &eviction_));
  }

  void TearDown() override {
    loom_serve_text_eviction_deinitialize(&eviction_);
  }

  void Describe(iree_host_size_t index, uint64_t bytes, iree_time_t last_active,
                bool pinned = false) {
    eviction_.entries[index] = {
        .id = index,
        .bytes = bytes,
        .tier = LOOM_RUNTIME_SPILL_TIER_DEVICE_IDLE,
        .last_active_ns = last_active,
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
        &eviction_, count, &demand, &victim_count);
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

TEST_F(EvictionTest, OldestIdleIsParkedFirstRegardlessOfSize) {
  Describe(0, 1000, 90 * kSecond);
  Describe(1, 40, 10 * kSecond);
  Describe(2, 40, 20 * kSecond);
  std::vector<uint64_t> victims;
  ASSERT_EQ(Select(3, 60, 0, &victims), LOOM_RUNTIME_SPILL_ROOM_EVICT);
  EXPECT_EQ(victims, (std::vector<uint64_t>{1, 2}));
}

TEST_F(EvictionTest, PinnedEntriesAreNeverChosen) {
  Describe(0, 100, 1 * kSecond, /*pinned=*/true);
  Describe(1, 100, 50 * kSecond);
  std::vector<uint64_t> victims;
  ASSERT_EQ(Select(2, 100, 0, &victims), LOOM_RUNTIME_SPILL_ROOM_EVICT);
  EXPECT_EQ(victims, (std::vector<uint64_t>{1}));
}

TEST_F(EvictionTest, AHistoryThatJustFinishedIsACandidate) {
  Describe(0, 100, kNow);
  std::vector<uint64_t> victims;
  ASSERT_EQ(Select(1, 100, 0, &victims), LOOM_RUNTIME_SPILL_ROOM_EVICT);
  EXPECT_EQ(victims, (std::vector<uint64_t>{0}));
}

TEST_F(EvictionTest, InsufficientSelectsEveryUnpinnedEntryOldestFirst) {
  Describe(0, 100, 1 * kSecond, /*pinned=*/true);
  Describe(1, 30, 60 * kSecond);
  Describe(2, 30, 50 * kSecond);
  const std::vector<loom_runtime_spill_entry_t> before(eviction_.entries,
                                                       eviction_.entries + 3);
  std::vector<uint64_t> victims;
  ASSERT_EQ(Select(3, 100, 0, &victims), LOOM_RUNTIME_SPILL_ROOM_INSUFFICIENT);
  EXPECT_EQ(victims, (std::vector<uint64_t>{2, 1}));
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

TEST(EvictionRowNameTest, ARunningRequestsNameCarriesItsSequence) {
  loom_serve_text_shard_decision_t decision = {};
  loom_serve_text_eviction_name_row(UINT64_C(0x1234abcd5678ef90), &decision);
  loom_serve_text_eviction_name_row(7, &decision);
  ASSERT_EQ(decision.value, 2u);
  EXPECT_EQ(decision.names[0][0], LOOM_SERVE_TEXT_EVICTION_ROW_NAME);
  EXPECT_EQ(loom_serve_text_eviction_named_row(decision.names[0]),
            UINT64_C(0x1234abcd5678ef90));
  EXPECT_EQ(loom_serve_text_eviction_named_row(decision.names[1]), 7u);
  EXPECT_EQ(loom_serve_text_eviction_named_row("s-1"), 0u);
  EXPECT_EQ(loom_serve_text_eviction_named_row(
                std::string("\x02").append("12").c_str()),
            0u);
}

// A ring hands every shard the same decision, through decide or catch_up,
// whichever kind of proposal established it. Running requests in it are
// suspended through the ring's table, never parked.
TEST_F(EvictionTest, ParkingIgnoresTheRunningRequestsADecisionNames) {
  loom_serve_text_session_cache_t cache = {};
  loom_serve_text_shard_decision_t decision = {};
  loom_serve_text_eviction_name_row(3, &decision);
  loom_serve_text_eviction_name_row(4, &decision);
  loom_runtime_execution_frontier_t frontier = {};
  bool parked = true;
  IREE_ASSERT_OK(loom_serve_text_eviction_park(&eviction_, &cache, nullptr,
                                               &decision, &frontier, &parked));
  EXPECT_FALSE(parked);
  EXPECT_EQ(eviction_.parking_count, 0u);
  EXPECT_EQ(eviction_.parking_prefix_count, 0u);
}

TEST_F(EvictionTest, InsufficientWithEverythingPinnedSelectsNothing) {
  Describe(0, 100, 1 * kSecond, /*pinned=*/true);
  std::vector<uint64_t> victims;
  ASSERT_EQ(Select(1, 100, 0, &victims), LOOM_RUNTIME_SPILL_ROOM_INSUFFICIENT);
  EXPECT_TRUE(victims.empty());
}

class RingParkTest : public EvictionTest {
 protected:
  void SetUp() override {
    EvictionTest::SetUp();
    IREE_ASSERT_OK(loom_serve_text_session_cache_initialize(
        kCapacity, iree_allocator_system(), &cache_));
    std::strcpy(cache_.entries[0].lifetime.name, "held");
    cache_.entries[0].lifetime.id = 1;
    cache_.entry_extent = 1;
    loom_serve_text_parked_list_initialize(iree_allocator_system(), &parked_);
    std::strcpy(gone_.lifetime.name, "gone");
    parked_.first = parked_.last = &gone_;
    parked_.count = 1;
  }

  void TearDown() override {
    loom_serve_text_session_cache_deinitialize(&cache_);
    EvictionTest::TearDown();
  }

  iree_status_t Apply(std::vector<const char*> names, bool* out_parked) {
    loom_serve_text_shard_decision_t decision = {};
    for (const char* name : names) {
      std::strcpy(decision.names[decision.value++], name);
    }
    loom_runtime_execution_frontier_t frontier = {};
    return loom_serve_text_eviction_apply(&eviction_, &cache_, &parked_,
                                          nullptr, &decision, &frontier,
                                          out_parked);
  }

  loom_serve_text_session_cache_t cache_ = {};
  loom_serve_text_parked_list_t parked_ = {};
  loom_serve_text_parked_t gone_ = {};
};

TEST_F(RingParkTest, ClassifiesEachStandingOfANamedHistory) {
  EXPECT_EQ(loom_serve_text_eviction_classify(&cache_, &parked_, nullptr,
                                              "gone"),
            LOOM_SERVE_TEXT_EVICTION_PARKED);
  EXPECT_EQ(loom_serve_text_eviction_classify(&cache_, &parked_, nullptr,
                                              "held"),
            LOOM_SERVE_TEXT_EVICTION_UNPARKABLE);
  EXPECT_EQ(loom_serve_text_eviction_classify(&cache_, &parked_, nullptr,
                                              "missing"),
            LOOM_SERVE_TEXT_EVICTION_UNPARKABLE);
}

TEST_F(RingParkTest, ARunningRequestsNameIsLeftToItsSuspension) {
  loom_serve_text_shard_decision_t row = {};
  loom_serve_text_eviction_name_row(9, &row);
  EXPECT_EQ(loom_serve_text_eviction_classify(&cache_, &parked_, nullptr,
                                              row.names[0]),
            LOOM_SERVE_TEXT_EVICTION_PARKED);
  bool parked = true;
  IREE_EXPECT_OK(Apply({row.names[0]}, &parked));
  EXPECT_FALSE(parked);
  EXPECT_EQ(eviction_.parking_count, 0u);
}

TEST_F(RingParkTest, AnAlreadyParkedNameIsFollowedWithoutWork) {
  bool parked = true;
  IREE_EXPECT_OK(Apply({"gone"}, &parked));
  EXPECT_FALSE(parked);
  EXPECT_EQ(eviction_.parking_count, 0u);
}

TEST_F(RingParkTest, ANameThisShardCannotParkFailsAndSubmitsNothing) {
  bool parked = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INTERNAL,
                        Apply({"gone", "missing"}, &parked));
  EXPECT_FALSE(parked);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INTERNAL, Apply({"held"}, &parked));
  EXPECT_FALSE(parked);
  EXPECT_EQ(eviction_.parking_count, 0u);
}

TEST_F(EvictionTest, AWakeIsReportedOnceItsRequestIsAdmitted) {
  EXPECT_EQ(loom_serve_text_eviction_wake_end(&eviction_), 0u);
  loom_serve_text_eviction_wake_begin(&eviction_, nullptr);
  EXPECT_EQ(loom_serve_text_eviction_wake_end(&eviction_), 0u);
}

}  // namespace
