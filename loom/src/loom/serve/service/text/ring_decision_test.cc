// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/ring_decision.h"

#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

loom_serve_text_shard_decision_t Park(std::vector<std::string> names) {
  loom_serve_text_shard_decision_t decision = {};
  decision.value = static_cast<uint32_t>(names.size());
  for (size_t i = 0; i < names.size(); ++i) {
    std::strncpy(decision.names[i], names[i].c_str(),
                 sizeof(decision.names[i]) - 1);
  }
  return decision;
}

std::vector<std::string> Names(const loom_serve_text_shard_decision_t& d) {
  std::vector<std::string> names;
  for (uint32_t i = 0; i < d.value; ++i) {
    names.emplace_back(d.names[i]);
  }
  return names;
}

class RingDecisionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    decisions_ = std::make_unique<loom_serve_text_ring_decisions_t>();
    loom_serve_text_ring_decisions_initialize(decisions_.get());
  }
  void TearDown() override {
    loom_serve_text_ring_decisions_deinitialize(decisions_.get());
  }

  loom_serve_text_shard_decision_t Decide(
      size_t shards, uint64_t sequence, uint32_t step, size_t shard,
      const loom_serve_text_shard_decision_t& proposal) {
    loom_serve_text_shard_decision_t decision = {};
    IREE_CHECK_OK(loom_serve_text_ring_decisions_decide(
        decisions_.get(), shards, sequence, step, shard, &proposal,
        &decision));
    return decision;
  }

  bool CatchUp(size_t shard, loom_serve_text_shard_decision_t* decision,
               std::vector<uint64_t> held = {}) {
    return loom_serve_text_ring_decisions_catch_up(
        decisions_.get(), shard, held.data(), held.size(), decision);
  }

  std::unique_ptr<loom_serve_text_ring_decisions_t> decisions_;
};

TEST_F(RingDecisionTest, FirstShardToAskDecidesForEveryShard) {
  const auto lead = Decide(3, 7, 0, 2, Park({"alice", "bob"}));
  EXPECT_EQ(Names(lead), (std::vector<std::string>{"alice", "bob"}));
  EXPECT_EQ(Names(Decide(3, 7, 0, 0, Park({"carol"}))), Names(lead));
  EXPECT_EQ(Names(Decide(3, 7, 0, 1, Park({}))), Names(lead));
}

// A suspension round names running requests rather than idle histories; a
// shard catching up receives those names unchanged, and parking ignores them.
TEST_F(RingDecisionTest, ASuspensionRoundCatchesUpUnchanged) {
  const std::string victim = std::string("\x02") + "000000000000002a";
  Decide(2, 7, 3, 0, Park({victim}));
  loom_serve_text_shard_decision_t decision = {};
  ASSERT_TRUE(
      CatchUp(1, &decision));
  EXPECT_EQ(Names(decision), std::vector<std::string>{victim});
  EXPECT_FALSE(
      CatchUp(1, &decision));
}

TEST_F(RingDecisionTest, StepsAndRequestsAreDecidedSeparately) {
  Decide(2, 7, 0, 0, Park({"alice"}));
  Decide(2, 7, 1, 1, Park({"bob"}));
  Decide(2, 8, 0, 1, Park({"carol"}));
  Decide(2, 7, 2, 1, Park({"dave"}));
  EXPECT_EQ(Names(Decide(2, 7, 0, 1, Park({}))),
            std::vector<std::string>{"alice"});
  EXPECT_EQ(Names(Decide(2, 7, 1, 0, Park({}))),
            std::vector<std::string>{"bob"});
  EXPECT_EQ(Names(Decide(2, 8, 0, 0, Park({}))),
            std::vector<std::string>{"carol"});
  EXPECT_EQ(Names(Decide(2, 7, 2, 0, Park({}))),
            std::vector<std::string>{"dave"});
}

TEST_F(RingDecisionTest, AskingAgainReturnsTheSameAnswer) {
  Decide(3, 7, 0, 1, Park({"alice"}));
  Decide(3, 7, 0, 0, Park({"bob"}));
  EXPECT_EQ(Names(Decide(3, 7, 0, 0, Park({"carol"}))),
            std::vector<std::string>{"alice"});
  EXPECT_EQ(Names(Decide(3, 7, 0, 1, Park({"carol"}))),
            std::vector<std::string>{"alice"});
  EXPECT_EQ(Names(Decide(3, 7, 0, 2, Park({"carol"}))),
            std::vector<std::string>{"alice"});
}

TEST_F(RingDecisionTest, ARoundEveryShardHasReadFreesItsRecord) {
  for (uint32_t step = 0; step < 4 * LOOM_SERVE_TEXT_RING_DECISION_CAPACITY;
       ++step) {
    Decide(2, 7, step, step % 2, Park({"alice"}));
    EXPECT_EQ(Names(Decide(2, 7, step, 1 - step % 2, Park({"bob"}))),
              std::vector<std::string>{"alice"});
  }
  loom_serve_text_shard_decision_t decision = {};
  EXPECT_FALSE(CatchUp(0, &decision));
  EXPECT_FALSE(CatchUp(1, &decision));
}

TEST_F(RingDecisionTest, ADecisionOutlivesItsRequestUntilEveryShardReadsIt) {
  for (uint64_t sequence = 1;
       sequence < LOOM_SERVE_TEXT_RING_DECISION_CAPACITY; ++sequence) {
    Decide(2, sequence, 0, 0, Park({"alice"}));
  }
  loom_serve_text_shard_decision_t decision = {};
  for (uint64_t sequence = 1;
       sequence < LOOM_SERVE_TEXT_RING_DECISION_CAPACITY; ++sequence) {
    ASSERT_TRUE(CatchUp(1, &decision));
    EXPECT_EQ(Names(decision), std::vector<std::string>{"alice"});
  }
  EXPECT_FALSE(CatchUp(1, &decision));
  EXPECT_FALSE(CatchUp(0, &decision));
}

TEST_F(RingDecisionTest, AskingWhetherOneIsUnreadReadsNothing) {
  EXPECT_FALSE(CatchUp(1, nullptr));
  Decide(2, 7, 0, 0, Park({"alice"}));
  EXPECT_FALSE(CatchUp(0, nullptr));
  EXPECT_TRUE(CatchUp(1, nullptr));
  EXPECT_TRUE(CatchUp(1, nullptr));
  loom_serve_text_shard_decision_t decision = {};
  ASSERT_TRUE(CatchUp(1, &decision));
  EXPECT_EQ(Names(decision), std::vector<std::string>{"alice"});
  EXPECT_FALSE(CatchUp(1, nullptr));
}

TEST_F(RingDecisionTest, AnEmptyProposalRecordsNothing) {
  EXPECT_TRUE(Names(Decide(2, 7, 0, 0, Park({}))).empty());
  EXPECT_FALSE(CatchUp(1, nullptr));
  EXPECT_EQ(Names(Decide(2, 7, 0, 1, Park({"bob"}))),
            std::vector<std::string>{"bob"});
}

TEST_F(RingDecisionTest, ClearingDropsEveryUnreadDecision) {
  Decide(2, 7, 0, 0, Park({"alice"}));
  Decide(2, 8, 0, 1, Park({"bob"}));
  loom_serve_text_ring_decisions_clear(decisions_.get());
  EXPECT_FALSE(CatchUp(0, nullptr));
  EXPECT_FALSE(CatchUp(1, nullptr));
  EXPECT_EQ(Names(Decide(2, 7, 0, 1, Park({"carol"}))),
            std::vector<std::string>{"carol"});
}

TEST_F(RingDecisionTest, ALaggingShardCatchesUpOnPeerParksInOrder) {
  Decide(2, 7, 0, 0, Park({"alice"}));
  Decide(2, 9, 0, 0, Park({"bob"}));
  Decide(2, 9, 1, 1, Park({"carol"}));
  loom_serve_text_shard_decision_t decision = {};
  ASSERT_TRUE(CatchUp(1, &decision));
  EXPECT_EQ(Names(decision), std::vector<std::string>{"alice"});
  ASSERT_TRUE(CatchUp(1, &decision));
  EXPECT_EQ(Names(decision), std::vector<std::string>{"bob"});
  EXPECT_FALSE(CatchUp(1, &decision));
  ASSERT_TRUE(CatchUp(0, &decision));
  EXPECT_EQ(Names(decision), std::vector<std::string>{"carol"});
  EXPECT_FALSE(CatchUp(0, &decision));
  EXPECT_EQ(Names(Decide(2, 7, 0, 1, Park({"dave"}))),
            std::vector<std::string>{"dave"});
  ASSERT_TRUE(CatchUp(0, &decision));
  EXPECT_EQ(Names(decision), std::vector<std::string>{"dave"});
}

TEST_F(RingDecisionTest, ASingleShardKeepsNoRecords) {
  for (uint64_t sequence = 1;
       sequence <= 2 * LOOM_SERVE_TEXT_RING_DECISION_CAPACITY; ++sequence) {
    EXPECT_EQ(Names(Decide(1, sequence, 0, 0, Park({"alice"}))),
              std::vector<std::string>{"alice"});
  }
  loom_serve_text_shard_decision_t decision = {};
  EXPECT_FALSE(CatchUp(0, &decision));
}

TEST_F(RingDecisionTest, UndeliveredDecisionsAreNeverForgottenSilently) {
  for (uint64_t sequence = 1; sequence <= LOOM_SERVE_TEXT_RING_DECISION_CAPACITY;
       ++sequence) {
    Decide(2, sequence, 0, 0, Park({"alice"}));
  }
  loom_serve_text_shard_decision_t proposal = Park({"bob"});
  loom_serve_text_shard_decision_t decision = {};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_serve_text_ring_decisions_decide(
          decisions_.get(), 2, LOOM_SERVE_TEXT_RING_DECISION_CAPACITY + 1, 0,
          0, &proposal, &decision));
  EXPECT_EQ(Names(Decide(2, 1, 0, 1, Park({}))),
            std::vector<std::string>{"alice"});
}

TEST_F(RingDecisionTest, RejectsRequestsWithoutRingIdentity) {
  loom_serve_text_shard_decision_t proposal = Park({"alice"});
  loom_serve_text_shard_decision_t decision = {};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_ring_decisions_decide(decisions_.get(), 2, 0, 0, 0,
                                            &proposal, &decision));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_ring_decisions_decide(decisions_.get(), 2, 7, 0, 2,
                                            &proposal, &decision));
}

TEST_F(RingDecisionTest, ConcurrentShardsAlwaysAgree) {
  constexpr uint64_t kRequests = LOOM_SERVE_TEXT_RING_DECISION_CAPACITY - 1;
  std::vector<std::vector<std::string>> answers[2];
  auto shard = [&](size_t index) {
    for (uint64_t sequence = 1; sequence <= kRequests; ++sequence) {
      answers[index].push_back(Names(
          Decide(2, sequence, 0, index,
                 Park({index ? "bob" : "alice", std::to_string(sequence)}))));
    }
  };
  std::thread first(shard, 0), second(shard, 1);
  first.join();
  second.join();
  for (uint64_t i = 0; i < kRequests; ++i) {
    EXPECT_EQ(answers[0][i], answers[1][i]) << "request " << i + 1;
  }
}

}  // namespace

TEST_F(RingDecisionTest, RoundsOfARequestStillHeldAreLeftForItsOwnAdmission) {
  Decide(2, 7, 0, 0, Park({"alice"}));
  Decide(2, 8, 0, 0, Park({"bob"}));
  loom_serve_text_shard_decision_t decision = {};
  ASSERT_TRUE(CatchUp(1, &decision, {7}));
  EXPECT_EQ(Names(decision), std::vector<std::string>{"bob"});
  EXPECT_FALSE(CatchUp(1, nullptr, {7}));
  EXPECT_EQ(Names(Decide(2, 7, 0, 1, Park({"carol"}))),
            std::vector<std::string>{"alice"});
  EXPECT_FALSE(CatchUp(1, nullptr));
}

TEST_F(RingDecisionTest, ANameIsNeverCaughtUpOnAndIsDroppedOnceNotHeld) {
  Decide(2, 7, LOOM_SERVE_TEXT_SHARD_NAME_STEP, 0, Park({"~3"}));
  loom_serve_text_shard_decision_t decision = {};
  EXPECT_FALSE(CatchUp(1, &decision, {7}));
  EXPECT_EQ(Names(Decide(2, 7, LOOM_SERVE_TEXT_SHARD_NAME_STEP, 1,
                         Park({"~7"}))),
            std::vector<std::string>{"~3"});
  Decide(2, 9, LOOM_SERVE_TEXT_SHARD_NAME_STEP, 0, Park({"~9"}));
  EXPECT_FALSE(CatchUp(1, &decision));
  EXPECT_EQ(Names(Decide(2, 9, LOOM_SERVE_TEXT_SHARD_NAME_STEP, 1,
                         Park({"~1"}))),
            std::vector<std::string>{"~1"});
}
