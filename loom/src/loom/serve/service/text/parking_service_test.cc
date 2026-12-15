// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <chrono>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include "loom/serve/service/text/parked.h"
#include "loom/serve/service/text/ring_decision.h"
#include "loom/serve/service/text/ring_plan.h"
#include "loom/serve/service/text/ring_suspension.h"
#include "loom/serve/service/text/service_owner.h"
#include "loom/serve/service/text/service_test_fixture.h"
#include "loom/serve/service/text/telemetry.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::SourceTextServiceTest;

constexpr size_t kSessions = 6;
// The first sessions are detached into the cache; the last two stay in their
// rows until pressure makes them park candidates too.
constexpr size_t kDetached = 4;

class ParkingTextServiceTest : public SourceTextServiceTest {
 protected:
  void SetUp() override {
    directory_ =
        std::filesystem::path(::testing::TempDir()) / "parking_service_test";
    std::filesystem::remove_all(directory_);
    std::filesystem::create_directories(directory_);
    ASSERT_NO_FATAL_FAILURE(SourceTextServiceTest::SetUp());
  }

  void TearDown() override {
    SourceTextServiceTest::TearDown();
    std::filesystem::remove_all(directory_);
  }

  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.row_count = 2;
    options.pool_capacity = 40;
    options.state_pool = StatePool();
    options.checkpoint_capacity = kSessions + 4;
    options.spill = {.directory = iree_make_cstring_view(directory_.c_str()),
                     .prefix = IREE_SV("fixture-text"),
                     .identity = 1,
                     .ram_budget_bytes = 1 << 30};
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = SourceTextServiceTest::ServiceOptions();
    options.row_count = 2;
    options.session_cache_capacity = kSessions + 2;
    return options;
  }

  // Sends one named session's first turn and returns its reply.
  std::string FirstTurn(size_t session) {
    return Content(
        Read(Send(Request(Message("user", "abxa"), 2),
                  "X-Loom-Session: s-" + std::to_string(session) + "\r\n")));
  }

  // Continues the first session after its reply and returns the response.
  std::string SecondTurn(size_t session, const std::string& reply) {
    return Read(Send(
        Request(Message("user", "abxa") + "," + Message("assistant", reply) +
                    "," + Message("user", "b"),
                2),
        "X-Loom-Session: s-" + std::to_string(session) + "\r\n"));
  }

  std::vector<std::string> FillPool() {
    std::vector<std::string> replies;
    for (size_t i = 0; i < kSessions; ++i) {
      replies.push_back(FirstTurn(i));
      EXPECT_EQ(replies.back(), Oracle::Complete("abxa", 2));
    }
    return replies;
  }

  // Second turns of every session, each of which must continue its parked or
  // resident history rather than recompute it.
  void ExpectEveryConversationRestored(
      const std::vector<std::string>& replies) {
    for (size_t i = 0; i < replies.size(); ++i) {
      const auto response = SecondTurn(i, replies[i]);
      EXPECT_EQ(Content(response),
                Oracle::Complete("abxa" + replies[i] + "#b", 2));
      EXPECT_NE(response.find(R"("cached_tokens":5})"), std::string::npos)
          << "session " << i << ": " << response;
    }
  }

  uint64_t ParkedBytes() const {
    loom_runtime_snapshot_store_stats_t stats;
    loom_serve_text_model_spill_stats(model_, &stats);
    return stats.ram_bytes + stats.disk_bytes;
  }

  size_t SpillFileCount() const {
    size_t count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(directory_)) {
      count += entry.path().extension() == ".kvspill";
    }
    return count;
  }

  uint64_t ParkedCount() const {
    loom_runtime_snapshot_store_stats_t stats;
    loom_serve_text_model_spill_stats(model_, &stats);
    return stats.ram_count + stats.disk_count;
  }

  std::filesystem::path directory_;
};

TEST_F(ParkingTextServiceTest, PressureParksIdleHistoriesAndTheyWakeIntact) {
  Start();
  const auto replies = FillPool();
  EXPECT_GT(ParkedBytes(), 0u);
  for (size_t i = 0; i < kDetached; ++i) {
    const auto response = SecondTurn(i, replies[i]);
    EXPECT_EQ(Content(response),
              Oracle::Complete("abxa" + replies[i] + "#b", 2));
    EXPECT_NE(response.find(R"("cached_tokens":5})"), std::string::npos)
        << response;
  }
}

TEST_F(ParkingTextServiceTest, NoConversationIsDiscardedAndEveryOneRestores) {
  Start();
  const auto replies = FillPool();
  ASSERT_GT(ParkedBytes(), 0u);
  ExpectEveryConversationRestored(replies);
}

TEST_F(ParkingTextServiceTest, StateIsCommittedOnceInItsOwnPoolAndNeverGrows) {
  const auto state = loom_runtime_pool_statistics(StatePool()).storage;
  EXPECT_GT(state.bytes_reserved, 0u);
  Start();
  const auto replies = FillPool();
  ASSERT_GT(ParkedBytes(), 0u);
  ExpectEveryConversationRestored(replies);
  EXPECT_EQ(loom_runtime_pool_statistics(StatePool()).storage.bytes_reserved,
            state.bytes_reserved);
}

class SmallCacheParkingTextServiceTest : public ParkingTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = ParkingTextServiceTest::ModelOptions();
    options.checkpoint_capacity = 3;
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = ParkingTextServiceTest::ServiceOptions();
    options.session_cache_capacity = 2;
    return options;
  }
};

TEST_F(SmallCacheParkingTextServiceTest,
       AFullCacheParksItsOldestAndParkedHistoriesNeedNoRecords) {
  Start();
  const auto replies = FillPool();
  ASSERT_GT(ParkedBytes(), 0u);
  ExpectEveryConversationRestored(replies);
}

TEST_F(SmallCacheParkingTextServiceTest,
       EveryIdleConversationIsRecoveredFromDiskAfterARestart) {
  Start();
  const auto replies = FillPool();
  ASSERT_GT(ParkedCount(), 0u);
  ASSERT_LT(ParkedCount(), kSessions);
  ASSERT_NO_FATAL_FAILURE(Restart());
  EXPECT_EQ(SpillFileCount(), kSessions);
  Start();
  for (size_t i = 0; i < replies.size(); ++i) {
    const auto response = SecondTurn(i, replies[i]);
    EXPECT_EQ(Content(response),
              Oracle::Complete("abxa" + replies[i] + "#b", 2));
    EXPECT_NE(response.find(R"("cached_tokens":5})"), std::string::npos)
        << "session " << i << ": " << response;
  }
}

TEST_F(SmallCacheParkingTextServiceTest,
       UntaggedConversationsAreParkedAndFoundAgainByTheirHistory) {
  Start();
  std::vector<std::string> replies;
  for (size_t i = 0; i < kSessions; ++i) {
    replies.push_back(Content(Read(Send(Request(Message("user", "abxa"), 2)))));
    EXPECT_EQ(replies.back(), Oracle::Complete("abxa", 2));
  }
  ASSERT_GT(ParkedBytes(), 0u);
  for (size_t i = 0; i < replies.size(); ++i) {
    const auto response = Read(Send(Request(
        Message("user", "abxa") + "," + Message("assistant", replies[i]) + "," +
            Message("user", "b"),
        2)));
    EXPECT_EQ(Content(response),
              Oracle::Complete("abxa" + replies[i] + "#b", 2));
    EXPECT_NE(response.find(R"("cached_tokens":5})"), std::string::npos)
        << "conversation " << i << ": " << response;
  }
}

TEST_F(SmallCacheParkingTextServiceTest,
       ReturnsWhoseClientsLeaveDoNotKeepANewPromptFromParkingIdleRows) {
  Start();
  const auto replies = FillPool();
  ASSERT_GE(ParkedCount(), 2u);
  // Each return takes its parked history back into a cache record before its
  // closed client is noticed, leaving that record suspended.
  for (size_t i = 0; i < 2; ++i) {
    const int client = Send(Request(Message("user", "abxa") + "," +
                                        Message("assistant", replies[i]) + "," +
                                        Message("user", "b"),
                                    2),
                            "X-Loom-Session: s-" + std::to_string(i) + "\r\n");
    EXPECT_EQ(close(client), 0);
  }
  std::string prompt(30, 'a');
  for (size_t i = 0; i < prompt.size(); ++i) {
    prompt[i] = "abx"[i * 7 % 3];
  }
  const auto response =
      Read(Send(Request(Message("user", prompt), 2)), /*allow_empty=*/true);
  EXPECT_EQ(Content(response), Oracle::Complete(prompt, 2)) << response;
  // A return cancelled after it started running gives up its history, so
  // only the conversations nobody left must come back from host memory.
  for (size_t i = 0; i < replies.size(); ++i) {
    const auto turn = SecondTurn(i, replies[i]);
    EXPECT_EQ(Content(turn), Oracle::Complete("abxa" + replies[i] + "#b", 2))
        << "session " << i << ": " << turn;
    if (i >= 2) {
      EXPECT_NE(turn.find(R"("cached_tokens":5})"), std::string::npos)
          << "session " << i << ": " << turn;
    }
  }
}

// Each prompt below captures one frontier and each of its returns one more.
constexpr size_t kFrontiers = 8;

class FrontierParkingTextServiceTest : public ParkingTextServiceTest {
 protected:
  // The prompts and their frontiers fit; the pool fills only after them.
  loom_serve_text_options_t ModelOptions() const override {
    auto options = ParkingTextServiceTest::ModelOptions();
    options.pool_capacity = 96;
    options.checkpoint_capacity = kSessions + kFrontiers + 5;
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = ParkingTextServiceTest::ServiceOptions();
    options.prefix_cache_capacity = kFrontiers;
    return options;
  }

  const std::vector<std::string> prompts_ = {"abxabbxa", "baxabbxa", "bbxaabxa",
                                             "xabbaxab"};

  void SendPrompts() {
    for (const auto& prompt : prompts_) {
      EXPECT_EQ(Content(Read(Send(Request(Message("user", prompt), 2)))),
                Oracle::Complete(prompt, 2));
    }
  }

  // Returns to each prompt with a history it shares only up to the prompt,
  // expecting the prompt's frontier to be reused.
  void ExpectReturnsShareTheirFrontiers() {
    for (const auto& prompt : prompts_) {
      const auto response = Read(Send(Request(Message("user", prompt) + "," +
                                                  Message("assistant", "xx") +
                                                  "," + Message("user", "b"),
                                              2)));
      EXPECT_EQ(Content(response), Oracle::Complete(prompt + "xx#b", 2));
      EXPECT_EQ(response.find(R"("cached_tokens":0})"), std::string::npos)
          << prompt << ": " << response;
    }
  }
};

// A row that cannot pin under pressure captures nothing, so the frontiers are
// captured first; the pressure that follows parks the oldest idle state,
// frontiers included.
TEST_F(FrontierParkingTextServiceTest,
       UnderPressureIdleStateParksAndFrontiersStillServeTheirReturns) {
  Start();
  SendPrompts();
  FillPool();
  ASSERT_GT(ParkedBytes(), 0u);
  ExpectReturnsShareTheirFrontiers();
}

// The pool and the detached cache hold every history and frontier, so nothing
// leaves the device.
class RoomyFrontierParkingTextServiceTest
    : public FrontierParkingTextServiceTest {
 protected:
  static constexpr size_t kHistories = 16;

  loom_serve_text_options_t ModelOptions() const override {
    auto options = FrontierParkingTextServiceTest::ModelOptions();
    options.pool_capacity = 256;
    options.checkpoint_capacity = kHistories + kFrontiers + 3;
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = FrontierParkingTextServiceTest::ServiceOptions();
    options.session_cache_capacity = kHistories;
    return options;
  }
};

TEST_F(RoomyFrontierParkingTextServiceTest,
       WithoutPressureNothingIsSnapshottedOrParked) {
  Start();
  SendPrompts();
  ExpectReturnsShareTheirFrontiers();
  EXPECT_EQ(ParkedCount(), 0u);
  EXPECT_EQ(ParkedBytes(), 0u);
  EXPECT_EQ(SpillFileCount(), 0u);
}

class OtherPrefixParkingTextServiceTest
    : public SmallCacheParkingTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = SmallCacheParkingTextServiceTest::ModelOptions();
    if (restarted_) {
      options.spill.prefix = IREE_SV("other");
    }
    return options;
  }

  bool restarted_ = false;
};

TEST_F(OtherPrefixParkingTextServiceTest,
       AnotherPrefixNeitherRecoversNorRemovesTheFiles) {
  Start();
  FillPool();
  const uint64_t parked = ParkedCount();
  ASSERT_GT(parked, 0u);
  restarted_ = true;
  ASSERT_NO_FATAL_FAILURE(Restart());
  EXPECT_EQ(ParkedCount(), 0u);
  EXPECT_EQ(SpillFileCount(), kSessions);
}

TEST_F(SmallCacheParkingTextServiceTest,
       ARingShardReleasesWhatAPreviousProcessParkedInsteadOfAdoptingIt) {
  Start();
  const auto replies = FillPool();
  ASSERT_GT(ParkedCount(), 0u);
  ASSERT_NO_FATAL_FAILURE(Restart());
  ASSERT_EQ(SpillFileCount(), kSessions);
  loom_serve_text_parked_list_t parked;
  loom_serve_text_parked_list_initialize(iree_allocator_system(), &parked);
  IREE_ASSERT_OK(loom_serve_text_parked_recover(&parked, model_,
                                                /*adopt=*/false));
  EXPECT_EQ(parked.count, 0u);
  EXPECT_EQ(SpillFileCount(), 0u);
  loom_serve_text_parked_list_deinitialize(&parked, nullptr, /*persist=*/false);
  Start();
  for (size_t i = 0; i < replies.size(); ++i) {
    EXPECT_EQ(Content(SecondTurn(i, replies[i])),
              Oracle::Complete("abxa" + replies[i] + "#b", 2));
  }
}

// One shard of a two-card ring whose peer exists only as the decisions it
// records, so a test can stand in for it.
class FakeRing {
 public:
  FakeRing() { loom_serve_text_ring_decisions_initialize(&decisions_); }
  ~FakeRing() { loom_serve_text_ring_decisions_deinitialize(&decisions_); }

  loom_serve_text_shard_t Shard() { return {this, &kVtable, 0, 2}; }

  // Records a park the peer decided for a request of its own.
  void PeerParks(const char* name) {
    loom_serve_text_shard_decision_t proposal = {};
    std::strcpy(proposal.names[proposal.value++], name);
    loom_serve_text_shard_decision_t decision = {};
    IREE_CHECK_OK(loom_serve_text_ring_decisions_decide(
        &decisions_, 2, 1u << 20 | ++peer_sequence_, 0, 1, &proposal,
        &decision));
  }

  bool Unread() {
    return loom_serve_text_ring_decisions_catch_up(&decisions_, 0, nullptr, 0,
                                                   nullptr);
  }

  bool failed() const { return failed_; }
  iree_status_code_t failed_code() const { return failed_code_; }
  bool claimed_with_unread_parks() const { return claimed_with_unread_; }

 private:
  static FakeRing* Self(void* self) { return static_cast<FakeRing*>(self); }

  static uint64_t Mint(void* self) {
    std::lock_guard<std::mutex> lock(Self(self)->mutex_);
    return ++Self(self)->sequence_;
  }
  static iree_status_t Mirror(void*, iree_host_size_t, uint64_t,
                              iree_string_view_t, iree_string_view_t,
                              iree_string_view_t) {
    return iree_ok_status();
  }
  static iree_status_t Check(void*, iree_host_size_t, iree_string_view_t,
                             iree_string_view_t) {
    return iree_ok_status();
  }
  static iree_status_t ClaimRow(void* self, uint64_t sequence, iree_host_size_t,
                                iree_host_size_t candidate,
                                iree_host_size_t row_count,
                                iree_host_size_t* out_row) {
    FakeRing* ring = Self(self);
    std::lock_guard<std::mutex> lock(ring->mutex_);
    ring->claimed_with_unread_ |= ring->Unread();
    auto found = ring->claims_.find(sequence);
    if (found != ring->claims_.end()) {
      *out_row = found->second;
      return iree_ok_status();
    }
    auto taken = [&](iree_host_size_t row) {
      for (const auto& claim : ring->claims_) {
        if (claim.second == row) {
          return true;
        }
      }
      return false;
    };
    *out_row = LOOM_SERVE_TEXT_SHARD_ROW_NONE;
    if (candidate != LOOM_SERVE_TEXT_SHARD_ROW_NONE && !taken(candidate)) {
      *out_row = candidate;
    }
    for (iree_host_size_t row = 0;
         *out_row == LOOM_SERVE_TEXT_SHARD_ROW_NONE && row < row_count; ++row) {
      if (!taken(row)) {
        *out_row = row;
      }
    }
    if (*out_row != LOOM_SERVE_TEXT_SHARD_ROW_NONE) {
      ring->claims_[sequence] = *out_row;
    }
    return iree_ok_status();
  }
  static void ReleaseRow(void* self, uint64_t sequence, iree_host_size_t) {
    std::lock_guard<std::mutex> lock(Self(self)->mutex_);
    Self(self)->claims_.erase(sequence);
  }
  static uint64_t PlacedRows(void*, iree_host_size_t, uint64_t, uint64_t ready,
                             const uint64_t*) {
    return ready;
  }
  static iree_status_t Decide(void* self, uint64_t sequence, uint32_t step,
                              iree_host_size_t shard_index,
                              const loom_serve_text_shard_decision_t* proposal,
                              loom_serve_text_shard_decision_t* out_decision) {
    FakeRing* ring = Self(self);
    IREE_RETURN_IF_ERROR(loom_serve_text_ring_decisions_decide(
        &ring->decisions_, 2, sequence, step, shard_index, proposal,
        out_decision));
    loom_serve_text_shard_decision_t ignored;
    if (step == LOOM_SERVE_TEXT_SHARD_START_STEP && proposal->value) {
      // The peer starts every request where this shard does.
      const loom_serve_text_shard_decision_t none = {};
      IREE_RETURN_IF_ERROR(loom_serve_text_ring_decisions_decide(
          &ring->decisions_, 2, sequence, step, 1, &none, &ignored));
      IREE_RETURN_IF_ERROR(loom_serve_text_ring_decisions_decide(
          &ring->decisions_, 2, sequence, step + 1, 1, proposal, &ignored));
    }
    while (loom_serve_text_ring_decisions_catch_up(&ring->decisions_, 1,
                                                   nullptr, 0, &ignored)) {
    }
    return iree_ok_status();
  }
  static bool CatchUp(void* self, iree_host_size_t shard_index,
                      const uint64_t* held, iree_host_size_t held_count,
                      loom_serve_text_shard_decision_t* out_decision) {
    return loom_serve_text_ring_decisions_catch_up(
        &Self(self)->decisions_, shard_index, held, held_count, out_decision);
  }
  static void Fail(void* self, iree_host_size_t, iree_status_code_t code) {
    FakeRing* ring = Self(self);
    if (!ring->failed_) {
      ring->failed_ = true;
      ring->failed_code_ = code;
    }
  }
  static bool Failed(void* self, iree_host_size_t* out_shard_index,
                     iree_status_code_t* out_code) {
    *out_shard_index = 0;
    *out_code = Self(self)->failed_code_;
    return Self(self)->failed_;
  }
  static void Cancel(void*, uint64_t) {}
  static void Reject(void*, uint64_t, iree_status_code_t, iree_string_view_t) {}
  static bool Cancelled(void*, uint64_t, uint64_t* out_submission) {
    *out_submission = 0;
    return false;
  }
  static bool Rejection(void*, uint64_t, iree_status_code_t* out_code,
                        char* out_message) {
    *out_code = IREE_STATUS_OK;
    out_message[0] = 0;
    return false;
  }
  static bool Submitted(void*, iree_host_size_t, uint64_t, uint64_t) {
    return true;
  }

  static constexpr loom_serve_text_shard_vtable_t kVtable = {
      .mint = Mint,
      .mirror = Mirror,
      .check = Check,
      .claim_row = ClaimRow,
      .release_row = ReleaseRow,
      .placed_rows = PlacedRows,
      .decide = Decide,
      .catch_up = CatchUp,
      .fail = Fail,
      .failed = Failed,
      .cancel = Cancel,
      .reject = Reject,
      .cancelled = Cancelled,
      .rejection = Rejection,
      .submitted = Submitted,
  };

  std::mutex mutex_;
  loom_serve_text_ring_decisions_t decisions_;
  uint64_t sequence_ = 0;
  uint64_t peer_sequence_ = 0;
  std::map<uint64_t, iree_host_size_t> claims_;
  bool claimed_with_unread_ = false;
  bool failed_ = false;
  iree_status_code_t failed_code_ = IREE_STATUS_OK;
};

class RingedParkingTextServiceTest : public ParkingTextServiceTest {
 protected:
  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = ParkingTextServiceTest::ServiceOptions();
    options.shard = ring_->Shard();
    return options;
  }

  std::unique_ptr<FakeRing> ring_ = std::make_unique<FakeRing>();
};

TEST_F(RingedParkingTextServiceTest,
       APeerParkIsAppliedBeforeTheNextAdmissionAndWakesIntact) {
  Start();
  std::vector<std::string> replies;
  for (size_t i = 0; i < 3; ++i) {
    replies.push_back(FirstTurn(i));
    ASSERT_EQ(replies.back(), Oracle::Complete("abxa", 2));
  }
  ASSERT_EQ(ParkedCount(), 0u);
  ring_->PeerParks("s-0");
  EXPECT_EQ(Content(SecondTurn(1, replies[1])),
            Oracle::Complete("abxa" + replies[1] + "#b", 2));
  EXPECT_FALSE(ring_->Unread());
  EXPECT_FALSE(ring_->claimed_with_unread_parks());
  EXPECT_EQ(ParkedCount(), 1u);
  const auto response = SecondTurn(0, replies[0]);
  EXPECT_EQ(Content(response), Oracle::Complete("abxa" + replies[0] + "#b", 2));
  EXPECT_NE(response.find(R"("cached_tokens":5})"), std::string::npos)
      << response;
  EXPECT_FALSE(ring_->failed());
}

TEST_F(RingedParkingTextServiceTest,
       APeerParkThisShardCannotFollowFailsTheRingInsteadOfDiverging) {
  Start();
  ASSERT_EQ(FirstTurn(0), Oracle::Complete("abxa", 2));
  ring_->PeerParks("s-missing");
  const int client =
      Send(Request(Message("user", "abxa"), 2), "X-Loom-Session: s-1\r\n");
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INTERNAL, http_.Join());
  EXPECT_EQ(close(client), 0);
  EXPECT_TRUE(ring_->failed());
  EXPECT_EQ(ring_->failed_code(), IREE_STATUS_INTERNAL);
}

// Untagged agent turns leave their histories idle in their rows, holding the
// room a new prompt needs.
class UnnamedRowsParkingTextServiceTest : public ParkingTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = ParkingTextServiceTest::ModelOptions();
    options.row_count = 4;
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = ParkingTextServiceTest::ServiceOptions();
    options.row_count = 4;
    options.session_cache_capacity = 2;
    return options;
  }

  // A prompt of |length| whose completion runs past one token.
  static std::string TruncatedPrompt(size_t length, size_t seed) {
    for (size_t attempt = seed;; ++attempt) {
      std::string prompt;
      for (size_t i = 0; i < length; ++i) {
        prompt.push_back(
            "abx"[((attempt + 1) * 2654435761u + i * 40503u) / 7 % 3]);
      }
      if (Oracle::Complete(prompt, 2).size() == 2) {
        return prompt;
      }
    }
  }
};

TEST_F(UnnamedRowsParkingTextServiceTest,
       IdleUnnamedHistoriesMoveToHostMemoryForANewPrompt) {
  Start();
  std::vector<std::string> prompts;
  std::vector<std::string> replies;
  for (size_t i = 0; i < 3; ++i) {
    prompts.push_back(TruncatedPrompt(12, 3 * i + 1));
    replies.push_back(
        Content(Read(Send(Request(Message("user", prompts.back()), 1)))));
    ASSERT_EQ(replies.back(), Oracle::Complete(prompts.back(), 1));
  }
  const std::string fresh = TruncatedPrompt(24, 100);
  EXPECT_EQ(Content(Read(Send(Request(Message("user", fresh), 1)))),
            Oracle::Complete(fresh, 1));
  EXPECT_GT(ParkedCount(), 0u);
  for (size_t i = 0; i < prompts.size(); ++i) {
    const auto response = Read(Send(Request(
        Message("user", prompts[i]) + "," + Message("assistant", replies[i]) +
            "," + Message("user", "b"),
        1)));
    EXPECT_EQ(Content(response),
              Oracle::Complete(prompts[i] + replies[i] + "#b", 1))
        << response;
    EXPECT_EQ(response.find(R"("cached_tokens":0})"), std::string::npos)
        << "conversation " << i << ": " << response;
  }
}

// Both shards of a two-card ring, each a whole service over its own model,
// agreeing the way the production ring does: one row per request, entry into
// packets on the previous pass's intersection, park decisions every shard can
// follow, and cancellation at an agreed submission.
class TwoShardRing {
 public:
  static constexpr iree_host_size_t kNone = IREE_HOST_SIZE_MAX;

  TwoShardRing() { loom_serve_text_ring_decisions_initialize(&decisions_); }
  ~TwoShardRing() { loom_serve_text_ring_decisions_deinitialize(&decisions_); }

  loom_serve_text_shard_t Shard(iree_host_size_t index) {
    return {this, &kVtable, index, 2};
  }

  void Attach(iree_host_size_t index, loom_serve_text_service_t* service) {
    std::lock_guard<std::mutex> lock(mutex_);
    services_[index] = service;
    if (!services_[0] && !services_[1]) {
      loom_serve_text_ring_decisions_clear(&decisions_);
    }
  }

  iree_host_size_t failed_shard() {
    std::lock_guard<std::mutex> lock(mutex_);
    return failed_shard_;
  }

  void SuspendOnlyInStep() { in_step_ = true; }

  size_t suspensions() {
    std::lock_guard<std::mutex> lock(mutex_);
    return suspensions_made_;
  }
  size_t resumes(size_t shard) {
    std::lock_guard<std::mutex> lock(mutex_);
    return resumes_[shard];
  }

  size_t live_suspensions() {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t count = 0;
    for (const auto& entry : suspensions_.entries) {
      count += entry.sequence != 0;
    }
    return count;
  }

  iree_host_size_t LiveDecisions() {
    return loom_serve_text_ring_decisions_live(&decisions_);
  }

  // Has shard 0 record, at its next pass, a park of |name| for a request of
  // its own that shard 1 never held.
  void PeerParksLater(const char* name) {
    std::lock_guard<std::mutex> lock(mutex_);
    peer_park_ = name;
  }

  // Waits for the request after |minted| to enter the ring, then cancels it
  // the way a lost client does.
  void CancelNext(uint64_t minted) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (Minted() == minted && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    Cancel(this, minted + 1);
  }

  uint64_t Minted() {
    std::lock_guard<std::mutex> lock(mutex_);
    return sequence_;
  }

  // Holds the next |count| mirrored requests back from the peer and then hands
  // them over together, so the peer queues them only after the origin has
  // begun admitting them.
  void HoldMirrors(size_t count) {
    std::lock_guard<std::mutex> lock(mutex_);
    held_count_ = count;
  }

 private:
  struct Claim {
    iree_host_size_t row;
    uint64_t holders;
  };
  struct Cancellation {
    uint64_t submission;
    uint64_t released;
    iree_status_code_t code = IREE_STATUS_OK;
    std::string message;
  };

  static TwoShardRing* Self(void* self) {
    return static_cast<TwoShardRing*>(self);
  }

  loom_serve_text_service_t* Peer(iree_host_size_t origin) {
    std::lock_guard<std::mutex> lock(mutex_);
    return services_[1 - origin];
  }

  static uint64_t Mint(void* self) {
    std::lock_guard<std::mutex> lock(Self(self)->mutex_);
    return ++Self(self)->sequence_;
  }
  static iree_status_t Check(void* self, iree_host_size_t origin,
                             iree_string_view_t name,
                             iree_string_view_t checkpoint) {
    loom_serve_text_service_t* peer = Self(self)->Peer(origin);
    if (!peer) {
      return iree_make_status(IREE_STATUS_UNAVAILABLE, "peer shard detached");
    }
    return loom_serve_text_service_check_mirror(peer, name, checkpoint);
  }
  struct HeldMirror {
    iree_host_size_t origin;
    uint64_t sequence;
    std::string body, name, checkpoint;
  };
  static iree_status_t Mirror(void* self, iree_host_size_t origin,
                              uint64_t sequence, iree_string_view_t body,
                              iree_string_view_t name,
                              iree_string_view_t checkpoint) {
    IREE_RETURN_IF_ERROR(Check(self, origin, name, checkpoint));
    TwoShardRing* ring = Self(self);
    std::vector<HeldMirror> release;
    {
      std::lock_guard<std::mutex> lock(ring->mutex_);
      if (ring->held_count_) {
        ring->held_mirrors_.push_back(
            {origin, sequence, std::string(body.data, body.size),
             std::string(name.data, name.size),
             std::string(checkpoint.data, checkpoint.size)});
        if (ring->held_mirrors_.size() < ring->held_count_) {
          return iree_ok_status();
        }
        release.swap(ring->held_mirrors_);
        ring->held_count_ = 0;
      }
    }
    if (release.empty()) {
      return loom_serve_text_service_try_open_mirror(
          ring->Peer(origin), sequence, body, name, checkpoint);
    }
    for (const HeldMirror& held : release) {
      IREE_EXPECT_OK(loom_serve_text_service_try_open_mirror(
          ring->Peer(held.origin), held.sequence,
          iree_make_string_view(held.body.data(), held.body.size()),
          iree_make_string_view(held.name.data(), held.name.size()),
          iree_make_string_view(held.checkpoint.data(),
                                held.checkpoint.size())));
    }
    return iree_ok_status();
  }
  static iree_status_t OpenCheckpoint(
      void*, iree_host_size_t,
      const struct loom_serve_text_checkpoint_request_t*,
      struct loom_serve_text_checkpoint_control_t** out_control) {
    *out_control = nullptr;
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED);
  }
  static iree_status_t ClaimRow(void* self, uint64_t sequence,
                                iree_host_size_t shard_index,
                                iree_host_size_t candidate,
                                iree_host_size_t row_count,
                                iree_host_size_t* out_row) {
    TwoShardRing* ring = Self(self);
    std::lock_guard<std::mutex> lock(ring->mutex_);
    *out_row = LOOM_SERVE_TEXT_SHARD_ROW_NONE;
    auto found = ring->claims_.find(sequence);
    if (found != ring->claims_.end()) {
      found->second.holders |= UINT64_C(1) << shard_index;
      *out_row = found->second.row;
      return iree_ok_status();
    }
    if (candidate == LOOM_SERVE_TEXT_SHARD_ROW_NONE) {
      return iree_ok_status();
    }
    auto taken = [&](iree_host_size_t row) {
      for (const auto& claim : ring->claims_) {
        if (claim.second.row == row) {
          return true;
        }
      }
      return false;
    };
    iree_host_size_t row = candidate;
    for (iree_host_size_t i = 0; taken(row) && i <= row_count; ++i) {
      row = i < row_count ? i : LOOM_SERVE_TEXT_SHARD_ROW_NONE;
    }
    if (row != LOOM_SERVE_TEXT_SHARD_ROW_NONE) {
      ring->claims_[sequence] = {row, UINT64_C(1) << shard_index};
      *out_row = row;
    }
    return iree_ok_status();
  }
  static void ReleaseRow(void* self, uint64_t sequence,
                         iree_host_size_t shard_index) {
    TwoShardRing* ring = Self(self);
    std::lock_guard<std::mutex> lock(ring->mutex_);
    const uint64_t bit = UINT64_C(1) << shard_index;
    auto cancelled = ring->cancels_.find(sequence);
    if (cancelled != ring->cancels_.end() &&
        (cancelled->second.released |= bit) == 3) {
      ring->cancels_.erase(cancelled);
    }
    loom_serve_text_ring_suspensions_settle(&ring->suspensions_, sequence,
                                            shard_index, 3);
    auto found = ring->claims_.find(sequence);
    if (found != ring->claims_.end() && !(found->second.holders &= ~bit)) {
      ring->claims_.erase(found);
    }
  }
  static uint64_t PlacedRows(void* self, iree_host_size_t shard_index,
                             uint64_t submission, uint64_t ready,
                             const uint64_t* occupants) {
    TwoShardRing* ring = Self(self);
    std::lock_guard<std::mutex> lock(ring->mutex_);
    if (!ring->peer_park_.empty() && shard_index == 0) {
      loom_serve_text_shard_decision_t proposal = {};
      std::strcpy(proposal.names[proposal.value++], ring->peer_park_.c_str());
      loom_serve_text_shard_decision_t decision = {};
      IREE_CHECK_OK(loom_serve_text_ring_decisions_decide(
          &ring->decisions_, 2, UINT64_C(1) << 40, 0, 0, &proposal, &decision));
      ring->peer_park_.clear();
    }
    return loom_serve_text_ring_plans_placed(&ring->plans_, 2, shard_index,
                                             submission, ready, occupants);
  }
  static iree_status_t Decide(void* self, uint64_t sequence, uint32_t step,
                              iree_host_size_t shard_index,
                              const loom_serve_text_shard_decision_t* proposal,
                              loom_serve_text_shard_decision_t* out_decision) {
    return loom_serve_text_ring_decisions_decide(&Self(self)->decisions_, 2,
                                                 sequence, step, shard_index,
                                                 proposal, out_decision);
  }
  static bool CatchUp(void* self, iree_host_size_t shard_index,
                      const uint64_t* held, iree_host_size_t held_count,
                      loom_serve_text_shard_decision_t* out_decision) {
    return loom_serve_text_ring_decisions_catch_up(
        &Self(self)->decisions_, shard_index, held, held_count, out_decision);
  }
  static void Fail(void* self, iree_host_size_t shard_index,
                   iree_status_code_t) {
    TwoShardRing* ring = Self(self);
    std::lock_guard<std::mutex> lock(ring->mutex_);
    if (ring->failed_shard_ == kNone) {
      ring->failed_shard_ = shard_index;
    }
  }
  static bool Failed(void* self, iree_host_size_t* out_shard_index,
                     iree_status_code_t* out_code) {
    TwoShardRing* ring = Self(self);
    std::lock_guard<std::mutex> lock(ring->mutex_);
    *out_shard_index = ring->failed_shard_;
    *out_code = IREE_STATUS_INTERNAL;
    return ring->failed_shard_ != kNone;
  }
  static void Cancel(void* self, uint64_t sequence) {
    TwoShardRing* ring = Self(self);
    std::lock_guard<std::mutex> lock(ring->mutex_);
    if (!ring->cancels_.count(sequence)) {
      ring->cancels_[sequence] = {
          std::max(ring->submitted_[0], ring->submitted_[1]) + 2,
          0,
          IREE_STATUS_OK,
          {}};
    }
  }
  static void Reject(void* self, uint64_t sequence, iree_status_code_t code,
                     iree_string_view_t message) {
    TwoShardRing* ring = Self(self);
    std::lock_guard<std::mutex> lock(ring->mutex_);
    Cancellation& cancellation = ring->cancels_[sequence];
    cancellation.submission = 0;
    if (code && !cancellation.code) {
      cancellation.code = code;
      cancellation.message.assign(message.data, message.size);
    }
  }
  static bool Rejection(void* self, uint64_t sequence,
                        iree_status_code_t* out_code, char* out_message) {
    TwoShardRing* ring = Self(self);
    std::lock_guard<std::mutex> lock(ring->mutex_);
    auto found = ring->cancels_.find(sequence);
    *out_code =
        found == ring->cancels_.end() ? IREE_STATUS_OK : found->second.code;
    snprintf(out_message, LOOM_SERVE_TEXT_SHARD_REASON_CAPACITY, "%s",
             *out_code ? found->second.message.c_str() : "");
    return *out_code != IREE_STATUS_OK;
  }
  static bool Cancelled(void* self, uint64_t sequence,
                        uint64_t* out_submission) {
    TwoShardRing* ring = Self(self);
    std::lock_guard<std::mutex> lock(ring->mutex_);
    auto found = ring->cancels_.find(sequence);
    *out_submission =
        found == ring->cancels_.end() ? 0 : found->second.submission;
    return found != ring->cancels_.end();
  }
  static bool MayPlan(void* self, iree_host_size_t shard_index,
                      uint64_t submission) {
    TwoShardRing* ring = Self(self);
    std::lock_guard<std::mutex> lock(ring->mutex_);
    return ring->submitted_[1 - shard_index] + 1 >= submission;
  }
  static bool Submitted(void* self, iree_host_size_t shard_index,
                        uint64_t count, uint64_t plan) {
    TwoShardRing* ring = Self(self);
    std::lock_guard<std::mutex> lock(ring->mutex_);
    ring->submitted_[shard_index] = count;
    iree_host_size_t peer = shard_index;
    const bool agreed = loom_serve_text_ring_plans_submitted(
        &ring->plans_, shard_index, count, plan, &peer);
    if (!agreed && ring->failed_shard_ == kNone) {
      ring->failed_shard_ = shard_index;
    }
    return agreed;
  }
  static void Suspend(void* self, uint64_t sequence, uint64_t beneficiary,
                      iree_host_size_t shard_index) {
    TwoShardRing* ring = Self(self);
    std::lock_guard<std::mutex> lock(ring->mutex_);
    auto found = ring->claims_.find(sequence);
    const uint64_t held =
        found == ring->claims_.end() ? 0 : found->second.holders;
    bool live = false;
    for (const auto& entry : ring->suspensions_.entries) {
      live |= entry.sequence == sequence;
    }
    if (!live && ring->in_step_ && !ring->InStepUntilSuspended(sequence)) {
      return;
    }
    ring->suspensions_made_ += held && !live;
    if (!loom_serve_text_ring_suspensions_suspend(
            &ring->suspensions_, sequence, beneficiary,
            std::max(ring->submitted_[0], ring->submitted_[1]), held) &&
        ring->failed_shard_ == kNone) {
      ring->failed_shard_ = shard_index;
    }
  }
  static bool Suspended(void* self, uint64_t sequence,
                        iree_host_size_t shard_index, uint64_t* out_submission,
                        uint64_t* out_beneficiary) {
    TwoShardRing* ring = Self(self);
    std::lock_guard<std::mutex> lock(ring->mutex_);
    return loom_serve_text_ring_suspensions_lookup(
        &ring->suspensions_, sequence, shard_index, out_submission,
        out_beneficiary);
  }
  static void Resumed(void* self, uint64_t sequence,
                      iree_host_size_t shard_index) {
    TwoShardRing* ring = Self(self);
    std::lock_guard<std::mutex> lock(ring->mutex_);
    ++ring->resumes_[shard_index];
    loom_serve_text_ring_suspensions_settle(&ring->suspensions_, sequence,
                                            shard_index, 3);
  }

  // Nothing holds these shards' packets in step, as the peer reduce does on
  // real cards, so one shard can finish a request before it reaches the
  // submission a suspension starts at while the other suspends it. Records
  // only suspensions of a request still in prefill on every shard until then;
  // a refused one suspends nothing anywhere.
  bool InStepUntilSuspended(uint64_t sequence) {
    const uint64_t first = std::max(submitted_[0], submitted_[1]) + 2;
    for (size_t shard = 0; shard < 2; ++shard) {
      const loom_serve_text_service_t* service = services_[shard];
      bool running = false;
      for (iree_host_size_t i = 0; service && i < service->row_count; ++i) {
        const loom_serve_text_session_t* session = service->sessions[i];
        if (!session->request.consumer.self ||
            session->request.ring_sequence != sequence) {
          continue;
        }
        const size_t left =
            session->request.phase == LOOM_SERVE_TEXT_REQUEST_PREFILL
                ? session->request.input.count - session->request.input.offset
                : 0;
        if (left <=
            service->scheduling.chunk_size * (first - submitted_[shard])) {
          return false;
        }
        running = true;
      }
      if (!running) {
        return false;
      }
    }
    return true;
  }

  static constexpr loom_serve_text_shard_vtable_t kVtable = {
      .mint = Mint,
      .mirror = Mirror,
      .check = Check,
      .open_checkpoint = OpenCheckpoint,
      .claim_row = ClaimRow,
      .release_row = ReleaseRow,
      .placed_rows = PlacedRows,
      .may_plan = MayPlan,
      .decide = Decide,
      .catch_up = CatchUp,
      .fail = Fail,
      .failed = Failed,
      .cancel = Cancel,
      .reject = Reject,
      .cancelled = Cancelled,
      .rejection = Rejection,
      .submitted = Submitted,
      .suspend = Suspend,
      .suspended = Suspended,
      .resumed = Resumed,
  };

  std::mutex mutex_;
  loom_serve_text_service_t* services_[2] = {};
  loom_serve_text_ring_decisions_t decisions_;
  uint64_t sequence_ = 0;
  std::map<uint64_t, Claim> claims_;
  std::map<uint64_t, Cancellation> cancels_;
  loom_serve_text_ring_plans_t plans_ = {};
  uint64_t submitted_[2] = {};
  loom_serve_text_ring_suspensions_t suspensions_ = {};
  size_t suspensions_made_ = 0;
  bool in_step_ = false;
  size_t resumes_[2] = {};
  std::string peer_park_;
  size_t held_count_ = 0;
  std::vector<HeldMirror> held_mirrors_;
  iree_host_size_t failed_shard_ = kNone;
};

// Untagged agent conversations on a two-card ring whose cards each run the
// whole model, so every history, frontier and reservation is visible per card.
class RingedPairParkingTextServiceTest : public ParkingTextServiceTest {
 protected:
  static constexpr const char* kShards[2] = {"fixture-text",
                                             "fixture-text-shard1"};
  // Characters of the longest prompt an empty pool admits.
  static constexpr size_t kLongPrompt = 30;

  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(ParkingTextServiceTest::SetUp());
    auto options = PeerModelOptions();
    IREE_ASSERT_OK(loom_serve_text_model_allocate(
        device_, storage_owner_, &options, host_allocator_, &peer_model_));
  }

  void TearDown() override {
    if (http_.joinable()) {
      loom_serve_http_server_request_stop(server_);
      IREE_EXPECT_OK(http_.Join());
    }
    IREE_EXPECT_OK(loom_serve_text_model_free(peer_model_));
    ParkingTextServiceTest::TearDown();
  }

  loom_serve_text_options_t ModelOptions() const override {
    auto options = ParkingTextServiceTest::ModelOptions();
    options.row_count = 4;
    options.checkpoint_capacity = 10;
    return options;
  }

  virtual loom_serve_text_options_t PeerModelOptions() const {
    auto options = ModelOptions();
    options.spill.prefix = IREE_SV("fixture-text-shard1");
    options.spill.identity = 2;
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = ParkingTextServiceTest::ServiceOptions();
    options.row_count = 4;
    options.max_sessions = 4;
    options.session_cache_capacity = 2;
    options.prefix_cache_capacity = 2;
    return options;
  }

  virtual loom_serve_text_service_options_t ShardServiceOptions(
      size_t shard) const {
    return ServiceOptions();
  }

  void StartPair() {
    http_.Start([this] {
      loom_serve_text_model_t* models[2] = {model_, peer_model_};
      loom_serve_text_service_t* services[2] = {};
      loom_serve_service_t interfaces[2];
      iree_status_t status = iree_ok_status();
      for (iree_host_size_t i = 0; i < 2 && iree_status_is_ok(status); ++i) {
        auto options = ShardServiceOptions(i);
        options.name = iree_make_cstring_view(kShards[i]);
        options.schedule_mode = LOOM_SERVICE_TEXT_SCHEDULE_PACKED;
        options.shard = ring_.Shard(i);
        status = loom_serve_text_service_allocate(
            models[i], &options, nullptr, host_allocator_, &services[i]);
        if (iree_status_is_ok(status)) {
          interfaces[i] = loom_serve_text_service_interface(services[i]);
          streams_[i].store(interfaces[i].telemetry.stream);
        }
      }
      if (iree_status_is_ok(status)) {
        ring_.Attach(0, services[0]);
        ring_.Attach(1, services[1]);
        loom_serve_registry_t* registry = nullptr;
        status = loom_serve_registry_allocate(2, interfaces, 0, {},
                                              host_allocator_, &registry);
        if (iree_status_is_ok(status)) {
          status = loom_serve_router_run(
              loom_runtime_host_executor(host_), server_, registry,
              {
                  .request_quota = 8,
                  .holding_capacity =
                      loom_serve_http_server_connection_capacity(server_) / 2,
                  .resources = {.device_group = group_},
              },
              host_allocator_);
        }
        status = iree_status_join(status, loom_serve_registry_free(registry));
      }
      ring_.Attach(0, nullptr);
      ring_.Attach(1, nullptr);
      streams_[0].store(nullptr);
      streams_[1].store(nullptr);
      for (auto* service : services) {
        if (service) {
          loom_serve_text_service_free(service, iree_status_code(status));
        }
      }
      return status;
    });
  }

  // One model's counter, or one field of its observations, from a /metrics
  // listing; -1 when absent.
  static int64_t Metric(const std::string& metrics, const std::string& name,
                        size_t shard, const std::string& field = "") {
    const std::string prefix = name + "{model=\"" + kShards[shard] + "\",";
    size_t begin = 0;
    while (begin < metrics.size()) {
      size_t end = metrics.find('\n', begin);
      if (end == std::string::npos) {
        end = metrics.size();
      }
      const std::string line = metrics.substr(begin, end - begin);
      begin = end + 1;
      if (line.rfind(prefix, 0) != 0 ||
          (!field.empty() &&
           line.find("field=\"" + field + "\"") == std::string::npos)) {
        continue;
      }
      return std::stoll(line.substr(line.rfind(' ') + 1));
    }
    return -1;
  }

  uint64_t ParkedCount(size_t shard) const {
    loom_runtime_snapshot_store_stats_t stats;
    loom_serve_text_model_spill_stats(shard ? peer_model_ : model_, &stats);
    return stats.ram_count + stats.disk_count;
  }

  // Waits until neither shard holds a request and both report the same pool,
  // then returns the listing.
  std::string IdleMetrics() {
    std::string metrics;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (;;) {
      metrics = Read(Send("", "", "/metrics", "GET"));
      bool settled = ParkedCount(0) == ParkedCount(1);
      for (size_t shard = 0; shard < 2; ++shard) {
        settled =
            settled &&
            Metric(metrics, "loom_serve_model_active_requests", shard) == 0 &&
            Metric(metrics, "loom_serve_model_queued_requests", shard) == 0;
      }
      for (const char* field : {"pool_resident", "pool_reserved"}) {
        settled = settled &&
                  Metric(metrics, "loom_serve_model_observation", 0, field) ==
                      Metric(metrics, "loom_serve_model_observation", 1, field);
      }
      if (settled || std::chrono::steady_clock::now() > deadline ||
          HasFatalFailure()) {
        return metrics;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  }

  // Every request ended the same way on both cards and both cards hold the
  // same histories, frontiers and pool. Epoch counts are not compared: this
  // ring exchanges no partials, so nothing holds its shards' epochs in step.
  void ExpectShardsAgree(const std::string& metrics) {
    for (size_t shard = 0; shard < 2; ++shard) {
      SCOPED_TRACE(kShards[shard]);
      EXPECT_EQ(Metric(metrics, "loom_serve_model_active_requests", shard), 0);
      EXPECT_EQ(Metric(metrics, "loom_serve_model_queued_requests", shard), 0);
      EXPECT_EQ(Metric(metrics, "loom_serve_model_failed_total", shard), 0);
    }
    for (const char* counter :
         {"loom_serve_model_requests_total", "loom_serve_model_completed_total",
          "loom_serve_model_input_tokens_total",
          "loom_serve_model_output_tokens_total"}) {
      EXPECT_EQ(Metric(metrics, counter, 0), Metric(metrics, counter, 1))
          << counter;
    }
    for (const char* field :
         {"pool_resident", "pool_reserved", "session_cache_endpoints",
          "prefix_cache_endpoints", "prefill_tokens"}) {
      const std::string name = std::string(field) == "prefill_tokens"
                                   ? "loom_serve_model_observation_total"
                                   : "loom_serve_model_observation";
      EXPECT_EQ(Metric(metrics, name, 0, field),
                Metric(metrics, name, 1, field))
          << field;
    }
    EXPECT_EQ(ParkedCount(0), ParkedCount(1));
    EXPECT_EQ(ring_.failed_shard(), TwoShardRing::kNone);
  }

  static std::string Prompt(size_t length, size_t seed) {
    std::string prompt;
    for (size_t i = 0; i < length; ++i) {
      prompt.push_back("abx"[((seed + 1) * 2654435761u + i * 40503u) / 7 % 3]);
    }
    return prompt;
  }

  TwoShardRing ring_;
  loom_serve_text_model_t* peer_model_ = nullptr;
  std::atomic<const loom_runtime_telemetry_stream_t*> streams_[2] = {};
};

TEST_F(RingedPairParkingTextServiceTest,
       UnnamedAgentTurnsUnderPressureLeaveBothCardsHoldingTheSameState) {
  StartPair();
  constexpr size_t kConversations = 6;
  constexpr size_t kTurns = 3;
  std::vector<std::string> messages, transcripts;
  for (size_t i = 0; i < kConversations; ++i) {
    transcripts.push_back(Prompt(6 + i, i));
    messages.push_back(Message("user", transcripts.back()));
  }
  for (size_t turn = 0; turn < kTurns; ++turn) {
    std::vector<int> clients;
    for (size_t i = 0; i < kConversations; ++i) {
      clients.push_back(Send(Request(messages[i], 2)));
    }
    for (size_t i = 0; i < kConversations; ++i) {
      const std::string reply = Content(Read(clients[i]));
      EXPECT_EQ(reply, Oracle::Complete(transcripts[i], 2))
          << "conversation " << i << " turn " << turn;
      messages[i] +=
          "," + Message("assistant", reply) + "," + Message("user", "b");
      transcripts[i] += reply + "#b";
    }
    SCOPED_TRACE("turn " + std::to_string(turn));
    ExpectShardsAgree(IdleMetrics());
    if (HasFailure()) {
      return;
    }
  }
  EXPECT_GT(ParkedCount(0), 0u);
}

// Where a card starts a request is settled with its peers without waiting on
// how far either card has got through its queue.
TEST_F(RingedPairParkingTextServiceTest,
       NewConversationsOneCardQueuesLateAreAllServed) {
  constexpr size_t kConversations = 16;
  ring_.HoldMirrors(kConversations);
  StartPair();
  std::vector<std::string> prompts;
  std::vector<int> clients;
  for (size_t i = 0; i < kConversations; ++i) {
    prompts.push_back(Prompt(5 + i % 8, 100 + i));
    clients.push_back(Send(Request(Message("user", prompts.back()), 2)));
  }
  for (size_t i = 0; i < kConversations; ++i) {
    const auto response = Read(clients[i]);
    EXPECT_EQ(response.find("HTTP/1.1 200"), 0u) << i << ": " << response;
    EXPECT_EQ(Content(response), Oracle::Complete(prompts[i], 2)) << i;
  }
  ExpectShardsAgree(IdleMetrics());
}

// Idle prefix frontiers hold pool pages a long new prompt needs; the ring
// parks them with the idle histories instead of refusing the prompt.
TEST_F(RingedPairParkingTextServiceTest,
       ALongPromptParksIdleFrontiersOnEveryCardAndIsServed) {
  StartPair();
  for (size_t i = 0; i < 4; ++i) {
    const std::string prompt = Prompt(10, 50 + i);
    EXPECT_EQ(Content(Read(Send(Request(Message("user", prompt), 2)))),
              Oracle::Complete(prompt, 2));
  }
  auto metrics = IdleMetrics();
  ExpectShardsAgree(metrics);
  ASSERT_GT(Metric(metrics, "loom_serve_model_observation", 0,
                   "prefix_cache_endpoints"),
            0);
  const std::string prompt = Prompt(kLongPrompt, 99);
  const auto response =
      Read(Send(Request(Message("user", prompt), 2)), /*allow_empty=*/true);
  EXPECT_EQ(Content(response), Oracle::Complete(prompt, 2)) << response;
  metrics = IdleMetrics();
  ExpectShardsAgree(metrics);
  EXPECT_GT(ParkedCount(0), 0u);
}

TEST_F(RingedPairParkingTextServiceTest,
       ALongTurnParksEveryOtherIdleHistoryAndIsServed) {
  StartPair();
  constexpr size_t kConversations = 6;
  std::vector<std::string> messages, transcripts;
  for (size_t i = 0; i < kConversations; ++i) {
    transcripts.push_back(Prompt(8, 200 + i));
    messages.push_back(Message("user", transcripts.back()));
  }
  for (size_t turn = 0; turn < 2; ++turn) {
    for (size_t i = 0; i < kConversations; ++i) {
      const auto response =
          Read(Send(Request(messages[i], 2)), /*allow_empty=*/true);
      ASSERT_EQ(response.find("HTTP/1.1 200"), 0u)
          << "conversation " << i << " turn " << turn << ": " << response;
      const std::string reply = Content(response);
      ASSERT_EQ(reply, Oracle::Complete(transcripts[i], 2));
      messages[i] +=
          "," + Message("assistant", reply) + "," + Message("user", "b");
      transcripts[i] += reply + "#b";
    }
  }
  ExpectShardsAgree(IdleMetrics());
  for (size_t i : {size_t{0}, kConversations - 1}) {
    SCOPED_TRACE("conversation " + std::to_string(i));
    const std::string turn = Prompt(kLongPrompt - transcripts[i].size(), 300);
    const auto response =
        Read(Send(Request(messages[i] + "," + Message("assistant", "a") + "," +
                              Message("user", turn),
                          2)),
             /*allow_empty=*/true);
    EXPECT_EQ(response.find("HTTP/1.1 200"), 0u) << response;
    ExpectShardsAgree(IdleMetrics());
  }
}

TEST_F(RingedPairParkingTextServiceTest,
       EveryRingDecisionIsReadAndFreedOnceTheRingIsAtRest) {
  StartPair();
  constexpr size_t kConversations = 6;
  constexpr size_t kTurns = 8;
  std::vector<std::string> messages, transcripts;
  size_t served = 0, refused = 0;
  for (size_t turn = 0; turn < kTurns; ++turn) {
    if (turn % 4 == 0) {
      messages.clear();
      transcripts.clear();
      for (size_t i = 0; i < kConversations; ++i) {
        transcripts.push_back(Prompt(5 + i % 4, 11 + i + turn));
        messages.push_back(Message("user", transcripts.back()));
      }
    }
    // A turn the ring rejects for capacity is asked again next turn.
    auto take = [&](size_t i, const std::string& response) {
      if (response.find("HTTP/1.1 200") != 0) {
        EXPECT_NE(response.find("\"error\":{\"message\":"), std::string::npos)
            << "conversation " << i << " turn " << turn << ": " << response;
        ++refused;
        return;
      }
      const std::string reply = Content(response);
      EXPECT_EQ(reply, Oracle::Complete(transcripts[i], 2))
          << "conversation " << i << " turn " << turn;
      messages[i] +=
          "," + Message("assistant", reply) + "," + Message("user", "b");
      transcripts[i] += reply + "#b";
      ++served;
    };
    std::vector<int> clients;
    for (size_t i = 0; i < kConversations; ++i) {
      if (turn % 2 && i % 2) {
        take(i, Read(Send(Request(messages[i], 2)), /*allow_empty=*/true));
        continue;
      }
      clients.push_back(Send(Request(messages[i], 2)));
    }
    const int rejected = Send(Request(Message("user", Prompt(60, turn)), 2));
    size_t next = 0;
    for (size_t i = 0; i < kConversations; ++i) {
      if (turn % 2 && i % 2) {
        continue;
      }
      take(i, Read(clients[next++], /*allow_empty=*/true));
    }
    EXPECT_NE(Read(rejected, /*allow_empty=*/true).find("HTTP/1.1 200"), 0u);
    const uint64_t minted = ring_.Minted();
    const int cancelled =
        Send(Request(Message("user", Prompt(9, 40 + turn)), 2));
    ring_.CancelNext(minted);
    Read(cancelled, /*allow_empty=*/true);
    SCOPED_TRACE("turn " + std::to_string(turn));
    // A shard catches up on its peers' rounds once it is idle. This ring does
    // not step its shards together, so a cancellation can land on them at
    // different points and their states are not compared here.
    IdleMetrics();
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (ring_.LiveDecisions() &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_EQ(ring_.LiveDecisions(), 0u);
    EXPECT_EQ(ring_.failed_shard(), TwoShardRing::kNone);
    if (HasFailure()) {
      return;
    }
  }
  EXPECT_GE(served, kConversations * kTurns / 4) << refused << " refused";
  EXPECT_GT(ParkedCount(0), 0u);
}

// The mirror's card has room the origin's lacks.
class LopsidedRingedPairParkingTextServiceTest
    : public RingedPairParkingTextServiceTest {
 protected:
  loom_serve_text_options_t PeerModelOptions() const override {
    auto options = RingedPairParkingTextServiceTest::PeerModelOptions();
    options.pool_capacity = 96;
    return options;
  }
};

TEST_F(LopsidedRingedPairParkingTextServiceTest,
       ARequestOneCardRejectsIsDroppedByEveryCard) {
  StartPair();
  const std::string prompt = Prompt(60, 7);
  const auto response = Read(Send(Request(Message("user", prompt), 2)));
  EXPECT_NE(response.find("HTTP/1.1 200"), 0u) << response;
  const auto metrics = IdleMetrics();
  for (size_t shard = 0; shard < 2; ++shard) {
    SCOPED_TRACE(kShards[shard]);
    EXPECT_EQ(Metric(metrics, "loom_serve_model_active_requests", shard), 0);
    EXPECT_EQ(Metric(metrics, "loom_serve_model_completed_total", shard), 0);
    EXPECT_EQ(
        Metric(metrics, "loom_serve_model_observation", shard, "pool_reserved"),
        0);
  }
  EXPECT_EQ(Metric(metrics, "loom_serve_model_rejected_total", 0), 1);
  EXPECT_EQ(ring_.failed_shard(), TwoShardRing::kNone);
  const std::string fits = Prompt(8, 3);
  EXPECT_EQ(Content(Read(Send(Request(Message("user", fits), 2)))),
            Oracle::Complete(fits, 2));
}

// The origin's card has room the mirror's lacks.
class MirrorRefusesRingedPairParkingTextServiceTest
    : public RingedPairParkingTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = RingedPairParkingTextServiceTest::ModelOptions();
    options.pool_capacity = 96;
    return options;
  }
  loom_serve_text_options_t PeerModelOptions() const override {
    auto options = RingedPairParkingTextServiceTest::PeerModelOptions();
    options.pool_capacity = 40;
    return options;
  }
};

TEST_F(MirrorRefusesRingedPairParkingTextServiceTest,
       ARequestThePeerRefusesGetsThePeersErrorResponse) {
  StartPair();
  const auto response = Read(Send(Request(Message("user", Prompt(60, 7)), 2)),
                             /*allow_empty=*/true);
  EXPECT_EQ(response.find("HTTP/1.1 400 Bad Request"), 0u) << response;
  EXPECT_NE(response.find("\"code\":\"OUT_OF_RANGE\""), std::string::npos)
      << response;
  EXPECT_NE(response.find("the shared pool holds 40;"), std::string::npos)
      << response;
  const auto metrics = IdleMetrics();
  EXPECT_EQ(Metric(metrics, "loom_serve_model_rejected_total", 1), 1);
  for (size_t shard = 0; shard < 2; ++shard) {
    SCOPED_TRACE(kShards[shard]);
    EXPECT_EQ(Metric(metrics, "loom_serve_model_active_requests", shard), 0);
    EXPECT_EQ(
        Metric(metrics, "loom_serve_model_observation", shard, "pool_reserved"),
        0);
  }
  EXPECT_EQ(ring_.failed_shard(), TwoShardRing::kNone);
  const std::string fits = Prompt(8, 3);
  EXPECT_EQ(Content(Read(Send(Request(Message("user", fits), 2)))),
            Oracle::Complete(fits, 2));
}

// Only the peer's card keeps prompt frontiers, so it alone can resume a prompt
// that extends one it served.
class OneCardFrontiersRingedPairParkingTextServiceTest
    : public RingedPairParkingTextServiceTest {
 protected:
  loom_serve_text_service_options_t ShardServiceOptions(
      size_t shard) const override {
    auto options = RingedPairParkingTextServiceTest::ShardServiceOptions(shard);
    if (shard == 0) {
      options.prefix_cache_capacity = 0;
    }
    return options;
  }
};

TEST_F(OneCardFrontiersRingedPairParkingTextServiceTest,
       AHistoryOnlyOneCardHoldsIsReplayedFromTheFirstTokenOnEveryCard) {
  StartPair();
  const std::string prompt = Prompt(20, 11);
  EXPECT_EQ(Content(Read(Send(Request(Message("user", prompt), 2)))),
            Oracle::Complete(prompt, 2));
  auto metrics = IdleMetrics();
  ASSERT_GT(Metric(metrics, "loom_serve_model_observation", 1,
                   "prefix_cache_endpoints"),
            0);
  const int64_t before = Metric(metrics, "loom_serve_model_observation_total",
                                0, "prefill_tokens");
  const std::string longer = prompt + "bb";
  const auto response = Read(Send(Request(Message("user", longer), 2)));
  EXPECT_EQ(response.find("HTTP/1.1 200"), 0u) << response;
  EXPECT_EQ(Content(response), Oracle::Complete(longer, 2));
  metrics = IdleMetrics();
  const int64_t replayed = Metric(metrics, "loom_serve_model_observation_total",
                                  0, "prefill_tokens");
  EXPECT_GT(replayed - before, 20);
  EXPECT_EQ(Metric(metrics, "loom_serve_model_observation_total", 1,
                   "prefill_tokens"),
            replayed);
  for (size_t shard = 0; shard < 2; ++shard) {
    SCOPED_TRACE(kShards[shard]);
    EXPECT_EQ(Metric(metrics, "loom_serve_model_active_requests", shard), 0);
    EXPECT_EQ(Metric(metrics, "loom_serve_model_completed_total", shard), 2);
    EXPECT_EQ(Metric(metrics, "loom_serve_model_failed_total", shard), 0);
  }
  EXPECT_EQ(ring_.failed_shard(), TwoShardRing::kNone);
}

TEST_F(RingedPairParkingTextServiceTest, StoppingLeavesNoParkedHistoryOnDisk) {
  StartPair();
  for (size_t i = 0; i < kSessions; ++i) {
    EXPECT_EQ(FirstTurn(i), Oracle::Complete("abxa", 2));
  }
  ExpectShardsAgree(IdleMetrics());
  ASSERT_GT(ParkedCount(0), 0u);
  EXPECT_EQ(SpillFileCount(), 0u);
  loom_serve_http_server_request_stop(server_);
  IREE_ASSERT_OK(http_.Join());
  EXPECT_EQ(SpillFileCount(), 0u);
}

class DiskRingedPairParkingTextServiceTest
    : public RingedPairParkingTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = RingedPairParkingTextServiceTest::ModelOptions();
    options.spill.ram_budget_bytes = 0;
    return options;
  }
};

TEST_F(DiskRingedPairParkingTextServiceTest,
       StoppingRemovesTheSpillFilesOfParkedHistories) {
  StartPair();
  for (size_t i = 0; i < kSessions; ++i) {
    EXPECT_EQ(FirstTurn(i), Oracle::Complete("abxa", 2));
  }
  ExpectShardsAgree(IdleMetrics());
  ASSERT_GT(ParkedCount(0), 0u);
  for (int i = 0; i < 500 && !SpillFileCount(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_GT(SpillFileCount(), 0u);
  loom_serve_http_server_request_stop(server_);
  IREE_ASSERT_OK(http_.Join());
  EXPECT_EQ(SpillFileCount(), 0u);
}

class DiskParkingTextServiceTest : public ParkingTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = ParkingTextServiceTest::ModelOptions();
    options.spill.ram_budget_bytes = 0;
    return options;
  }
};

TEST_F(DiskParkingTextServiceTest, ParkedHistoriesPastTheRamBudgetGoToDisk) {
  Start();
  const auto replies = FillPool();
  ASSERT_GT(ParkedBytes(), 0u);
  for (int i = 0; i < 500 && !SpillFileCount(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_GT(SpillFileCount(), 0u);
  ExpectEveryConversationRestored(replies);
}

class UnspilledParkingTextServiceTest : public ParkingTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = ParkingTextServiceTest::ModelOptions();
    options.spill = {};
    return options;
  }
};

TEST_F(UnspilledParkingTextServiceTest, WithoutASpillStoreNothingIsParked) {
  Start();
  FillPool();
  EXPECT_EQ(ParkedBytes(), 0u);
}

// Two rows over a pool that holds a long request beside a short one but not
// beside a second long one. A runs on a stalled client so it stays resident
// without finishing; C runs beside it until A has been in enough packets to be
// suspended; B then needs the room A holds.
class PreemptionTextServiceTest : public ParkingTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = ParkingTextServiceTest::ModelOptions();
    options.pool_capacity = 64;
    return options;
  }

  static constexpr size_t kLong = 36;
  static constexpr size_t kShort = 12;
  static constexpr size_t kSecond = 24;

  void WaitForRecord(const char* event) {
    for (int i = 0; i < 1000 && !CountRecords(event); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    ASSERT_GT(CountRecords(event), 0u)
        << "no " << event << " record\n"
        << Read(Send("", "X-Loom-Model: fixture-text\r\n", "/v1/requests",
                     "GET"))
        << "\n"
        << ModelStatus("fixture-text") << "\nparked " << ParkedCount();
  }

  // Starts A and runs C to completion beside it.
  void StartLongAndRunShort(loom_serve::testing::StalledHttpClient* a) {
    ASSERT_NO_FATAL_FAILURE(
        a->Send(server_, "/v1/chat/completions",
                Request(Message("user", "abxa"), kLong), "POST",
                "X-Loom-Session: long\r\nX-Loom-Model: fixture-text\r\n"));
    WaitModelState("fixture-text",
                   R"("phase":"idle","queued_requests":0,"active_requests":1)");
    EXPECT_EQ(Content(Read(Send(Request(Message("user", "ba"), kShort)))),
              Oracle::Complete("ba", kShort));
  }

  uint64_t Restores() const {
    loom_runtime_snapshot_store_stats_t stats;
    loom_serve_text_model_spill_stats(model_, &stats);
    return stats.restores;
  }

  void ExpectBothExact() {
    Start();
    loom_serve::testing::StalledHttpClient a;
    ASSERT_NO_FATAL_FAILURE(StartLongAndRunShort(&a));
    const int b = Send(Request(Message("user", "xab"), kSecond));
    ASSERT_NO_FATAL_FAILURE(WaitForRecord("row_suspend"));
    std::string a_response;
    std::thread reader([&] {
      a_response = a.Read();
      a.Close();
    });
    const std::string b_response = Read(b);
    reader.join();
    EXPECT_EQ(Content(b_response), Oracle::Complete("xab", kSecond));
    EXPECT_EQ(Content(a_response), Oracle::Complete("abxa", kLong));
    EXPECT_GT(CountRecords("row_resume"), 0u);
  }
};

TEST_F(PreemptionTextServiceTest,
       ARunningRequestIsSuspendedForAQueuedOneAndBothFinishExactly) {
  ExpectBothExact();
}

TEST_F(PreemptionTextServiceTest, ClosingASuspendedRequestFreesItsSnapshot) {
  Start();
  loom_serve::testing::StalledHttpClient a;
  ASSERT_NO_FATAL_FAILURE(StartLongAndRunShort(&a));
  // B stalls too, so it never runs long enough for A to take the room back.
  loom_serve::testing::StalledHttpClient b;
  ASSERT_NO_FATAL_FAILURE(b.Send(
      server_, "/v1/chat/completions", Request(Message("user", "xab"), kSecond),
      "POST", "X-Loom-Session: second\r\nX-Loom-Model: fixture-text\r\n"));
  ASSERT_NO_FATAL_FAILURE(WaitForRecord("row_suspend"));
  const uint64_t parked = ParkedCount();
  ASSERT_GT(parked, 0u);
  a.Close();
  for (int i = 0; i < 2000 && ParkedCount() != parked - 1; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_EQ(ParkedCount(), parked - 1);
  EXPECT_EQ(Content(b.Read()), Oracle::Complete("xab", kSecond));
  EXPECT_EQ(CountRecords("row_resume"), 0u);
}

class DiskPreemptionTextServiceTest : public PreemptionTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = PreemptionTextServiceTest::ModelOptions();
    options.spill.ram_budget_bytes = 0;
    return options;
  }
};

TEST_F(DiskPreemptionTextServiceTest, ASuspendedRequestResumesFromDisk) {
  Start();
  loom_serve::testing::StalledHttpClient a;
  ASSERT_NO_FATAL_FAILURE(StartLongAndRunShort(&a));
  // B stalls until A's snapshot has left host memory: a resume that finds the
  // write still queued keeps the snapshot and reads nothing back.
  loom_serve::testing::StalledHttpClient b;
  ASSERT_NO_FATAL_FAILURE(b.Send(
      server_, "/v1/chat/completions", Request(Message("user", "xab"), kSecond),
      "POST", "X-Loom-Session: second\r\nX-Loom-Model: fixture-text\r\n"));
  ASSERT_NO_FATAL_FAILURE(WaitForRecord("row_suspend"));
  loom_runtime_snapshot_store_stats_t stats = {};
  for (int i = 0; i < 2000; ++i) {
    loom_serve_text_model_spill_stats(model_, &stats);
    if (stats.disk_count && !stats.host_bytes) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ASSERT_GT(stats.disk_count, 0u);
  ASSERT_EQ(stats.host_bytes, 0u);
  std::string a_response;
  std::thread reader([&] {
    a_response = a.Read();
    a.Close();
  });
  const std::string b_response = b.Read();
  reader.join();
  EXPECT_EQ(Content(b_response), Oracle::Complete("xab", kSecond));
  EXPECT_EQ(Content(a_response), Oracle::Complete("abxa", kLong));
  EXPECT_GT(CountRecords("row_resume"), 0u);
  EXPECT_GT(Restores(), 0u);
}

// The preemption scenario on a two-card ring, where every card must suspend
// the same request from the same packet and resume it the same way. A client
// stalls only its own card's copy of a request, so A stays running through a
// long prompt prefilled a few tokens per packet instead, and B finishes before
// it could be suspended in turn.
class RingedPairPreemptionTextServiceTest
    : public RingedPairParkingTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = RingedPairParkingTextServiceTest::ModelOptions();
    options.context_capacity = 384;
    options.pool_capacity = 368;
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = RingedPairParkingTextServiceTest::ServiceOptions();
    options.chunk_size = 2;
    return options;
  }

  static constexpr size_t kLongMax = 4;
  static constexpr size_t kShortMax = 12;
  static constexpr size_t kSecondMax = 24;

  static std::string LongPrompt() { return Prompt(340, 11); }

  // A short prompt whose completion is a single token.
  static std::string SecondPrompt() {
    for (size_t seed = 0;; ++seed) {
      std::string prompt = Prompt(10, seed);
      if (Oracle::Complete(prompt, kSecondMax).size() == 1) {
        return prompt;
      }
    }
  }

  std::vector<loom_service_text_suspension_record_t> Suspensions(
      size_t shard, const char* event) {
    std::vector<loom_service_text_suspension_record_t> suspensions;
    for (const auto& record : Records(streams_[shard].load(), event)) {
      loom_service_text_suspension_record_t suspension;
      std::memcpy(&suspension, record.data.words, sizeof(suspension));
      suspensions.push_back(suspension);
    }
    return suspensions;
  }

  size_t Parks(size_t shard) {
    return Records(streams_[shard].load(), "spill_park").size();
  }

  // Every shard's stores are settled once both have completed the same parks
  // and neither holds a capture it has not yet handed to its spill store.
  bool StoresSettled() {
    bool settled = Parks(0) == Parks(1);
    for (size_t shard = 0; shard < 2; ++shard) {
      loom_runtime_snapshot_store_stats_t stats;
      loom_serve_text_model_spill_stats(shard ? peer_model_ : model_, &stats);
      settled = settled && stats.host_bytes == stats.ram_bytes;
    }
    return settled;
  }

  void ExpectStoresSettled() {
    for (int i = 0; i < 1000 && !StoresSettled(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    ASSERT_TRUE(StoresSettled());
  }

  // Waits for |event| on both shards and expects one record of it on each,
  // naming the same request in the same row at the same submission.
  void ExpectOneSuspensionEach(const char* event) {
    for (int i = 0; i < 1000 && (Suspensions(0, event).empty() ||
                                 Suspensions(1, event).empty());
         ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const auto first = Suspensions(0, event);
    const auto second = Suspensions(1, event);
    ASSERT_EQ(first.size(), 1u) << event << "\n"
                                << ModelStatus(kShards[0]) << "\n"
                                << ModelStatus(kShards[1]);
    ASSERT_EQ(second.size(), 1u) << event;
    EXPECT_NE(first[0].ring_sequence, 0u);
    EXPECT_NE(first[0].submission, 0u);
    EXPECT_EQ(first[0].ring_sequence, second[0].ring_sequence);
    EXPECT_EQ(first[0].submission, second[0].submission);
    EXPECT_EQ(first[0].row, second[0].row);
    EXPECT_EQ(first[0].position, second[0].position);
    EXPECT_EQ(first[0].bytes, second[0].bytes);
  }

  // Every shard suspends the request and captures its own snapshot of the row.
  void ExpectEveryShardSuspends() {
    ASSERT_NO_FATAL_FAILURE(ExpectOneSuspensionEach("row_suspend"));
    EXPECT_GT(Suspensions(0, "row_suspend")[0].bytes, 0u);
  }

  // Runs C to completion beside A, which is still prefilling.
  void RunShortBesideLong() {
    WaitModelState(kShards[1], R"("active_requests":1)");
    EXPECT_EQ(Content(Read(Send(Request(Message("user", "ba"), kShortMax)))),
              Oracle::Complete("ba", kShortMax));
  }
};

TEST_F(RingedPairPreemptionTextServiceTest,
       EveryCardSuspendsTheSameRequestAtTheSamePacketAndAllFinishExactly) {
  StartPair();
  const int a = Send(Request(Message("user", LongPrompt()), kLongMax),
                     "X-Loom-Session: long\r\n");
  ASSERT_NO_FATAL_FAILURE(RunShortBesideLong());
  const int b = Send(Request(Message("user", SecondPrompt()), kSecondMax));
  ASSERT_NO_FATAL_FAILURE(ExpectEveryShardSuspends());
  EXPECT_EQ(Content(Read(b)), Oracle::Complete(SecondPrompt(), kSecondMax));
  ASSERT_NO_FATAL_FAILURE(ExpectOneSuspensionEach("row_resume"));
  EXPECT_EQ(Content(Read(a)), Oracle::Complete(LongPrompt(), kLongMax));
  ExpectShardsAgree(IdleMetrics());
  EXPECT_EQ(ring_.live_suspensions(), 0u);
}

TEST_F(RingedPairPreemptionTextServiceTest,
       ClosingASuspendedRequestDropsItOnEveryCardAndFreesItsSnapshots) {
  StartPair();
  loom_serve::testing::StalledHttpClient a;
  ASSERT_NO_FATAL_FAILURE(
      a.Send(server_, "/v1/chat/completions",
             Request(Message("user", LongPrompt()), kLongMax), "POST",
             "X-Loom-Session: long\r\nX-Loom-Model: fixture-text\r\n"));
  ASSERT_NO_FATAL_FAILURE(RunShortBesideLong());
  // B stalls too, so it never releases the room A needs to resume.
  loom_serve::testing::StalledHttpClient b;
  ASSERT_NO_FATAL_FAILURE(
      b.Send(server_, "/v1/chat/completions",
             Request(Message("user", SecondPrompt()), kSecondMax), "POST",
             "X-Loom-Model: fixture-text\r\n"));
  ASSERT_NO_FATAL_FAILURE(ExpectEveryShardSuspends());
  ASSERT_NO_FATAL_FAILURE(ExpectStoresSettled());
  const uint64_t parked = ParkedCount(0);
  ASSERT_GT(parked, 0u);
  // Only shard 0's copy of B stalls, so shard 1 resumes A once its own copy
  // finishes. It holds A's snapshot until then; the snapshot is released just
  // before the resume is recorded.
  bool resumed = false;
  uint64_t held = 0;
  for (int i = 0; i < 1000; ++i) {
    resumed = !Suspensions(1, "row_resume").empty();
    held = ParkedCount(1);
    if (resumed || held == parked) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_EQ(held, resumed ? parked - 1 : parked);
  a.Close();
  for (int i = 0; i < 2000 && (ParkedCount(0) != parked - 1 ||
                               ParkedCount(1) != parked - 1);
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_EQ(ParkedCount(0), parked - 1);
  EXPECT_EQ(ParkedCount(1), parked - 1);
  EXPECT_EQ(Content(b.Read()), Oracle::Complete(SecondPrompt(), kSecondMax));
  ExpectShardsAgree(IdleMetrics());
  EXPECT_EQ(ring_.live_suspensions(), 0u);
}

// Shard 0 decides a park of a history shard 1 does not hold, as it does once
// the cards stopped finishing the same requests. Shard 1 keeps prefilling A,
// so it is never idle, and must fail the ring rather than owe it forever.
TEST_F(RingedPairPreemptionTextServiceTest,
       AShardOwingADecisionWhileItsRowsRunFailsTheRingWithinItsBound) {
  StartPair();
  const int a = Send(Request(Message("user", LongPrompt()), kLongMax));
  WaitModelState(kShards[1], R"("active_requests":1)");
  ring_.PeerParksLater("s-missing");
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (ring_.failed_shard() == TwoShardRing::kNone &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_EQ(ring_.failed_shard(), 1u);
  const std::string response = Read(a, /*allow_empty=*/true);
  EXPECT_EQ(response.find("data: [DONE]"), std::string::npos) << response;
  loom_serve_http_server_request_stop(server_);
  iree_status_ignore(http_.Join());
}

class RingedPairPressureTextServiceTest
    : public RingedPairPreemptionTextServiceTest {
 protected:
  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = RingedPairPreemptionTextServiceTest::ServiceOptions();
    options.prefix_cache_capacity = 0;
    options.heartbeat_interval = 50 * 1000 * 1000;
    return options;
  }
};

TEST_F(RingedPairPressureTextServiceTest,
       MoreLongConversationsThanFitAllFinishExactlyThroughSuspensions) {
  ring_.SuspendOnlyInStep();
  StartPair();
  constexpr size_t kConversations = 8;
  constexpr size_t kTurns = 4;
  constexpr size_t kMax = 8;
  std::vector<std::string> messages, transcripts;
  for (size_t i = 0; i < kConversations; ++i) {
    transcripts.push_back(Prompt(90 + 5 * i, 20 + i));
    messages.push_back(Message("user", transcripts.back()));
  }
  for (size_t turn = 0; turn < kTurns; ++turn) {
    SCOPED_TRACE("turn " + std::to_string(turn));
    std::vector<int> clients;
    for (size_t i = 0; i < kConversations; ++i) {
      clients.push_back(Send(Request(messages[i], kMax)));
    }
    for (size_t i = 0; i < kConversations; ++i) {
      const std::string reply = Content(Read(clients[i]));
      EXPECT_EQ(reply, Oracle::Complete(transcripts[i], kMax))
          << "conversation " << i;
      const std::string next = Prompt(24, 40 + 10 * turn + i);
      messages[i] +=
          "," + Message("assistant", reply) + "," + Message("user", next);
      transcripts[i] += reply + "#" + next;
    }
    ExpectShardsAgree(IdleMetrics());
    if (HasFailure()) {
      return;
    }
  }
  const size_t suspensions = ring_.suspensions();
  EXPECT_GE(suspensions, 2u);
  EXPECT_EQ(ring_.resumes(0), suspensions);
  EXPECT_EQ(ring_.resumes(1), suspensions);
  EXPECT_EQ(ring_.live_suspensions(), 0u);
  EXPECT_EQ(ring_.LiveDecisions(), 0u);
}

}  // namespace
