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

#include "loom/serve/service/text/parked.h"
#include "loom/serve/service/text/ring_decision.h"
#include "loom/serve/service/text/service_test_fixture.h"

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
  void ExpectEveryConversationRestored(const std::vector<std::string>& replies) {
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
    const auto response = Read(Send(
        Request(Message("user", "abxa") + "," +
                    Message("assistant", replies[i]) + "," +
                    Message("user", "b"),
                2)));
    EXPECT_EQ(Content(response),
              Oracle::Complete("abxa" + replies[i] + "#b", 2));
    EXPECT_NE(response.find(R"("cached_tokens":5})"), std::string::npos)
        << "conversation " << i << ": " << response;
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
  loom_serve_text_parked_list_deinitialize(&parked, nullptr);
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
    return loom_serve_text_ring_decisions_catch_up(&decisions_, 0, nullptr);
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
        if (claim.second == row) return true;
      }
      return false;
    };
    *out_row = LOOM_SERVE_TEXT_SHARD_ROW_NONE;
    if (candidate != LOOM_SERVE_TEXT_SHARD_ROW_NONE && !taken(candidate)) {
      *out_row = candidate;
    }
    for (iree_host_size_t row = 0;
         *out_row == LOOM_SERVE_TEXT_SHARD_ROW_NONE && row < row_count; ++row) {
      if (!taken(row)) *out_row = row;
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
  static uint64_t PlacedRows(void*, iree_host_size_t, uint64_t ready) {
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
    while (loom_serve_text_ring_decisions_catch_up(&ring->decisions_, 1,
                                                   &ignored)) {
    }
    return iree_ok_status();
  }
  static bool CatchUp(void* self, iree_host_size_t shard_index,
                      loom_serve_text_shard_decision_t* out_decision) {
    return loom_serve_text_ring_decisions_catch_up(&Self(self)->decisions_,
                                                   shard_index, out_decision);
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
  static bool Cancelled(void*, uint64_t, uint64_t* out_submission) {
    *out_submission = 0;
    return false;
  }
  static void Submitted(void*, iree_host_size_t, uint64_t) {}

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
      .cancelled = Cancelled,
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
  EXPECT_EQ(Content(response),
            Oracle::Complete("abxa" + replies[0] + "#b", 2));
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
        prompt.push_back("abx"[((attempt + 1) * 2654435761u + i * 40503u) /
                               7 % 3]);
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
    const auto response = Read(Send(
        Request(Message("user", prompts[i]) + "," +
                    Message("assistant", replies[i]) + "," +
                    Message("user", "b"),
                1)));
    EXPECT_EQ(Content(response),
              Oracle::Complete(prompts[i] + replies[i] + "#b", 1))
        << response;
    EXPECT_EQ(response.find(R"("cached_tokens":0})"), std::string::npos)
        << "conversation " << i << ": " << response;
  }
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
  ExpectBothExact();
  EXPECT_GT(Restores(), 0u);
}

}  // namespace
