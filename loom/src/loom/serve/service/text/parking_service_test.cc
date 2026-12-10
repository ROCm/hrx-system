// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <chrono>
#include <filesystem>
#include <thread>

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
