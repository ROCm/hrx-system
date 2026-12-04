// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <filesystem>

#include "loom/runtime/storage/spill_policy.h"
#include "loom/serve/service/text/service_test_fixture.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::SourceTextServiceTest;

constexpr size_t kSessions = 6;
// The first sessions are detached into the cache; the last two stay in their
// rows, which are released under pressure as before and never parked.
constexpr size_t kDetached = 4;

class ParkingTextServiceTest : public SourceTextServiceTest {
 protected:
  void SetUp() override {
    directory_ =
        std::filesystem::path(::testing::TempDir()) / "parking_service_test";
    std::filesystem::remove_all(directory_);
    std::filesystem::create_directories(directory_);
    policy_.min_residency_ns = 0;
    ASSERT_NO_FATAL_FAILURE(SourceTextServiceTest::SetUp());
    if (!loom_serve_text_model_memory_statistics(model_).reserved_bytes) {
      GTEST_SKIP() << "parking suspends into elastic backing";
    }
  }

  void TearDown() override {
    SourceTextServiceTest::TearDown();
    std::filesystem::remove_all(directory_);
  }

  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.row_count = 2;
    options.pool_capacity = 40;
    options.checkpoint_capacity = 6;
    options.spill = {.directory = iree_make_cstring_view(directory_.c_str()),
                     .name = IREE_SV("fixture-text"),
                     .ram_budget_bytes = 1 << 30};
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = SourceTextServiceTest::ServiceOptions();
    options.row_count = 2;
    options.session_cache_capacity = 4;
    options.spill_policy = &policy_;
    options.spill_estimates = &estimates_;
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

  std::filesystem::path directory_;
  loom_runtime_spill_policy_options_t policy_ =
      loom_runtime_spill_policy_default_options();
  loom_runtime_spill_estimates_t estimates_ =
      loom_runtime_spill_default_estimates();
};

TEST_F(ParkingTextServiceTest, PressureParksIdleHistoriesAndTheyWakeIntact) {
  Start();
  const auto replies = FillPool();
  EXPECT_GT(loom_serve_text_model_checkpoint_suspended_bytes(model_), 0u);
  for (size_t i = 0; i < kDetached; ++i) {
    const auto response = SecondTurn(i, replies[i]);
    EXPECT_EQ(Content(response),
              Oracle::Complete("abxa" + replies[i] + "#b", 2));
    EXPECT_NE(response.find(R"("cached_tokens":5})"), std::string::npos)
        << response;
  }
}

TEST_F(ParkingTextServiceTest, FasterRecomputeThanWakeDropsTheParkedHistory) {
  estimates_.prefill_tokens_per_second = 1e12;
  Start();
  const auto replies = FillPool();
  ASSERT_GT(loom_serve_text_model_checkpoint_suspended_bytes(model_), 0u);
  size_t recomputed = 0;
  for (size_t i = 0; i < kDetached; ++i) {
    const auto response = SecondTurn(i, replies[i]);
    EXPECT_EQ(Content(response),
              Oracle::Complete("abxa" + replies[i] + "#b", 2));
    recomputed += response.find(R"("cached_tokens":0})") != std::string::npos;
  }
  EXPECT_GT(recomputed, 0u);
}

TEST_F(ParkingTextServiceTest, RecentlyAdmittedHistoriesAreNeverParked) {
  policy_.min_residency_ns = 3600 * INT64_C(1000000000);
  Start();
  FillPool();
  EXPECT_EQ(loom_serve_text_model_checkpoint_suspended_bytes(model_), 0u);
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
  EXPECT_EQ(loom_serve_text_model_checkpoint_suspended_bytes(model_), 0u);
}

}  // namespace
