// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/service_test_fixture.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::SourceTextServiceTest;
using loom_serve::testing::text::StalledClient;

class PrefixServiceTest : public SourceTextServiceTest {
 protected:
  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = SourceTextServiceTest::ServiceOptions();
    options.prefix_cache_capacity = 2;
    return options;
  }

  void ExpectResponse(const std::string& response, const std::string& prompt,
                      size_t limit, size_t cached) {
    EXPECT_EQ(Content(response), Oracle::Complete(prompt, limit));
    EXPECT_NE(
        response.find("\"cached_tokens\":" + std::to_string(cached) + "}"),
        std::string::npos)
        << response;
    EXPECT_NE(response.find(
                  "\"prompt_tokens\":" + std::to_string(prompt.size()) + ","),
              std::string::npos)
        << response;
  }
};

class RegisteredPrefixServiceTest : public PrefixServiceTest {
 protected:
  bool NeedsStandaloneModel() const override { return false; }
};

class SinglePrefixServiceTest : public PrefixServiceTest {
 protected:
  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = PrefixServiceTest::ServiceOptions();
    options.prefix_cache_capacity = 1;
    return options;
  }
};

class PrefixCaptureRetirementTest
    : public PrefixServiceTest,
      public ::testing::WithParamInterface<iree_host_size_t> {};

class ColdPrefixServiceTest : public PrefixServiceTest {
 protected:
  void Allocate(iree_host_size_t overtakes, iree_host_size_t entries) {
    auto options = ServiceOptions();
    options.chunk_size = 4;
    options.admission_overtakes = overtakes;
    options.prefix_cache_capacity = entries;
    IREE_ASSERT_OK(loom_serve_text_service_allocate(
        model_, &options, nullptr, host_allocator_, &service_));
    interface_ = loom_serve_text_service_interface(service_);
    Observe(interface_);
  }

  void TearDown() override {
    if (service_) {
      AdvanceUntil(
          interface_, [&] { return Idle(); },
          LOOM_RUNTIME_SERVICE_FLAG_STOPPING);
      interface_.runtime.vtable->set_observer(interface_.runtime.self, {});
      loom_serve_text_service_free(service_, IREE_STATUS_OK);
    }
    PrefixServiceTest::TearDown();
  }

  bool Idle() const {
    return !interface_.runtime.vtable->is_pending(interface_.runtime.self) &&
           !interface_.runtime.vtable->is_active(interface_.runtime.self) &&
           !interface_.snapshot(interface_.runtime.self).queued_requests;
  }

  // Accept in FIFO order without advancing the model between arrivals.
  int Enqueue(const std::string& prompt, size_t limit) {
    const int client = Send(Request(Message("user", prompt), limit));
    loom_serve_http_claim_t* connection = nullptr;
    Accept(client, interface_, &connection);
    return client;
  }

  void ExpectAdmissionOrder(const std::vector<uint64_t>& expected) {
    std::vector<uint64_t> admitted;
    auto* stream = interface_.telemetry.stream;
    const uint64_t end = loom_runtime_telemetry_stream_head(stream);
    uint64_t cursor = 0;
    while (cursor < end) {
      loom_runtime_telemetry_record_t record;
      ASSERT_EQ(loom_runtime_telemetry_stream_read(stream, &cursor, &record),
                LOOM_RUNTIME_TELEMETRY_READ_RECORD);
      if (record.event == &LOOM_SERVICE_TEXT_ADMIT) {
        admitted.push_back(record.request);
      }
    }
    EXPECT_EQ(admitted, expected);
  }

  // Sole owner of the manually advanced service for this fixture.
  loom_serve_text_service_t* service_ = nullptr;
  // Borrowed HTTP, telemetry and execution interfaces.
  loom_serve_service_t interface_ = {};
};

TEST_F(ColdPrefixServiceTest, ForksConcurrentRequestsBeforeFirstSelection) {
  ASSERT_NO_FATAL_FAILURE(Allocate(/*overtakes=*/4, /*entries=*/2));
  const std::string common = "abxabbxaxabb";
  const std::vector<std::string> prompts = {common + "ab", common + "ax",
                                            common + "ba", common + "xx"};
  std::vector<int> clients;
  for (const auto& prompt : prompts) {
    clients.push_back(Enqueue(prompt, 6));
  }
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
    return !interface_.snapshot(interface_.runtime.self).queued_requests;
  }));
  EXPECT_EQ(interface_.telemetry.counters->input_tokens, common.size());
  EXPECT_EQ(interface_.telemetry.counters->output_tokens, 0u);
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
  EXPECT_EQ(Sample(interface_).at("text").at("prefill_tokens"),
            common.size() + 4 * 2);
  for (size_t i = 0; i < clients.size(); ++i) {
    ExpectResponse(Read(clients[i]), prompts[i], 6, i ? common.size() : 0);
  }
}

TEST_F(ColdPrefixServiceTest, TakesEarlyHitWhenLateCaptureWouldCrossBranch) {
  ASSERT_NO_FATAL_FAILURE(Allocate(/*overtakes=*/1, /*entries=*/1));
  // The late threshold is ten, but the solo producer would replace its
  // four-token checkpoint at twelve, inside the divergent suffix.
  const std::string common = "abxabbxaxa";
  const int first = Enqueue(common + "xxba", 3);
  const int sibling = Enqueue(common + "baba", 5);
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
  ExpectResponse(Read(first), common + "xxba", 3, 0);
  ExpectResponse(Read(sibling), common + "baba", 5, 4);
  EXPECT_EQ(Sample(interface_).at("text").at("prefill_tokens"), 24u);
}

class ColdPrefixBackfillTest
    : public ColdPrefixServiceTest,
      public ::testing::WithParamInterface<iree_host_size_t> {};

TEST_P(ColdPrefixBackfillTest, VoluntaryDelayYieldsAtOvertakeLimit) {
  ASSERT_NO_FATAL_FAILURE(Allocate(GetParam(), /*entries=*/2));
  const std::vector<std::string> prompts = {"abxabbxaxabbax", "abxabbxaxabbbx",
                                            "b", "x"};
  std::vector<int> clients;
  for (const auto& prompt : prompts) {
    clients.push_back(Enqueue(prompt, 3));
  }
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
  // With one credit the first short request passes. The head then replays
  // so a second unrelated request need not wait on the producer's prefill.
  ExpectAdmissionOrder(GetParam() ? std::vector<uint64_t>{1, 3, 2, 4}
                                  : std::vector<uint64_t>{1, 2, 3, 4});
  for (size_t i = 0; i < clients.size(); ++i) {
    ExpectResponse(Read(clients[i]), prompts[i], 3, 0);
  }
}

INSTANTIATE_TEST_SUITE_P(Overtakes, ColdPrefixBackfillTest,
                         ::testing::Values(0, 1));

TEST_F(ColdPrefixServiceTest, ClosedProducerLeavesItsAcceptedCaptureUsable) {
  ASSERT_NO_FATAL_FAILURE(Allocate(/*overtakes=*/1, /*entries=*/2));
  loom_serve_text_request_t request = {};
  iree_string_builder_initialize(host_allocator_, &request.body);
  IREE_ASSERT_OK(iree_string_builder_append_cstring(
      &request.body, Request(Message("user", "abxabbxaxabbax"), 3).c_str()));
  loom_serve_text_stream_t* producer = nullptr;
  IREE_ASSERT_OK(
      loom_serve_text_service_try_open(service_, &request, &producer));
  ASSERT_NE(producer, nullptr);
  const std::string prompt = "abxabbxaxabbbx";
  const int sibling = Enqueue(prompt, 3);
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
    return std::string(interface_.snapshot(interface_.runtime.self).phase) ==
           "prefix_capture";
  }));
  EXPECT_EQ(interface_.snapshot(interface_.runtime.self).queued_requests, 1u);
  loom_serve_text_stream_close(producer);
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
  EXPECT_EQ(interface_.telemetry.counters->cancelled, 1u);
  EXPECT_EQ(Sample(interface_).at("text").at("prefill_tokens"), prompt.size());
  ExpectResponse(Read(sibling), prompt, 3, 4);
}

TEST_F(ColdPrefixServiceTest, BlockedStreamDoesNotHoldMatchingInput) {
  ASSERT_NO_FATAL_FAILURE(Allocate(/*overtakes=*/1, /*entries=*/2));
  loom_serve::testing::StalledHttpClient stalled;
  stalled.Send(server_, "/v1/chat/completions",
               Request(Message("user", "abxabbxaxabbax"), 3), "POST",
               "Expect: 100-continue\r\n");
  loom_serve_http_claim_t* connection = nullptr;
  ASSERT_NO_FATAL_FAILURE(AcceptLoopback(interface_, &connection));
  // The interim response occupies the only slot. The initial streaming
  // response cannot publish and this row cannot start its first epoch.
  ASSERT_FALSE(stalled.HasSendCredit());
  const std::string prompt = "abxabbxaxabbbx";
  const int sibling = Enqueue(prompt, 3);
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
    return interface_.telemetry.counters->completed == 1;
  }));
  EXPECT_EQ(Sample(interface_).at("text").at("prefill_tokens"), prompt.size());
  ExpectResponse(Read(sibling), prompt, 3, 0);
  stalled.Close();
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
  EXPECT_EQ(interface_.telemetry.counters->cancelled, 1u);
}

class BoundedColdPrefixTest : public ColdPrefixServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = PrefixServiceTest::ModelOptions();
    options.pool_capacity = 32;
    return options;
  }
};

TEST_F(BoundedColdPrefixTest, ReusesPublishedPrefixAheadOfBlockedTail) {
  ASSERT_NO_FATAL_FAILURE(Allocate(/*overtakes=*/1, /*entries=*/1));
  // The tail fits only after both branches retire. A failed probe of that
  // request must not keep the sibling from taking the first shared page.
  const std::string producer = "abxabbxaxaba";
  const std::string sibling = "abxaxxabxaba";
  const std::string tail(30, 'b');
  const int first = Enqueue(producer, 3);
  const int second = Enqueue(sibling, 3);
  const int third = Enqueue(tail, 3);
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
  ExpectAdmissionOrder({1, 2, 3});
  ExpectResponse(Read(first), producer, 3, 0);
  ExpectResponse(Read(second), sibling, 3, 4);
  ExpectResponse(Read(third), tail, 3, 0);
}

TEST_F(PrefixServiceTest, SharesActiveSourceWithIndependentDivergentRequests) {
  Start(4);
  StalledClient source;
  ASSERT_NO_FATAL_FAILURE(
      source.Send(server_, Request(Message("user", "abxabbxa"), 25)));
  const std::string held =
      R"("phase":"idle","queued_requests":0,"active_requests":1)";
  WaitModelState("fixture-text", held);

  // A real carrier-held source remains active with an outstanding completion
  // reservation. The cached first page is already usable by unrelated peers.
  for (const auto& [prompt, cached] :
       std::vector<std::pair<std::string, size_t>>{
           {"abxaxbb", 4}, {"abxa", 0}, {"abxax", 4}, {"axb", 0}}) {
    ExpectResponse(Read(Send(Request(Message("user", prompt), 3))), prompt, 3,
                   cached);
    WaitModelState("fixture-text", held);
  }

  // Cancelling the original row does not cancel an independently retained
  // immutable endpoint or change the tokens selected from another branch.
  ASSERT_NO_FATAL_FAILURE(source.Close());
  WaitModelState("fixture-text",
                 R"("phase":"idle","queued_requests":0,"active_requests":0)");
  ExpectResponse(Read(Send(Request(Message("user", "abxabx"), 3))), "abxabx", 3,
                 4);
  const auto log =
      Read(Send("", "X-Loom-Model: fixture-text\r\n", "/logz", "GET"));
  EXPECT_NE(log.find(R"("event":"prefix_capture")"), std::string::npos) << log;
}

TEST_F(PrefixServiceTest, KeepsCompletedAndSharedPrefillStateSeparate) {
  Start(4);
  ExpectResponse(Read(Send(Request(Message("user", "abxabb"), 2))), "abxabb", 2,
                 0);
  const std::string prompt = "abxaxa";
  const auto first = Read(
      Send(Request(Message("user", prompt), 3), "X-Loom-Session: branch\r\n"));
  ExpectResponse(first, prompt, 3, 4);
  const std::string output = Content(first);
  const auto next =
      Request(Message("user", prompt) + "," + Message("assistant", output) +
                  "," + Message("user", "abxbb"),
              3);
  const std::string history = prompt + output + "#abxbb";
  // The live row resumes at eight and crosses twelve with a spare cache slot.
  ExpectResponse(Read(Send(next, "X-Loom-Session: branch\r\n")), history, 3, 8);
  // Only the shared prefill at four is available to another conversation.
  // Replaying from there can publish a shared checkpoint at twelve.
  ExpectResponse(Read(Send(next)), history, 3, 4);
  ExpectResponse(Read(Send(next)), history, 3, 12);
}

TEST_F(PrefixServiceTest, LruEvictionKeepsRecentlyUsedAncestor) {
  Start(4);
  auto run = [&](const std::string& prompt, size_t cached) {
    ExpectResponse(Read(Send(Request(Message("user", prompt), 2))), prompt, 2,
                   cached);
  };
  run("abxabb", 0);
  run("baxaxx", 0);
  run("abxaxx", 4);
  run("xabaax", 0);
  run("abxaab", 4);
  run("baxaxb", 0);
}

TEST_F(PrefixServiceTest, SpareEndpointRetainsSharedAndLateFrontiers) {
  Start(4);
  const std::string initial = "abxabbxaxabbax";
  ExpectResponse(Read(Send(Request(Message("user", initial), 2))), initial, 2,
                 0);
  // The natural four-token frontier serves an earlier divergent request,
  // while the twelve-token frontier skips replay on the longer branch.
  const std::string short_branch = "abxaxbb";
  ExpectResponse(Read(Send(Request(Message("user", short_branch), 2))),
                 short_branch, 2, 4);
  const std::string long_branch = "abxabbxaxabbxx";
  ExpectResponse(Read(Send(Request(Message("user", long_branch), 2))),
                 long_branch, 2, 12);
}

TEST_F(PrefixServiceTest,
       FullCacheAdvancesLateFrontierWithoutDroppingEarlierBranch) {
  Start(4);
  const std::string initial = "abxabbxaxabbax";
  ExpectResponse(Read(Send(Request(Message("user", initial), 2))), initial, 2,
                 0);

  // The first request fills both records with four- and twelve-token
  // checkpoints. A later continuation advances the twelve-token checkpoint
  // while the four-token checkpoint remains available to an earlier fork.
  const std::string extended = initial + "bbxabbax";
  ExpectResponse(Read(Send(Request(Message("user", extended), 2))), extended, 2,
                 12);
  const std::string early_branch = "abxaxbb";
  ExpectResponse(Read(Send(Request(Message("user", early_branch), 2))),
                 early_branch, 2, 4);
  const std::string retry = extended.substr(0, 20) + "bxa";
  ExpectResponse(Read(Send(Request(Message("user", retry), 2))), retry, 2, 20);
}

TEST_F(PrefixServiceTest, FullCacheFollowsBranchFromRestoredSharedRoot) {
  Start(4);
  const std::string initial = "abxabbxaxabbax";
  ExpectResponse(Read(Send(Request(Message("user", initial), 2))), initial, 2,
                 0);

  // Each sibling restores the shared four-token root. Its late frontier
  // replaces the prior leaf, while the root remains available to the next
  // branch. Consecutive branches diverge immediately after the root.
  for (size_t ordinal = 0; ordinal < 12; ++ordinal) {
    std::string sibling = "abxa";
    sibling.push_back("xba"[ordinal % 3]);
    size_t value = ordinal;
    for (size_t position = 0; position < 9; ++position) {
      sibling.push_back("abx"[value % 3]);
      value /= 3;
    }
    ExpectResponse(Read(Send(Request(Message("user", sibling), 2))), sibling, 2,
                   4);
    ExpectResponse(Read(Send(Request(Message("user", sibling), 2))), sibling, 2,
                   12);
  }
  const std::string short_branch = "abxaxbb";
  ExpectResponse(Read(Send(Request(Message("user", short_branch), 2))),
                 short_branch, 2, 4);
  ExpectResponse(Read(Send(Request(Message("user", initial), 2))), initial, 2,
                 4);
}

TEST_F(PrefixServiceTest, DescendantsDoNotEvictCoveredBranches) {
  Start(4);
  // Each cold request advances the frontier it created without evicting the
  // other branch's late endpoint.
  const std::pair<std::string, size_t> cases[] = {
      {"abxabbxaxabbax", 0},
      {"baxaxabbxabbax", 0},
      {"abxabbxaxabbxx", 12},
      {"baxaxabbxabbxx", 12},
  };
  for (const auto& [prompt, cached] : cases) {
    ExpectResponse(Read(Send(Request(Message("user", prompt), 2))), prompt, 2,
                   cached);
  }
}

TEST_F(SinglePrefixServiceTest, AdvancesUnsharedFrontierWithoutSpareCapacity) {
  Start(4);
  // The cold request owns the only endpoint until it is reused, so its useful
  // late frontier can replace its earlier capture. An earlier divergence no
  // longer matches once that unshared frontier advances.
  const std::pair<std::string, size_t> cases[] = {
      {"abxabbxaxabbax", 0},
      {"abxabbxaxabbxx", 12},
      {"abxaxbb", 0},
  };
  for (const auto& [prompt, cached] : cases) {
    ExpectResponse(Read(Send(Request(Message("user", prompt), 2))), prompt, 2,
                   cached);
  }
}

TEST_F(PrefixServiceTest, PressureReplaysWhenSelectedPrefixCannotFit) {
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  auto options = ModelOptions();
  options.pool_capacity = 16;
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &options, host_allocator_, &model_));
  // A partial two-page endpoint consumes six tokens. Restoring a full-pool
  // request would need its shared partial tail plus a private replacement.
  // Dropping the optional prefix makes all sixteen positions available.
  Start(3);
  ExpectResponse(Read(Send(Request(Message("user", "abxabxabb"), 1))),
                 "abxabxabb", 1, 0);
  ExpectResponse(Read(Send(Request(Message("user", "abxabxabab"), 7))),
                 "abxabxabab", 7, 0);
}

TEST_F(RegisteredPrefixServiceTest,
       DynamicDeclarationReservesIndependentEndpointQuotas) {
  StartManaged();
  std::string declaration =
      Declaration("fixture-text", directory_, "open",
                  R"(,"prefix_cache_capacity":2,"session_cache_capacity":2)");
  ASSERT_EQ(
      Read(Send(declaration, "", "/v1/models/register")).find("HTTP/1.1 202"),
      0u);
  const std::string prefix(32, 'a');
  ExpectResponse(Read(Send(Request(Message("user", prefix + "bb"), 2),
                           "X-Loom-Session: first\r\n")),
                 prefix + "bb", 2, 0);
  ExpectResponse(Read(Send(Request(Message("user", prefix + "xx"), 2),
                           "X-Loom-Session: second\r\n")),
                 prefix + "xx", 2, 32);
  for (const auto& name : {"first", "second"}) {
    const auto pinned =
        Read(Send("", "X-Loom-Session: " + std::string(name) + "\r\n",
                  "/v1/checkpoints/" + std::string(name)));
    EXPECT_EQ(pinned.find("HTTP/1.1 201"), 0u) << pinned;
  }
}

TEST_P(PrefixCaptureRetirementTest,
       StopRetiresAcceptedCaptureBeforeReleasingOwners) {
  auto options = ServiceOptions();
  options.chunk_size = 4;
  loom_serve_text_service_t* service = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                  host_allocator_, &service));
  const auto interface = loom_serve_text_service_interface(service);
  Observe(interface);
  const int client = Send(Request(Message("user", "abxabbxaxa"), 12));
  loom_serve_http_claim_t* connection = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client, interface, &connection));
  const auto capture_accepted = [&] {
    return std::string(interface.snapshot(interface.runtime.self).phase) ==
               "prefix_capture" &&
           interface.telemetry.counters->input_tokens == GetParam();
  };
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, capture_accepted));
  EXPECT_TRUE(interface.runtime.vtable->is_pending(interface.runtime.self));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      interface,
      [&] {
        return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
               !interface.runtime.vtable->is_active(interface.runtime.self);
      },
      LOOM_RUNTIME_SERVICE_FLAG_STOPPING));
  EXPECT_EQ(interface.telemetry.counters->cancelled, 1u);
  EXPECT_EQ(interface.telemetry.counters->input_tokens, GetParam());
  EXPECT_EQ(interface.telemetry.counters->output_tokens, 0u);
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).pending, 0u);
  interface.runtime.vtable->set_observer(interface.runtime.self, {});
  loom_serve_text_service_free(service, IREE_STATUS_OK);
  Read(client, /*allow_empty=*/true);
  for (iree_host_size_t i = 0; i < options.row_count; ++i) {
    loom_serve_text_row_reset_retired(loom_serve_text_model_row(model_, i));
  }
  const auto pool = loom_serve_text_model_pool_usage(model_);
  EXPECT_EQ(pool.available, pool.capacity);
}

INSTANTIATE_TEST_SUITE_P(NaturalFrontiers, PrefixCaptureRetirementTest,
                         ::testing::Values(4, 8));

}  // namespace
