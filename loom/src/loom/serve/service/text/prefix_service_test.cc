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

TEST_F(PrefixServiceTest, PreservesNamedCompletedHistoryAfterAutomaticReuse) {
  Start(4);
  ExpectResponse(Read(Send(Request(Message("user", "abxabb"), 2))), "abxabb", 2,
                 0);
  const std::string prompt = "abxaxa";
  const auto first = Read(
      Send(Request(Message("user", prompt), 3), "X-Loom-Session: branch\r\n"));
  ExpectResponse(first, prompt, 3, 4);
  const std::string output = Content(first);
  const auto next = Read(Send(
      Request(Message("user", prompt) + "," + Message("assistant", output) +
                  "," + Message("user", "b"),
              3),
      "X-Loom-Session: branch\r\n"));
  ExpectResponse(next, prompt + output + "#b", 3, prompt.size() + 2);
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

class LargePrefixServiceTest : public PrefixServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = PrefixServiceTest::ModelOptions();
    options.checkpoint_capacity = 0;
    options.cache.prefix_capacity = 6;
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = PrefixServiceTest::ServiceOptions();
    options.prefix_cache_capacity = 6;
    return options;
  }
};

class ScopedPrefixCoalesce {
 public:
  explicit ScopedPrefixCoalesce(const char* coalesce_min) {
    setenv("LOOM_SERVE_PREFIX_COALESCE_MIN", coalesce_min, 1);
  }
  ~ScopedPrefixCoalesce() { unsetenv("LOOM_SERVE_PREFIX_COALESCE_MIN"); }
};

TEST_F(LargePrefixServiceTest, CoalescesSimultaneousSharedPrefixFollowers) {
  ScopedPrefixCoalesce coalesce("4");
  auto options = ServiceOptions();
  options.chunk_size = 4;
  loom_serve_text_service_t* service = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                  host_allocator_, &service));
  const auto interface = loom_serve_text_service_interface(service);
  Observe(interface);

  // 10-token shared prefix + 6-token distinct suffix with chunk_size = 4:
  // leader captures the first 4-token chunk checkpoint (capture_start = 4)
  // before diverging at token 10, releasing all 3 followers to reuse it.
  const std::string sys = "abxabbxaxa";
  const std::vector<std::string> users = {"bbxaab", "xabbba", "aabxbb",
                                          "bbabxa"};
  std::vector<int> clients;
  for (const auto& user : users) {
    const int client =
        Send(Request(Message("system", sys) + "," + Message("user", user), 2));
    loom_serve_http_claim_t* connection = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(client, interface, &connection));
    clients.push_back(client);
  }

  // On the first GPU execution epoch, only the single leader is admitted while
  // the 3 shared-prefix followers stay queued awaiting the prefix checkpoint.
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return std::string(interface.snapshot(interface.runtime.self).phase) ==
           "execute";
  }));
  const auto first_epoch = interface.snapshot(interface.runtime.self);
  EXPECT_EQ(first_epoch.active_requests, 1u);
  EXPECT_EQ(first_epoch.queued_requests, 3u);

  // All 4 requests finish cleanly; the leader prefills cold while all 3
  // followers reuse the leader's captured chunk checkpoint.
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    const auto s = interface.snapshot(interface.runtime.self);
    return !s.active_requests && !s.queued_requests &&
           !interface.runtime.vtable->is_pending(interface.runtime.self);
  }));
  ExpectResponse(Read(clients[0]), sys + users[0], 2, 0);
  for (size_t i = 1; i < clients.size(); ++i) {
    ExpectResponse(Read(clients[i]), sys + users[i], 2, 4);
  }

  interface.runtime.vtable->set_observer(interface.runtime.self, {});
  loom_serve_text_service_free(service, IREE_STATUS_OK);
}

TEST_F(LargePrefixServiceTest,
       LeaderCancellationReleasesCoalescedFollowersImmediately) {
  ScopedPrefixCoalesce coalesce("4");
  auto options = ServiceOptions();
  options.chunk_size = 4;
  loom_serve_text_service_t* service = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                  host_allocator_, &service));
  const auto interface = loom_serve_text_service_interface(service);
  Observe(interface);

  const std::string sys = "abxabbxaxa";
  const std::string user0 = "bbxaab";
  const std::string user1 = "xabbba";
  const int leader =
      Send(Request(Message("system", sys) + "," + Message("user", user0), 2));
  loom_serve_http_claim_t* conn0 = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(leader, interface, &conn0));
  const int follower =
      Send(Request(Message("system", sys) + "," + Message("user", user1), 2));
  loom_serve_http_claim_t* conn1 = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(follower, interface, &conn1));

  // Leader is executing its first prefill chunk while follower is coalesced.
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    const auto s = interface.snapshot(interface.runtime.self);
    return std::string(s.phase) == "execute" && s.active_requests == 1u &&
           s.queued_requests == 1u;
  }));

  // Drop the leader mid-prefill; the follower must be released immediately and
  // complete normally without stalling.
  ASSERT_EQ(close(leader), 0);
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    const auto s = interface.snapshot(interface.runtime.self);
    return !s.active_requests && !s.queued_requests &&
           !interface.runtime.vtable->is_pending(interface.runtime.self);
  }));
  EXPECT_EQ(interface.telemetry.counters->cancelled, 1u);
  EXPECT_EQ(interface.telemetry.counters->completed, 1u);
  const auto response = Read(follower);
  EXPECT_EQ(Content(response), Oracle::Complete(sys + user1, 2));

  interface.runtime.vtable->set_observer(interface.runtime.self, {});
  loom_serve_text_service_free(service, IREE_STATUS_OK);
}

TEST_F(LargePrefixServiceTest,
       DistinctPrefixesAdmitConcurrentlyWithoutHeadOfLineBlocking) {
  ScopedPrefixCoalesce coalesce("4");
  auto options = ServiceOptions();
  options.chunk_size = 4;
  options.admission_overtakes = 0;
  loom_serve_text_service_t* service = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                  host_allocator_, &service));
  const auto interface = loom_serve_text_service_interface(service);
  Observe(interface);

  const std::string sys_a = "abxabbxaxa";
  const std::string sys_b = "baxaxabbxa";
  const std::string user_a1 = "bbxaab";
  const std::string user_a2 = "xabbba";
  const std::string user_b1 = "aabxbb";

  // Queue order: A1 (leader A), A2 (follower of A1), B1 (distinct prefix B).
  const int client_a1 = Send(
      Request(Message("system", sys_a) + "," + Message("user", user_a1), 2));
  loom_serve_http_claim_t* conn_a1 = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client_a1, interface, &conn_a1));
  const int client_a2 = Send(
      Request(Message("system", sys_a) + "," + Message("user", user_a2), 2));
  loom_serve_http_claim_t* conn_a2 = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client_a2, interface, &conn_a2));
  const int client_b1 = Send(
      Request(Message("system", sys_b) + "," + Message("user", user_b1), 2));
  loom_serve_http_claim_t* conn_b1 = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client_b1, interface, &conn_b1));

  // On the very first GPU epoch, BOTH A1 and B1 must be active concurrently
  // (zero delay for distinct prefix B1 despite A2 sitting ahead in FIFO), while
  // A2 stays coalesced in the queue.
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return std::string(interface.snapshot(interface.runtime.self).phase) ==
           "execute";
  }));
  const auto first_epoch = interface.snapshot(interface.runtime.self);
  EXPECT_EQ(first_epoch.active_requests, 2u);
  EXPECT_EQ(first_epoch.queued_requests, 1u);

  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    const auto s = interface.snapshot(interface.runtime.self);
    return !s.active_requests && !s.queued_requests &&
           !interface.runtime.vtable->is_pending(interface.runtime.self);
  }));
  ExpectResponse(Read(client_a1), sys_a + user_a1, 2, 0);
  ExpectResponse(Read(client_b1), sys_b + user_b1, 2, 0);
  ExpectResponse(Read(client_a2), sys_a + user_a2, 2, 4);

  interface.runtime.vtable->set_observer(interface.runtime.self, {});
  loom_serve_text_service_free(service, IREE_STATUS_OK);
}

TEST_F(LargePrefixServiceTest, BackpressuredStreamingLeaderDoesNotStallFollowers) {
  ScopedPrefixCoalesce coalesce("4");
  auto options = ServiceOptions();
  options.chunk_size = 4;
  loom_serve_text_service_t* service = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                  host_allocator_, &service));
  const auto interface = loom_serve_text_service_interface(service);
  Observe(interface);

  // Create a loopback carrier with a single send slot. Sending an unpolled
  // informational frame on the server half holds the sole send credit so the
  // streaming leader blocks on its initial SSE header packet before its first
  // prefill epoch (`is_blocked() == true`, `is_open() == true`).
  auto proactor_options = iree_async_proactor_options_default();
  proactor_options.threading_mode = IREE_ASYNC_PROACTOR_THREADING_CROSS_THREAD;
  iree_async_proactor_t* client_proactor = nullptr;
  IREE_ASSERT_OK(iree_async_proactor_create_platform(
      proactor_options, host_allocator_, &client_proactor));
  iree_async_proactor_t* server_proactor = nullptr;
  IREE_ASSERT_OK(iree_async_proactor_pool_get(
      loom_serve_http_server_proactor_pool(server_), 0, &server_proactor));
  auto carrier_options = iree_net_loopback_carrier_options_default();
  carrier_options.max_send_operations = 1;
  iree_net_carrier_t* client_carrier = nullptr;
  iree_net_carrier_t* server_carrier = nullptr;
  IREE_ASSERT_OK(iree_net_loopback_carrier_create_pair(
      client_proactor, server_proactor, &carrier_options, host_allocator_,
      &client_carrier, &server_carrier));
  iree_net_carrier_retain(server_carrier);
  uint64_t wait_value = 0;
  ASSERT_TRUE(loom_serve_http_server_try_accept(
      server_, server_carrier,
      {LOOM_SERVE_HTTP_ORIGIN_DIRECT, LOOM_SERVE_HTTP_ACCESS_DEFAULT},
      &wait_value));
  IREE_ASSERT_OK(iree_net_carrier_set_handlers(
      client_carrier,
      {[](void*, iree_async_span_t, iree_async_buffer_lease_t*) {
         return iree_ok_status();
       },
       [](void*, iree_status_t) {}, nullptr}));
  IREE_ASSERT_OK(iree_net_carrier_activate(client_carrier));

  const std::string sys = "abxabbxaxa";
  const std::string leader_body =
      std::string("{\"model\":\"fixture-text\",\"messages\":[") +
      Message("system", sys) + "," + Message("user", "bbxaab") +
      "],\"max_tokens\":2,\"stream\":true}";
  const std::string leader_req =
      "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\n"
      "Content-Type: application/json\r\nContent-Length: " +
      std::to_string(leader_body.size()) + "\r\n\r\n" + leader_body;
  const iree_net_send_params_t send_params = {
      .generated_prefix = iree_net_send_prefix_from_bytes(
          iree_make_const_byte_span(leader_req.data(), leader_req.size())),
      .completion_callback = {
          [](void*, iree_status_t status, iree_host_size_t) {
            IREE_EXPECT_OK(status);
          },
          nullptr},
  };
  IREE_ASSERT_OK(iree_net_carrier_send(client_carrier, &send_params));

  loom_serve_http_claim_t* leader_claim = nullptr;
  ASSERT_NO_FATAL_FAILURE(AcceptLoopback(interface, &leader_claim));

  // Hold the server carrier's single send slot without polling client_proactor.
  const std::string hold_bytes = "HTTP/1.1 100 Continue\r\n\r\n";
  const iree_net_send_params_t hold_params = {
      .generated_prefix = iree_net_send_prefix_from_bytes(
          iree_make_const_byte_span(hold_bytes.data(), hold_bytes.size())),
      .completion_callback = {[](void*, iree_status_t status,
                                 iree_host_size_t) { iree_status_ignore(status); },
                              nullptr},
  };
  IREE_ASSERT_OK(iree_net_carrier_send(server_carrier, &hold_params));
  ASSERT_EQ(iree_net_carrier_query_send_budget(server_carrier).slots, 0u);

  // Advance until the streaming leader is admitted in PREFILL and blocked on
  // its initial SSE packet (`is_blocked() == true`), leaving the service idle.
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    const auto s = interface.snapshot(interface.runtime.self);
    return s.active_requests == 1u && s.queued_requests == 0u &&
           std::string(s.phase) == "idle" &&
           !interface.runtime.vtable->is_pending(interface.runtime.self);
  }));
  EXPECT_EQ(interface.telemetry.counters->input_tokens, 0u);

  // A matching follower must NOT coalesce behind the backpressured leader; it
  // admits immediately and completes while the blocked leader remains active.
  const std::string user_f = "xabbba";
  const int follower = Send(
      Request(Message("system", sys) + "," + Message("user", user_f), 2));
  loom_serve_http_claim_t* follower_conn = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(follower, interface, &follower_conn));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return interface.telemetry.counters->completed == 1u &&
           !interface.runtime.vtable->is_pending(interface.runtime.self);
  }));
  ExpectResponse(Read(follower), sys + user_f, 2, 0);

  // Tear down the stalled client cleanly.
  bool drained = false;
  iree_net_carrier_deactivate(
      client_carrier, [](void* self) { *static_cast<bool*>(self) = true; },
      &drained);
  while (!drained) {
    IREE_ASSERT_OK(iree_async_proactor_poll(client_proactor,
                                            iree_infinite_timeout(), nullptr));
  }
  iree_net_carrier_release(client_carrier);
  iree_net_carrier_release(server_carrier);
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    const auto s = interface.snapshot(interface.runtime.self);
    return !s.active_requests && !s.queued_requests &&
           !interface.runtime.vtable->is_pending(interface.runtime.self);
  }));
  interface.runtime.vtable->set_observer(interface.runtime.self, {});
  loom_serve_text_service_free(service, IREE_STATUS_OK);
  iree_async_proactor_release(client_proactor);
}

TEST_F(LargePrefixServiceTest,
       ReleasedFollowerPreemptsCapacityBlockedTailWithoutSpendingOvertakes) {
  ScopedPrefixCoalesce coalesce("4");
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  auto model_options = ModelOptions();
  model_options.pool_capacity = 64;
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &model_options, host_allocator_, &model_));

  auto options = ServiceOptions();
  options.chunk_size = 4;
  options.admission_overtakes = 1;
  loom_serve_text_service_t* service = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                  host_allocator_, &service));
  const auto interface = loom_serve_text_service_interface(service);
  Observe(interface);

  const std::string sys_a = "abxabbxaxa";
  const std::string sys_b = "baxaxabbxa";
  const std::string user_l = "bbxaab";
  const std::string user_f = "xabbba";
  const std::string user_b = "aabxbb";
  const std::string user_s = "xa";

  // Queue: L (leader, reserves 20), F (coalesced behind L, reserves 20),
  // B (huge distinct tail, reserves 64 -> capacity-blocked while L is active),
  // S (small distinct tail, reserves 8 -> fits concurrently).
  const int client_l = Send(
      Request(Message("system", sys_a) + "," + Message("user", user_l), 2));
  loom_serve_http_claim_t* c_l = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client_l, interface, &c_l));
  const int client_f = Send(
      Request(Message("system", sys_a) + "," + Message("user", user_f), 2));
  loom_serve_http_claim_t* c_f = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client_f, interface, &c_f));
  const int client_b = Send(
      Request(Message("system", sys_b) + "," + Message("user", user_b), 48));
  loom_serve_http_claim_t* c_b = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client_b, interface, &c_b));
  const int client_s = Send(Request(Message("user", user_s), 2));
  loom_serve_http_claim_t* c_s = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client_s, interface, &c_s));

  // On the first GPU epoch, L and S are active concurrently while F stays
  // coalesced and B is capacity-blocked.
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return std::string(interface.snapshot(interface.runtime.self).phase) ==
           "execute";
  }));
  const auto first_epoch = interface.snapshot(interface.runtime.self);
  EXPECT_EQ(first_epoch.active_requests, 2u);
  EXPECT_EQ(first_epoch.queued_requests, 2u);

  // All 4 complete cleanly; F must be released once L captures the shared
  // chunk checkpoint (even with B parked behind it) and reuse it.
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    const auto s = interface.snapshot(interface.runtime.self);
    return !s.active_requests && !s.queued_requests &&
           !interface.runtime.vtable->is_pending(interface.runtime.self);
  }));
  ExpectResponse(Read(client_l), sys_a + user_l, 2, 0);
  ExpectResponse(Read(client_s), user_s, 2, 0);
  ExpectResponse(Read(client_f), sys_a + user_f, 2, 4);
  ExpectResponse(Read(client_b), sys_b + user_b, 48, 0);

  interface.runtime.vtable->set_observer(interface.runtime.self, {});
  loom_serve_text_service_free(service, IREE_STATUS_OK);
}

TEST_F(LargePrefixServiceTest, CoalesceZeroDisablesDeferral) {
  ScopedPrefixCoalesce coalesce("0");
  auto options = ServiceOptions();
  options.chunk_size = 4;
  loom_serve_text_service_t* service = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                  host_allocator_, &service));
  const auto interface = loom_serve_text_service_interface(service);
  Observe(interface);

  const std::string sys = "abxabbxaxa";
  const int c0 = Send(
      Request(Message("system", sys) + "," + Message("user", "bbxaab"), 2));
  loom_serve_http_claim_t* conn0 = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(c0, interface, &conn0));
  const int c1 = Send(
      Request(Message("system", sys) + "," + Message("user", "xabbba"), 2));
  loom_serve_http_claim_t* conn1 = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(c1, interface, &conn1));

  // With LOOM_SERVE_PREFIX_COALESCE_MIN=0, both requests admit immediately.
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return std::string(interface.snapshot(interface.runtime.self).phase) ==
           "execute";
  }));
  const auto first_epoch = interface.snapshot(interface.runtime.self);
  EXPECT_EQ(first_epoch.active_requests, 2u);
  EXPECT_EQ(first_epoch.queued_requests, 0u);

  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    const auto s = interface.snapshot(interface.runtime.self);
    return !s.active_requests && !s.queued_requests &&
           !interface.runtime.vtable->is_pending(interface.runtime.self);
  }));
  ExpectResponse(Read(c0), sys + "bbxaab", 2, 0);
  ExpectResponse(Read(c1), sys + "xabbba", 2, 0);

  interface.runtime.vtable->set_observer(interface.runtime.self, {});
  loom_serve_text_service_free(service, IREE_STATUS_OK);
}

TEST_F(LargePrefixServiceTest, ShortPromptsDoNotCoalesce) {
  ScopedPrefixCoalesce coalesce("8");
  auto options = ServiceOptions();
  options.chunk_size = 4;
  loom_serve_text_service_t* service = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                  host_allocator_, &service));
  const auto interface = loom_serve_text_service_interface(service);
  Observe(interface);

  // 8-token prompt is <= coalesce_min (8), so both requests admit concurrently.
  const int c0 = Send(Request(Message("user", "abxabbxa"), 2));
  loom_serve_http_claim_t* conn0 = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(c0, interface, &conn0));
  const int c1 = Send(Request(Message("user", "abxabbxa"), 2));
  loom_serve_http_claim_t* conn1 = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(c1, interface, &conn1));

  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return std::string(interface.snapshot(interface.runtime.self).phase) ==
           "execute";
  }));
  const auto first_epoch = interface.snapshot(interface.runtime.self);
  EXPECT_EQ(first_epoch.active_requests, 2u);
  EXPECT_EQ(first_epoch.queued_requests, 0u);

  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    const auto s = interface.snapshot(interface.runtime.self);
    return !s.active_requests && !s.queued_requests &&
           !interface.runtime.vtable->is_pending(interface.runtime.self);
  }));
  ExpectResponse(Read(c0), "abxabbxa", 2, 0);
  ExpectResponse(Read(c1), "abxabbxa", 2, 0);

  interface.runtime.vtable->set_observer(interface.runtime.self, {});
  loom_serve_text_service_free(service, IREE_STATUS_OK);
}
}  // namespace
