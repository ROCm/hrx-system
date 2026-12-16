// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/testing/native_allocator.h"
#include "loom/serve/service/text/service_test_fixture.h"
#include "loom/serve/service/text/session.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::RegisteredSourceTextServiceTest;
using loom_serve::testing::text::SourceTextServiceTest;
using loom_serve::testing::text::StalledClient;

TEST_F(SourceTextServiceTest, RejectsInvalidSchedulingQuantumDurations) {
  for (const iree_duration_t scheduling_quantum :
       {iree_duration_t{-1}, IREE_TIME_INFINITE_FUTURE}) {
    SCOPED_TRACE(scheduling_quantum);
    auto options = ServiceOptions();
    options.scheduling_quantum = scheduling_quantum;
    loom_serve_text_service_t* service = nullptr;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_service_allocate(model_, &options, nullptr,
                                         host_allocator_, &service));
    EXPECT_EQ(service, nullptr);
  }
}

TEST_F(SourceTextServiceTest, IdleSessionOwnsOnlyOutputStorage) {
  for (const auto mode :
       {LOOM_SERVE_TEXT_MODE_ENCODE, LOOM_SERVE_TEXT_MODE_GENERATE}) {
    SCOPED_TRACE(mode);
    loom_runtime::testing::NativeAllocator allocator;
    loom_serve_text_session_t session = {};
    auto status = loom_serve_text_session_initialize(
        mode, loom_serve_text_model_tokenizer(model_), allocator.allocator(),
        &session);
    const auto metrics = allocator.allocation_metrics();
    const std::string prefix =
        mode == LOOM_SERVE_TEXT_MODE_ENCODE ? "encode_" : "generate_";
    RecordProperty(prefix + "allocations", metrics.request_count);
    RecordProperty(prefix + "requested_bytes",
                   std::to_string(metrics.requested_bytes));
    RecordProperty(prefix + "largest_request_bytes",
                   std::to_string(metrics.largest_request_bytes));
    EXPECT_EQ(session.request.input.storage, nullptr);
    EXPECT_EQ(metrics.request_count,
              mode == LOOM_SERVE_TEXT_MODE_ENCODE ? 0u : 2u);
    loom_serve_text_session_deinitialize(&session);
    IREE_ASSERT_OK(status);
  }
}

class TextServiceCapacityTest : public SourceTextServiceTest {
 protected:
  loom_serve_http_server_options_t ServerOptions() const override {
    auto options = SourceTextServiceTest::ServerOptions();
    options.connection_capacity = 128;
    return options;
  }

  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.prefill_capacity = 128;
    options.pool_capacity = 4096;
    options.span_capacity = 128;
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = SourceTextServiceTest::ServiceOptions();
    options.pending_capacity = 128;
    return options;
  }

  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(SourceTextServiceTest::SetUp());
    ASSERT_NO_FATAL_FAILURE(SetUpService());
  }

  void SetUpService() {
    const auto options = ServiceOptions();
    IREE_ASSERT_OK(loom_serve_text_service_allocate(
        model_, &options, nullptr, host_allocator_, &service_));
    interface_ = loom_serve_text_service_interface(service_);
    Observe(interface_);
  }

  void TearDown() override {
    if (service_) {
      // Even an assertion failure joins accepted CPU/device work before free.
      AdvanceUntil(
          interface_, [&] { return Idle(); },
          LOOM_RUNTIME_SERVICE_FLAG_STOPPING);
      interface_.runtime.vtable->set_observer(interface_.runtime.self, {});
      loom_serve_text_service_free(service_, IREE_STATUS_OK);
    }
    SourceTextServiceTest::TearDown();
  }

  bool Idle() const {
    return !interface_.runtime.vtable->is_pending(interface_.runtime.self) &&
           !interface_.runtime.vtable->is_active(interface_.runtime.self) &&
           !interface_.snapshot(interface_.runtime.self).queued_requests;
  }

  void Submit(size_t count, std::vector<int>* clients, size_t first = 0) {
    for (size_t i = 0; i < count; ++i) {
      const auto prompt = std::string(1, "abx"[i % 3]);
      const auto name =
          "X-Loom-Session: resident-" + std::to_string(first + i) + "\r\n";
      clients->push_back(Send(Request(Message("user", prompt), 8), name));
      loom_serve_http_claim_t* connection = nullptr;
      ASSERT_NO_FATAL_FAILURE(Accept(clients->back(), interface_, &connection));
    }
  }

  // Service owns only request state; the parent fixture retains its model.
  loom_serve_text_service_t* service_ = nullptr;
  // Borrowed public scheduler callbacks used by the real HTTP router.
  loom_serve_service_t interface_ = {};
};

TEST_F(TextServiceCapacityTest, HttpDemandGrowsWithoutDuplicatingTheModel) {
  ASSERT_EQ(loom_serve_text_model_row_count(model_), 4u);
  std::vector<int> clients;
  ASSERT_NO_FATAL_FAILURE(Submit(100, &clients));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
    return interface_.snapshot(interface_.runtime.self).active_requests ==
               clients.size() ||
           interface_.telemetry.counters->completed;
  }));
  EXPECT_EQ(interface_.snapshot(interface_.runtime.self).active_requests, 100u);
  EXPECT_EQ(interface_.telemetry.counters->completed, 0u);
  EXPECT_GE(loom_serve_text_model_row_count(model_), 100u);
  const auto first_outputs = [&] {
    uint64_t count = 0;
    for (uint64_t bucket : interface_.telemetry.latency->first_output.buckets) {
      count += bucket;
    }
    return count;
  };
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
    return first_outputs() == clients.size() ||
           interface_.telemetry.counters->completed;
  }));
  EXPECT_EQ(first_outputs(), 100u);
  EXPECT_EQ(interface_.telemetry.counters->completed, 0u);
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
  for (size_t i = 0; i < clients.size(); ++i) {
    EXPECT_EQ(Content(Read(clients[i])),
              Oracle::Complete(std::string(1, "abx"[i % 3]), 8))
        << i;
  }
  EXPECT_EQ(interface_.telemetry.counters->completed, 100u);
  EXPECT_EQ(interface_.telemetry.counters->failed, 0u);
  EXPECT_EQ(loom_serve_text_model_parameter_activity(model_).activations, 1u);

  // The last named history survives directory publication and resumes through
  // the same route and resident, without reconstructing its consumed prefix.
  const std::string response = Oracle::Complete("a", 8);
  const std::string request =
      Request(Message("user", "a") + "," + Message("assistant", response) +
                  "," + Message("user", "b"),
              8);
  const int resumed = Send(request, "X-Loom-Session: resident-99\r\n");
  loom_serve_http_claim_t* connection = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(resumed, interface_, &connection));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
  EXPECT_EQ(Content(Read(resumed)), Oracle::Complete("a" + response + "#b", 8));
}

TEST_F(TextServiceCapacityTest, StoppingJoinsAcceptedCapacityGrowth) {
  std::vector<int> clients;
  ASSERT_NO_FATAL_FAILURE(Submit(5, &clients));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
    return std::string(interface_.snapshot(interface_.runtime.self).phase) ==
           "grow";
  }));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      interface_, [&] { return Idle(); }, LOOM_RUNTIME_SERVICE_FLAG_STOPPING));
  // Stopping joins the host task and discards its unbound session records;
  // there is no reason to acquire native storage for cancelled demand.
  EXPECT_EQ(loom_serve_text_model_row_count(model_), 4u);
  EXPECT_EQ(interface_.telemetry.counters->cancelled, 5u);
  EXPECT_EQ(interface_.telemetry.counters->failed, 0u);
  for (int client : clients) {
    Read(client, true);
  }
}

TEST_F(TextServiceCapacityTest, RejectsMaximumBelowPreparedResidentCapacity) {
  auto options = ServiceOptions();
  options.max_sessions = options.row_count - 1;
  loom_serve_text_service_t* limited = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_service_allocate(model_, &options, nullptr,
                                       host_allocator_, &limited));
  EXPECT_EQ(limited, nullptr);
}

class ElasticTextServiceCapacityTest : public TextServiceCapacityTest {
 protected:
  bool NeedsStandaloneModel() const override { return false; }

  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(SourceTextServiceTest::SetUp());
    constexpr uint64_t kPage = 2 * 1024 * 1024;
    const loom_runtime_pool_options_t pool_options = {
        .elastic = true,
        .weight_slab_size = kPage,
        .state_slab_size = kPage,
        .memory_limit = 16 * kPage,
    };
    const auto name =
        "growth" + std::to_string(loom_runtime_device_group_pool_count(group_));
    IREE_ASSERT_OK(loom_runtime_device_group_create_pool(
        group_, {iree_make_cstring_view(name.c_str()), 1}, &pool_options,
        &storage_owner_));

    // Make the replacement table alone require half the pool. The initial
    // layout, request working set, and program remain the ordinary fixture.
    const auto path = iree::testing::MakeTempFilePath("growing_table", ".loom");
    ASSERT_NO_FATAL_FAILURE(EditNativeProvider(
        directory_ + "/storage.loom", path,
        "%table_bytes = scalar.addi %map_origin, %map_bytes : i64",
        "%minimum_table = scalar.addi %map_origin, %map_bytes : i64\n"
        "  %grown = scalar.cmpi ugt, %rows, %c4_i64 : i64\n"
        "  %enlarged = scalar.constant 16777216 : i64\n"
        "  %table_bytes = scf.select %grown, %enlarged, %minimum_table : i64"));
    auto options = ModelOptions();
    std::vector<iree_string_view_t> providers(
        options.sources.values, options.sources.values + options.sources.count);
    for (auto& provider : providers) {
      if (iree_string_view_ends_with(provider, IREE_SV("storage.loom"))) {
        provider = iree_make_cstring_view(path.c_str());
      }
    }
    options.sources.values = providers.data();
    IREE_ASSERT_OK(loom_serve_text_model_allocate(
        device_, storage_owner_, &options, host_allocator_, &model_));
    ASSERT_NO_FATAL_FAILURE(SetUpService());
  }
};

TEST_F(ElasticTextServiceCapacityTest,
       GrowthUnderPressureDrainsAtCurrentWidth) {
  auto* memory = loom_runtime_pool_memory(storage_owner_);
  const uint64_t half = loom_runtime_memory_pool_limit(memory) / 2;
  loom_runtime_storage_statistics_t statistics = {};
  VirtualBufferOwner filler(nullptr, FreeVirtualBuffer);
  ASSERT_LT(loom_runtime_memory_pool_live_bytes(memory), half);
  ASSERT_NO_FATAL_FAILURE(
      FillPoolLeaving(half - loom_runtime_memory_pool_live_bytes(memory),
                      &statistics, &filler));
  for (size_t burst = 0; burst < 2; ++burst) {
    std::vector<int> clients;
    ASSERT_NO_FATAL_FAILURE(Submit(5, &clients, burst * 5));
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
    for (size_t i = 0; i < clients.size(); ++i) {
      EXPECT_EQ(Content(Read(clients[i])),
                Oracle::Complete(std::string(1, "abx"[i % 3]), 8));
    }
    EXPECT_EQ(loom_serve_text_model_row_count(model_), burst ? 8u : 4u);
    filler.reset();
  }
  EXPECT_EQ(interface_.telemetry.counters->completed, 10u);
  EXPECT_EQ(interface_.telemetry.counters->failed, 0u);
}

class LimitedTextServiceCapacityTest
    : public TextServiceCapacityTest,
      public ::testing::WithParamInterface<iree_host_size_t> {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = TextServiceCapacityTest::ModelOptions();
    options.row_count = std::min(options.row_count, GetParam());
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = TextServiceCapacityTest::ServiceOptions();
    options.row_count = std::min(options.row_count, GetParam());
    options.max_sessions = GetParam();
    return options;
  }
};

TEST_P(LimitedTextServiceCapacityTest,
       BurstReusesOwnersWithoutExceedingMaximum) {
  std::vector<int> clients;
  ASSERT_NO_FATAL_FAILURE(Submit(13, &clients));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
    return interface_.snapshot(interface_.runtime.self).active_requests ==
               GetParam() ||
           interface_.telemetry.counters->completed;
  }));
  EXPECT_EQ(interface_.snapshot(interface_.runtime.self).active_requests,
            GetParam());
  EXPECT_EQ(interface_.snapshot(interface_.runtime.self).queued_requests,
            clients.size() - GetParam());
  EXPECT_EQ(interface_.telemetry.counters->completed, 0u);
  EXPECT_EQ(loom_serve_text_model_row_count(model_), GetParam());
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
    EXPECT_LE(interface_.snapshot(interface_.runtime.self).active_requests,
              GetParam());
    EXPECT_EQ(loom_serve_text_model_row_count(model_), GetParam());
    return Idle();
  }));
  for (size_t i = 0; i < clients.size(); ++i) {
    EXPECT_EQ(Content(Read(clients[i])),
              Oracle::Complete(std::string(1, "abx"[i % 3]), 8))
        << i;
  }
  EXPECT_EQ(interface_.telemetry.counters->completed, clients.size());
  EXPECT_EQ(interface_.telemetry.counters->failed, 0u);
  EXPECT_EQ(loom_serve_text_model_parameter_activity(model_).activations, 1u);
}

INSTANTIATE_TEST_SUITE_P(DeploymentLimits, LimitedTextServiceCapacityTest,
                         ::testing::Values(1, 4, 6));

class TextPeerLifetimeTest : public TextServiceCapacityTest,
                             public ::testing::WithParamInterface<bool> {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.row_count = 1;
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = SourceTextServiceTest::ServiceOptions();
    options.row_count = 1;
    options.max_sessions = 1;
    return options;
  }

  // Run the router's HTTP collection without advancing the model owner.
  // A live reader waits for actual response bytes. A departed peer waits
  // for a terminal transport failure on the still-borrowed claim.
  void AwaitPeer(loom_serve_http_claim_t* connection, int client) {
    loom_serve_http_server_set_observer(
        server_, {[](void* self) {
                    static_cast<TextPeerLifetimeTest*>(self)->http_.Notify();
                  },
                  this});
    auto status = http_.Await(client, [&] {
      EXPECT_EQ(loom_serve_http_server_take_request(server_), nullptr);
      if (!loom_serve_http_claim_is_open(connection)) {
        return true;
      }
      char byte;
      return client >= 0 && recv(client, &byte, 1, MSG_PEEK) == 1;
    });
    loom_serve_http_server_set_observer(server_, {});
    IREE_ASSERT_OK(status);
    ASSERT_EQ(!loom_serve_http_claim_is_open(connection), client < 0);
  }

  enum class Loss { kActiveClose, kQueuedClose, kActiveResetAfterFin };

  std::string ChatRequest(size_t limit) const {
    const std::string message = Message("user", "abxa");
    if (GetParam()) {
      return Request(message, limit);
    }
    return R"({"model":"fixture-text","messages":[)" + message +
           R"(],"max_tokens":)" + std::to_string(limit) + "}";
  }

  void CheckPeers(Loss loss) {
    const bool streaming = GetParam();
    const std::string request = ChatRequest(2);
    loom_serve::testing::HttpClient active(Send(request));
    loom_serve_http_claim_t* active_connection = nullptr;
    ASSERT_NO_FATAL_FAILURE(
        Accept(active.get(), interface_, &active_connection));
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
      return std::string(interface_.snapshot(interface_.runtime.self).phase) ==
             "execute";
    }));

    // Closing a socket with unread data can reset it immediately. Drain
    // the entire role event before exercising an ordinary stream close.
    std::string role;
    if (streaming) {
      while (role.find("\n\n") == std::string::npos) {
        IREE_ASSERT_OK(http_.AwaitResponse(active.get()));
        char bytes[512];
        const ssize_t count = recv(active.get(), bytes, sizeof(bytes), 0);
        ASSERT_GT(count, 0);
        role.append(bytes, count);
      }
      ASSERT_NE(role.find(R"("role":"assistant")"), std::string::npos);
    }
    IREE_ASSERT_OK(http_.CheckPending(active.get()));

    loom_serve::testing::HttpClient queued(Send(request));
    loom_serve_http_claim_t* queued_connection = nullptr;
    ASSERT_NO_FATAL_FAILURE(
        Accept(queued.get(), interface_, &queued_connection));
    ASSERT_EQ(interface_.snapshot(interface_.runtime.self).queued_requests, 1u);
    IREE_ASSERT_OK(http_.CheckPending(queued.get()));

    const bool lose_active = loss != Loss::kQueuedClose;
    auto& reader = lose_active ? queued : active;
    auto* reader_connection =
        lose_active ? queued_connection : active_connection;
    ASSERT_EQ(shutdown(reader.get(), SHUT_WR), 0);
    ASSERT_NO_FATAL_FAILURE(AwaitPeer(reader_connection, reader.get()));

    auto& lost = lose_active ? active : queued;
    auto* lost_connection = lose_active ? active_connection : queued_connection;
    if (loss == Loss::kActiveResetAfterFin) {
      ASSERT_EQ(shutdown(lost.get(), SHUT_WR), 0);
      ASSERT_NO_FATAL_FAILURE(AwaitPeer(lost_connection, lost.get()));
      const linger reset = {1, 0};
      ASSERT_EQ(
          setsockopt(lost.get(), SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
          0);
    }
    ASSERT_EQ(close(lost.release()), 0);
    ASSERT_NO_FATAL_FAILURE(AwaitPeer(lost_connection, -1));

    // The accepted epoch and queued input still belong to the service.
    EXPECT_EQ(interface_.snapshot(interface_.runtime.self).active_requests, 1u);
    EXPECT_EQ(interface_.snapshot(interface_.runtime.self).queued_requests, 1u);
    EXPECT_EQ(interface_.telemetry.counters->cancelled, 0u);
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
      return interface_.telemetry.counters->cancelled == 1;
    }));
    if (!lose_active) {
      EXPECT_EQ(interface_.snapshot(interface_.runtime.self).queued_requests,
                0u);
      EXPECT_EQ(interface_.snapshot(interface_.runtime.self).active_requests,
                1u);
    }
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
    const std::string response =
        (lose_active ? "" : role) + Read(reader.release());
    EXPECT_EQ(response.find("HTTP/1.1 200 OK\r\n"), 0u);
    EXPECT_EQ(response.find("HTTP/1.1 ", 1), std::string::npos);
    if (streaming) {
      EXPECT_EQ(Content(response), "bx");
      EXPECT_EQ(response.find(": keep-alive\n\n") != std::string::npos,
                !lose_active);
    } else {
      EXPECT_NE(
          response.find(R"("message":{"role":"assistant","content":"bx"})"),
          std::string::npos);
    }
    EXPECT_EQ(interface_.telemetry.counters->completed, 1u);
    EXPECT_EQ(interface_.telemetry.counters->cancelled, 1u);
    EXPECT_EQ(interface_.telemetry.counters->failed, 0u);
    EXPECT_EQ(interface_.telemetry.counters->output_tokens, 2u);
    EXPECT_EQ(loom_serve_text_model_pool_usage(model_).pending, 0u);
  }
};

TEST_P(TextPeerLifetimeTest, OrdinaryCloseYieldsRowToHalfClosedReader) {
  CheckPeers(Loss::kActiveClose);
}

TEST_P(TextPeerLifetimeTest, QueuedClosePreservesHalfClosedActiveReader) {
  CheckPeers(Loss::kQueuedClose);
}

TEST_P(TextPeerLifetimeTest, ResetAfterFinYieldsRowToHalfClosedReader) {
  CheckPeers(Loss::kActiveResetAfterFin);
}

TEST_P(TextPeerLifetimeTest, HalfCloseBeforeAdmissionPreservesErrorStatus) {
  loom_serve::testing::HttpClient client(Send(ChatRequest(0)));
  ASSERT_EQ(shutdown(client.get(), SHUT_WR), 0);
  loom_serve_http_claim_t* connection = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client.get(), interface_, &connection));
  ASSERT_NO_FATAL_FAILURE(AwaitPeer(connection, client.get()));
  std::string prefix;
  while (prefix.size() < strlen("HTTP/1.1 ")) {
    IREE_ASSERT_OK(http_.AwaitResponse(client.get()));
    char bytes[64];
    const ssize_t count = recv(client.get(), bytes, sizeof(bytes), 0);
    ASSERT_GT(count, 0);
    prefix.append(bytes, count);
  }
  ASSERT_EQ(prefix, "HTTP/1.1 ");
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
  const std::string response = prefix + Read(client.release());
  EXPECT_EQ(response.find("HTTP/1.1 400 Bad Request\r\n"), 0u);
  EXPECT_NE(response.find("output limit must be"), std::string::npos);
  EXPECT_EQ(interface_.telemetry.counters->rejected, 1u);
  EXPECT_EQ(interface_.telemetry.counters->cancelled, 0u);
  EXPECT_EQ(interface_.telemetry.counters->output_tokens, 0u);
}

INSTANTIATE_TEST_SUITE_P(Delivery, TextPeerLifetimeTest, ::testing::Bool());

TEST_F(RegisteredSourceTextServiceTest,
       SessionMaximumRetainsSlowOutputUntilCancellation) {
  StartManaged();
  EXPECT_EQ(Read(Send(Declaration("fixture-text", directory_, "open",
                                  R"(,"max_sessions":1,"pending_requests":1)"),
                      "", "/v1/models/register"))
                .find("HTTP/1.1 202"),
            0u);
  StalledClient stalled;
  ASSERT_NO_FATAL_FAILURE(
      stalled.Send(server_, Request(Message("user", "abxa"), 4)));
  WaitModelState("fixture-text",
                 R"("phase":"idle","queued_requests":0,"active_requests":1)");
  const int pending = Send(Request(Message("user", "b"), 2));
  WaitModelState("fixture-text",
                 R"("phase":"idle","queued_requests":1,"active_requests":1)");
  // A full waiting queue rejects excess work, rather than growing another
  // resident to bypass the slow consumer's ownership.
  EXPECT_EQ(Read(Send(Request(Message("user", "x"), 2))).find("HTTP/1.1 503"),
            0u);
  // The ceiling belongs to this deployment, not the model's source identity
  // or shared device. A peer with the same programs can still serve work.
  EXPECT_EQ(
      Read(Send(Declaration("peer", directory_, "open", R"(,"max_sessions":1)"),
                "", "/v1/models/register"))
          .find("HTTP/1.1 202"),
      0u);
  const auto peer = Read(Send(
      R"({"model":"peer","stream":true,"max_tokens":2,"messages":[{"role":"user","content":"x"}]})"));
  EXPECT_EQ(Content(peer), Oracle::Complete("x", 2));
  ASSERT_NO_FATAL_FAILURE(stalled.Close());
  EXPECT_EQ(Content(Read(pending)), Oracle::Complete("b", 2));
  WaitModelState("fixture-text",
                 R"("phase":"idle","queued_requests":0,"active_requests":0)");
}

}  // namespace
