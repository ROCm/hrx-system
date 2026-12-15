// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "loom/serve/service/text/service_test_fixture.h"
#include "loom/service/text/telemetry.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::SourceTextServiceTest;

class DraftedTextServiceTest : public SourceTextServiceTest {
 protected:
  bool NeedsStandaloneModel() const override { return false; }

  void StartOwner(
      size_t epochs,
      loom_service_text_packing_mode_t mode = LOOM_SERVICE_TEXT_PACKING_MIXED,
      size_t rows = 2, size_t tokens = 8, size_t spans = 2,
      iree_duration_t scheduling_quantum = 0) {
    auto model_options = ModelOptions();
    model_options.row_count = rows;
    model_options.span_capacity = spans;
    model_options.prefill_capacity = tokens;
    model_options.draft_depth = 3;
    IREE_ASSERT_OK(loom_serve_text_model_allocate(
        device_, storage_owner_, &model_options, host_allocator_, &model_));
    auto options = ServiceOptions();
    options.row_count = options.max_sessions = model_options.row_count;
    options.chunk_size = model_options.prefill_capacity;
    options.continuation_epochs = epochs;
    options.packing_mode = mode;
    options.scheduling_quantum = scheduling_quantum;
    IREE_ASSERT_OK(loom_serve_text_service_allocate(
        model_, &options, nullptr, host_allocator_, &service_));
    interface_ = loom_serve_text_service_interface(service_);
    Observe(interface_);
  }

  void TearDown() override {
    loom_serve_text_service_free(service_, IREE_STATUS_OK);
    SourceTextServiceTest::TearDown();
  }

  bool Idle() const {
    const auto snapshot = interface_.snapshot(interface_.runtime.self);
    return !snapshot.active_requests && !snapshot.queued_requests &&
           !interface_.runtime.vtable->is_pending(interface_.runtime.self);
  }

  struct Client {
    // Owned until the reply is read or the peer disconnects.
    int socket;
    // Borrowed while the request is active.
    loom_serve_http_claim_t* connection;
  };

  Client Queue(const std::string& prompt, size_t limit = 8) {
    const int client =
        Send(R"({"model":"fixture-text","stream":false,"max_tokens":)" +
             std::to_string(limit) + R"(,"messages":[)" +
             Message("user", prompt) + "]}");
    loom_serve_http_claim_t* connection = nullptr;
    Accept(client, interface_, &connection);
    return {client, connection};
  }

  void CheckReply(Client client, const std::string& prompt, size_t limit = 8) {
    const std::string reply = Read(client.socket);
    EXPECT_EQ(reply.find("HTTP/1.1 200 "), 0u) << reply;
    EXPECT_NE(
        reply.find("\"content\":\"" + Oracle::Complete(prompt, limit) + "\""),
        std::string::npos)
        << reply;
  }

  void Disconnect(Client client) {
    const linger reset = {1, 0};
    ASSERT_EQ(
        setsockopt(client.socket, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
        0);
    ASSERT_EQ(close(client.socket), 0);
    ASSERT_TRUE(iree_notification_await(
        loom_serve_http_server_notification(server_),
        [](void* self) {
          return !loom_serve_http_claim_is_open(
              static_cast<loom_serve_http_claim_t*>(self));
        },
        client.connection, iree_infinite_timeout()));
  }

  bool ExecutingPair() const {
    const auto snapshot = interface_.snapshot(interface_.runtime.self);
    if (snapshot.active_requests != 2 || snapshot.queued_requests != 1 ||
        std::strcmp(snapshot.phase, "execute") != 0) {
      return false;
    }
    // Both active requests have selected an anchor. Their successor stays
    // queued until a model row and its output borrower have retired.
    size_t selected = 0;
    loom_service_request_snapshot_t request;
    for (size_t i = 0;
         interface_.inspection.request_at(interface_.runtime.self, i, &request);
         ++i) {
      selected += (request.id == 1 || request.id == 2) &&
                  request.counters.output_tokens > 0;
    }
    return selected == 2;
  }

  bool RequestHasOutput(uint64_t request_id) const {
    loom_service_request_snapshot_t request;
    for (size_t i = 0;
         interface_.inspection.request_at(interface_.runtime.self, i, &request);
         ++i) {
      if (request.id == request_id) {
        return request.counters.output_tokens > 0;
      }
    }
    return false;
  }

  struct Cohort {
    // Aggregate work retired in this owner turn.
    loom_service_text_epoch_record_t epoch = {};
    // Committed model progress by request ID, independent of packed order.
    std::map<uint64_t, loom_service_text_span_record_t> spans;
  };

  void ReadCohorts(std::vector<Cohort>& cohorts) {
    auto* stream = interface_.telemetry.stream;
    const auto head = loom_runtime_telemetry_stream_head(stream);
    uint64_t cursor = 0;
    Cohort cohort;
    std::map<uint64_t, uint64_t> positions;
    while (cursor < head) {
      loom_runtime_telemetry_record_t record;
      ASSERT_EQ(loom_runtime_telemetry_stream_read(stream, &cursor, &record),
                LOOM_RUNTIME_TELEMETRY_READ_RECORD);
      if (record.event == &LOOM_SERVICE_TEXT_SPAN) {
        loom_service_text_span_record_t span;
        std::memcpy(&span, record.data.words, sizeof(span));
        EXPECT_EQ(span.position, positions[record.request]);
        positions[record.request] += span.consumed_tokens;
        EXPECT_EQ(span.proposed_tokens, 3 * span.verification_epochs);
        ASSERT_TRUE(cohort.spans.emplace(record.request, span).second);
      } else if (record.event == &LOOM_SERVICE_TEXT_EPOCH) {
        std::memcpy(&cohort.epoch, record.data.words, sizeof(cohort.epoch));
        ASSERT_EQ(cohort.spans.size(), cohort.epoch.spans);
        cohorts.push_back(std::move(cohort));
        cohort = {};
      }
    }
    EXPECT_TRUE(cohort.spans.empty());
  }

  void CheckTransition(uint64_t cancelled) {
    ASSERT_NO_FATAL_FAILURE(StartOwner(1));
    const std::string prompt(13, 'x');
    const auto first = Queue(prompt, 10);
    const auto second = Queue("a", 10);
    const auto third = Queue("abxa");
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_NO_FATAL_FAILURE(
        AdvanceUntil(interface_, [&] { return Idle() || ExecutingPair(); }));
    ASSERT_TRUE(ExecutingPair());
    // Observe the accepted pair before its owner consumes the callback.
    if (!cancelled) {
      ASSERT_TRUE(iree_notification_await(
          loom_serve_http_server_notification(server_),
          [](void* self) {
            const auto topics =
                Sample(*static_cast<loom_serve_service_t*>(self));
            return topics.at("text_device_epoch").at("published") != 0;
          },
          &interface_, iree_infinite_timeout()));
    }
    const auto progress = Sample(interface_);
    const auto& pair_cohort = progress.at("text_cohort");
    EXPECT_EQ(pair_cohort.at("device_epochs"), 1u);
    EXPECT_EQ(pair_cohort.at("spans"), 2u);
    EXPECT_EQ(pair_cohort.at("verifier_spans"), 2u);
    ASSERT_TRUE(progress.count("text_device_epoch"));
    const auto again = Sample(interface_);
    EXPECT_EQ(again.at("text_cohort"), pair_cohort);
    for (auto* name : {"text_work_wait", "text_feedback_wait"}) {
      const auto& wait = progress.at(name);
      EXPECT_GT(wait.at("target"), 0u);
      EXPECT_EQ(wait.at("target"), wait.at("submitted"));
      EXPECT_EQ(wait.at("failure_code"), 0u);
      EXPECT_EQ(again.at(name).at("target"), wait.at("target"));
      EXPECT_GE(again.at(name).at("observed"), wait.at("observed"));
      if (!cancelled) {
        EXPECT_GE(wait.at("observed"), wait.at("target"));
      }
    }
    if (!cancelled) {
      EXPECT_EQ(progress.at("text_device_epoch").at("published"), 1u);
      EXPECT_EQ(progress.at("text_device_epoch").at("failure_code"), 0u);
      EXPECT_EQ(again.at("text_device_epoch"),
                progress.at("text_device_epoch"));
      bool advanced = false;
      IREE_ASSERT_OK(interface_.runtime.vtable->advance(interface_.runtime.self,
                                                        0, &advanced));
      EXPECT_TRUE(advanced);
      const auto output = Sample(interface_);
      if (output.count("text_cpu_output")) {
        EXPECT_EQ(output.at("text_cohort"), pair_cohort);
        EXPECT_FALSE(output.count("text_work_wait"));
      } else {
        // Small non-completing decode outputs are decoded inline on the owner
        // thread, advancing directly to the next epoch in the same turn.
        EXPECT_GT(output.at("text_cohort").at("epoch"),
                  pair_cohort.at("epoch"));
      }
    }
    if (cancelled) {
      ASSERT_NO_FATAL_FAILURE(Disconnect(cancelled == 1 ? first : second));
    }
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
    if (cancelled != 1) {
      CheckReply(first, prompt, 10);
    }
    if (cancelled != 2) {
      CheckReply(second, "a", 10);
    }
    CheckReply(third, "abxa");
    EXPECT_EQ(interface_.telemetry.counters->completed, cancelled ? 2u : 3u);
    EXPECT_EQ(interface_.telemetry.counters->cancelled, cancelled ? 1u : 0u);

    std::vector<Cohort> cohorts;
    ASSERT_NO_FATAL_FAILURE(ReadCohorts(cohorts));
    uint64_t tail = 0, pair = 0, successor = 0;
    const loom_service_text_span_record_t* released = nullptr;
    for (const auto& cohort : cohorts) {
      const auto& spans = cohort.spans;
      if (spans.count(1) && spans.count(2)) {
        const auto& a = spans.at(1);
        const auto& b = spans.at(2);
        if (a.prefill && a.select && b.verification_epochs) {
          tail = a.epoch;
        }
        if (!pair && a.verification_epochs && b.verification_epochs) {
          pair = a.epoch;
          EXPECT_EQ(a.tokens, 4u);
          EXPECT_EQ(b.tokens, 4u);
          released = cancelled == 1 ? &a : &b;
        }
      }
      if (!successor && spans.count(3)) {
        successor = cohort.epoch.epoch;
        ASSERT_NE(released, nullptr);
        EXPECT_EQ(spans.at(3).position, 0u);
        EXPECT_EQ(spans.at(3).row, released->row);
        EXPECT_NE(spans.at(3).session, released->session);
        EXPECT_TRUE(spans.count(cancelled == 1 ? 2 : 1));
      }
    }
    EXPECT_GT(tail, 0u);
    EXPECT_EQ(pair, tail + 1);
    EXPECT_EQ(pair, pair_cohort.at("epoch"));
    EXPECT_GT(successor, pair);
    const auto idle = Sample(interface_);
    EXPECT_EQ(idle.size(), 1u);
    EXPECT_TRUE(idle.count("text"));
  }

  void CheckSeparateProgress(size_t epochs, size_t tokens, size_t spans,
                             const std::array<std::string, 3>& prompts,
                             size_t limit = 10) {
    ASSERT_NO_FATAL_FAILURE(StartOwner(epochs,
                                       LOOM_SERVICE_TEXT_PACKING_SEPARATE,
                                       prompts.size(), tokens, spans));
    std::array<Client, 3> clients;
    for (size_t i = 0; i < clients.size(); ++i) {
      clients[i] = Queue(prompts[i], limit);
    }
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
    for (size_t i = 0; i < clients.size(); ++i) {
      CheckReply(clients[i], prompts[i], limit);
    }

    // Nonstreaming clients stay eligible through final selection. Count
    // owner turns, since a device continuation can only serve the same lease.
    std::vector<Cohort> cohorts;
    ASSERT_NO_FATAL_FAILURE(ReadCohorts(cohorts));
    std::array<size_t, 3> last = {}, consumed = {}, outputs = {};
    size_t continuations = 0;
    for (size_t i = 0; i < cohorts.size(); ++i) {
      const auto& cohort = cohorts[i];
      continuations += cohort.epoch.device_epochs == 2;
      ASSERT_FALSE(cohort.spans.empty());
      size_t scheduled = 0;
      for (const auto& [request, span] : cohort.spans) {
        SCOPED_TRACE(::testing::Message()
                     << "turn " << i + 1 << " request " << request);
        ASSERT_GE(request, 1u);
        ASSERT_LE(request, prompts.size());
        const auto index = request - 1;
        EXPECT_LE(i + 1 - last[index], prompts.size());
        last[index] = i + 1;
        EXPECT_EQ(span.prefill, cohort.spans.begin()->second.prefill);
        if (!span.prefill && span.output_limit) {
          EXPECT_EQ(span.tokens, 4u);
        }
        scheduled += span.tokens;
        consumed[index] += span.consumed_tokens;
        outputs[index] += span.output_tokens;
      }
      EXPECT_LE(scheduled, tokens);
      EXPECT_LE(cohort.spans.size(), spans);
    }
    EXPECT_EQ(continuations != 0, epochs == 2);
    for (size_t i = 0; i < prompts.size(); ++i) {
      const auto reply = Oracle::Complete(prompts[i], limit);
      const auto selected = reply.size() + (reply.size() < limit);
      EXPECT_EQ(outputs[i], selected);
      EXPECT_EQ(consumed[i], prompts[i].size() + selected - 1);
    }
  }

  void CheckAdaptiveSchedulingQuantum(size_t epochs) {
    ASSERT_NO_FATAL_FAILURE(StartOwner(epochs, LOOM_SERVICE_TEXT_PACKING_MIXED,
                                       2, 8, 2,
                                       /*scheduling_quantum=*/1));
    const auto generation = Queue("a", 10);
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
        interface_, [&] { return Idle() || RequestHasOutput(1); }));
    ASSERT_FALSE(Idle());

    const std::string prompt(37, 'x');
    const auto prefill = Queue(prompt, 2);
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
    CheckReply(generation, "a", 10);
    CheckReply(prefill, prompt, 2);

    std::vector<Cohort> cohorts;
    ASSERT_NO_FATAL_FAILURE(ReadCohorts(cohorts));
    const loom_service_text_epoch_record_t* search = nullptr;
    const loom_service_text_epoch_record_t* reduced = nullptr;
    for (const auto& cohort : cohorts) {
      const auto& epoch = cohort.epoch;
      EXPECT_EQ(epoch.scheduling_quantum_target_ns, 1u);
      EXPECT_LE(epoch.minimum_scheduled_tokens, epoch.selected_token_limit);
      EXPECT_LE(epoch.scheduled_tokens, epoch.selected_token_limit);
      if (!epoch.scheduling_quantum_contended) {
        continue;
      }
      EXPECT_GT(epoch.prefill_tokens, 0u);
      if (!search && epoch.scheduling_quantum_state ==
                         LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_SEARCH) {
        search = &epoch;
      } else if (search &&
                 epoch.scheduling_quantum_state !=
                     LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_SEARCH &&
                 epoch.selected_token_limit < search->selected_token_limit) {
        reduced = &epoch;
      }
    }
    ASSERT_NE(search, nullptr);
    ASSERT_NE(reduced, nullptr);
    EXPECT_TRUE(reduced->scheduling_quantum_state ==
                    LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_TRACK ||
                reduced->scheduling_quantum_state ==
                    LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_FLOOR);
    if (reduced->scheduling_quantum_state ==
        LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_FLOOR) {
      EXPECT_EQ(reduced->selected_token_limit,
                reduced->minimum_scheduled_tokens);
    }
  }

  // Released before the underlying model and transport.
  loom_serve_text_service_t* service_ = nullptr;
  // The test drives the production owner at submission and retirement
  // boundaries.
  loom_serve_service_t interface_ = {};
};

TEST_F(DraftedTextServiceTest, MixedVerifiersCompleteAndAdmitQueuedRequest) {
  CheckTransition(0);
}

TEST_F(DraftedTextServiceTest, CancellingLongRequestRetiresPairedVerification) {
  CheckTransition(1);
}

TEST_F(DraftedTextServiceTest,
       CancellingShortRequestRetiresPairedVerification) {
  CheckTransition(2);
}

TEST_F(DraftedTextServiceTest, DeviceContinuationPreservesTargetSequence) {
  ASSERT_NO_FATAL_FAILURE(StartOwner(2));
  const std::string prompt(23, 'x');
  const auto first = Queue(prompt);
  const auto second = Queue("a");
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
  CheckReply(first, prompt);
  CheckReply(second, "a");
  std::vector<Cohort> cohorts;
  ASSERT_NO_FATAL_FAILURE(ReadCohorts(cohorts));
  uint64_t continued = 0, paired = 0, accepted = 0, proposed = 0;
  for (const auto& cohort : cohorts) {
    continued += cohort.epoch.continued_prefill_tokens;
    accepted += cohort.epoch.accepted_draft_inputs;
    proposed += cohort.epoch.proposed_tokens;
    for (const auto& span : cohort.spans) {
      paired += span.second.verification_epochs == 2;
    }
  }
  EXPECT_GT(continued, 0u);
  EXPECT_GT(paired, 0u);
  EXPECT_GT(accepted, 0u);
  EXPECT_GT(proposed, accepted);

  // Both rows must retain every selected ID except the final prediction,
  // including inputs accepted in the second verifier epoch.
  for (const auto& seed : {prompt, std::string("a")}) {
    const auto history = seed + Oracle::Complete(seed, 8);
    const auto next = Queue(history + "b", 1);
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
    const auto reply = Read(next.socket);
    EXPECT_NE(reply.find("\"cached_tokens\":" +
                         std::to_string(history.size() - 1) + "}"),
              std::string::npos)
        << reply;
    EXPECT_NE(reply.find("\"content\":\"" + Oracle::Complete(history + "b", 1) +
                         "\""),
              std::string::npos)
        << reply;
  }
}

TEST_F(DraftedTextServiceTest, AdaptiveQuantumReducesContendedPublication) {
  CheckAdaptiveSchedulingQuantum(1);
}

TEST_F(DraftedTextServiceTest,
       AdaptiveQuantumBudgetsCompleteContinuationGroup) {
  CheckAdaptiveSchedulingQuantum(2);
}

TEST_F(DraftedTextServiceTest, CallerProposalsStopAtFirstMismatch) {
  ASSERT_NO_FATAL_FAILURE(StartOwner(1));
  const int32_t prompt = Oracle::Id('a');
  const auto select = LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT;
  const loom_serve_text_span_t known = {0, 1, &prompt, select};
  IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, 1, &known));

  // The target predicts b, b, a, a. Consume the anchor and the matching
  // proposal. A later match cannot repair the gap at x.
  const int32_t tokens[] = {Oracle::Id('b'), Oracle::Id('b'), Oracle::Id('x'),
                            Oracle::Id('a')};
  const loom_serve_text_span_t verifier = {0, 4, tokens, select};
  const uint32_t limit = 4;
  loom_serve_text_result_t result;
  IREE_ASSERT_OK(loom_serve_text_model_verify(model_, 1, &verifier, &limit,
                                              nullptr, &result));
  EXPECT_EQ(result.known_count, 0u);
  EXPECT_EQ(result.verification_count, 1u);
  EXPECT_EQ(result.proposal_count, 3u);
  EXPECT_EQ(result.consumed_count, 2u);
  ASSERT_EQ(result.output_count, 2u);
  EXPECT_EQ(result.tokens[0], Oracle::Id('b'));
  EXPECT_EQ(result.tokens[1], Oracle::Id('a'));
  EXPECT_EQ(loom_serve_text_row_position(loom_serve_text_model_row(model_, 0)),
            3u);
}

TEST_F(DraftedTextServiceTest, VerificationStopsBoundEachPackedAcceptedPrefix) {
  constexpr size_t kRowCount = 5;
  ASSERT_NO_FATAL_FAILURE(
      StartOwner(1, LOOM_SERVICE_TEXT_PACKING_MIXED, kRowCount, 20, kRowCount));
  EXPECT_EQ(loom_serve_text_model_verification_stop_capacity(model_), 4u);

  const auto select = LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT;
  const int32_t prompts[kRowCount] = {
      Oracle::Id('b'), Oracle::Id('a'), Oracle::Id('b'),
      Oracle::Id('b'), Oracle::Id('b'),
  };
  std::array<loom_serve_text_span_t, kRowCount> known;
  for (size_t i = 0; i < known.size(); ++i) {
    known[i] = {i, 1, &prompts[i], select};
  }
  IREE_ASSERT_OK(
      loom_serve_text_model_epoch(model_, known.size(), known.data()));

  // Independent histories make each stop distinct from its pending anchor and
  // any earlier target prediction. Stop the first three rows at a different
  // accepted-prefix boundary. The fourth row has an empty record and the fifth
  // uses the legacy entry point.
  const int32_t tokens[kRowCount][4] = {
      {Oracle::Id('a'), Oracle::Id('x'), Oracle::Id('a'), Oracle::Id('b')},
      {Oracle::Id('b'), Oracle::Id('b'), Oracle::Id('a'), Oracle::Id('a')},
      {Oracle::Id('a'), Oracle::Id('x'), Oracle::Id('a'), Oracle::Id('b')},
      {Oracle::Id('a'), Oracle::Id('x'), Oracle::Id('a'), Oracle::Id('b')},
      {Oracle::Id('a'), Oracle::Id('x'), Oracle::Id('a'), Oracle::Id('b')},
  };
  std::array<loom_serve_text_span_t, kRowCount> verifiers;
  std::array<uint32_t, kRowCount> limits;
  for (size_t i = 0; i < verifiers.size(); ++i) {
    verifiers[i] = {i, 4, tokens[i], select};
    limits[i] = 4;
  }
  std::array<loom_serve_text_verification_stops_t, 4> stops = {};
  stops[0] = {4, {100, 101, 102, Oracle::Id('x')}};
  stops[1] = {1, {Oracle::Id('a')}};
  stops[2] = {1, {Oracle::Id('b')}};
  std::array<loom_serve_text_result_t, 4> results;
  IREE_ASSERT_OK(loom_serve_text_model_verify_with_verification_stops(
      model_, results.size(), verifiers.data(), limits.data(), stops.data(),
      nullptr, results.data()));

  const uint32_t expected_counts[] = {1, 2, 3, 4};
  const int32_t expected_tokens[][4] = {
      {Oracle::Id('x')},
      {Oracle::Id('b'), Oracle::Id('a')},
      {Oracle::Id('x'), Oracle::Id('a'), Oracle::Id('b')},
      {Oracle::Id('x'), Oracle::Id('a'), Oracle::Id('b'), Oracle::Id('a')},
  };
  for (size_t i = 0; i < results.size(); ++i) {
    SCOPED_TRACE(i);
    const auto& result = results[i];
    EXPECT_EQ(result.known_count, 0u);
    EXPECT_EQ(result.verification_count, 1u);
    EXPECT_EQ(result.proposal_count, 3u);
    EXPECT_EQ(result.consumed_count, expected_counts[i]);
    ASSERT_EQ(result.output_count, expected_counts[i]);
    for (size_t j = 0; j < result.output_count; ++j) {
      EXPECT_EQ(result.tokens[j], expected_tokens[i][j]);
    }
    const auto* row = loom_serve_text_model_row(model_, i);
    EXPECT_EQ(loom_serve_text_row_position(row), 1 + expected_counts[i]);
    EXPECT_EQ(loom_serve_text_row_token(row),
              expected_tokens[i][expected_counts[i] - 1]);
  }

  loom_serve_text_result_t legacy_result;
  IREE_ASSERT_OK(loom_serve_text_model_verify(
      model_, 1, &verifiers.back(), &limits.back(), nullptr, &legacy_result));
  const auto& empty_result = results.back();
  EXPECT_EQ(legacy_result.consumed_count, empty_result.consumed_count);
  EXPECT_EQ(legacy_result.known_count, empty_result.known_count);
  EXPECT_EQ(legacy_result.output_count, empty_result.output_count);
  EXPECT_EQ(legacy_result.verification_count, empty_result.verification_count);
  EXPECT_EQ(legacy_result.proposal_count, empty_result.proposal_count);
  for (size_t i = 0; i < legacy_result.output_count; ++i) {
    EXPECT_EQ(legacy_result.tokens[i], empty_result.tokens[i]);
  }
}

TEST_F(DraftedTextServiceTest,
       VerificationStopSuppressesPreissuedVerifierContinuation) {
  ASSERT_NO_FATAL_FAILURE(StartOwner(1));
  const int32_t prompt = Oracle::Id('b');
  const auto select = LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT;
  const loom_serve_text_span_t known = {0, 1, &prompt, select};
  IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, 1, &known));

  const int32_t tokens[] = {Oracle::Id('a'), Oracle::Id('x'), Oracle::Id('a'),
                            Oracle::Id('b')};
  const loom_serve_text_span_t verifier = {0, std::size(tokens), tokens,
                                           select};
  const uint32_t limit = 7;
  const auto propose = select | LOOM_SERVICE_TEXT_SPAN_FLAG_PROPOSE;
  const loom_serve_text_span_t next = {0, std::size(tokens), nullptr, propose};
  const loom_serve_text_continuation_t continuation = {1, &next, &limit};
  const loom_serve_text_verification_stops_t stops = {1, {Oracle::Id('b')}};
  loom_serve_text_result_t result;
  IREE_ASSERT_OK(loom_serve_text_model_verify_with_verification_stops(
      model_, 1, &verifier, &limit, &stops, &continuation, &result));

  EXPECT_EQ(result.known_count, 0u);
  EXPECT_EQ(result.verification_count, 1u);
  EXPECT_EQ(result.proposal_count, 3u);
  EXPECT_EQ(result.consumed_count, 3u);
  ASSERT_EQ(result.output_count, 3u);
  EXPECT_EQ(result.tokens[0], Oracle::Id('x'));
  EXPECT_EQ(result.tokens[1], Oracle::Id('a'));
  EXPECT_EQ(result.tokens[2], Oracle::Id('b'));
  const auto* row = loom_serve_text_model_row(model_, 0);
  EXPECT_EQ(loom_serve_text_row_position(row), 4u);
  EXPECT_EQ(loom_serve_text_row_token(row), Oracle::Id('b'));
}

TEST_F(DraftedTextServiceTest,
       KnownSelectionStopSuppressesSpeculativeContinuation) {
  ASSERT_NO_FATAL_FAILURE(StartOwner(1));
  const int32_t prompt = Oracle::Id('b');
  const auto select = LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT;
  const loom_serve_text_span_t known = {0, 1, &prompt, select};
  const uint32_t known_limit = 0;
  const auto propose = select | LOOM_SERVICE_TEXT_SPAN_FLAG_PROPOSE;
  const loom_serve_text_span_t next = {0, 4, nullptr, propose};
  const uint32_t next_limit = 5;
  const loom_serve_text_continuation_t continuation = {1, &next, &next_limit};
  const loom_serve_text_verification_stops_t stops = {1, {Oracle::Id('a')}};
  loom_serve_text_result_t result;
  IREE_ASSERT_OK(loom_serve_text_model_verify_with_verification_stops(
      model_, 1, &known, &known_limit, &stops, &continuation, &result));

  EXPECT_EQ(result.known_count, 1u);
  EXPECT_EQ(result.verification_count, 0u);
  EXPECT_EQ(result.proposal_count, 0u);
  EXPECT_EQ(result.consumed_count, 1u);
  ASSERT_EQ(result.output_count, 1u);
  EXPECT_EQ(result.tokens[0], Oracle::Id('a'));
  const auto* row = loom_serve_text_model_row(model_, 0);
  EXPECT_EQ(loom_serve_text_row_position(row), 1u);
  EXPECT_EQ(loom_serve_text_row_token(row), Oracle::Id('a'));
}

TEST_F(DraftedTextServiceTest, InvalidVerificationStopsPreservePendingState) {
  ASSERT_NO_FATAL_FAILURE(StartOwner(1));
  const int32_t prompt = Oracle::Id('b');
  const auto select = LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT;
  const loom_serve_text_span_t known = {0, 1, &prompt, select};
  IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, 1, &known));

  const int32_t tokens[] = {Oracle::Id('a'), Oracle::Id('x'), Oracle::Id('a'),
                            Oracle::Id('b')};
  const loom_serve_text_span_t verifier = {0, std::size(tokens), tokens,
                                           select};
  const uint32_t limit = 4;
  auto expect_rejected =
      [&](iree_status_code_t expected,
          const loom_serve_text_span_t& submitted_span,
          const uint32_t* submitted_limit,
          const loom_serve_text_verification_stops_t& submitted_stops) {
        loom_serve_text_result_t result = {};
        IREE_EXPECT_STATUS_IS(
            expected, loom_serve_text_model_verify_with_verification_stops(
                          model_, 1, &submitted_span, submitted_limit,
                          &submitted_stops, nullptr, &result));
        const auto* row = loom_serve_text_model_row(model_, 0);
        EXPECT_EQ(loom_serve_text_row_position(row), 1u);
        EXPECT_EQ(loom_serve_text_row_token(row), Oracle::Id('a'));
      };

  const loom_serve_text_verification_stops_t too_many = {5, {}};
  expect_rejected(IREE_STATUS_OUT_OF_RANGE, verifier, &limit, too_many);
  const loom_serve_text_verification_stops_t negative = {1, {-1}};
  expect_rejected(IREE_STATUS_INVALID_ARGUMENT, verifier, &limit, negative);
  const loom_serve_text_verification_stops_t terminal = {1, {3}};
  expect_rejected(IREE_STATUS_INVALID_ARGUMENT, verifier, &limit, terminal);
  const loom_serve_text_verification_stops_t duplicate = {
      2, {Oracle::Id('x'), Oracle::Id('x')}};
  expect_rejected(IREE_STATUS_INVALID_ARGUMENT, verifier, &limit, duplicate);
  const loom_serve_text_verification_stops_t anchor = {1, {Oracle::Id('a')}};
  expect_rejected(IREE_STATUS_INVALID_ARGUMENT, verifier, &limit, anchor);

  const int32_t pending = Oracle::Id('a');
  const loom_serve_text_span_t ordinary = {0, 1, &pending, select};
  const uint32_t ordinary_limit = 0;
  const loom_serve_text_verification_stops_t speculative_only = {
      1, {Oracle::Id('x')}};
  expect_rejected(IREE_STATUS_INVALID_ARGUMENT, ordinary, &ordinary_limit,
                  speculative_only);

  loom_serve_text_result_t result;
  IREE_ASSERT_OK(loom_serve_text_model_verify_with_verification_stops(
      model_, 1, &verifier, &limit, &speculative_only, nullptr, &result));
  EXPECT_EQ(result.consumed_count, 1u);
  ASSERT_EQ(result.output_count, 1u);
  EXPECT_EQ(result.tokens[0], Oracle::Id('x'));
  const auto* row = loom_serve_text_model_row(model_, 0);
  EXPECT_EQ(loom_serve_text_row_position(row), 2u);
  EXPECT_EQ(loom_serve_text_row_token(row), Oracle::Id('x'));
}

TEST_F(DraftedTextServiceTest, EpochMustFitAnchorAndAllProposals) {
  auto options = ModelOptions();
  options.span_capacity = 2;
  options.prefill_capacity = 3;
  options.draft_depth = 3;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_model_allocate(device_, storage_owner_, &options,
                                     host_allocator_, &model_));
  EXPECT_EQ(model_, nullptr);
}

TEST_F(DraftedTextServiceTest, SeparateVerifiersShareTokenBudgetWithPrompt) {
  CheckSeparateProgress(1, 4, 3, {"a", "b", std::string(23, 'x')});
}

TEST_F(DraftedTextServiceTest, SeparateOneTokenTailAndFinalDecodes) {
  // After the first four inputs, all three rows need one input position.
  // Only the last row is still prefilling.
  CheckSeparateProgress(1, 4, 3, {"a", "b", "xxx"}, 2);
}

TEST_F(DraftedTextServiceTest, SeparatePromptsShareSpanBudgetWithVerifier) {
  CheckSeparateProgress(1, 8, 1,
                        {std::string(67, 'x'), "a", std::string(69, 'b')});
}

TEST_F(DraftedTextServiceTest, ContinuingPromptsYieldToInterleavedVerifier) {
  CheckSeparateProgress(2, 8, 3,
                        {std::string(67, 'x'), "ab", std::string(69, 'b')});
}

TEST_F(DraftedTextServiceTest, ContinuingVerifiersYieldToInterleavedPrompt) {
  CheckSeparateProgress(2, 8, 3, {"a", std::string(67, 'x'), "b"});
}

TEST_F(DraftedTextServiceTest, CancelledPhasePriorityIsReusedByQueuedClient) {
  ASSERT_NO_FATAL_FAILURE(
      StartOwner(1, LOOM_SERVICE_TEXT_PACKING_SEPARATE, 3, 4, 3));
  const auto first = Queue("a");
  const auto second = Queue("b");
  const auto prompt = Queue(std::string(23, 'x'));
  const auto successor = Queue("abxa");
  ASSERT_FALSE(HasFatalFailure());
  // One verifier fits per turn. During the second verifier's lease the
  // omitted prompt has next priority, but no ownership of the next turn.
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
    return Idle() ||
           (interface_.telemetry.counters->batches == 2 &&
            std::strcmp(interface_.snapshot(interface_.runtime.self).phase,
                        "execute") == 0);
  }));
  ASSERT_EQ(interface_.snapshot(interface_.runtime.self).queued_requests, 1u);
  ASSERT_NO_FATAL_FAILURE(Disconnect(prompt));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
  CheckReply(first, "a");
  CheckReply(second, "b");
  CheckReply(successor, "abxa");
  EXPECT_EQ(interface_.telemetry.counters->cancelled, 1u);
  EXPECT_EQ(interface_.telemetry.counters->completed, 3u);
  std::vector<Cohort> cohorts;
  ASSERT_NO_FATAL_FAILURE(ReadCohorts(cohorts));
  ASSERT_GE(cohorts.size(), 4u);
  ASSERT_TRUE(cohorts.front().spans.count(3));
  EXPECT_EQ(cohorts[1].epoch.verifications, 1u);
  EXPECT_EQ(cohorts[2].epoch.verifications, 1u);
  const auto released = cohorts.front().spans.at(3).row;
  bool reused = false;
  for (size_t i = 1; i < cohorts.size(); ++i) {
    EXPECT_FALSE(cohorts[i].spans.count(3));
    if (cohorts[i].spans.count(4)) {
      EXPECT_EQ(cohorts[i].spans.at(4).row, released);
      reused = true;
    }
  }
  EXPECT_TRUE(reused);
}

TEST_F(DraftedTextServiceTest, ReturningCreditRejoinsContinuingPrompts) {
  ASSERT_NO_FATAL_FAILURE(
      StartOwner(2, LOOM_SERVICE_TEXT_PACKING_SEPARATE, 3, 8, 3));
  const std::string left(67, 'x');
  const std::string right(69, 'b');
  const auto first = Queue(left);
  loom_serve::testing::text::StalledClient stalled;
  ASSERT_NO_FATAL_FAILURE(
      stalled.Send(server_, Request(Message("user", "ab"))));
  loom_serve_http_claim_t* connection = nullptr;
  ASSERT_NO_FATAL_FAILURE(AcceptLoopback(interface_, &connection));
  const auto third = Queue(right);
  ASSERT_FALSE(HasFatalFailure());

  // The streaming headers occupy the client's only send credit. Both peers
  // can keep prefilling after the middle row selects its first token.
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      interface_, [&] { return interface_.telemetry.counters->batches >= 4; }));
  stalled.WaitUntilSendCreditExhausted();
  const auto snapshot = interface_.snapshot(interface_.runtime.self);
  ASSERT_EQ(snapshot.active_requests, 3u);
  ASSERT_STREQ(snapshot.phase, "execute");
  const size_t issued = interface_.telemetry.counters->batches + 1;

  // Wait for real transport credit before driving another owner turn. The
  // already issued cohort keeps its lease through both device epochs.
  std::string response;
  std::thread reader([&] {
    response = stalled.Read();
    stalled.Close();
  });
  stalled.WaitUntilSendCreditAvailable();
  EXPECT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
  reader.join();
  EXPECT_EQ(Content(response), Oracle::Complete("ab", 16));
  CheckReply(first, left);
  CheckReply(third, right);

  std::vector<Cohort> cohorts;
  ASSERT_NO_FATAL_FAILURE(ReadCohorts(cohorts));
  ASSERT_GT(cohorts.size(), issued);
  ASSERT_TRUE(cohorts[0].spans.count(2));
  EXPECT_EQ(cohorts[0].spans.at(2).output_tokens, 1u);
  for (size_t i = 1; i < issued; ++i) {
    EXPECT_EQ(cohorts[i].epoch.device_epochs, 2u);
    EXPECT_TRUE(cohorts[i].spans.count(1));
    EXPECT_FALSE(cohorts[i].spans.count(2));
    EXPECT_TRUE(cohorts[i].spans.count(3));
  }
  size_t resumed = issued;
  while (resumed < cohorts.size() && !cohorts[resumed].spans.count(2)) {
    ++resumed;
  }
  ASSERT_LT(resumed, cohorts.size());
  EXPECT_LT(resumed - issued, 3u);
  EXPECT_GT(cohorts[resumed].spans.at(2).verification_epochs, 0u);
}

}  // namespace
