// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/service/telemetry/latency.h"

#include <cstring>
#include <initializer_list>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/telemetry/stream.h"
#include "loom/service/outcome.h"
#include "loom/service/telemetry/lifecycle.h"
#include "loom/service/telemetry/record.h"

namespace {

TEST(RequestOutcomeTest, WorkAndDeliverySettleOnce) {
  using Outcome = loom_service_telemetry_outcome_t;
  const Outcome expected[4][3] = {
      {LOOM_SERVICE_TELEMETRY_COMPLETED, LOOM_SERVICE_TELEMETRY_CANCELLED,
       LOOM_SERVICE_TELEMETRY_FAILED},
      {LOOM_SERVICE_TELEMETRY_REJECTED, LOOM_SERVICE_TELEMETRY_CANCELLED,
       LOOM_SERVICE_TELEMETRY_FAILED},
      {LOOM_SERVICE_TELEMETRY_FAILED, LOOM_SERVICE_TELEMETRY_FAILED,
       LOOM_SERVICE_TELEMETRY_FAILED},
      {LOOM_SERVICE_TELEMETRY_CANCELLED, LOOM_SERVICE_TELEMETRY_CANCELLED,
       LOOM_SERVICE_TELEMETRY_FAILED},
  };
  const iree_status_code_t work_codes[] = {
      IREE_STATUS_OK, IREE_STATUS_INVALID_ARGUMENT, IREE_STATUS_DATA_LOSS,
      IREE_STATUS_CANCELLED};
  loom_service_telemetry_counters_t counters = {};
  for (auto work : {LOOM_SERVICE_WORK_COMPLETED, LOOM_SERVICE_WORK_DECLINED,
                    LOOM_SERVICE_WORK_FAILED, LOOM_SERVICE_WORK_CANCELLED}) {
    for (auto delivery :
         {LOOM_SERVICE_DELIVERY_ACCEPTED, LOOM_SERVICE_DELIVERY_WITHDRAWN,
          LOOM_SERVICE_DELIVERY_FAILED}) {
      const auto work_status = iree_status_from_code(work_codes[work]);
      const auto delivery_status =
          iree_status_from_code(delivery == LOOM_SERVICE_DELIVERY_FAILED
                                    ? IREE_STATUS_RESOURCE_EXHAUSTED
                                    : IREE_STATUS_OK);
      const auto result = loom_service_request_result(
          work, work_status, delivery == LOOM_SERVICE_DELIVERY_ACCEPTED,
          delivery_status);
      EXPECT_EQ(expected[work][delivery], result.outcome);
      const auto expected_code =
          expected[work][delivery] == LOOM_SERVICE_TELEMETRY_FAILED &&
                  work != LOOM_SERVICE_WORK_FAILED
              ? IREE_STATUS_RESOURCE_EXHAUSTED
              : work_codes[work];
      EXPECT_EQ(expected_code, iree_status_code(result.primary_status));
      loom_service_telemetry_count_outcome(&counters, result.outcome);
      iree_status_free(work_status);
      iree_status_free(delivery_status);
    }
  }
  EXPECT_EQ(1u, counters.completed);
  EXPECT_EQ(1u, counters.rejected);
  EXPECT_EQ(4u, counters.cancelled);
  EXPECT_EQ(6u, counters.failed);
}

TEST(TelemetryLatency, InclusiveBoundsAndOverflowAreDisjoint) {
  for (size_t outcome = 0; outcome <= LOOM_SERVICE_TELEMETRY_FAILED;
       ++outcome) {
    loom_service_telemetry_latency_t latency = {};
    loom_service_telemetry_latency_observe(&latency.outcomes[outcome], 0);
    uint64_t sum_ns = 0;
    for (size_t i = 0; i + 1 < LOOM_SERVICE_TELEMETRY_LATENCY_BUCKET_COUNT;
         ++i) {
      const uint64_t bound = loom_service_telemetry_latency_bound_ns(i);
      for (uint64_t duration : {bound - 1, bound, bound + 1}) {
        loom_service_telemetry_latency_observe(&latency.outcomes[outcome],
                                               duration);
        sum_ns += duration;
      }
    }
    for (size_t i = 0; i < IREE_ARRAYSIZE(latency.outcomes); ++i) {
      const auto& histogram = latency.outcomes[i];
      EXPECT_EQ(histogram.sum_ns, i == outcome ? sum_ns : 0u);
      for (size_t j = 0; j < LOOM_SERVICE_TELEMETRY_LATENCY_BUCKET_COUNT; ++j) {
        const uint64_t expected =
            i != outcome                                           ? 0
            : j + 1 == LOOM_SERVICE_TELEMETRY_LATENCY_BUCKET_COUNT ? 1
                                                                   : 3;
        EXPECT_EQ(histogram.buckets[j], expected) << i << ":" << j;
      }
    }
  }
}

TEST(TelemetryLatency, MergePreservesIndependentOutcomesAndExactSums) {
  loom_service_telemetry_latency_t accumulated = {};
  for (size_t i = 0; i <= LOOM_SERVICE_TELEMETRY_FAILED; ++i) {
    loom_service_telemetry_latency_t source = {};
    loom_service_telemetry_latency_observe(&source.outcomes[i], 123);
    loom_service_telemetry_latency_observe(&source.outcomes[i], 1000001);
    loom_service_telemetry_latency_observe(&source.first_output, 2500001);
    loom_service_telemetry_latency_merge(&accumulated, &source);
    loom_service_telemetry_latency_merge(&accumulated, &source);
    EXPECT_EQ(source.outcomes[i].sum_ns, 1000124u);
    EXPECT_EQ(source.first_output.sum_ns, 2500001u);
  }
  for (const auto& histogram : accumulated.outcomes) {
    EXPECT_EQ(histogram.sum_ns, 2000248u);
    EXPECT_EQ(histogram.buckets[0], 2u);
    EXPECT_EQ(histogram.buckets[1], 2u);
    for (size_t j = 2; j < LOOM_SERVICE_TELEMETRY_LATENCY_BUCKET_COUNT; ++j) {
      EXPECT_EQ(histogram.buckets[j], 0u);
    }
  }
  EXPECT_EQ(accumulated.first_output.buckets[2], 8u);
  EXPECT_EQ(accumulated.first_output.sum_ns, 20000008u);
}

TEST(TelemetryLatency, RetirementPreservesTokenWorkAndOutcomeIndependently) {
  loom_service_telemetry_t owner = {};
  IREE_ASSERT_OK(
      loom_service_telemetry_initialize(LOOM_SERVICE_HISTORY_DEFAULT, nullptr,
                                        4, 0, iree_allocator_system(), &owner));
  const iree_time_t arrival = iree_time_now();
  const loom_service_telemetry_completion_t completion = {
      .request = loom_service_telemetry_request_begin(&owner, arrival),
      .arrival_time = arrival,
      .input_tokens = (uint64_t{1} << 33) + 7,
      .outcome = LOOM_SERVICE_TELEMETRY_FAILED,
  };
  iree_status_t failure =
      iree_make_status(IREE_STATUS_DATA_LOSS, "collection failed");
  const iree_time_t end =
      loom_service_telemetry_request_end(&owner, &completion, failure);
  iree_status_free(failure);
  EXPECT_EQ(owner.counters.requests, 1u);
  EXPECT_EQ(owner.counters.failed, 1u);
  EXPECT_EQ(owner.latency.outcomes[LOOM_SERVICE_TELEMETRY_FAILED].sum_ns,
            end - arrival);
  uint64_t cursor = 0;
  loom_runtime_telemetry_record_t record;
  for (const auto* event : {&LOOM_SERVICE_TELEMETRY_STREAM_BEGIN,
                            &LOOM_SERVICE_TELEMETRY_REQUEST_BEGIN,
                            &LOOM_SERVICE_TELEMETRY_REQUEST_END}) {
    ASSERT_EQ(
        loom_runtime_telemetry_stream_read(owner.stream, &cursor, &record),
        LOOM_RUNTIME_TELEMETRY_READ_RECORD);
    EXPECT_EQ(record.event, event);
  }
  loom_service_telemetry_deinitialize(&owner);
  EXPECT_EQ(record.time_ns, end);
  EXPECT_EQ(record.request, completion.request);
  loom_service_telemetry_end_record_t result;
  std::memcpy(&result, record.data.words, sizeof(result));
  EXPECT_EQ(result.outcome, uint64_t{LOOM_SERVICE_TELEMETRY_FAILED});
  EXPECT_EQ(result.duration_ns, end - arrival);
  EXPECT_EQ(result.input_tokens, completion.input_tokens);
  EXPECT_EQ(result.diagnostic.code, uint64_t{IREE_STATUS_DATA_LOSS});
}

TEST(TelemetryLatency, FirstOutputEventAndHistogramShareOneObservation) {
  loom_runtime_telemetry_stream_t* stream = nullptr;
  IREE_ASSERT_OK(loom_runtime_telemetry_stream_allocate(
      2, iree_allocator_system(), &stream));
  loom_service_telemetry_latency_t latency = {};
  const iree_time_t arrival_time = iree_time_now();
  loom_service_telemetry_latency_publish_output(&latency, stream, 37,
                                                arrival_time);
  uint64_t cursor = 0;
  loom_runtime_telemetry_record_t record;
  ASSERT_EQ(loom_runtime_telemetry_stream_read(stream, &cursor, &record),
            LOOM_RUNTIME_TELEMETRY_READ_RECORD);
  loom_runtime_telemetry_stream_free(stream);
  EXPECT_EQ(record.event, &LOOM_SERVICE_TELEMETRY_FIRST_OUTPUT);
  EXPECT_EQ(record.request, 37u);
  loom_service_telemetry_first_output_record_t first_output;
  std::memcpy(&first_output, record.data.words, sizeof(first_output));
  EXPECT_EQ(record.time_ns - arrival_time, first_output.duration_ns);
  EXPECT_EQ(latency.first_output.sum_ns, first_output.duration_ns);
  uint64_t count = 0;
  for (const auto bucket : latency.first_output.buckets) {
    count += bucket;
  }
  EXPECT_EQ(count, 1u);
  for (const auto& histogram : latency.outcomes) {
    EXPECT_EQ(histogram.sum_ns, 0u);
    for (const auto bucket : histogram.buckets) {
      EXPECT_EQ(bucket, 0u);
    }
  }
}

}  // namespace
