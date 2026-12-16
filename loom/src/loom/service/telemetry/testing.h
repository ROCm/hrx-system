// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVICE_TELEMETRY_TESTING_H_
#define LOOM_SERVICE_TELEMETRY_TESTING_H_

#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "iree/base/api.h"
#include "iree/base/status_cc.h"
#include "iree/testing/gtest.h"
#include "loom/runtime/telemetry/stream.h"
#include "loom/service/diagnostic.h"
#include "loom/service/outcome.h"
#include "loom/service/telemetry/latency.h"
#include "loom/service/telemetry/lifecycle.h"
#include "loom/service/telemetry/record.h"

namespace loom_service::testing {

// A host that renders the complete borrowed view during the callback. Read
// the collected values on the service owner or after it has joined.
struct RequestDiagnostic {
  // Deployment name supplied by the host.
  std::string model;
  // Identity of the optional history.
  uint64_t stream_ordinal;
  // Owner-local receipt serial.
  uint64_t request;
  // Final work decision.
  loom_service_work_result_t work;
  // Submission decision, independent of work.
  loom_service_delivery_result_t delivery;
  // Public reason selected by the owner.
  std::string summary;
  // Private work cause, including any available annotations and stack.
  std::string work_status;
  // Private submission cause, independent of the work cause.
  std::string delivery_status;

  bool delivery_is_primary() const {
    return loom_service_delivery_is_primary(work, delivery);
  }
};

inline loom_service_request_diagnostic_sink_t CollectDiagnostics(
    std::vector<RequestDiagnostic>* diagnostics) {
  return {
      [](void* self, const loom_service_request_diagnostic_t* diagnostic) {
        const auto model = diagnostic->model;
        const auto summary = diagnostic->work_summary;
        static_cast<std::vector<RequestDiagnostic>*>(self)->push_back(
            {std::string(model.data, model.size), diagnostic->stream_ordinal,
             diagnostic->request, diagnostic->work, diagnostic->delivery,
             summary.size ? std::string(summary.data, summary.size) : "",
             iree::Status::ToString(diagnostic->work_status),
             iree::Status::ToString(diagnostic->delivery_status)});
      },
      diagnostics};
}

enum class History { kPrivate, kBorrowed, kOverwritten, kDisabled };
inline const auto kHistories =
    ::testing::Values(History::kPrivate, History::kBorrowed,
                      History::kOverwritten, History::kDisabled);

inline iree_status_t ConfigureHistory(
    History history, iree_allocator_t allocator,
    loom_service_history_mode_t* out_mode,
    loom_runtime_telemetry_stream_t** out_stream) {
  *out_mode = LOOM_SERVICE_HISTORY_DEFAULT;
  *out_stream = nullptr;
  switch (history) {
    case History::kPrivate:
      break;
    case History::kBorrowed:
    case History::kOverwritten:
      return loom_runtime_telemetry_stream_allocate(
          history == History::kBorrowed ? 256 : 1, allocator, out_stream);
    case History::kDisabled:
      *out_mode = LOOM_SERVICE_HISTORY_DISABLED;
      break;
  }
  return iree_ok_status();
}

inline void CheckHistory(History history,
                         loom_runtime_telemetry_stream_t* stream,
                         const loom_runtime_telemetry_stream_t* actual) {
  EXPECT_EQ(actual == nullptr, history == History::kDisabled);
  if (stream) {
    EXPECT_EQ(actual, stream);
  }
  if (history == History::kOverwritten) {
    uint64_t cursor = 0;
    loom_runtime_telemetry_record_t record;
    EXPECT_EQ(loom_runtime_telemetry_stream_read(stream, &cursor, &record),
              LOOM_RUNTIME_TELEMETRY_READ_GAP);
    EXPECT_GT(cursor, 0u);
  }
}

inline uint64_t SampleCount(
    const loom_service_telemetry_latency_histogram_t& histogram) {
  uint64_t count = 0;
  for (const auto bucket : histogram.buckets) {
    count += bucket;
  }
  return count;
}

// Checks a quiescent request whose entire lifetime fits in the retained
// history. Every diagnostic belongs between a single begin and end.
inline void ExpectRequestHistory(const loom_runtime_telemetry_stream_t* stream,
                                 uint64_t request,
                                 loom_service_telemetry_outcome_t outcome,
                                 uint64_t code,
                                 const std::vector<uint64_t>& causes,
                                 std::string_view first_cause_prefix = {}) {
  ASSERT_NE(stream, nullptr);
  const uint64_t head = loom_runtime_telemetry_stream_head(stream);
  uint64_t cursor = 0;
  bool begun = false;
  bool ended = false;
  std::vector<uint64_t> observed;
  while (cursor < head) {
    loom_runtime_telemetry_record_t record;
    ASSERT_EQ(loom_runtime_telemetry_stream_read(stream, &cursor, &record),
              LOOM_RUNTIME_TELEMETRY_READ_RECORD);
    if (record.request != request) {
      continue;
    }
    if (record.event == &LOOM_SERVICE_TELEMETRY_REQUEST_BEGIN) {
      EXPECT_FALSE(begun);
      begun = true;
    } else if (record.event == &LOOM_SERVICE_TELEMETRY_ERROR) {
      EXPECT_TRUE(begun);
      EXPECT_FALSE(ended);
      loom_service_telemetry_diagnostic_t cause;
      std::memcpy(&cause, record.data.words, sizeof(cause));
      if (observed.empty() && !first_cause_prefix.empty()) {
        const std::string_view message(cause.message, cause.length);
        EXPECT_EQ(message.substr(0, first_cause_prefix.size()),
                  first_cause_prefix);
      }
      observed.push_back(cause.code);
    } else if (record.event == &LOOM_SERVICE_TELEMETRY_REQUEST_END) {
      EXPECT_TRUE(begun);
      EXPECT_FALSE(ended);
      ended = true;
      loom_service_telemetry_end_record_t end;
      std::memcpy(&end, record.data.words, sizeof(end));
      EXPECT_EQ(end.outcome, static_cast<uint64_t>(outcome));
      EXPECT_EQ(end.diagnostic.code, code);
    }
  }
  EXPECT_TRUE(ended);
  EXPECT_EQ(observed, causes);
}

}  // namespace loom_service::testing

#endif  // LOOM_SERVICE_TELEMETRY_TESTING_H_
