// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_TESTING_REQUEST_HISTORY_H_
#define LOOM_SERVE_TESTING_REQUEST_HISTORY_H_

#include <cstdint>
#include <cstring>
#include <vector>

#include "iree/testing/gtest.h"
#include "loom/runtime/telemetry/stream.h"
#include "loom/service/outcome.h"
#include "loom/service/telemetry/record.h"

namespace loom_serve::testing {

// Checks a quiescent request whose entire lifetime fits in the retained
// history. Every diagnostic belongs between a single begin and end.
inline void ExpectRequestHistory(const loom_runtime_telemetry_stream_t* stream,
                                 uint64_t request,
                                 loom_service_telemetry_outcome_t outcome,
                                 uint64_t code,
                                 const std::vector<uint64_t>& causes) {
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

}  // namespace loom_serve::testing

#endif  // LOOM_SERVE_TESTING_REQUEST_HISTORY_H_
