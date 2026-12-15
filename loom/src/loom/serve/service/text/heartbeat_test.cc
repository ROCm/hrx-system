// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/heartbeat.h"

#include <atomic>
#include <string>
#include <utility>

#include "iree/async/proactor.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/threading/notification.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/serve/telemetry/record.h"
#include "loom/serve/telemetry/sample.h"

namespace {

// Drives only the timer's native dependency. The real arm callback submits
// the deadline and the real owner consumes its completion on a later turn.
struct TimerSubmissions : iree_async_proactor_t {
  TimerSubmissions() {
    static const iree_async_proactor_vtable_t operations = {.submit = Submit};
    iree_async_proactor_initialize(&operations, IREE_SV("heartbeat"),
                                   iree_allocator_system(), this);
  }

  static iree_status_t Submit(iree_async_proactor_t* proactor,
                              iree_async_operation_list_t operations,
                              iree_host_size_t* out_retry_batch_size) {
    auto* self = static_cast<TimerSubmissions*>(proactor);
    EXPECT_EQ(operations.count, 1u);
    if (++self->attempts > self->capacity) {
      return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
    }
    EXPECT_EQ(self->pending, nullptr);
    self->pending = operations.values[0];
    return iree_ok_status();
  }

  void Complete(iree_async_operation_type_t type, iree_status_t status) {
    auto* operation = std::exchange(pending, nullptr);
    ASSERT_NE(operation, nullptr);
    EXPECT_EQ(operation->type, type);
    operation->completion_fn(operation->user_data, operation, status,
                             IREE_ASYNC_COMPLETION_FLAG_NONE);
  }

  // Number of accepted submissions before the next operation is refused.
  size_t capacity = 0;
  // Includes rejected submissions so a rearm after failure is observable.
  size_t attempts = 0;
  // Owned operation until its callback, which can submit the next operation.
  iree_async_operation_t* pending = nullptr;
};

class TextHeartbeatTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_notification_initialize(&notification_);
    Initialize();
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        1, nullptr, iree_async_proactor_pool_options_default(),
        iree_allocator_system(), &pool_));
    IREE_ASSERT_OK(iree_async_proactor_pool_get(pool_, 0, &proactor_));
    IREE_ASSERT_OK(loom_runtime_telemetry_stream_allocate(
        8, iree_allocator_system(), &stream_));
  }

  void TearDown() override {
    Stop();
    loom_serve_text_heartbeat_deinitialize(&heartbeat_);
    loom_runtime_telemetry_stream_free(stream_);
    iree_async_proactor_pool_release(pool_);
    iree_notification_deinitialize(&notification_);
  }

  static void Wake(void* user_data) {
    auto* self = static_cast<TextHeartbeatTest*>(user_data);
    self->wake_count_.fetch_add(1, std::memory_order_release);
    iree_notification_post(&self->notification_, IREE_ALL_WAITERS);
  }

  void Initialize() {
    loom_serve_text_heartbeat_initialize(&heartbeat_);
    loom_runtime_timer_set_observer(&heartbeat_.timer, {Wake, this});
  }

  void Configure(iree_duration_t interval) {
    loom_serve_text_heartbeat_configure(&heartbeat_, proactor_, stream_,
                                        &counters_, interval);
  }

  std::string ReadRecords(uint64_t* cursor) {
    iree_string_builder_t output;
    iree_string_builder_initialize(iree_allocator_system(), &output);
    loom_runtime_telemetry_record_t record;
    while (loom_runtime_telemetry_stream_read(stream_, cursor, &record) ==
           LOOM_RUNTIME_TELEMETRY_READ_RECORD) {
      IREE_EXPECT_OK(
          loom_serve_telemetry_record_format(*cursor - 1, &record, &output));
    }
    const auto view = iree_string_builder_view(&output);
    const std::string result(view.data, view.size);
    iree_string_builder_deinitialize(&output);
    return result;
  }

  void AwaitWake(uint32_t previous_count) {
    for (;;) {
      const auto token = iree_notification_prepare_wait(&notification_);
      if (wake_count_.load(std::memory_order_acquire) != previous_count) {
        iree_notification_cancel_wait(&notification_);
        return;
      }
      iree_notification_commit_wait(&notification_, token, IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
    }
  }

  void Stop() {
    for (;;) {
      const auto token = iree_notification_prepare_wait(&notification_);
      const bool progress =
          loom_serve_text_heartbeat_advance(&heartbeat_, /*stopping=*/true);
      if (!loom_serve_text_heartbeat_is_pending(&heartbeat_)) {
        iree_notification_cancel_wait(&notification_);
        return;
      }
      if (progress) {
        iree_notification_cancel_wait(&notification_);
      } else {
        iree_notification_commit_wait(&notification_, token, IREE_DURATION_ZERO,
                                      IREE_TIME_INFINITE_FUTURE);
      }
    }
  }

  void ConfigureSubmissions(size_t capacity) {
    submissions_.capacity = capacity;
    loom_serve_text_heartbeat_configure(&heartbeat_, &submissions_, stream_,
                                        &counters_, iree_make_duration_ms(1));
  }

  void ExpectFailure(uint64_t cursor, size_t attempts,
                     iree_status_code_t code) {
    EXPECT_FALSE(loom_serve_text_heartbeat_is_pending(&heartbeat_));
    EXPECT_FALSE(loom_serve_text_heartbeat_advance(&heartbeat_, false));
    EXPECT_EQ(submissions_.attempts, attempts);
    EXPECT_EQ(loom_runtime_telemetry_stream_head(stream_), cursor + 1);
    const auto error = ReadRecords(&cursor);
    EXPECT_NE(error.find("\"event\":\"error\""), std::string::npos);
    EXPECT_NE(error.find("\"status\":" + std::to_string(code) + ","),
              std::string::npos);
    EXPECT_NE(error.find("service heartbeat stopped"), std::string::npos);
  }

  // Submission dependency for deterministic failure paths.
  TimerSubmissions submissions_;
  // Production reporter with real intrusive proactor operations.
  loom_serve_text_heartbeat_t heartbeat_ = {};
  // Shared I/O pool, released only after reporter callback retirement.
  iree_async_proactor_pool_t* pool_ = nullptr;
  // Borrowed proactor driven by the pool's normal poll owner.
  iree_async_proactor_t* proactor_ = nullptr;
  // Outer test-owner wake, never waited on by a task worker or callback.
  iree_notification_t notification_;
  // Callback count for explicit readiness, independent of wall-clock sleeps.
  std::atomic<uint32_t> wake_count_{0};
  // Bounded production transport; its readers never hold timer readiness.
  loom_runtime_telemetry_stream_t* stream_ = nullptr;
  // Serialized model-owner counters borrowed by heartbeat publication.
  loom_service_telemetry_counters_t counters_ = {};
};

TEST_F(TextHeartbeatTest, RefusedArmNeverBorrowsOrReportsASnapshot) {
  ConfigureSubmissions(0);
  EXPECT_TRUE(loom_serve_text_heartbeat_advance(&heartbeat_, false));
  EXPECT_EQ(wake_count_.load(), 0u);
  ExpectFailure(0, 1, IREE_STATUS_RESOURCE_EXHAUSTED);
}

TEST_F(TextHeartbeatTest, RefusedDeadlineWakesOwnerAndStopsOnlyReporting) {
  ConfigureSubmissions(1);
  EXPECT_TRUE(loom_serve_text_heartbeat_advance(&heartbeat_, false));
  const uint64_t cursor = loom_runtime_telemetry_stream_head(stream_);
  submissions_.Complete(IREE_ASYNC_OPERATION_TYPE_NOP, iree_ok_status());
  EXPECT_EQ(wake_count_.load(), 1u);
  EXPECT_TRUE(loom_serve_text_heartbeat_is_pending(&heartbeat_));
  EXPECT_TRUE(loom_serve_text_heartbeat_advance(&heartbeat_, false));
  ExpectFailure(cursor, 2, IREE_STATUS_RESOURCE_EXHAUSTED);
}

TEST_F(TextHeartbeatTest, FailedDeadlineCompletionCannotTriggerAnotherTick) {
  ConfigureSubmissions(2);
  EXPECT_TRUE(loom_serve_text_heartbeat_advance(&heartbeat_, false));
  const uint64_t cursor = loom_runtime_telemetry_stream_head(stream_);
  submissions_.Complete(IREE_ASYNC_OPERATION_TYPE_NOP, iree_ok_status());
  submissions_.Complete(
      IREE_ASYNC_OPERATION_TYPE_TIMER,
      iree_make_status(IREE_STATUS_DATA_LOSS, "deadline completion failed"));
  EXPECT_TRUE(loom_serve_text_heartbeat_advance(&heartbeat_, false));
  ExpectFailure(cursor, 2, IREE_STATUS_DATA_LOSS);
}

TEST_F(TextHeartbeatTest, RefusedStopHandoffStillOwesTheAcceptedDeadline) {
  ConfigureSubmissions(2);
  EXPECT_TRUE(loom_serve_text_heartbeat_advance(&heartbeat_, false));
  const uint64_t cursor = loom_runtime_telemetry_stream_head(stream_);
  submissions_.Complete(IREE_ASYNC_OPERATION_TYPE_NOP, iree_ok_status());
  EXPECT_TRUE(loom_serve_text_heartbeat_advance(&heartbeat_, true));
  EXPECT_TRUE(loom_serve_text_heartbeat_is_pending(&heartbeat_));
  EXPECT_FALSE(loom_serve_text_heartbeat_advance(&heartbeat_, true));
  submissions_.Complete(IREE_ASYNC_OPERATION_TYPE_TIMER, iree_ok_status());
  EXPECT_TRUE(loom_serve_text_heartbeat_advance(&heartbeat_, true));
  ExpectFailure(cursor, 3, IREE_STATUS_RESOURCE_EXHAUSTED);
}

TEST_F(TextHeartbeatTest, TimerReadinessPublishesCopiedCounters) {
  Configure(iree_make_duration_ms(1));
  heartbeat_.snapshot.prefill_tokens = 42;
  heartbeat_.snapshot.session_capacity = 4;
  heartbeat_.snapshot.max_sessions = 6;
  heartbeat_.snapshot.session_cache = {24, 17};
  heartbeat_.snapshot.cache_target_bytes = 65536;
  heartbeat_.snapshot.cache_additional_bytes = 64000;
  counters_.input_tokens = 42;
  heartbeat_.snapshot.parameter_activity = {2, 1, 64, 32, 4};
  heartbeat_.snapshot.state_memory = {
      .reserved_bytes = 100,
      .committed_bytes = 60,
      .pending_bytes = 20,
      .releasing_bytes = 10,
      .peak_bytes = 80,
      .released_bytes = 40,
  };
  heartbeat_.snapshot.parameter_memory = {200, 90, 30, 15, 50};
  heartbeat_.snapshot.pool_memory.workspace_committed_bytes = 1234;
  const uint32_t previous_count = wake_count_.load(std::memory_order_acquire);
  EXPECT_TRUE(loom_serve_text_heartbeat_advance(&heartbeat_, false));
  uint64_t cursor = 0;
  const std::string first = ReadRecords(&cursor);
  EXPECT_NE(first.find("\"prefill_tokens\":42"), std::string::npos);
  EXPECT_NE(first.find("\"input_tokens\":42"), std::string::npos);
  EXPECT_NE(first.find("\"session_capacity\":4,\"max_sessions\":6"),
            std::string::npos);
  EXPECT_NE(first.find("\"session_cache\":{\"capacity\":24,\"endpoints\":17}"),
            std::string::npos);
  EXPECT_NE(
      first.find(
          "\"cache_target_bytes\":65536,\"cache_additional_bytes\":64000"),
      std::string::npos);
  EXPECT_NE(
      first.find("\"activations\":2,\"deactivations\":1,\"read_bytes\":64"),
      std::string::npos);
  EXPECT_NE(first.find("\"workspace_committed_bytes\":1234"),
            std::string::npos);
  EXPECT_NE(first.find("\"elastic_state\":{\"reserved_bytes\":100,"
                       "\"committed_bytes\":60,\"pending_bytes\":20,"
                       "\"releasing_bytes\":10,"
                       "\"peak_bytes\":80,\"released_bytes\":40}"),
            std::string::npos);
  EXPECT_NE(first.find("\"elastic_parameters\":{\"reserved_bytes\":200,"
                       "\"committed_bytes\":90,\"pending_bytes\":30,"
                       "\"releasing_bytes\":15,"
                       "\"released_bytes\":50}"),
            std::string::npos);
  EXPECT_EQ(cursor, 7u);
  AwaitWake(previous_count);
  iree_slim_mutex_lock(&heartbeat_.mutex);
  heartbeat_.snapshot.prefill_tokens = 49;
  counters_.input_tokens = 49;
  iree_slim_mutex_unlock(&heartbeat_.mutex);
  EXPECT_TRUE(loom_serve_text_heartbeat_advance(&heartbeat_, false));
  const std::string second = ReadRecords(&cursor);
  EXPECT_NE(second.find("\"prefill_tokens\":49"), std::string::npos);
  EXPECT_EQ(cursor, 14u);
}

TEST_F(TextHeartbeatTest, SamplingIsIndependentOfTimerAndRingRetention) {
  Configure(0);
  heartbeat_.snapshot.prefill_tokens = UINT64_MAX;
  heartbeat_.snapshot.decode_rows = 3;
  heartbeat_.snapshot.pool = {128, 16, 64};
  heartbeat_.snapshot.completed_epochs = 7;
  iree_string_builder_t output;
  iree_string_builder_initialize(iree_allocator_system(), &output);
  IREE_EXPECT_OK(loom_serve_text_heartbeat_sample(
      &heartbeat_,
      {&output, [](void* self, const loom_runtime_telemetry_topic_t* topic,
                   const uint64_t* values) {
         EXPECT_STREQ(topic->name, "text");
         EXPECT_EQ(topic->version, 1u);
         return loom_serve_telemetry_sample_write_json(
             topic, values, static_cast<iree_string_builder_t*>(self));
       }}));
  const auto view = iree_string_builder_view(&output);
  const std::string json(view.data, view.size);
  EXPECT_NE(
      json.find("\"name\":\"prefill_tokens\",\"unit\":\"tokens\","
                "\"kind\":\"counter\",\"value\":\"18446744073709551615\""),
      std::string::npos);
  EXPECT_NE(json.find("\"name\":\"decode_rows\",\"unit\":\"requests\","
                      "\"kind\":\"gauge\",\"value\":\"3\""),
            std::string::npos);
  EXPECT_NE(json.find("\"name\":\"pool_reserved\",\"unit\":\"tokens\","
                      "\"kind\":\"gauge\",\"value\":\"16\""),
            std::string::npos);
  EXPECT_EQ(loom_runtime_telemetry_stream_head(stream_), 0u);
  EXPECT_FALSE(loom_serve_text_heartbeat_is_pending(&heartbeat_));
  iree_string_builder_deinitialize(&output);
}

}  // namespace
