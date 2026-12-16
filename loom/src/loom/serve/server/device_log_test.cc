// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/server/device_log.h"

#include <future>
#include <thread>

#include "loom/runtime/device/device.h"
#include "loom/runtime/telemetry/stream.h"
#include "loom/runtime/testing/stalled_stderr.h"
#include "loom/serve/server/router_test_fixture.h"
#include "loom/tooling/io/device_output.h"

namespace {

using loom_serve::testing::ObservationClient;

class DeviceLogTest : public loom_serve::testing::HttpRouterTest {};

TEST_P(DeviceLogTest, DriverFailureWakesReadersAndKeepsPrivateDetailsBorrowed) {
  ObservationClient observer;
  ASSERT_NO_FATAL_FAILURE(observer.Open(server_));
  observer.Frame();
  observer.WaitCredit(true);

  auto event = iree_hal_device_event_default();
  event.type = IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE;
  event.severity = IREE_HAL_DEVICE_EVENT_SEVERITY_ERROR;
  event.source.device_id = IREE_SV("private device");
  event.source.physical_device_ordinal = 2;
  event.source.queue_ordinal = 7;
  auto site = iree_hal_device_event_site_default();
  site.source_file = IREE_SV("private file");
  event.site = &site;
  iree_hal_device_driver_failure_event_t payload = {
      .record_length = sizeof(payload),
      .abi_version = IREE_HAL_DEVICE_DRIVER_FAILURE_EVENT_ABI_VERSION_0,
      .status_code = IREE_STATUS_DATA_LOSS,
      .backend_result_code = UINT64_C(4294967305),
      .message = IREE_SV("private operation"),
  };
  event.payload = iree_make_const_byte_span(&payload, sizeof(payload));
  event.implementation_payload = iree_make_const_byte_span("private data", 12);

  struct Host {
    // Original envelope and everything it borrows are live in the callback.
    const iree_hal_device_event_t* expected;
    // Total reports, including those that stay private.
    size_t count;
  } host = {&event, 0};
  loom_serve_device_log_t log = {
      .server = server_,
      .device_index = 4,
      .details = {[](void* self, const iree_hal_device_event_t* report) {
                    auto& host = *static_cast<Host*>(self);
                    EXPECT_EQ(report, host.expected);
                    ++host.count;
                  },
                  &host},
  };
  const auto sink = loom_serve_device_log_sink(&log);
  iree_hal_device_event_sink_publish(sink, &event);
  EXPECT_EQ(host.count, 1u);
  payload = {};
  observer.WaitCredit(false);
  for (const auto& history : {observer.Frame(), Read(Send("GET", "/logz"))}) {
    EXPECT_NE(history.find(R"("event":"device_failure")"), std::string::npos);
    EXPECT_NE(
        history.find(
            R"("request":0,"device_index":4,"physical_device":2,)"
            R"("queue":7,"severity":3,"status":15,)"
            R"("status_name":"DATA_LOSS","backend_result_code":4294967305})"),
        std::string::npos);
    EXPECT_EQ(history.find("private"), std::string::npos);
  }

  const auto* stream = loom_serve_http_server_diagnostics(server_);
  const uint64_t head = loom_runtime_telemetry_stream_head(stream);
  event.type = IREE_HAL_DEVICE_EVENT_TYPE_USER;
  event.payload = iree_const_byte_span_empty();
  iree_hal_device_event_sink_publish(sink, &event);
  EXPECT_EQ(host.count, 2u);
  EXPECT_EQ(loom_runtime_telemetry_stream_head(stream), head);

  iree_hal_device_printf_event_t text = {
      .record_length = sizeof(text),
      .abi_version = IREE_HAL_DEVICE_PRINTF_EVENT_ABI_VERSION_0,
      .text = IREE_SV("private output"),
  };
  event.type = IREE_HAL_DEVICE_EVENT_TYPE_PRINTF;
  event.payload = iree_make_const_byte_span(&text, sizeof(text));
  iree_hal_device_event_sink_publish(sink, &event);
  EXPECT_EQ(host.count, 3u);
  EXPECT_EQ(loom_runtime_telemetry_stream_head(stream), head);

  loom_serve_http_server_request_stop(server_);
  owner_.join();
  observer.Join();
  // Resource release can report after the router has detached its observer.
  const uint64_t retired = loom_runtime_telemetry_stream_head(stream);
  event.type = IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE;
  event.payload = iree_const_byte_span_empty();
  iree_hal_device_event_sink_publish(sink, &event);
  EXPECT_EQ(host.count, 4u);
  EXPECT_EQ(loom_runtime_telemetry_stream_head(stream), retired + 1);
}

TEST_P(DeviceLogTest, UnknownDriverPayloadRetainsOnlyKnownFacts) {
  loom_serve_device_log_t log = {.server = server_};
  const auto sink = loom_serve_device_log_sink(&log);
  auto event = iree_hal_device_event_default();
  event.type = IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE;
  event.severity = IREE_HAL_DEVICE_EVENT_SEVERITY_WARNING;
  iree_hal_device_driver_failure_event_t payload = {
      .record_length = sizeof(payload),
      .abi_version = IREE_HAL_DEVICE_DRIVER_FAILURE_EVENT_ABI_VERSION_0 + 1,
      .status_code = IREE_STATUS_INTERNAL,
      .backend_result_code = 13,
  };
  event.payload = iree_make_const_byte_span(&payload, sizeof(payload));
  iree_hal_device_event_sink_publish(sink, &event);
  payload.abi_version = IREE_HAL_DEVICE_DRIVER_FAILURE_EVENT_ABI_VERSION_0;
  event.payload.data_length = 1;
  iree_hal_device_event_sink_publish(sink, &event);
  const auto history = Read(Send("GET", "/logz"));
  const std::string expected =
      R"("device_index":0,"physical_device":null,"queue":null,"severity":2,)"
      R"("status":null,"status_name":null,"backend_result_code":null})";
  ASSERT_NE(history.find(expected), std::string::npos);
  EXPECT_NE(history.find(expected), history.rfind(expected));
}

TEST_P(DeviceLogTest, PausedDeviceConsumerAndReaderLeaveOtherPublishersFree) {
  ObservationClient slow;
  ASSERT_NO_FATAL_FAILURE(slow.Open(server_));
  slow.Frame();
  slow.WaitCredit(true);

  auto event = iree_hal_device_event_default();
  event.type = IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE;
  struct Host {
    // Ensures the private consumer has entered before the other writers.
    std::promise<void> entered;
    // Released after all readers, publishers, and the router made progress.
    std::promise<void> release;
  } host;
  loom_serve_device_log_t paused = {
      .server = server_,
      .details = {[](void* self, const iree_hal_device_event_t*) {
                    auto& host = *static_cast<Host*>(self);
                    host.entered.set_value();
                    host.release.get_future().wait();
                  },
                  &host},
  };
  std::thread first([&] {
    iree_hal_device_event_sink_publish(loom_serve_device_log_sink(&paused),
                                       &event);
  });
  host.entered.get_future().wait();
  slow.WaitCredit(false);
  const auto* stream = loom_serve_http_server_diagnostics(server_);
  const uint64_t head = loom_runtime_telemetry_stream_head(stream);
  const size_t count = loom_runtime_telemetry_stream_capacity(stream);
  std::thread second([&] {
    loom_serve_device_log_t log = {.server = server_, .device_index = 1};
    const auto sink = loom_serve_device_log_sink(&log);
    for (size_t i = 0; i < count; ++i) {
      iree_hal_device_event_sink_publish(sink, &event);
    }
  });
  for (size_t i = 0; i < count; ++i) {
    loom_serve_http_server_record_error(server_, IREE_SV("server failure"),
                                        IREE_STATUS_INTERNAL);
  }
  second.join();
  EXPECT_EQ(loom_runtime_telemetry_stream_head(stream), head + 2 * count);
  EXPECT_EQ(Read(Send("GET", "/healthz")).find("HTTP/1.1 200"), 0u);
  EXPECT_NE(slow.Frame().find(R"("device_index":0)"), std::string::npos);
  EXPECT_NE(slow.Frame().find(R"("event":"gap")"), std::string::npos);
  loom_serve_http_server_request_stop(server_);
  owner_.join();
  slow.Join();
  host.release.set_value();
  first.join();
}

TEST_P(DeviceLogTest, FullOutputPipeLeavesQueueAndPublicHistoryLive) {
  loom_output_stream_t stream;
  loom_output_stream_for_file(stderr, &stream);
  loom_tooling_device_output_t* output = nullptr;
  IREE_ASSERT_OK(loom_tooling_device_output_allocate(
      stream, iree_allocator_system(), &output));
  loom_serve_device_log_t log = {
      .server = server_,
      .details = loom_tooling_device_output_sink(output),
  };
  auto sink = loom_serve_device_log_sink(&log);
  loom_runtime_host_t* host = nullptr;
  IREE_ASSERT_OK(loom_runtime_host_create(1, nullptr, nullptr,
                                          iree_allocator_system(), &host));
  const loom_runtime_device_options_t options = {
      .driver = loom_runtime_host_task_driver(host),
      .uri = IREE_SV("task"),
      .event_sink = sink,
  };
  loom_runtime_device_group_t* group = nullptr;
  IREE_ASSERT_OK(loom_runtime_device_group_allocate(
      host, 1, &options, iree_allocator_system(), &group));
  auto* device = loom_runtime_device_group_at(group, 0);
  iree_hal_semaphore_t* completed = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      loom_runtime_device_handle(device), IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &completed));
  const auto report = iree_hal_make_host_call(
      [](void* user_data, const uint64_t[4], iree_hal_host_call_context_t*) {
        auto event = iree_hal_device_event_default();
        event.type = IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE;
        iree_hal_device_driver_failure_event_t payload = {
            .record_length = sizeof(payload),
            .status_code = IREE_STATUS_DATA_LOSS,
            .message = IREE_SV("private queue failure"),
        };
        event.payload = iree_make_const_byte_span(&payload, sizeof(payload));
        iree_hal_device_event_sink_publish(
            *static_cast<iree_hal_device_event_sink_t*>(user_data), &event);
        return iree_ok_status();
      },
      &sink);
  loom_runtime::testing::StalledStderr stalled;
  ASSERT_NO_FATAL_FAILURE(stalled.Begin());
  uint64_t value = 1;
  const uint64_t args[4] = {};
  IREE_ASSERT_OK(iree_hal_queue_host_call(
      loom_runtime_device_transfer_queue(device), {}, {1, &completed, &value},
      report, args, IREE_HAL_HOST_CALL_FLAG_NONE));
  // This signal is ordered after the reporting callback returns. No one
  // makes room in the pipe until the device and its worker have retired.
  IREE_ASSERT_OK(iree_hal_semaphore_wait(
      completed, value, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
  iree_hal_semaphore_release(completed);
  IREE_EXPECT_OK(loom_runtime_device_group_free(group));
  loom_runtime_host_release(host);
  const auto history = Read(Send("GET", "/logz"));
  EXPECT_NE(history.find(R"("event":"device_failure")"), std::string::npos);
  EXPECT_EQ(history.find("private queue failure"), std::string::npos);

  ASSERT_NO_FATAL_FAILURE(stalled.Resume());
  IREE_EXPECT_OK(loom_tooling_device_output_free(output));
  const auto details = stalled.End();
  EXPECT_NE(details.find(R"(message="private queue failure")"),
            std::string::npos);
}

INSTANTIATE_TEST_SUITE_P(Workers, DeviceLogTest, ::testing::Values(1, 4));

}  // namespace
