// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tooling/testbench/device_event.h"

#include <algorithm>
#include <cstring>
#include <string>

#include "iree/base/status_cc.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/vm/test_allocator.h"

namespace loom {
namespace {

class DeviceEventTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(loom_testbench_device_event_capture_initialize(
        2, iree_allocator_system(), &capture_));
  }

  void TearDown() override {
    loom_testbench_device_event_snapshot_deinitialize(&snapshot_);
    loom_testbench_device_event_capture_deinitialize(&capture_);
  }

  void Publish(iree_hal_device_event_type_t type, const void* payload,
               iree_host_size_t payload_length,
               const iree_hal_device_event_site_t* site = nullptr,
               iree_const_byte_span_t implementation_payload =
                   iree_const_byte_span_empty()) {
    iree_hal_device_event_t event = iree_hal_device_event_default();
    event.type = type;
    event.severity = IREE_HAL_DEVICE_EVENT_SEVERITY_ERROR;
    event.source.driver_id = IREE_SV("test");
    event.site = site;
    event.payload = iree_make_const_byte_span(payload, payload_length);
    event.implementation_payload = implementation_payload;
    iree_hal_device_event_sink_publish(
        loom_testbench_device_event_capture_sink(&capture_), &event);
  }

  void SnapshotAndReset() {
    IREE_ASSERT_OK(loom_testbench_device_event_capture_snapshot(
        &capture_, iree_allocator_system(), &snapshot_));
    loom_testbench_device_event_capture_reset(&capture_);
    // Replace the recorder's storage while the snapshot remains live.
    const iree_hal_device_asan_report_t report = {
        .record_length = sizeof(report),
    };
    Publish(IREE_HAL_DEVICE_EVENT_TYPE_ASAN_REPORT, &report, sizeof(report));
  }

  std::string Dump() {
    ::testing::internal::CaptureStderr();
    loom_testbench_device_event_capture_dump(&capture_);
    return ::testing::internal::GetCapturedStderr();
  }

  std::string SnapshotJson() {
    iree_string_builder_t builder;
    iree_string_builder_initialize(iree_allocator_system(), &builder);
    loom_output_stream_t stream;
    loom_output_stream_for_builder(&builder, &stream);
    IREE_EXPECT_OK(loom_testbench_device_event_failure_write_json(
        &snapshot_.events, nullptr,
        loom_testbench_device_event_unhandled_error_count(&snapshot_.events,
                                                          nullptr),
        &stream));
    const auto view = iree_string_builder_view(&builder);
    std::string json(view.data, view.size);
    iree_string_builder_deinitialize(&builder);
    return json;
  }

  // Recorder owning the callback payload beyond the producer's lifetime.
  loom_testbench_device_event_capture_t capture_ = {};
  // Immutable copy retained across recorder reuse.
  loom_testbench_device_event_snapshot_t snapshot_ = {};
};

TEST_F(DeviceEventTest, RetainsNativeObservationAndMessageAcrossReset) {
  constexpr uint64_t kNativeResult = UINT64_C(0x600000003);
  const std::string expected =
      std::string(LOOM_TESTBENCH_DEVICE_EVENT_STRING_CAPACITY, 'x') +
      " native event wait lost the device";
  std::string message = expected;
  iree_hal_device_driver_failure_event_t failure = {
      .record_length = sizeof(failure),
      .status_code = IREE_STATUS_DATA_LOSS,
      .backend_result_code = kNativeResult,
      .message = iree_make_string_view(message.data(), message.size()),
  };
  const std::string expected_payload =
      std::string(LOOM_TESTBENCH_DEVICE_EVENT_PAYLOAD_CAPACITY, 'a') +
      std::string("\0b", 2);
  std::string native_payload = expected_payload;
  Publish(
      IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE, &failure, sizeof(failure),
      nullptr,
      iree_make_const_byte_span(native_payload.data(), native_payload.size()));
  std::fill(native_payload.begin(), native_payload.end(), 'Y');
  std::fill(message.begin(), message.end(), 'X');
  SnapshotAndReset();
  ASSERT_EQ(snapshot_.events.count, 1u);
  const iree_const_byte_span_t payload =
      snapshot_.events.records[0].event.implementation_payload;
  ASSERT_EQ(payload.data_length, expected_payload.size());
  EXPECT_EQ(
      std::memcmp(payload.data, expected_payload.data(), payload.data_length),
      0);
  iree_hal_device_driver_failure_event_t retained = {};
  std::memcpy(&retained, snapshot_.events.records[0].event.payload.data,
              sizeof(retained));
  EXPECT_EQ(retained.status_code, IREE_STATUS_DATA_LOSS);
  EXPECT_EQ(retained.backend_result_code, kNativeResult);
  EXPECT_EQ(std::string(retained.message.data, retained.message.size),
            expected);
  const std::string json = SnapshotJson();
  EXPECT_NE(json.find("\"status_code\":15"), std::string::npos);
  EXPECT_NE(
      json.find("\"backend_result_code\":" + std::to_string(kNativeResult)),
      std::string::npos);
  EXPECT_NE(json.find("\"message\":\"" + expected + "\""), std::string::npos);
}

TEST_F(DeviceEventTest, RetainsCompleteTextAfterOriginalStatusIsFreed) {
  const std::string message(LOOM_TESTBENCH_DEVICE_EVENT_STRING_CAPACITY + 1,
                            'x');
  iree_status_t status = iree_status_join(
      iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "%s", message.c_str()),
      iree_make_status(IREE_STATUS_UNAVAILABLE, "memory query failed"));
  const std::string expected = "scratch: " + iree::Status::ToString(status);
  const auto source = iree_hal_device_event_source_default();
  iree_hal_device_event_sink_publish_status(
      loom_testbench_device_event_capture_sink(&capture_), &source, status,
      IREE_SV("scratch"));
  iree_status_free(status);
  EXPECT_NE(Dump().find("message=\"" + expected + "\""), std::string::npos);

  SnapshotAndReset();
  ASSERT_EQ(snapshot_.events.count, 1u);
  const auto& event = snapshot_.events.records[0].event;
  iree_hal_device_driver_failure_view_t failure;
  ASSERT_TRUE(iree_hal_device_event_read_driver_failure(&event, &failure));
  EXPECT_EQ(event.payload.data_length, sizeof(failure.report));
  EXPECT_EQ(failure.report.flags, IREE_HAL_DEVICE_DRIVER_FAILURE_FLAG_NONE);
  EXPECT_EQ(failure.status,
            iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED));
  EXPECT_EQ(
      std::string(failure.report.message.data, failure.report.message.size),
      expected);
  const std::string json = SnapshotJson();
  EXPECT_NE(json.find("\"message\":\"scratch: "), std::string::npos);
  if constexpr (IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS) {
    EXPECT_NE(json.find(message), std::string::npos);
    EXPECT_NE(json.find("memory query failed"), std::string::npos);
  }
}

TEST_F(DeviceEventTest, FailedSnapshotReleasesOnlyItsOwnCopies) {
  const std::string text(LOOM_TESTBENCH_DEVICE_EVENT_STRING_CAPACITY + 1, 'x');
  const iree_hal_device_driver_failure_event_t report = {
      .record_length = sizeof(report),
      .status_code = IREE_STATUS_DATA_LOSS,
      .message = iree_make_string_view(text.data(), text.size()),
  };
  Publish(IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE, &report, sizeof(report));
  const std::string native(LOOM_TESTBENCH_DEVICE_EVENT_PAYLOAD_CAPACITY + 1,
                           'p');
  Publish(IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE, &report, sizeof(report),
          nullptr, iree_make_const_byte_span(native.data(), native.size()));
  // Fail each allocation for the array, two messages, and native observation.
  for (iree_host_size_t fail_at = 1; fail_at <= 4; ++fail_at) {
    iree::vm::testing::CountingAllocator allocator(fail_at);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                          loom_testbench_device_event_capture_snapshot(
                              &capture_, allocator.allocator(), &snapshot_));
    EXPECT_EQ(allocator.free_count(), fail_at - 1);
    EXPECT_EQ(snapshot_.records, nullptr);
  }
  SnapshotAndReset();
  ASSERT_EQ(snapshot_.events.count, 2u);
  EXPECT_EQ(snapshot_.events.dropped_count, 0u);
}

TEST(DeviceEventCaptureTest, AllocationFailureDropsOnlyTheOversizedMessage) {
  // Only the record array fits. Short code-only reports must still work.
  iree::vm::testing::CountingAllocator allocator(2);
  loom_testbench_device_event_capture_t capture = {};
  IREE_ASSERT_OK(loom_testbench_device_event_capture_initialize(
      2, allocator.allocator(), &capture));
  auto sink = loom_testbench_device_event_capture_sink(&capture);
  const auto source = iree_hal_device_event_source_default();
  const std::string text(LOOM_TESTBENCH_DEVICE_EVENT_STRING_CAPACITY, 'x');
  iree_hal_device_event_sink_publish_status(
      sink, &source, iree_status_from_code(IREE_STATUS_DATA_LOSS),
      iree_make_string_view(text.data(), text.size()));
  iree_hal_device_event_sink_publish_status(
      sink, &source, iree_status_from_code(IREE_STATUS_ABORTED),
      IREE_SV("queue stopped"));
  EXPECT_EQ(allocator.allocation_count(), 2u);
  EXPECT_EQ(capture.dropped_count, 1u);
  EXPECT_EQ(capture.record_count, 1u);
  loom_testbench_device_event_capture_deinitialize(&capture);
  EXPECT_EQ(allocator.free_count(), 1u);
}

TEST_F(DeviceEventTest, PrintfRetainsTextAndArgumentsAcrossSnapshotAndReset) {
  const std::string expected_text = "device diagnostic";
  const std::string expected_arguments("\x00\x12\x00\x34", 4);
  std::string text = expected_text;
  std::string arguments = expected_arguments;
  iree_hal_device_printf_event_t payload = {
      .record_length = sizeof(payload),
      .text = iree_make_string_view(text.data(), text.size()),
      .arguments =
          iree_make_const_byte_span(arguments.data(), arguments.size()),
  };
  Publish(IREE_HAL_DEVICE_EVENT_TYPE_PRINTF, &payload, sizeof(payload));
  std::fill(text.begin(), text.end(), 'X');
  std::fill(arguments.begin(), arguments.end(), 'X');
  SnapshotAndReset();
  ASSERT_EQ(snapshot_.events.count, 1u);
  iree_hal_device_printf_event_t retained = {};
  std::memcpy(&retained, snapshot_.events.records[0].event.payload.data,
              sizeof(retained));
  EXPECT_EQ(std::string(retained.text.data, retained.text.size), expected_text);
  EXPECT_EQ(std::string(reinterpret_cast<const char*>(retained.arguments.data),
                        retained.arguments.data_length),
            expected_arguments);
}

TEST_F(DeviceEventTest,
       DumpsOriginalDriverFailureAndSourceAfterProducerReturns) {
  {
    std::string message = "native event wait lost the device";
    std::string source_file = "fault.loom";
    std::string function = "kernel_entry";
    iree_hal_device_driver_failure_event_t failure = {
        .record_length = sizeof(failure),
        .status_code = IREE_STATUS_DATA_LOSS,
        .backend_result_code = 0x12345678,
        .message = iree_make_string_view(message.data(), message.size()),
    };
    iree_hal_device_event_site_t site = iree_hal_device_event_site_default();
    site.source_file =
        iree_make_string_view(source_file.data(), source_file.size());
    site.function_name =
        iree_make_string_view(function.data(), function.size());
    site.start_line = 17;
    site.start_column = 3;
    Publish(IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE, &failure,
            sizeof(failure), &site);
  }
  const std::string output = Dump();
  EXPECT_NE(output.find("type=driver_failure"), std::string::npos);
  EXPECT_NE(output.find("status=DATA_LOSS"), std::string::npos);
  EXPECT_NE(output.find("backend_result=0x0000000012345678"),
            std::string::npos);
  EXPECT_NE(output.find("native event wait lost the device"),
            std::string::npos);
  EXPECT_NE(output.find("fault.loom:17:3"), std::string::npos);
  EXPECT_NE(output.find("function=kernel_entry"), std::string::npos);
}

TEST_F(DeviceEventTest, OversizedBorrowedFieldsAreReportedAsDropped) {
  const std::string text(LOOM_TESTBENCH_DEVICE_EVENT_STRING_CAPACITY + 1, 'X');
  const std::string arguments(LOOM_TESTBENCH_DEVICE_EVENT_PAYLOAD_CAPACITY + 1,
                              'X');
  auto site = iree_hal_device_event_site_default();
  site.operation_name = iree_make_string_view(text.data(), text.size());
  Publish(IREE_HAL_DEVICE_EVENT_TYPE_USER, nullptr, 0, &site);
  iree_hal_device_printf_event_t printf_event = {
      .record_length = sizeof(printf_event),
      .text = iree_make_string_view(text.data(), text.size()),
  };
  Publish(IREE_HAL_DEVICE_EVENT_TYPE_PRINTF, &printf_event,
          sizeof(printf_event));
  printf_event.text = iree_string_view_empty();
  printf_event.arguments =
      iree_make_const_byte_span(arguments.data(), arguments.size());
  Publish(IREE_HAL_DEVICE_EVENT_TYPE_PRINTF, &printf_event,
          sizeof(printf_event));
  EXPECT_EQ(Dump(), "device event capture: dropped 3 events\n");
  SnapshotAndReset();
  EXPECT_EQ(snapshot_.events.count, 0u);
  EXPECT_EQ(snapshot_.events.dropped_count, 3u);
  loom_testbench_device_event_capture_reset(&capture_);
  EXPECT_EQ(Dump(), "");
}

TEST_F(DeviceEventTest, CaptureOverflowPreservesReportsAndCountsDroppedEvents) {
  iree_hal_device_driver_failure_event_t failure = {
      .record_length = sizeof(failure),
      .status_code = IREE_STATUS_DATA_LOSS,
      .message = IREE_SV("retained failure"),
  };
  for (int i = 0; i < 3; ++i) {
    Publish(IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE, &failure,
            sizeof(failure));
  }
  const std::string output = Dump();
  EXPECT_NE(output.find("retained failure"), std::string::npos);
  EXPECT_NE(output.find("dropped 1 events"), std::string::npos);
  SnapshotAndReset();
  EXPECT_EQ(snapshot_.events.count, 2u);
  EXPECT_EQ(snapshot_.events.dropped_count, 1u);
}

}  // namespace
}  // namespace loom
