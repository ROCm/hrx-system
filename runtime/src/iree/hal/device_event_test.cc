// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/device_event.h"

#include <cstring>
#include <string>

#include "iree/base/status_cc.h"
#include "iree/testing/gtest.h"

namespace {

TEST(DeviceEventTest, BorrowsAndPrintsTheOriginalJoinedStatus) {
  iree_status_t status = iree_status_join(
      iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "allocation failed %s",
                       std::string(2048, 'x').c_str()),
      iree_make_status(IREE_STATUS_UNAVAILABLE, "sampling failed"));
  const std::string expected = iree::Status::ToString(status);
  auto source = iree_hal_device_event_source_default();
  source.queue_ordinal = 7;
  iree_hal_device_event_sink_t sink = {
      [](void* user_data, const iree_hal_device_event_t* event) {
        iree_hal_device_driver_failure_view_t failure;
        ASSERT_TRUE(iree_hal_device_event_read_driver_failure(event, &failure));
        EXPECT_EQ(failure.status, *static_cast<iree_status_t*>(user_data));
        EXPECT_EQ(failure.report.status_code, IREE_STATUS_RESOURCE_EXHAUSTED);
        EXPECT_EQ(failure.report.flags,
                  IREE_HAL_DEVICE_DRIVER_FAILURE_FLAG_HAS_STATUS);
        EXPECT_TRUE(iree_string_view_equal(
            failure.report.message, iree_status_message(failure.status)));
        EXPECT_EQ(event->source.queue_ordinal, 7u);
        iree_hal_device_event_sink_publish(iree_hal_device_event_sink_stderr(),
                                           event);
      },
      &status};
  ::testing::internal::CaptureStderr();
  iree_hal_device_event_sink_publish_status(sink, &source, status,
                                            iree_string_view_empty());
  const std::string output = ::testing::internal::GetCapturedStderr();
  EXPECT_NE(output.find("message=\"" + expected + "\""), std::string::npos);
  EXPECT_EQ(iree::Status::ToString(status), expected);
  iree_status_free(status);
}

TEST(DeviceEventTest, NativePrefixDecodesWithoutStatusStorage) {
  iree_hal_device_driver_failure_event_t report = {
      .record_length = sizeof(report),
      .status_code = IREE_STATUS_DATA_LOSS,
      .backend_result_code = UINT64_C(0x600000003),
      .message = IREE_SV("device lost"),
  };
  alignas(decltype(report)) uint8_t bytes[sizeof(report) + 1];
  std::memcpy(bytes + 1, &report, sizeof(report));
  auto event = iree_hal_device_event_default();
  event.type = IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE;
  event.payload = iree_make_const_byte_span(bytes + 1, sizeof(report));
  iree_hal_device_driver_failure_view_t failure;
  ASSERT_TRUE(iree_hal_device_event_read_driver_failure(&event, &failure));
  EXPECT_EQ(failure.status, iree_status_from_code(IREE_STATUS_DATA_LOSS));
  EXPECT_EQ(failure.report.backend_result_code, report.backend_result_code);
  EXPECT_EQ(failure.report.message.data, report.message.data);
}

TEST(DeviceEventTest, StatusRequiresFlagAndCompleteSupportedRecord) {
  iree_hal_device_driver_failure_view_t payload = {
      .report =
          {
              .record_length = sizeof(payload),
              .status_code = IREE_STATUS_ABORTED,
          },
  };
  auto event = iree_hal_device_event_default();
  event.type = IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE;
  event.payload = iree_make_const_byte_span(&payload, sizeof(payload));
  iree_hal_device_driver_failure_view_t failure;
  ASSERT_TRUE(iree_hal_device_event_read_driver_failure(&event, &failure));
  EXPECT_EQ(failure.status, iree_status_from_code(IREE_STATUS_ABORTED));

  payload.report.flags = IREE_HAL_DEVICE_DRIVER_FAILURE_FLAG_HAS_STATUS;
  payload.report.record_length = sizeof(payload.report);
  EXPECT_FALSE(iree_hal_device_event_read_driver_failure(&event, &failure));
  payload.report.record_length = sizeof(payload);
  event.payload.data_length = sizeof(payload) - 1;
  EXPECT_FALSE(iree_hal_device_event_read_driver_failure(&event, &failure));
  event.payload.data_length = sizeof(payload);
  payload.report.abi_version =
      IREE_HAL_DEVICE_DRIVER_FAILURE_EVENT_ABI_VERSION_0 + 1;
  EXPECT_FALSE(iree_hal_device_event_read_driver_failure(&event, &failure));
}

}  // namespace
