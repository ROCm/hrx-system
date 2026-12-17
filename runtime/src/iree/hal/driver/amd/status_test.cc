// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/status.h"

#include <cerrno>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

using iree::Status;
using iree::StatusCode;
using testing::HasSubstr;

TEST(AmdfStatusTest, PreservesSuccess) {
  EXPECT_EQ(iree_hal_amd_status_code_from_amdf(AMDF_STATUS_OK), IREE_STATUS_OK);
  Status status(iree_hal_amd_status_from_amdf_status(
      __FILE__, __LINE__, AMDF_STATUS_OK, "operation"));
  EXPECT_TRUE(status.ok());
}

TEST(AmdfStatusTest, MapsPortableApiCodes) {
  struct TestCase {
    // Portable libamdf API status code.
    amdf_status_code_t amdf_code;
    // Canonical IREE status code.
    StatusCode iree_code;
  };
  constexpr TestCase kTestCases[] = {
      {AMDF_STATUS_CODE_INVALID_ARGUMENT, StatusCode::kInvalidArgument},
      {AMDF_STATUS_CODE_OUT_OF_RANGE, StatusCode::kOutOfRange},
      {AMDF_STATUS_CODE_BUFFER_TOO_SMALL, StatusCode::kOutOfRange},
      {AMDF_STATUS_CODE_UNSUPPORTED, StatusCode::kUnimplemented},
      {AMDF_STATUS_CODE_NOT_FOUND, StatusCode::kNotFound},
      {AMDF_STATUS_CODE_RESOURCE_EXHAUSTED, StatusCode::kResourceExhausted},
      {AMDF_STATUS_CODE_BUSY, StatusCode::kAborted},
      {AMDF_STATUS_CODE_DEADLINE_EXCEEDED, StatusCode::kDeadlineExceeded},
      {AMDF_STATUS_CODE_PERMISSION_DENIED, StatusCode::kPermissionDenied},
      {AMDF_STATUS_CODE_DEVICE_LOST, StatusCode::kDataLoss},
      {AMDF_STATUS_CODE_VERSION_MISMATCH, StatusCode::kIncompatible},
      {AMDF_STATUS_CODE_FAILED_PRECONDITION, StatusCode::kFailedPrecondition},
      {AMDF_STATUS_CODE_INTERNAL, StatusCode::kInternal},
  };
  for (const TestCase& test_case : kTestCases) {
    SCOPED_TRACE(test_case.amdf_code);
    const amdf_status_t native = amdf_make_api_status(test_case.amdf_code);
    EXPECT_EQ(
        static_cast<StatusCode>(iree_hal_amd_status_code_from_amdf(native)),
        test_case.iree_code);
    Status status(iree_hal_amd_status_from_amdf_status(__FILE__, __LINE__,
                                                       native, "operation"));
    EXPECT_EQ(status.code(), test_case.iree_code);
  }
}

TEST(AmdfStatusTest, MapsErrnoCodes) {
  Status status(iree_hal_amd_status_from_amdf_status(
      __FILE__, __LINE__, amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EACCES),
      "memory_map"));
  EXPECT_EQ(status.code(), StatusCode::kPermissionDenied);
}

TEST(AmdfStatusTest, MapsD3dkmtExecutionFailure) {
  Status status(iree_hal_amd_status_from_amdf_status(
      __FILE__, __LINE__,
      amdf_make_status(AMDF_STATUS_DOMAIN_D3DKMT_DEVICE_EXECUTION, UINT32_C(5)),
      "kernel_queue_wait"));
  EXPECT_EQ(status.code(), StatusCode::kDataLoss);
  EXPECT_THAT(status.ToString(), HasSubstr("[kernel_queue_wait]"));
  EXPECT_THAT(status.ToString(),
              HasSubstr("D3DKMT_DEVICE_EXECUTION status 0x00000005"));
}

TEST(AmdfStatusTest, DistinguishesRemovalFromAllocationRejection) {
  Status removed(iree_hal_amd_status_from_amdf_status(
      __FILE__, __LINE__,
      amdf_make_status(AMDF_STATUS_DOMAIN_NTSTATUS, UINT32_C(0xC00002B6)),
      "memory_reservation_update"));
  EXPECT_EQ(removed.code(), StatusCode::kDataLoss);
  EXPECT_THAT(removed.ToString(), HasSubstr("NTSTATUS status 0xC00002B6"));
  Status rejected(iree_hal_amd_status_from_amdf_status(
      __FILE__, __LINE__,
      amdf_make_status(AMDF_STATUS_DOMAIN_NTSTATUS, UINT32_C(0xC0000017)),
      "memory_reservation_update"));
  EXPECT_EQ(rejected.code(), StatusCode::kUnknown);
}

TEST(AmdfStatusTest, PreservesRawDomainAndCodeInDiagnostics) {
  Status status(iree_hal_amd_status_from_amdf_status(
      __FILE__, __LINE__,
      amdf_make_status(AMDF_STATUS_DOMAIN_FIRMWARE, UINT32_C(0xA5)),
      "kernel_queue_submit"));
  EXPECT_EQ(status.code(), StatusCode::kUnknown);
  EXPECT_THAT(status.ToString(), HasSubstr("[kernel_queue_submit]"));
  EXPECT_THAT(status.ToString(), HasSubstr("FIRMWARE status 0x000000A5"));
}

TEST(AmdfStatusTest, PreservesFailureEventSource) {
  int device_identity = 0;
  iree_hal_device_event_source_t source =
      iree_hal_device_event_source_default();
  source.device = reinterpret_cast<iree_hal_device_t*>(&device_identity);
  source.device_id = IREE_SV("rdna");
  source.driver_id = IREE_SV("amd");
  source.physical_device_ordinal = 2;
  source.queue_ordinal = 7;
  source.executable_id = 0x1234;
  source.export_ordinal = 9;
  struct ReportCapture {
    // Expected borrowed device identity.
    iree_hal_device_t* device;
    // Original domain and code before mapping to a portable failure.
    amdf_status_t expected_status;
    // Number of synchronously observed reports.
    uint32_t report_count;
  } capture = {.device = source.device};
  const iree_hal_device_event_sink_t sink = {
      .fn =
          [](void* user_data, const iree_hal_device_event_t* event) {
            auto* capture = static_cast<ReportCapture*>(user_data);
            ++capture->report_count;
            EXPECT_EQ(event->type, IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE);
            EXPECT_EQ(event->source.device, capture->device);
            EXPECT_TRUE(iree_string_view_equal(event->source.device_id,
                                               IREE_SV("rdna")));
            EXPECT_TRUE(iree_string_view_equal(event->source.driver_id,
                                               IREE_SV("amd")));
            EXPECT_EQ(event->source.physical_device_ordinal, 2u);
            EXPECT_EQ(event->source.queue_ordinal, 7u);
            EXPECT_EQ(event->source.executable_id, 0x1234u);
            EXPECT_EQ(event->source.export_ordinal, 9u);
            EXPECT_EQ(event->implementation_payload.data_length, 0u);
            const auto* payload =
                reinterpret_cast<const iree_hal_device_driver_failure_event_t*>(
                    event->payload.data);
            EXPECT_EQ(payload->status_code, IREE_STATUS_DATA_LOSS);
            EXPECT_EQ(payload->backend_result_code, capture->expected_status);
            EXPECT_TRUE(iree_string_view_equal(payload->message,
                                               IREE_SV("gpu.event_wait")));
          },
      .user_data = &capture,
  };
  const amdf_status_t failures[] = {
      amdf_make_status(AMDF_STATUS_DOMAIN_D3DKMT_DEVICE_EXECUTION, UINT32_C(5)),
      amdf_make_status(AMDF_STATUS_DOMAIN_NTSTATUS, UINT32_C(0xC00002B6)),
  };
  for (amdf_status_t failure : failures) {
    capture.expected_status = failure;
    iree_hal_amd_report_failure_with_source(sink, &source, failure,
                                            "gpu.event_wait");
  }
  EXPECT_EQ(capture.report_count, 2u);
}

TEST(AmdfStatusTest, PreservesFailureImplementationPayload) {
  struct ReportCapture {
    // Expected native diagnostic payload value.
    uint32_t expected_value;
    // Number of synchronously observed reports.
    uint32_t report_count;
  } capture = {.expected_value = 0xA5A5u};
  const iree_hal_device_event_sink_t sink = {
      .fn =
          [](void* user_data, const iree_hal_device_event_t* event) {
            auto* capture = static_cast<ReportCapture*>(user_data);
            ++capture->report_count;
            ASSERT_EQ(event->implementation_payload.data_length,
                      sizeof(capture->expected_value));
            EXPECT_EQ(*reinterpret_cast<const uint32_t*>(
                          event->implementation_payload.data),
                      capture->expected_value);
          },
      .user_data = &capture,
  };
  const iree_hal_device_event_source_t source =
      iree_hal_device_event_source_default();
  iree_hal_amd_report_failure_event(
      sink, &source, amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST),
      IREE_SV("terminal observation"),
      iree_make_const_byte_span(&capture.expected_value,
                                sizeof(capture.expected_value)));
  EXPECT_EQ(capture.report_count, 1u);
}

}  // namespace
