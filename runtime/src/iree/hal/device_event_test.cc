// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/device_event.h"

#include <cstring>
#include <string>

#include "iree/testing/gtest.h"

namespace iree::hal {
namespace {

std::string Render(const iree_hal_device_event_t& event) {
  std::string text;
  EXPECT_TRUE(iree_hal_device_event_format_to(
      &event,
      [](iree_string_view_t chunk, void* user_data) {
        static_cast<std::string*>(user_data)->append(chunk.data, chunk.size);
        return true;
      },
      &text));
  return text;
}

TEST(DeviceEventTest, StreamsUnalignedFailureAndLengthDelimitedFields) {
  std::string message(8192, 'x');
  message[42] = '\0';
  iree_hal_device_driver_failure_event_t payload = {
      .record_length = sizeof(payload),
      .status_code = IREE_STATUS_DATA_LOSS,
      .backend_result_code = UINT64_MAX,
      .message = iree_make_string_view(message.data(), message.size()),
  };
  alignas(decltype(payload)) uint8_t bytes[1 + sizeof(payload)];
  std::memcpy(bytes + 1, &payload, sizeof(payload));
  auto event = iree_hal_device_event_default();
  event.sequence = UINT64_MAX;
  event.type = IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE;
  event.severity = IREE_HAL_DEVICE_EVENT_SEVERITY_ERROR;
  event.source.driver_id = IREE_SV("driver");
  event.source.queue_ordinal = 42;
  event.payload = iree_make_const_byte_span(bytes + 1, sizeof(payload));
  auto site = iree_hal_device_event_site_default();
  site.source_file = IREE_SV("source.loom");
  site.function_name = IREE_SV("function");
  site.operation_name = IREE_SV("operation");
  event.site = &site;
  EXPECT_EQ(
      Render(event),
      "IREE HAL device event: type=driver_failure severity=error "
      "sequence=18446744073709551615\n"
      "  source: source.loom:0:0-0:0\n"
      "  site: id=0x0000000000000000 function=function operation=operation\n"
      "  driver_failure: status=DATA_LOSS(15) "
      "backend_result=0xffffffffffffffff message=\"" +
          message +
          "\"\n  device: driver=driver device=n/a physical_device=n/a "
          "queue=42 executable=0x0000000000000000 export=n/a\n\n");
  int calls = 0;
  EXPECT_FALSE(iree_hal_device_event_format_to(
      &event,
      [](iree_string_view_t, void* count) {
        ++*static_cast<int*>(count);
        return false;
      },
      &calls));
  EXPECT_EQ(calls, 1);
}

TEST(DeviceEventTest, InterpretsOnlyKnownLayouts) {
  auto event = iree_hal_device_event_default();
  event.type = IREE_HAL_DEVICE_EVENT_TYPE_PRINTF;
  iree_hal_device_printf_event_t payload = {
      .record_length = sizeof(payload),
      .format_id = 42,
      .text = IREE_SV("decoded"),
  };
  event.payload = iree_make_const_byte_span(&payload, sizeof(payload));
  EXPECT_NE(Render(event).find("  printf: decoded\n"), std::string::npos);
  payload.text = iree_string_view_empty();
  EXPECT_NE(Render(event).find("format_id=0x000000000000002a argument_bytes=0"),
            std::string::npos);
  payload.abi_version += 1;
  const auto opaque = Render(event);
  EXPECT_NE(opaque.find("  payload: bytes="), std::string::npos);
  EXPECT_EQ(opaque.find("format_id"), std::string::npos);
  payload.abi_version -= 1;
  payload.record_length -= 1;
  EXPECT_EQ(Render(event), opaque);
  event.payload.data_length = 1;
  event.type = IREE_HAL_DEVICE_EVENT_TYPE_USER;
  EXPECT_NE(Render(event).find("  payload: bytes=1\n"), std::string::npos);
  event.abi_version += 1;
  EXPECT_EQ(Render(event).find("IREE HAL device event: unsupported"), 0u);
}

TEST(DeviceEventTest, PreservesDistinctSanitizerDetails) {
  auto event = iree_hal_device_event_default();
  iree_hal_device_asan_report_t asan = {
      .record_length = sizeof(asan),
      .access_kind = IREE_HAL_DEVICE_ASAN_ACCESS_KIND_READ,
      .access_length = 1,
      .site_id = 1,
  };
  event.type = IREE_HAL_DEVICE_EVENT_TYPE_ASAN_REPORT;
  event.payload = iree_make_const_byte_span(&asan, sizeof(asan));
  EXPECT_NE(Render(event).find("site: id=0x0000000000000001 unresolved\n"
                               "  asan: read access of 1 byte"),
            std::string::npos);
  iree_hal_device_ubsan_report_t ubsan = {
      .record_length = sizeof(ubsan),
      .check_kind = IREE_HAL_DEVICE_UBSAN_CHECK_KIND_DIVIDE_BY_ZERO,
      .operand0 = 15,
  };
  event.type = IREE_HAL_DEVICE_EVENT_TYPE_UBSAN_REPORT;
  event.payload = iree_make_const_byte_span(&ubsan, sizeof(ubsan));
  EXPECT_NE(
      Render(event).find("check=divide_by_zero operand0=0x000000000000000f"),
      std::string::npos);
  iree_hal_device_tsan_report_t tsan = {
      .record_length = sizeof(tsan),
      .check_kind = IREE_HAL_DEVICE_TSAN_CHECK_KIND_DATA_RACE,
      .flags = IREE_HAL_DEVICE_TSAN_REPORT_FLAG_PRIOR_WORKITEM_LINEAR,
  };
  event.type = IREE_HAL_DEVICE_EVENT_TYPE_TSAN_REPORT;
  event.payload = iree_make_const_byte_span(&tsan, sizeof(tsan));
  tsan.detail.data_race.prior_workitem_id[0] = 17;
  EXPECT_NE(Render(event).find("prior: workgroup=(0,0,0) workitem_linear=17"),
            std::string::npos);
  tsan.check_kind = IREE_HAL_DEVICE_TSAN_CHECK_KIND_SHADOW_CAPACITY;
  tsan.detail.shadow_capacity = {};
  tsan.detail.shadow_capacity.required_shadow_end = 1024;
  EXPECT_NE(Render(event).find(
                "check=shadow_capacity shadow_size=0 required_end=1024"),
            std::string::npos);
  tsan.check_kind = IREE_HAL_DEVICE_TSAN_CHECK_KIND_SYNCHRONIZATION_CAPACITY;
  tsan.detail.synchronization_capacity = {};
  tsan.detail.synchronization_capacity.subgroup_epoch = 12;
  EXPECT_NE(
      Render(event).find("check=synchronization_capacity subgroup_epoch=12"),
      std::string::npos);
}

}  // namespace
}  // namespace iree::hal
