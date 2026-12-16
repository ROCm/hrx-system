// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tooling/io/device_output.h"

#include <future>
#include <string>
#include <thread>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace loom {
namespace {

// The first write borrows its batch while producers fill the next.
struct PausedWriter {
  // The writer has acquired the first batch.
  std::promise<void> entered;
  // The test permits the writer to read its bytes.
  std::promise<void> resume;
  // Transferred to the caller on the first write, if set.
  iree_status_t failure = iree_ok_status();
  // Writes observed, including a failed write.
  size_t calls = 0;
  // Successfully written bytes, inspected only after joining.
  std::string text;

  loom_output_stream_t stream() {
    return {
        .write =
            [](void* user_data, iree_string_view_t data) {
              auto* writer = static_cast<PausedWriter*>(user_data);
              if (++writer->calls == 1) {
                writer->entered.set_value();
                writer->resume.get_future().wait();
                if (!iree_status_is_ok(writer->failure)) {
                  return writer->failure;
                }
              }
              writer->text.append(data.data, data.size);
              return iree_ok_status();
            },
        .user_data = this,
    };
  }
};

void Publish(iree_hal_device_event_sink_t sink, const std::string& text,
             const std::string& device = {}) {
  auto event = iree_hal_device_event_default();
  event.type = IREE_HAL_DEVICE_EVENT_TYPE_PRINTF;
  event.source.device_id = iree_make_string_view(device.data(), device.size());
  iree_hal_device_printf_event_t payload = {
      .record_length = sizeof(payload),
      .text = iree_make_string_view(text.data(), text.size()),
  };
  event.payload = iree_make_const_byte_span(&payload, sizeof(payload));
  iree_hal_device_event_sink_publish(sink, &event);
}

TEST(DeviceOutputTest, ConcurrentProducersPreserveWholeReportsUnderPressure) {
  PausedWriter writer;
  loom_tooling_device_output_t* output = nullptr;
  IREE_ASSERT_OK(loom_tooling_device_output_allocate(
      writer.stream(), iree_allocator_system(), &output));
  auto sink = loom_tooling_device_output_sink(output);
  Publish(sink, "first", "before");
  writer.entered.get_future().wait();

  // Only the first large report fits. The second runs out of storage after
  // its printf payload, while appending the source. Both small reports fit.
  Publish(sink, std::string(40000, 'A'));
  Publish(sink, "incomplete", std::string(40000, 'B'));
  std::thread other([&] { Publish(sink, "other", "device-a"); });
  Publish(sink, "another", "device-b");
  other.join();

  writer.resume.set_value();
  IREE_EXPECT_OK(loom_tooling_device_output_free(output));
  EXPECT_NE(
      writer.text.find("printf: first\n  device: driver=n/a device=before"),
      std::string::npos);
  EXPECT_NE(writer.text.find(std::string(40000, 'A')), std::string::npos);
  EXPECT_EQ(writer.text.find("incomplete"), std::string::npos);
  EXPECT_NE(
      writer.text.find("printf: other\n  device: driver=n/a device=device-a"),
      std::string::npos);
  EXPECT_NE(
      writer.text.find("printf: another\n  device: driver=n/a device=device-b"),
      std::string::npos);
  EXPECT_NE(writer.text.find("omitted 1 event"), std::string::npos);
}

TEST(DeviceOutputTest, OversizedEventWakesIdleWriterAndReportsLoss) {
  PausedWriter writer;
  loom_tooling_device_output_t* output = nullptr;
  IREE_ASSERT_OK(loom_tooling_device_output_allocate(
      writer.stream(), iree_allocator_system(), &output));
  Publish(loom_tooling_device_output_sink(output), std::string(65536, 'X'));
  writer.entered.get_future().wait();
  writer.resume.set_value();
  IREE_EXPECT_OK(loom_tooling_device_output_free(output));
  EXPECT_EQ(writer.text,
            "IREE HAL device output: omitted 1 event from this batch\n");
}

TEST(DeviceOutputTest, BrokenDestinationReturnsItsOriginalJoinedStatus) {
  PausedWriter writer;
  writer.failure =
      iree_status_join(iree_make_status(IREE_STATUS_DATA_LOSS, "write"),
                       iree_make_status(IREE_STATUS_INTERNAL, "flush"));
  loom_tooling_device_output_t* output = nullptr;
  IREE_ASSERT_OK(loom_tooling_device_output_allocate(
      writer.stream(), iree_allocator_system(), &output));
  auto sink = loom_tooling_device_output_sink(output);
  Publish(sink, "first");
  writer.entered.get_future().wait();
  Publish(sink, "pending");
  writer.resume.set_value();
  iree_status_t status = loom_tooling_device_output_free(output);
  EXPECT_EQ(writer.calls, 1u);
  EXPECT_EQ(status, writer.failure);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS, status);
}

}  // namespace
}  // namespace loom
