// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_CTS_XDNA_RECIPES_FIRMWARE_RECORDER_H_
#define AMDF_CTS_XDNA_RECIPES_FIRMWARE_RECORDER_H_

#include <span>
#include <vector>

#include "amdf/xdna.h"
#include "gtest/gtest.h"

// One capture on the corpus's exclusively assigned device. Configuration
// authority is independent of the right to query the device or execute work.
class XdnaFirmwareRecorder {
 public:
  XdnaFirmwareRecorder() = default;
  XdnaFirmwareRecorder(const XdnaFirmwareRecorder&) = delete;
  XdnaFirmwareRecorder& operator=(const XdnaFirmwareRecorder&) = delete;
  ~XdnaFirmwareRecorder() {
    if (device_) {
      EXPECT_EQ(api_->device_configure_firmware_trace(device_, 0, 0),
                AMDF_STATUS_OK);
    }
  }

  void Start(const amdf_xdna_api_t* api, amdf_device_t* device) {
    amdf_xdna_firmware_trace_info_t info = {
        .type = AMDF_STRUCTURE_TYPE_XDNA_FIRMWARE_TRACE_INFO,
        .structure_size = sizeof(info),
    };
    const auto initial = api->device_query_firmware_trace_info(device, &info);
    if (initial == amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED)) {
      GTEST_SKIP() << "native firmware recorder is unavailable";
    }
    if (amdf_status_is_permission_denied(initial)) {
      GTEST_SKIP() << "firmware recorder query denied (" << initial << ")";
    }
    ASSERT_EQ(initial, AMDF_STATUS_OK);
    ASSERT_EQ(info.enabled, 0u) << "firmware recorder is already owned";
    storage_.resize((info.recommended_buffer_byte_length + 7) / 8);

    api_ = api;
    const auto configured = api->device_configure_firmware_trace(
        device, 1,
        AMDF_XDNA_FIRMWARE_TRACE_CATEGORY_SCHEDULING |
            AMDF_XDNA_FIRMWARE_TRACE_CATEGORY_CLOCK_POWER);
    if (amdf_status_is_ok(configured)) {
      device_ = device;
    }
    // A failed native configuration can leave the recorder running. Recheck
    // its live state before deciding if this scope has anything to disable.
    ASSERT_EQ(api->device_query_firmware_trace_info(device, &info),
              AMDF_STATUS_OK)
        << "configure status " << configured;
    if (amdf_status_is_permission_denied(configured)) {
      ASSERT_EQ(info.enabled, 0u) << "recorder ownership changed during setup";
      GTEST_SKIP() << "firmware recorder configuration denied (" << configured
                   << ")";
    }
    if (info.enabled) {
      device_ = device;
    }
    ASSERT_EQ(configured, AMDF_STATUS_OK);
    ASSERT_EQ(info.enabled, 1u);
    ASSERT_EQ(info.format_version, AMDF_XDNA_FIRMWARE_TRACE_FORMAT_2_0);
    ASSERT_EQ(info.clock.frequency_hz, UINT64_C(1000000000));
    ASSERT_EQ(info.clock.counter_bit_count, 64u);
  }

  // Borrows one contiguous run of decoded events until the next read.
  void Read(std::span<const uint8_t>* out_events) {
    amdf_observation_read_result_t result = {};
    const auto capacity = static_cast<uint32_t>(storage_.size() * 8);
    ASSERT_EQ(api_->device_read_firmware_trace(
                  device_, AMDF_XDNA_FIRMWARE_TRACE_FORMAT_2_0, position_,
                  storage_.data(), capacity, &result),
              AMDF_STATUS_OK);
    ASSERT_EQ(result.flags, 0u);
    ASSERT_EQ(result.lost_byte_length, 0u);
    ASSERT_GE(result.next_position, position_);
    ASSERT_LE(result.byte_offset, capacity);
    ASSERT_LE(result.byte_length, capacity - result.byte_offset);
    ASSERT_EQ(result.byte_length % sizeof(amdf_xdna_firmware_trace_event_t),
              0u);
    position_ = result.next_position;
    const auto* bytes = reinterpret_cast<const uint8_t*>(storage_.data());
    *out_events = {bytes + result.byte_offset, result.byte_length};
  }

 private:
  // Borrowed API table for this capture.
  const amdf_xdna_api_t* api_ = nullptr;
  // Non-null while this scope owes a recorder disable.
  amdf_device_t* device_ = nullptr;
  // Aligned request and decoded-event storage reused across reads.
  std::vector<uint64_t> storage_;
  // Next accepted native byte position.
  uint64_t position_ = 0;
};

#endif  // AMDF_CTS_XDNA_RECIPES_FIRMWARE_RECORDER_H_
