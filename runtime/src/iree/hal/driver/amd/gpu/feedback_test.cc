// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/feedback.h"

#include <array>
#include <cstring>
#include <semaphore>
#include <vector>

#include "iree/async/event.h"
#include "iree/base/threading/processor.h"
#include "iree/hal/driver/amd/gpu/completion.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree::hal::amd::gpu {
namespace {

class FeedbackTest : public ::testing::Test {
 protected:
  void SetUp() override {
    context_.event_sink = {Publish, this};
    feedback_.context = &context_;
    feedback_.device_id = IREE_SV("rdna");
    feedback_.control = &control_;
    feedback_.notification_value = &notification_value_;
    feedback_.ring = ring_.data();
    control_.ring_capacity = ring_.size();
    iree_hal_amd_gpu_source_context_registry_initialize(iree_allocator_system(),
                                                        &feedback_.sources);
    IREE_ASSERT_OK(iree_hal_amd_gpu_source_context_registry_register(
        &feedback_.sources, iree_const_byte_span_empty(), &source_));
  }
  void TearDown() override {
    EXPECT_TRUE(iree_hal_amd_gpu_feedback_deinitialize(&feedback_));
  }
  bool Poll() {
    iree_hal_amd_gpu_completion_source_t source = {
        .fn = iree_hal_amd_gpu_feedback_poll,
        .user_data = &feedback_,
    };
    iree_hal_amd_gpu_completion_t completion = {
        .context = &context_,
        .source_count = 1,
        .sources = &source,
    };
    iree_slim_mutex_initialize(&completion.drain_mutex);
    const bool ready = iree_hal_amd_gpu_completion_try_drain(&completion);
    iree_slim_mutex_deinitialize(&completion.drain_mutex);
    return ready;
  }
  // Publish the rest of a prepared ring from inside the native wait. The
  // first poll can only see the old head, and there is no successful wake
  // between the shader notification and the terminal completion round.
  void PublishOnDeviceLoss(uint64_t head) {
    struct FailedWait {
      // Channel shared by the producer and the real completion worker.
      FeedbackTest* owner;
      // Reservation frontier made visible with the device fault.
      uint64_t head;
    } wait{this, head};
    const amdf_gpu_api_t gpu = {
        .event_signal = [](amdf_gpu_event_t*) { return AMDF_STATUS_OK; },
        .event_wait =
            [](amdf_gpu_event_t* event, uint64_t) {
              auto* wait = reinterpret_cast<FailedWait*>(event);
              iree_atomic_store(
                  (iree_atomic_int64_t*)&wait->owner->control_.reservation_head,
                  wait->head, iree_memory_order_release);
              iree_atomic_store(&wait->owner->notification_value_, 1,
                                iree_memory_order_release);
              return amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
            },
    };
    context_.gpu = &gpu;
    context_.event = reinterpret_cast<amdf_gpu_event_t*>(&wait);
    std::binary_semaphore joined{0};
    context_.execution_failure.user_data = &joined;
    context_.execution_failure.join = [](void* user_data,
                                         amdf_status_t status) {
      EXPECT_EQ(status, amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST));
      static_cast<std::binary_semaphore*>(user_data)->release();
    };
    iree_hal_amd_gpu_completion_source_t source = {
        .fn = iree_hal_amd_gpu_feedback_poll,
        .user_data = &feedback_,
    };
    iree_hal_amd_gpu_completion_t completion = {};
    IREE_ASSERT_OK(iree_hal_amd_gpu_completion_initialize(
        &context_, 1, &source, 0, {}, iree_allocator_system(), &completion));
    joined.acquire();
    IREE_ASSERT_OK(iree_hal_amd_gpu_completion_deinitialize(&completion));
    context_.execution_failure = {};
    context_.event = nullptr;
    context_.gpu = nullptr;
  }
  static void Publish(void* user_data, const iree_hal_device_event_t* event) {
    auto& self = *static_cast<FeedbackTest*>(user_data);
    if (event->type == IREE_HAL_DEVICE_EVENT_TYPE_UBSAN_REPORT) {
      EXPECT_EQ(event->source.executable_id,
                iree_hal_amd_gpu_source_context_executable_id(self.source_));
      EXPECT_TRUE(
          iree_string_view_equal(event->source.device_id, IREE_SV("rdna")));
      EXPECT_EQ(event->implementation_payload.data_length, 128u);
      self.sequences_.push_back(event->sequence);
      self.reports_.push_back(
          *reinterpret_cast<const iree_hal_device_ubsan_report_t*>(
              event->payload.data));
    } else if (event->type == IREE_HAL_DEVICE_EVENT_TYPE_ASAN_REPORT) {
      self.asan_reports_.push_back(
          *reinterpret_cast<const iree_hal_device_asan_report_t*>(
              event->payload.data));
    } else if (event->type == IREE_HAL_DEVICE_EVENT_TYPE_TSAN_REPORT) {
      EXPECT_EQ(event->source.executable_id,
                iree_hal_amd_gpu_source_context_executable_id(self.source_));
      const auto check_kind =
          reinterpret_cast<const iree_hal_device_tsan_report_t*>(
              event->payload.data)
              ->check_kind;
      if (check_kind == IREE_HAL_DEVICE_TSAN_CHECK_KIND_SHADOW_CAPACITY ||
          check_kind == IREE_HAL_DEVICE_TSAN_CHECK_KIND_UNKNOWN) {
        EXPECT_EQ(event->site, nullptr);
      }
      if (event->site) {
        self.tsan_sites_.push_back(event->site->site_id);
      }
      self.tsan_reports_.push_back(
          *reinterpret_cast<const iree_hal_device_tsan_report_t*>(
              event->payload.data));
    } else {
      EXPECT_EQ(event->type, IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE);
      self.failures_.push_back(
          reinterpret_cast<const iree_hal_device_driver_failure_event_t*>(
              event->payload.data)
              ->status_code);
    }
    if (self.published_) {
      self.published_->release();
    }
  }
  void RegisterSiteZero() {
    std::array<uint8_t, 80> sites = {};
    iree_unaligned_store_le_u32(sites.data(), 0x5449534C);
    sites[4] = 1;
    sites[5] = 32;
    iree_unaligned_store_le_u16(sites.data() + 6, 48);
    iree_unaligned_store_le_u32(sites.data() + 8, 1);
    iree_unaligned_store_le_u32(sites.data() + 12, 80);
    iree_unaligned_store_le_u32(sites.data() + 20, 80);
    IREE_ASSERT_OK(iree_hal_amd_gpu_source_context_registry_register(
        &feedback_.sources,
        iree_make_const_byte_span(sites.data(), sites.size()), &source_));
    iree_hal_device_event_site_t site;
    ASSERT_TRUE(iree_hal_amd_gpu_source_context_resolve(source_, 0, &site));
  }
  iree_hal_amd_gpu_feedback_packet_t* Packet(uint64_t position) {
    auto* packet = reinterpret_cast<iree_hal_amd_gpu_feedback_packet_t*>(
        ring_.data() + (position & (ring_.size() - 1)));
    std::memset(packet, 0, 128);
    packet->record_length = 128;
    packet->header_length = 64;
    packet->kind = 5;
    packet->state = 1;
    packet->sequence = position;
    packet->source_context = reinterpret_cast<uintptr_t>(source_);
    packet->source_dispatch_ptr = 0x1200000040;
    packet->source_workgroup_id_x = 7;
    packet->source_workitem_id_x = 11;
    auto* payload = reinterpret_cast<uint8_t*>(packet + 1);
    iree_unaligned_store_le_u32(payload, 64);
    iree_unaligned_store_le_u32(payload + 8,
                                IREE_HAL_DEVICE_UBSAN_CHECK_KIND_ASSERTION);
    iree_unaligned_store_le_u64(payload + 16, 19);
    iree_unaligned_store_le_u64(payload + 24, 23);
    iree_unaligned_store_le_u64(payload + 32, 29);
    return packet;
  }
  iree_hal_amd_gpu_feedback_packet_t* TsanPacket(uint64_t position) {
    auto* packet = Packet(position);
    packet->kind = 4;
    packet->record_length = 192;
    auto* payload = reinterpret_cast<uint8_t*>(packet + 1);
    std::memset(payload, 0, 128);
    iree_unaligned_store_le_u32(payload, 120);
    return packet;
  }
  // Public event destination supplied by the owning device.
  iree_hal_amd_gpu_context_t context_ = {};
  // Production consumer; the test supplies bytes at its producer boundary.
  iree_hal_amd_gpu_feedback_t feedback_ = {};
  // Native shared control layout written at the GPU producer boundary.
  iree_hal_amd_gpu_feedback_control_t control_ = {};
  // Native signal value advanced by GPU producers after publishing a report.
  iree_atomic_int64_t notification_value_ = IREE_ATOMIC_VAR_INIT(0);
  // Report storage with enough records to cross the live-drain budget.
  alignas(64) std::array<uint8_t, 16384> ring_ = {};
  // Device-owned metadata independent of packet storage and executable
  // lifetime.
  const iree_hal_amd_gpu_source_context_t* source_ = nullptr;
  // Delivered packet generations, copied while the callback owns the view.
  std::vector<uint64_t> sequences_;
  // Delivered public report payloads.
  std::vector<iree_hal_device_ubsan_report_t> reports_;
  // Access reports copied from the shared consumer.
  std::vector<iree_hal_device_asan_report_t> asan_reports_;
  // Race reports copied before the native packet storage is reclaimed.
  std::vector<iree_hal_device_tsan_report_t> tsan_reports_;
  // Resolved TSAN source identities copied during event delivery.
  std::vector<uint64_t> tsan_sites_;
  // Channel errors, distinct from authored diagnostic events.
  std::vector<iree_status_code_t> failures_;
  // Optional acknowledgement after the event sink has copied its payload.
  std::binary_semaphore* published_ = nullptr;
};

TEST_F(FeedbackTest, NotificationInterruptsIndependentPendingWork) {
  // Prepare the packet before publication. The reservation and notification
  // stores below are the release edges used by the real device producer.
  Packet(0);
  std::binary_semaphore published{0};
  published_ = &published;
  struct PendingSource {
    // Unchanged native work on an independent queue.
    iree_atomic_int32_t word = IREE_ATOMIC_VAR_INIT(0);
    // Initial retirement opens the active observation budget.
    bool first_round = true;
  } pending;
  iree_hal_amd_gpu_completion_source_t sources[] = {
      {
          .fn =
              +[](void* user_data, amdf_status_t,
                  iree_hal_amd_gpu_completion_scope_t*,
                  iree_hal_amd_gpu_completion_wait_t* wait,
                  iree_hal_amd_gpu_completion_copy_t*) {
                auto* pending = static_cast<PendingSource*>(user_data);
                *wait = {
                    .address = &pending->word,
                    .value = 0,
                    .pending = true,
                };
                const bool ready = pending->first_round;
                pending->first_round = false;
                return ready;
              },
          .user_data = &pending,
      },
      {.fn = iree_hal_amd_gpu_feedback_poll, .user_data = &feedback_},
  };
  IREE_ASSERT_OK(iree_async_event_native_initialize(&context_.kernel_event));
  iree_hal_amd_gpu_completion_t completion = {};
  IREE_ASSERT_OK(iree_hal_amd_gpu_completion_initialize(
      &context_, IREE_ARRAYSIZE(sources), sources, IREE_DURATION_INFINITE, {},
      iree_allocator_system(), &completion));
  // Only coherent observation can set lifecycle state before this test stops
  // the worker; all source snapshots precede that transition.
  while (!iree_atomic_load(&completion.state, iree_memory_order_acquire)) {
    iree_processor_yield();
  }
  iree_atomic_store((iree_atomic_int64_t*)&control_.reservation_head, 128,
                    iree_memory_order_release);
  iree_atomic_store(&notification_value_, INT64_C(1) << 40,
                    iree_memory_order_release);
  published.acquire();
  IREE_ASSERT_OK(iree_hal_amd_gpu_completion_deinitialize(&completion));
  iree_async_event_native_deinitialize(&context_.kernel_event);
  published_ = nullptr;
  EXPECT_EQ(reports_.size(), 1u);
  EXPECT_EQ(control_.read_tail, 128u);
  EXPECT_EQ(iree_atomic_load(&pending.word, iree_memory_order_relaxed), 0);
}

TEST_F(FeedbackTest, TsanReportsPreserveBothAccessesAndWorkitemCoordinates) {
  auto* packet = TsanPacket(0);
  auto* payload = reinterpret_cast<uint8_t*>(packet + 1);
  iree_unaligned_store_le_u32(payload + 8,
                              IREE_HAL_DEVICE_TSAN_CHECK_KIND_DATA_RACE);
  iree_unaligned_store_le_u32(payload + 12,
                              IREE_HAL_DEVICE_TSAN_REPORT_FLAG_PRIOR_ATOMIC);
  iree_unaligned_store_le_u32(payload + 16,
                              IREE_HAL_DEVICE_TSAN_MEMORY_SPACE_WORKGROUP);
  iree_unaligned_store_le_u32(payload + 20,
                              IREE_HAL_DEVICE_TSAN_ACCESS_KIND_WRITE);
  iree_unaligned_store_le_u32(payload + 24,
                              IREE_HAL_DEVICE_TSAN_ACCESS_KIND_ATOMIC);
  iree_unaligned_store_le_u32(payload + 28, 8);
  for (uint32_t i = 0; i < 5; ++i) {
    iree_unaligned_store_le_u64(payload + 32 + i * 8,
                                UINT64_C(0x123400000000) + i);
  }
  for (uint32_t i = 0; i < 12; ++i) {
    iree_unaligned_store_le_u32(payload + 72 + i * 4, 17 + i);
  }
  control_.reservation_head = 192;
  iree_hal_amd_gpu_feedback_drain(&feedback_);
  ASSERT_EQ(tsan_reports_.size(), 1u);
  const auto& report = tsan_reports_[0];
  EXPECT_EQ(report.record_length, 128u);
  EXPECT_EQ(report.abi_version, 0u);
  EXPECT_EQ(report.check_kind, IREE_HAL_DEVICE_TSAN_CHECK_KIND_DATA_RACE);
  EXPECT_EQ(report.flags, IREE_HAL_DEVICE_TSAN_REPORT_FLAG_PRIOR_ATOMIC);
  const auto& data_race = report.detail.data_race;
  EXPECT_EQ(data_race.memory_space,
            IREE_HAL_DEVICE_TSAN_MEMORY_SPACE_WORKGROUP);
  EXPECT_EQ(data_race.current_access_kind,
            IREE_HAL_DEVICE_TSAN_ACCESS_KIND_WRITE);
  EXPECT_EQ(data_race.prior_access_kind,
            IREE_HAL_DEVICE_TSAN_ACCESS_KIND_ATOMIC);
  EXPECT_EQ(data_race.access_length, 8u);
  EXPECT_EQ(data_race.current_site_id, UINT64_C(0x123400000000));
  EXPECT_EQ(data_race.prior_site_id, UINT64_C(0x123400000001));
  EXPECT_EQ(data_race.memory_address, UINT64_C(0x123400000002));
  EXPECT_EQ(data_race.shadow_address, UINT64_C(0x123400000003));
  EXPECT_EQ(data_race.shadow_value, UINT64_C(0x123400000004));
  for (uint32_t i = 0; i < 3; ++i) {
    EXPECT_EQ(data_race.current_workgroup_id[i], 17 + i);
    EXPECT_EQ(data_race.current_workitem_id[i], 20 + i);
    EXPECT_EQ(data_race.prior_workgroup_id[i], 23 + i);
    EXPECT_EQ(data_race.prior_workitem_id[i], 26 + i);
  }
  EXPECT_EQ(report.source_dispatch_ptr, 0x1200000040u);
  EXPECT_EQ(control_.read_tail, 192u);
  EXPECT_EQ(
      iree_atomic_load(&feedback_.failure_code, iree_memory_order_acquire),
      IREE_STATUS_OK);
}

TEST_F(FeedbackTest, TsanShadowCapacityPreservesGeometryAndCoordinates) {
  // A valid site zero ensures dispatch-wide reports do not accidentally resolve
  // to the first instrumentation site of the executable.
  ASSERT_NO_FATAL_FAILURE(RegisterSiteZero());

  auto* packet = TsanPacket(0);
  auto* payload = reinterpret_cast<uint8_t*>(packet + 1);
  iree_unaligned_store_le_u32(payload + 8,
                              IREE_HAL_DEVICE_TSAN_CHECK_KIND_SHADOW_CAPACITY);
  iree_unaligned_store_le_u64(payload + 16, UINT64_C(1) << 33);
  iree_unaligned_store_le_u64(payload + 24, (UINT64_C(1) << 33) + 4096);
  iree_unaligned_store_le_u64(payload + 32, 4096);
  iree_unaligned_store_le_u64(payload + 40, UINT64_C(1) << 21);
  iree_unaligned_store_le_u32(payload + 48, 2048);
  iree_unaligned_store_le_u32(payload + 52, 16);
  iree_unaligned_store_le_u32(payload + 56, 2);
  for (uint32_t i = 0; i < 6; ++i) {
    iree_unaligned_store_le_u32(payload + 64 + i * 4, 31 + i);
  }
  control_.reservation_head = 192;
  iree_hal_amd_gpu_feedback_drain(&feedback_);
  ASSERT_EQ(tsan_reports_.size(), 1u);
  const auto& report = tsan_reports_[0];
  EXPECT_EQ(report.record_length, 128u);
  EXPECT_EQ(report.abi_version, 0u);
  EXPECT_EQ(report.check_kind, IREE_HAL_DEVICE_TSAN_CHECK_KIND_SHADOW_CAPACITY);
  EXPECT_EQ(report.flags, 0u);
  EXPECT_EQ(report.source_dispatch_ptr, 0x1200000040u);
  const auto& capacity = report.detail.shadow_capacity;
  EXPECT_EQ(capacity.shadow_size, UINT64_C(1) << 33);
  EXPECT_EQ(capacity.required_shadow_end, (UINT64_C(1) << 33) + 4096);
  EXPECT_EQ(capacity.workgroup_shadow_stride, 4096u);
  EXPECT_EQ(capacity.workgroup_ordinal, UINT64_C(1) << 21);
  EXPECT_EQ(capacity.workgroup_local_memory_size, 2048u);
  EXPECT_EQ(capacity.shadow_cell_size, 16u);
  EXPECT_EQ(capacity.shadow_history_count, 2u);
  EXPECT_EQ(capacity.reserved0, 0u);
  for (uint32_t i = 0; i < 3; ++i) {
    EXPECT_EQ(capacity.current_workgroup_id[i], 31 + i);
    EXPECT_EQ(capacity.current_workitem_id[i], 34 + i);
  }
  for (uint32_t i = 0; i < 4; ++i) {
    EXPECT_EQ(capacity.reserved1[i], 0u);
  }
  EXPECT_EQ(control_.read_tail, 192u);
  EXPECT_EQ(
      iree_atomic_load(&feedback_.failure_code, iree_memory_order_acquire),
      IREE_STATUS_OK);
}

TEST_F(FeedbackTest, TsanCapacityFailureReportsResourceExhaustion) {
  feedback_.tsan_report_policy =
      IREE_HAL_AMD_GPU_SANITIZER_REPORT_POLICY_FAIL_DEVICE;
  auto* packet = TsanPacket(0);
  auto* payload = reinterpret_cast<uint8_t*>(packet + 1);
  iree_unaligned_store_le_u32(payload + 8,
                              IREE_HAL_DEVICE_TSAN_CHECK_KIND_SHADOW_CAPACITY);
  control_.reservation_head = 192;
  iree_hal_amd_gpu_feedback_drain(&feedback_);
  ASSERT_EQ(tsan_reports_.size(), 1u);
  EXPECT_EQ(control_.read_tail, 192u);
  EXPECT_EQ(
      iree_atomic_load(&feedback_.failure_code, iree_memory_order_acquire),
      IREE_STATUS_RESOURCE_EXHAUSTED);
}

class TsanSynchronizationCapacityTest
    : public FeedbackTest,
      public ::testing::WithParamInterface<
          iree_hal_amd_gpu_sanitizer_report_policy_t> {};

TEST_P(TsanSynchronizationCapacityTest, PreservesClockCoordinatesAndSource) {
  ASSERT_NO_FATAL_FAILURE(RegisterSiteZero());
  feedback_.tsan_report_policy = GetParam();
  auto* packet = TsanPacket(0);
  auto* payload = reinterpret_cast<uint8_t*>(packet + 1);
  iree_unaligned_store_le_u32(
      payload + 8, IREE_HAL_DEVICE_TSAN_CHECK_KIND_SYNCHRONIZATION_CAPACITY);
  iree_unaligned_store_le_u64(payload + 16, 0);
  iree_unaligned_store_le_u32(payload + 24, 15);
  iree_unaligned_store_le_u32(payload + 28, 16);
  iree_unaligned_store_le_u32(payload + 32, 64);
  iree_unaligned_store_le_u32(payload + 36, 3);
  for (uint32_t i = 0; i < 3; ++i) {
    iree_unaligned_store_le_u32(payload + 40 + i * 4, 31 + i);
  }
  iree_unaligned_store_le_u32(payload + 52, 192);
  iree_unaligned_store_le_u64(payload + 56, UINT64_C(0x123400000000));
  std::memset(payload + 64, 0xff, 56);
  control_.reservation_head = 192;
  iree_hal_amd_gpu_feedback_drain(&feedback_);
  ASSERT_EQ(tsan_reports_.size(), 1u);
  const auto& report = tsan_reports_[0];
  EXPECT_EQ(report.record_length, 128u);
  EXPECT_EQ(report.abi_version, 0u);
  EXPECT_EQ(report.check_kind,
            IREE_HAL_DEVICE_TSAN_CHECK_KIND_SYNCHRONIZATION_CAPACITY);
  const auto& capacity = report.detail.synchronization_capacity;
  EXPECT_EQ(capacity.current_site_id, 0u);
  EXPECT_EQ(capacity.subgroup_epoch, 15u);
  EXPECT_EQ(capacity.subgroup_epoch_capacity, 16u);
  EXPECT_EQ(capacity.wavefront_size, 64u);
  EXPECT_EQ(capacity.subgroup_id, 3u);
  for (uint32_t i = 0; i < 3; ++i) {
    EXPECT_EQ(capacity.current_workgroup_id[i], 31 + i);
  }
  EXPECT_EQ(capacity.current_workitem_linear_id, 192u);
  EXPECT_EQ(capacity.subgroup_clock_address, UINT64_C(0x123400000000));
  for (auto value : capacity.reserved) {
    EXPECT_EQ(value, 0u);
  }
  ASSERT_EQ(tsan_sites_.size(), 1u);
  EXPECT_EQ(tsan_sites_[0], 0u);
  EXPECT_EQ(report.source_dispatch_ptr, 0x1200000040u);
  EXPECT_EQ(control_.read_tail, 192u);
  EXPECT_EQ(
      iree_atomic_load(&feedback_.failure_code, iree_memory_order_acquire),
      GetParam() == IREE_HAL_AMD_GPU_SANITIZER_REPORT_POLICY_FAIL_DEVICE
          ? IREE_STATUS_RESOURCE_EXHAUSTED
          : IREE_STATUS_OK);
}

INSTANTIATE_TEST_SUITE_P(
    ReportPolicy, TsanSynchronizationCapacityTest,
    ::testing::Values(IREE_HAL_AMD_GPU_SANITIZER_REPORT_POLICY_REPORT_ONLY,
                      IREE_HAL_AMD_GPU_SANITIZER_REPORT_POLICY_FAIL_DEVICE));

TEST_F(FeedbackTest, TsanUnknownKindLeavesDetailUninterpreted) {
  auto* packet = TsanPacket(0);
  auto* payload = reinterpret_cast<uint8_t*>(packet + 1);
  iree_unaligned_store_le_u32(payload + 8, UINT32_MAX);
  std::memset(payload + 16, 0xff, 104);
  control_.reservation_head = 192;
  iree_hal_amd_gpu_feedback_drain(&feedback_);
  ASSERT_EQ(tsan_reports_.size(), 1u);
  const auto& report = tsan_reports_[0];
  EXPECT_EQ(report.check_kind, IREE_HAL_DEVICE_TSAN_CHECK_KIND_UNKNOWN);
  const iree_hal_device_tsan_data_race_report_t zero = {};
  EXPECT_EQ(std::memcmp(&report.detail, &zero, sizeof(zero)), 0);
  EXPECT_EQ(control_.read_tail, 192u);
}

TEST_F(FeedbackTest, TsanFailDeviceRetainsAllReadyReports) {
  feedback_.tsan_report_policy =
      IREE_HAL_AMD_GPU_SANITIZER_REPORT_POLICY_FAIL_DEVICE;
  TsanPacket(0);
  TsanPacket(192);
  control_.reservation_head = 384;
  iree_hal_amd_gpu_feedback_drain(&feedback_);
  EXPECT_EQ(tsan_reports_.size(), 2u);
  ASSERT_EQ(failures_.size(), 1u);
  EXPECT_EQ(failures_[0], IREE_STATUS_DATA_LOSS);
  EXPECT_EQ(control_.read_tail, 384u);
  EXPECT_EQ(
      iree_atomic_load(&feedback_.failure_code, iree_memory_order_acquire),
      IREE_STATUS_DATA_LOSS);
}

TEST_F(FeedbackTest, RejectsTruncatedTsanPayloadBeforeReadingCoordinates) {
  Packet(0)->kind = 4;
  control_.reservation_head = 128;
  iree_hal_amd_gpu_feedback_drain(&feedback_);
  EXPECT_TRUE(tsan_reports_.empty());
  ASSERT_EQ(failures_.size(), 1u);
  EXPECT_EQ(failures_[0], IREE_STATUS_DATA_LOSS);
  EXPECT_EQ(control_.read_tail, 0u);
}

TEST_F(FeedbackTest, AsanReportsPreserveAccessAndSourceFields) {
  auto* packet = Packet(0);
  packet->kind = 1;
  auto* payload = reinterpret_cast<uint8_t*>(packet + 1);
  iree_unaligned_store_le_u32(payload + 8,
                              IREE_HAL_DEVICE_ASAN_ACCESS_KIND_WRITE);
  iree_unaligned_store_le_u64(payload + 16, 0x1234);
  iree_unaligned_store_le_u64(payload + 24, 4);
  iree_unaligned_store_le_u64(payload + 32, 19);
  iree_unaligned_store_le_u64(payload + 40, 0x2345);
  iree_unaligned_store_le_u64(payload + 48, 0xfa);
  control_.reservation_head = 128;
  iree_hal_amd_gpu_feedback_drain(&feedback_);
  ASSERT_EQ(asan_reports_.size(), 1u);
  const auto& report = asan_reports_[0];
  EXPECT_EQ(report.access_kind, IREE_HAL_DEVICE_ASAN_ACCESS_KIND_WRITE);
  EXPECT_EQ(report.access_length, 4u);
  EXPECT_EQ(report.fault_address, 0x1234u);
  EXPECT_EQ(report.shadow_address, 0x2345u);
  EXPECT_EQ(report.shadow_value, 0xfau);
  EXPECT_EQ(report.site_id, 19u);
  EXPECT_EQ(report.workgroup_id[0], 7u);
  EXPECT_EQ(report.workitem_id[0], 11u);
  EXPECT_EQ(report.source_dispatch_ptr, 0x1200000040u);
  EXPECT_EQ(
      iree_atomic_load(&feedback_.failure_code, iree_memory_order_acquire),
      IREE_STATUS_OK);
}

TEST_F(FeedbackTest, FailDeviceNotifiesOnceAndStillDrainsEveryReport) {
  feedback_.asan_report_policy =
      IREE_HAL_AMD_GPU_SANITIZER_REPORT_POLICY_FAIL_DEVICE;
  uint32_t notifications = 0;
  feedback_.failure_callback = [](void* user_data) {
    ++*static_cast<uint32_t*>(user_data);
  };
  feedback_.failure_user_data = &notifications;
  Packet(0)->kind = 1;
  Packet(128)->kind = 1;
  control_.reservation_head = 256;
  iree_hal_amd_gpu_feedback_drain(&feedback_);
  EXPECT_EQ(notifications, 1u);
  EXPECT_EQ(asan_reports_.size(), 2u);
  ASSERT_EQ(failures_.size(), 1u);
  EXPECT_EQ(failures_[0], IREE_STATUS_ABORTED);
  EXPECT_EQ(control_.read_tail, 256u);
  EXPECT_EQ(
      iree_atomic_load(&feedback_.failure_code, iree_memory_order_acquire),
      IREE_STATUS_ABORTED);
}

TEST_F(FeedbackTest, DrainsOnlyReadyPrefixWithoutWaitingForReservedHole) {
  Packet(0)->state = 0;
  Packet(128);
  control_.reservation_head = 256;
  EXPECT_FALSE(Poll());
  EXPECT_EQ(control_.read_tail, 0u);
  EXPECT_TRUE(reports_.empty());
  Packet(0);
  iree_hal_amd_gpu_feedback_drain(&feedback_);
  EXPECT_EQ(control_.read_tail, 256u);
  ASSERT_EQ(reports_.size(), 2u);
  EXPECT_EQ(reports_[0].site_id, 19u);
  EXPECT_EQ(reports_[0].operand0, 23u);
  EXPECT_EQ(reports_[0].operand1, 29u);
  EXPECT_EQ(reports_[0].workgroup_id[0], 7u);
  EXPECT_EQ(reports_[0].workitem_id[0], 11u);
  EXPECT_EQ(reports_[0].source_dispatch_ptr, 0x1200000040u);
}

TEST_F(FeedbackTest, RetirementJoinsOnlyItsFirstObservedPrefix) {
  // A different producer reserved the first slot but hasn't published it.
  // Native completion covers the report behind it.
  Packet(0)->state = 0;
  Packet(128);
  control_.reservation_head = 256;
  iree_hal_amd_gpu_feedback_checkpoint_t checkpoint = {};
  EXPECT_FALSE(
      iree_hal_amd_gpu_feedback_retirement_ready(&feedback_, &checkpoint));
  EXPECT_FALSE(Poll());

  // A newer hole must not extend this wait, even if observed on a retry.
  Packet(256)->state = 0;
  control_.reservation_head = 384;
  EXPECT_FALSE(
      iree_hal_amd_gpu_feedback_retirement_ready(&feedback_, &checkpoint));
  Packet(0);
  EXPECT_TRUE(Poll());
  EXPECT_EQ(sequences_, (std::vector<uint64_t>{0, 128}));
  EXPECT_TRUE(
      iree_hal_amd_gpu_feedback_retirement_ready(&feedback_, &checkpoint));

  // The next action takes its own checkpoint.
  EXPECT_FALSE(
      iree_hal_amd_gpu_feedback_retirement_ready(&feedback_, &checkpoint));
  Packet(256);
  EXPECT_TRUE(Poll());
  EXPECT_TRUE(
      iree_hal_amd_gpu_feedback_retirement_ready(&feedback_, &checkpoint));
  EXPECT_FALSE(Poll());
}

TEST_F(FeedbackTest, RetirementSpansBoundedDeliveryRounds) {
  for (uint64_t i = 0; i < 100; ++i) {
    Packet(i * 128);
  }
  control_.reservation_head = 12800;
  EXPECT_TRUE(Poll());
  EXPECT_EQ(reports_.size(), 64u);
  EXPECT_EQ(control_.read_tail, 8192u);
  iree_hal_amd_gpu_feedback_checkpoint_t checkpoint = {};
  EXPECT_FALSE(
      iree_hal_amd_gpu_feedback_retirement_ready(&feedback_, &checkpoint));
  EXPECT_TRUE(Poll());
  EXPECT_EQ(reports_.size(), 100u);
  EXPECT_EQ(control_.read_tail, 12800u);
  EXPECT_TRUE(
      iree_hal_amd_gpu_feedback_retirement_ready(&feedback_, &checkpoint));
}

TEST_F(FeedbackTest, DeviceLossPublishesTheEntireReadyPrefixOnce) {
  // One report is consumed before the failing wait. The terminal wake
  // exposes more than the live-drain limit, with both report policies.
  Packet(0);
  control_.reservation_head = 128;
  for (uint64_t i = 1; i <= 64; ++i) {
    Packet(i * 128);
  }
  Packet(65 * 128)->kind = 1;
  feedback_.tsan_report_policy =
      IREE_HAL_AMD_GPU_SANITIZER_REPORT_POLICY_FAIL_DEVICE;
  TsanPacket(66 * 128);
  constexpr uint64_t kHole = 66 * 128 + 192;
  Packet(kHole)->state = 0;
  Packet(kHole + 128);

  PublishOnDeviceLoss(kHole + 256);
  EXPECT_EQ(control_.read_tail, kHole);
  ASSERT_EQ(sequences_.size(), 65u);
  for (uint64_t i = 0; i < sequences_.size(); ++i) {
    EXPECT_EQ(sequences_[i], i * 128);
  }
  EXPECT_EQ(asan_reports_.size(), 1u);
  EXPECT_EQ(tsan_reports_.size(), 1u);
  EXPECT_EQ(failures_, std::vector<iree_status_code_t>{IREE_STATUS_DATA_LOSS});
  EXPECT_EQ(
      iree_atomic_load(&feedback_.failure_code, iree_memory_order_acquire),
      IREE_STATUS_OK);

  // If the interrupted producer finishes before native inactivation, the
  // post-join consumer must also see the suffix without replaying the prefix.
  Packet(kHole);
  EXPECT_TRUE(iree_hal_amd_gpu_feedback_deinitialize(&feedback_));
  EXPECT_EQ(control_.read_tail, kHole + 256);
  ASSERT_EQ(sequences_.size(), 67u);
  EXPECT_EQ(sequences_[65], kHole);
  EXPECT_EQ(sequences_[66], kHole + 128);
  EXPECT_EQ(failures_, std::vector<iree_status_code_t>{IREE_STATUS_DATA_LOSS});
}

TEST_F(FeedbackTest,
       CorruptTerminalPacketPreservesEarlierReportAndNativeCause) {
  feedback_.asan_report_policy =
      IREE_HAL_AMD_GPU_SANITIZER_REPORT_POLICY_FAIL_DEVICE;
  Packet(0)->kind = 1;
  Packet(128)->record_length = 0;
  Packet(256);

  PublishOnDeviceLoss(384);
  EXPECT_EQ(control_.read_tail, 128u);
  EXPECT_EQ(asan_reports_.size(), 1u);
  EXPECT_TRUE(reports_.empty());
  EXPECT_EQ(
      iree_atomic_load(&feedback_.channel_failure, iree_memory_order_relaxed),
      IREE_STATUS_DATA_LOSS);
  // The native fault and corrupt channel are both diagnosed. Neither the
  // ASan policy nor the decoder can start a second device failure.
  EXPECT_EQ(failures_, (std::vector<iree_status_code_t>{
                           IREE_STATUS_DATA_LOSS, IREE_STATUS_DATA_LOSS}));
  EXPECT_EQ(
      iree_atomic_load(&feedback_.failure_code, iree_memory_order_acquire),
      IREE_STATUS_OK);
}

TEST_F(FeedbackTest, StaleReadyGenerationCannotBeReplayedAfterWrap) {
  const uint64_t start = UINT64_MAX - 127;
  control_.read_tail = start;
  control_.reservation_head = 128;
  Packet(start)->sequence = start - ring_.size();
  Packet(0);
  iree_hal_amd_gpu_feedback_checkpoint_t checkpoint = {};
  EXPECT_FALSE(
      iree_hal_amd_gpu_feedback_retirement_ready(&feedback_, &checkpoint));
  EXPECT_FALSE(Poll());
  EXPECT_EQ(control_.read_tail, start);
  EXPECT_TRUE(reports_.empty());
  Packet(start);
  EXPECT_TRUE(Poll());
  EXPECT_TRUE(
      iree_hal_amd_gpu_feedback_retirement_ready(&feedback_, &checkpoint));
  EXPECT_EQ(control_.read_tail, 128u);
  ASSERT_EQ(sequences_.size(), 2u);
  EXPECT_EQ(sequences_[0], start);
  EXPECT_EQ(sequences_[1], 0u);
}

TEST_F(FeedbackTest, ReportsDropsOncePerObservedChange) {
  control_.dropped_packet_count = 3;
  iree_hal_amd_gpu_feedback_drain(&feedback_);
  iree_hal_amd_gpu_feedback_drain(&feedback_);
  ASSERT_EQ(failures_.size(), 1u);
  EXPECT_EQ(failures_[0], IREE_STATUS_RESOURCE_EXHAUSTED);
  control_.dropped_packet_count = 5;
  iree_hal_amd_gpu_feedback_drain(&feedback_);
  EXPECT_EQ(failures_.size(), 2u);
  EXPECT_EQ(
      iree_atomic_load(&feedback_.reported_drops, iree_memory_order_acquire),
      5);
}

TEST_F(FeedbackTest, ChannelFailureIsReportedOnceWithoutReusingMalformedData) {
  Packet(0)->record_length = 0;
  control_.reservation_head = 128;
  iree_hal_amd_gpu_feedback_checkpoint_t checkpoint = {};
  EXPECT_FALSE(
      iree_hal_amd_gpu_feedback_retirement_ready(&feedback_, &checkpoint));
  EXPECT_TRUE(Poll());
  EXPECT_TRUE(
      iree_hal_amd_gpu_feedback_retirement_ready(&feedback_, &checkpoint));
  EXPECT_EQ(iree_hal_amd_gpu_feedback_failure(&feedback_),
            IREE_STATUS_DATA_LOSS);
  Packet(0);
  EXPECT_FALSE(Poll());
  EXPECT_EQ(control_.read_tail, 0u);
  EXPECT_TRUE(reports_.empty());
  ASSERT_EQ(failures_.size(), 1u);
  EXPECT_EQ(failures_[0], IREE_STATUS_DATA_LOSS);
}

}  // namespace
}  // namespace iree::hal::amd::gpu
