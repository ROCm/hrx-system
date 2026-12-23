// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/xdna/umd/kernel_queue.h"

#include <drm/amdxdna_accel.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "libamdf/src/allocator.h"
#include "libamdf/src/xdna/elf_packet.h"
#include "libamdf/src/xdna/umd/drm/context.h"
#include "libamdf/src/xdna/umd/drm/controller_queue.h"

namespace {

// Native dependencies are replaced at link time in this Linux-only test. The
// shipping queue, packet framing, deadline handling and atomics execute intact.
struct NativeState {
  // Distinct cache-line-aligned command BOs supplied by the native dependency.
  struct Packet {
    // CPU mapping kept stable through all native operations in one case.
    alignas(64) std::array<uint32_t, 1024> words = {};
    // Whether the native allocation has been released.
    bool released = false;
  };
  // Fixed dependency storage large enough for creation and reacquisition.
  std::array<Packet, 16> packets;
  // Number of command BOs created, including those later released.
  uint32_t packet_count = 0;
  // Allocation attempt that fails, or UINT32_MAX when all attempts succeed.
  uint32_t failed_packet = UINT32_MAX;
  // Command BO handle for each accepted native sequence.
  std::vector<uint32_t> accepted_handles;
  // Number of completed native commands, including sequence zero.
  uint64_t completed_count = 0;
  // Fence captured by the first-point binary object.
  uint64_t captured_count = 0;
  // Native transfer failure before any following command is accepted.
  int capture_error = 0;
  // Number of first-point native fence transfers.
  uint32_t capture_count = 0;
  // Handle selected by the last native wait.
  uint32_t waited_handle = 0;
  // Number of binary first-fence objects released.
  uint32_t snapshot_release_count = 0;
  // Captured command payload at native acceptance.
  std::array<uint32_t, 12> submitted_packet = {};
  // Number of accepted native submissions.
  uint64_t submission_count = 0;
  // Kernel-managed ring header, with zero capacity for timeline tests.
  amdf_linux_xdna_controller_header_t controller = {};
  // Simulates a chain interrupted after publishing its first child.
  bool partial_chain = false;
  // Millisecond budget supplied to WAIT_CMD.
  uint32_t wait_milliseconds = 0;
  // Native sequence observed by the last timeline ioctl.
  uint64_t waited_sequence = UINT64_MAX;
  // Number of timeline ioctls issued.
  uint32_t wait_count = 0;
  // Scripted native submission errors; zero or an exhausted script accepts.
  std::vector<int> submission_results;
  // Number of native submission attempts, including rejected interruptions.
  uint32_t submission_attempt_count = 0;
  // Error returned by native timeline wait, or zero for completion.
  int wait_error = 0;
  // Error from GEM close after the packet's host view is unmapped.
  int packet_release_error = 0;
  // Number of final packet release attempts.
  uint32_t packet_release_count = 0;
  // Handle-zero capability response; ENOENT means the ioctl is implemented.
  int notification_probe_error = ENOENT;
  // Native notification registration error, or zero for acceptance.
  int notification_error = 0;
  // Number of actual registrations, excluding capability discovery.
  uint32_t notification_count = 0;
  // Exact syncobj and timeline point supplied to native registration.
  struct {
    // Requested syncobj handle.
    uint32_t handle = 0;
    // Requested point in the native object's domain.
    uint64_t point = UINT64_MAX;
  } notification;
  // Test synchronization protecting the controlled native wait.
  std::mutex mutex;
  // Notification when the native wait enters or may return.
  std::condition_variable changed;
  // Whether the native wait has reached the driver boundary.
  bool wait_entered = false;
  // Whether the driver may complete the current native wait.
  bool complete_wait = true;
  // Whether the first-fence transfer has reached the driver boundary.
  bool capture_entered = false;
  // Whether the driver may finish the first-fence transfer.
  bool complete_capture = true;
};

// Each case owns this dependency state through all joined native operations.
NativeState* native_state = nullptr;

amdf_status_t SubmitCommand(amdf_xdna_umd_kernel_queue_t* queue, uint32_t slot,
                            uint64_t address, uint32_t byte_length,
                            uint64_t* out_submission) {
  const amdf_xdna_umd_kernel_command_t command = {address, byte_length};
  return amdf_xdna_umd_kernel_queue_submit(queue, slot, 1, &command,
                                           out_submission);
}

class LinuxXdnaKernelQueueTest : public ::testing::Test {
 protected:
  void SetUp() override {
    native_state = &native_;
    profile_.execution_capabilities =
        AMDF_XDNA_EXECUTION_CAPABILITY_TRANSACTION_INTERPRETER_V1 |
        AMDF_XDNA_EXECUTION_CAPABILITY_ELF_INSTRUCTIONS;
    device_.host_allocator = amdf_allocator_system();
    device_.descriptor = 42;
    device_.page_size = 4096;
    device_.cache_line_size = 64;
    device_.profile = &profile_;
    context_.device = &device_;
    context_.handle = 7;
    if (native_.controller.capacity != 0) {
      context_.controller_capacity = native_.controller.capacity;
      context_.controller_queue.host_pointer = &native_.controller;
    } else {
      context_.completion_syncobj = 8;
    }
    ASSERT_EQ(amdf_xdna_umd_kernel_queue_create(&context_, 3, 0, &queue_),
              AMDF_STATUS_OK);
    ASSERT_EQ(
        amdf_wait_deadline_initialize(AMDF_TIMEOUT_INFINITE, 0, &deadline_),
        AMDF_STATUS_OK);
  }

  void TearDown() override {
    if (queue_ != nullptr) {
      EXPECT_EQ(amdf_xdna_umd_kernel_queue_destroy(queue_), AMDF_STATUS_OK);
    }
    EXPECT_EQ(amdf_atomic_uint32_load_acquire(&context_.queue_leased), 0u);
    if (event_.type != AMDF_NATIVE_EVENT_TYPE_NONE) {
      EXPECT_EQ(close(static_cast<int>(event_.payload.file_descriptor)), 0);
    }
    native_state = nullptr;
  }

  void CreateEvent() {
    const int descriptor = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    ASSERT_GE(descriptor, 0);
    event_.type = AMDF_NATIVE_EVENT_TYPE_EVENTFD;
    event_.payload.file_descriptor = descriptor;
  }

  void ConsumeEvent() {
    eventfd_t value = 0;
    ASSERT_EQ(
        eventfd_read(static_cast<int>(event_.payload.file_descriptor), &value),
        0);
    EXPECT_GT(value, 0u);
  }

  // Controlled native dependency state.
  NativeState native_;
  // Transaction transport profile selecting ELF packet framing.
  amdf_xdna_device_profile_t profile_ = {};
  // Borrowed native device and context with no live hardware resources.
  amdf_xdna_umd_device_t device_ = {};
  // Context owning the exclusive queue lease.
  amdf_xdna_umd_context_t context_ = {};
  // Actual queue implementation under test.
  amdf_xdna_umd_kernel_queue_t* queue_ = nullptr;
  // Infinite production wait; the outer test harness catches hangs.
  amdf_wait_deadline_t deadline_ = {};
  // Caller-owned native event, live through queue teardown.
  amdf_native_event_t event_ = {};
};

TEST_F(LinuxXdnaKernelQueueTest,
       NotificationUsesExactFirstSnapshotAndLaterPoint) {
  ASSERT_NO_FATAL_FAILURE(CreateEvent());
  EXPECT_NE(amdf_xdna_umd_kernel_queue_query_notification_types(queue_) &
                AMDF_NATIVE_EVENT_TYPE_BIT_EVENTFD,
            0u);
  uint64_t first = 0, second = 0;
  ASSERT_EQ(SubmitCommand(queue_, 0, 32768, 64, &first), AMDF_STATUS_OK);
  ASSERT_EQ(
      amdf_xdna_umd_kernel_queue_request_notification(queue_, first, &event_),
      AMDF_STATUS_OK);
  EXPECT_EQ(native_.notification.handle, 100u);
  EXPECT_EQ(native_.notification.point, 0u);
  EXPECT_EQ(native_.captured_count, 1u);
  ASSERT_EQ(SubmitCommand(queue_, 1, 65536, 64, &second), AMDF_STATUS_OK);
  ASSERT_EQ(
      amdf_xdna_umd_kernel_queue_request_notification(queue_, second, &event_),
      AMDF_STATUS_OK);
  EXPECT_EQ(native_.notification.handle, 8u);
  EXPECT_EQ(native_.notification.point, 1u);
  EXPECT_EQ(native_.notification_count, 2u);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_progress(queue_), 0u);
  EXPECT_EQ(native_.wait_count, 0u);
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, second, &deadline_),
            AMDF_STATUS_OK);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 0);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 1);
  for (uint32_t i = 0; i < 2; ++i) {
    ASSERT_EQ(
        amdf_xdna_umd_kernel_queue_request_notification(queue_, first, &event_),
        AMDF_STATUS_OK);
    ASSERT_NO_FATAL_FAILURE(ConsumeEvent());
  }
  EXPECT_EQ(native_.notification_count, 2u);
}

TEST_F(LinuxXdnaKernelQueueTest,
       FirstCaptureContentionProvidesImmediateRecheck) {
  ASSERT_NO_FATAL_FAILURE(CreateEvent());
  uint64_t first = 0;
  ASSERT_EQ(SubmitCommand(queue_, 0, 32768, 64, &first), AMDF_STATUS_OK);
  native_.complete_capture = false;
  amdf_status_t waiter_status = AMDF_STATUS_OK;
  std::jthread waiter([&] {
    waiter_status = amdf_xdna_umd_kernel_queue_wait(queue_, first, &deadline_);
  });
  {
    std::unique_lock<std::mutex> lock(native_.mutex);
    ASSERT_TRUE(native_.changed.wait_for(lock, std::chrono::seconds(10), [&] {
      return native_.capture_entered;
    }));
  }
  EXPECT_EQ(
      amdf_xdna_umd_kernel_queue_request_notification(queue_, first, &event_),
      AMDF_STATUS_OK);
  ConsumeEvent();
  EXPECT_EQ(native_.notification_count, 0u);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_progress(queue_), 0u);
  {
    std::lock_guard<std::mutex> lock(native_.mutex);
    native_.complete_capture = true;
  }
  native_.changed.notify_all();
  waiter.join();
  EXPECT_EQ(waiter_status, AMDF_STATUS_OK);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 0);
  ASSERT_EQ(
      amdf_xdna_umd_kernel_queue_request_notification(queue_, first, &event_),
      AMDF_STATUS_OK);
  ASSERT_NO_FATAL_FAILURE(ConsumeEvent());
}

TEST_F(LinuxXdnaKernelQueueTest,
       NotificationCaptureProtectsFirstFenceFromPublication) {
  ASSERT_NO_FATAL_FAILURE(CreateEvent());
  uint64_t first = 0;
  ASSERT_EQ(SubmitCommand(queue_, 0, 32768, 64, &first), AMDF_STATUS_OK);
  native_.complete_capture = false;
  amdf_status_t notification_status = AMDF_STATUS_OK;
  std::jthread notifier([&] {
    notification_status =
        amdf_xdna_umd_kernel_queue_request_notification(queue_, first, &event_);
  });
  {
    std::unique_lock<std::mutex> lock(native_.mutex);
    ASSERT_TRUE(native_.changed.wait_for(lock, std::chrono::seconds(10), [&] {
      return native_.capture_entered;
    }));
  }
  uint64_t second = UINT64_MAX;
  EXPECT_EQ(SubmitCommand(queue_, 1, 65536, 64, &second),
            amdf_make_api_status(AMDF_STATUS_CODE_BUSY));
  EXPECT_EQ(second, UINT64_MAX);
  EXPECT_EQ(native_.submission_count, 1u);
  {
    std::lock_guard<std::mutex> lock(native_.mutex);
    native_.complete_capture = true;
  }
  native_.changed.notify_all();
  notifier.join();
  ASSERT_EQ(notification_status, AMDF_STATUS_OK);
  EXPECT_EQ(native_.notification.handle, 100u);
  EXPECT_EQ(native_.notification.point, 0u);
  ASSERT_EQ(SubmitCommand(queue_, 1, 65536, 64, &second), AMDF_STATUS_OK);
  EXPECT_EQ(native_.captured_count, 1u);
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, second, &deadline_),
            AMDF_STATUS_OK);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 0);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 1);
}

TEST_F(LinuxXdnaKernelQueueTest, NotificationFailuresPreserveAcceptedIdentity) {
  ASSERT_NO_FATAL_FAILURE(CreateEvent());
  uint64_t first = 0;
  ASSERT_EQ(SubmitCommand(queue_, 0, 32768, 64, &first), AMDF_STATUS_OK);
  native_.capture_error = ENOMEM;
  EXPECT_EQ(
      amdf_xdna_umd_kernel_queue_request_notification(queue_, first, &event_),
      amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, ENOMEM));
  EXPECT_EQ(native_.notification_count, 0u);
  native_.capture_error = 0;
  native_.notification_error = ENOMEM;
  EXPECT_EQ(
      amdf_xdna_umd_kernel_queue_request_notification(queue_, first, &event_),
      amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, ENOMEM));
  EXPECT_EQ(native_.submission_count, 1u);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_progress(queue_), 0u);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_terminal_status(queue_),
            AMDF_STATUS_OK);
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, first, &deadline_),
            AMDF_STATUS_OK);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 0);
}

TEST_F(LinuxXdnaKernelQueueTest,
       MissingNotificationSupportDoesNotDisableExecution) {
  for (const int error : {EINVAL, ENOTTY, EOPNOTSUPP}) {
    ASSERT_EQ(amdf_xdna_umd_kernel_queue_destroy(queue_), AMDF_STATUS_OK);
    queue_ = nullptr;
    native_.notification_probe_error = error;
    ASSERT_EQ(amdf_xdna_umd_kernel_queue_create(&context_, 1, 0, &queue_),
              AMDF_STATUS_OK);
    EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_notification_types(queue_), 0u);
    uint64_t submission = 0;
    ASSERT_EQ(SubmitCommand(queue_, 0, 32768, 64, &submission), AMDF_STATUS_OK);
    ASSERT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, submission, &deadline_),
              AMDF_STATUS_OK);
    amdf_xdna_umd_kernel_queue_retire_command(queue_, 0);
  }
}

TEST_F(LinuxXdnaKernelQueueTest, UnexpectedProbeErrorRollsBackConstruction) {
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_destroy(queue_), AMDF_STATUS_OK);
  queue_ = nullptr;
  native_.notification_probe_error = EIO;
  auto* output = reinterpret_cast<amdf_xdna_umd_kernel_queue_t*>(uintptr_t{1});
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_create(&context_, 1, 0, &output),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EIO));
  EXPECT_EQ(output,
            reinterpret_cast<amdf_xdna_umd_kernel_queue_t*>(uintptr_t{1}));
  EXPECT_EQ(amdf_atomic_uint32_load_acquire(&context_.queue_leased), 0u);
  EXPECT_EQ(native_.packet_count, 3u);
}

TEST_F(LinuxXdnaKernelQueueTest, FullReadableEventCoalescesAnImmediateHint) {
  ASSERT_NO_FATAL_FAILURE(CreateEvent());
  ASSERT_EQ(eventfd_write(static_cast<int>(event_.payload.file_descriptor),
                          UINT64_MAX - 1),
            0);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_request_notification(queue_, 0, &event_),
            AMDF_STATUS_OK);
  ASSERT_NO_FATAL_FAILURE(ConsumeEvent());
}

TEST_F(LinuxXdnaKernelQueueTest, FailedPacketReleaseConsumesContextLease) {
  native_.packet_release_error = EBUSY;
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_destroy(queue_),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EBUSY));
  queue_ = nullptr;
  EXPECT_EQ(native_.packet_release_count, 3u);
  EXPECT_EQ(amdf_atomic_uint32_load_acquire(&context_.queue_leased), 0u);

  native_.packet_release_error = 0;
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_create(&context_, 3, 0, &queue_),
            AMDF_STATUS_OK);
  EXPECT_EQ(native_.packet_release_count, 3u);
  EXPECT_EQ(amdf_atomic_uint32_load_acquire(&context_.queue_leased), 1u);
}

TEST_F(LinuxXdnaKernelQueueTest, FramesByteLengthAndNoIndirectBufferList) {
  uint64_t sequence = UINT64_MAX;
  ASSERT_EQ(
      SubmitCommand(queue_, 0, UINT64_C(0x1234567887650000), 260, &sequence),
      AMDF_STATUS_OK);
  EXPECT_EQ(sequence, 1u);
  const std::array<uint32_t, 12> expected = {
      0x3B00B001, 1, 0x87650000, 0x12345678, 0, 0, 0, 0, 260, 0, 0, 0};
  EXPECT_EQ(native_.submitted_packet, expected);
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, sequence, &deadline_),
            AMDF_STATUS_OK);
  EXPECT_EQ(native_.waited_sequence, 0u);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_progress(queue_), 1u);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 0);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_terminal_status(queue_),
            AMDF_STATUS_OK);
}

TEST_F(LinuxXdnaKernelQueueTest,
       FirstPointObserverDoesNotBlockLaterPublication) {
  uint64_t first = 0;
  ASSERT_EQ(SubmitCommand(queue_, 0, 32768, 64, &first), AMDF_STATUS_OK);
  native_.complete_wait = false;
  amdf_status_t wait_status = AMDF_STATUS_OK;
  std::jthread observer([&] {
    wait_status = amdf_xdna_umd_kernel_queue_wait(queue_, first, &deadline_);
  });
  {
    std::unique_lock<std::mutex> lock(native_.mutex);
    ASSERT_TRUE(native_.changed.wait_for(lock, std::chrono::seconds(10),
                                         [&] { return native_.wait_entered; }));
  }
  const auto packet = native_.packets[0].words;
  uint64_t second = UINT64_MAX;
  EXPECT_EQ(SubmitCommand(queue_, 1, 65536, 64, &second), AMDF_STATUS_OK);
  EXPECT_EQ(second, 2u);
  EXPECT_EQ(native_.submission_count, 2u);
  EXPECT_EQ(native_.packets[0].words, packet);
  EXPECT_EQ(native_.captured_count, 1u);
  {
    std::lock_guard<std::mutex> lock(native_.mutex);
    native_.complete_wait = true;
    native_.changed.notify_all();
  }
  observer.join();
  ASSERT_EQ(wait_status, AMDF_STATUS_OK);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 0);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_progress(queue_), 1u);
  EXPECT_EQ(native_.waited_handle, 100u);
  // A late observer of point zero must consume cached retirement, not DRM's
  // new latest fence. No second timeline ioctl is issued for the old point.
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, first, &deadline_),
            AMDF_STATUS_OK);
  EXPECT_EQ(native_.wait_count, 1u);
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, second, &deadline_),
            AMDF_STATUS_OK);
  EXPECT_EQ(native_.waited_sequence, 1u);
  EXPECT_EQ(native_.waited_handle, context_.completion_syncobj);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 1);
}

TEST_F(LinuxXdnaKernelQueueTest,
       FirstFenceCaptureRejectsConcurrentReplacement) {
  uint64_t first = 0;
  ASSERT_EQ(SubmitCommand(queue_, 0, 32768, 64, &first), AMDF_STATUS_OK);
  native_.complete_capture = false;
  amdf_status_t wait_status = AMDF_STATUS_OK;
  std::jthread observer([&] {
    wait_status = amdf_xdna_umd_kernel_queue_wait(queue_, first, &deadline_);
  });
  {
    std::unique_lock<std::mutex> lock(native_.mutex);
    ASSERT_TRUE(native_.changed.wait_for(lock, std::chrono::seconds(10), [&] {
      return native_.capture_entered;
    }));
  }
  uint64_t second = UINT64_MAX;
  EXPECT_EQ(SubmitCommand(queue_, 1, 65536, 64, &second),
            amdf_make_api_status(AMDF_STATUS_CODE_BUSY));
  EXPECT_EQ(second, UINT64_MAX);
  EXPECT_EQ(native_.submission_count, 1u);
  {
    std::lock_guard<std::mutex> lock(native_.mutex);
    native_.complete_capture = true;
  }
  native_.changed.notify_all();
  observer.join();
  ASSERT_EQ(wait_status, AMDF_STATUS_OK);
  EXPECT_EQ(native_.captured_count, 1u);
  EXPECT_EQ(native_.capture_count, 1u);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 0);
  ASSERT_EQ(SubmitCommand(queue_, 1, 65536, 64, &second), AMDF_STATUS_OK);
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, second, &deadline_),
            AMDF_STATUS_OK);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 1);
}

TEST_F(LinuxXdnaKernelQueueTest, RejectionDoesNotPublishOrConsumeSequence) {
  native_.submission_results = {EBUSY};
  uint64_t sequence = UINT64_MAX;
  EXPECT_EQ(SubmitCommand(queue_, 0, 32768, 64, &sequence),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EBUSY));
  EXPECT_EQ(sequence, UINT64_MAX);
  EXPECT_EQ(native_.submission_attempt_count, 1u);
  EXPECT_EQ(context_.last_native_sequence, 0u);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_progress(queue_), 0u);
}

TEST_F(LinuxXdnaKernelQueueTest,
       ChainKeepsWrappedChildrenThroughRootRetirement) {
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_destroy(queue_), AMDF_STATUS_OK);
  queue_ = nullptr;
  const uint32_t packet_base = native_.packet_count;
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_create(&context_, 7, 0, &queue_),
            AMDF_STATUS_OK);
  const std::array<amdf_xdna_umd_kernel_command_t, 4> commands = {
      {{0x100004000, 64},
       {0x100008000, 128},
       {0x10000c000, 192},
       {0x100010000, 256}}};
  uint64_t first = 0;
  ASSERT_TRUE(amdf_xdna_umd_kernel_queue_has_capacity(queue_, commands.size()));
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_submit(queue_, 0, commands.size(),
                                              commands.data(), &first),
            AMDF_STATUS_OK);
  const auto& root = native_.packets[packet_base].words;
  EXPECT_EQ(root[0], (19u << 23) | (14u << 12) | 1u);
  EXPECT_EQ(root[1], commands.size());
  for (uint32_t i = 0; i < commands.size(); ++i) {
    uint64_t handle = 0;
    std::memcpy(&handle, &root[7 + i * 2], sizeof(handle));
    EXPECT_EQ(handle, packet_base + 10 + i);
    const auto& child = native_.packets[handle - 9].words;
    EXPECT_EQ(child[0], 0x3b00b001u);
    uint64_t address = 0;
    std::memcpy(&address, &child[2], sizeof(address));
    EXPECT_EQ(address, commands[i].instruction_address);
    EXPECT_EQ(child[8], commands[i].instruction_byte_length);
  }
  uint64_t second = 0;
  ASSERT_EQ(SubmitCommand(queue_, 1, 0x200004000, 64, &second), AMDF_STATUS_OK);
  const auto retained_single = native_.packets[packet_base + 5].words;
  EXPECT_FALSE(amdf_xdna_umd_kernel_queue_has_capacity(queue_, 2));
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, first, &deadline_),
            AMDF_STATUS_OK);
  // Fence observation alone cannot authorize packet reuse.
  EXPECT_FALSE(amdf_xdna_umd_kernel_queue_has_capacity(queue_, 2));
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 0);
  ASSERT_TRUE(amdf_xdna_umd_kernel_queue_has_capacity(queue_, 3));
  uint64_t third = 0;
  ASSERT_EQ(
      amdf_xdna_umd_kernel_queue_submit(queue_, 2, 3, commands.data(), &third),
      AMDF_STATUS_OK);
  const auto& wrapped = native_.packets[packet_base + 6].words;
  for (uint32_t i = 0; i < 3; ++i) {
    uint64_t handle = 0;
    std::memcpy(&handle, &wrapped[7 + i * 2], sizeof(handle));
    EXPECT_EQ(handle, packet_base + 9 + i);
  }
  EXPECT_EQ(native_.packets[packet_base + 5].words, retained_single);
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, third, &deadline_),
            AMDF_STATUS_OK);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 1);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 2);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_terminal_status(queue_),
            AMDF_STATUS_OK);
  // The native result belongs to the root; children remain in NEW state.
  EXPECT_EQ(native_.packets[packet_base].words[0] & 15u, 1u);
  EXPECT_TRUE(amdf_xdna_umd_kernel_queue_has_capacity(queue_, 6));
}

TEST_F(LinuxXdnaKernelQueueTest,
       RejectedChainRetainsCreditsAndRootFailureRetires) {
  const std::array<amdf_xdna_umd_kernel_command_t, 2> commands = {
      {{32768, 64}, {65536, 128}}};
  native_.submission_results = {EBUSY, 0};
  uint64_t point = UINT64_MAX;
  EXPECT_EQ(
      amdf_xdna_umd_kernel_queue_submit(queue_, 0, 2, commands.data(), &point),
      amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EBUSY));
  EXPECT_EQ(point, UINT64_MAX);
  ASSERT_TRUE(amdf_xdna_umd_kernel_queue_has_capacity(queue_, 2));
  ASSERT_EQ(
      amdf_xdna_umd_kernel_queue_submit(queue_, 0, 2, commands.data(), &point),
      AMDF_STATUS_OK);
  EXPECT_EQ(native_.accepted_handles[0], 9u);
  EXPECT_FALSE(amdf_xdna_umd_kernel_queue_has_capacity(queue_, 1));
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, point, &deadline_),
            AMDF_STATUS_OK);
  // A native list-builder error may signal the fence with root state NEW.
  // Result inspection must report failure and still release the entire array.
  native_.packets[0].words[0] = (native_.packets[0].words[0] & ~15u) | 1u;
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 0);
  EXPECT_NE(amdf_xdna_umd_kernel_queue_query_terminal_status(queue_),
            AMDF_STATUS_OK);
  EXPECT_TRUE(amdf_xdna_umd_kernel_queue_has_capacity(queue_, 2));
  EXPECT_NE(
      amdf_xdna_umd_kernel_queue_submit(queue_, 1, 2, commands.data(), &point),
      AMDF_STATUS_OK);
  EXPECT_EQ(native_.submission_count, 1u);
}

TEST_F(LinuxXdnaKernelQueueTest, InterruptedPublicationAcceptsExactlyOnce) {
  native_.submission_results = {EINTR, EINTR, EINTR, 0};
  uint64_t sequence = UINT64_MAX;
  ASSERT_EQ(SubmitCommand(queue_, 0, 32768, 64, &sequence), AMDF_STATUS_OK);
  EXPECT_EQ(sequence, 1u);
  EXPECT_EQ(context_.last_native_sequence, sequence);
  EXPECT_EQ(native_.submission_attempt_count, 4u);
  EXPECT_EQ(native_.submission_count, 1u);
  EXPECT_EQ(native_.accepted_handles, std::vector<uint32_t>({9}));
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_progress(queue_), 0u);
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, sequence, &deadline_),
            AMDF_STATUS_OK);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 0);
}

TEST_F(LinuxXdnaKernelQueueTest,
       InterruptedPublicationPreservesFollowingRejection) {
  native_.submission_results = {0, EINTR, EINTR, EIO};
  uint64_t first = 0;
  ASSERT_EQ(SubmitCommand(queue_, 0, 32768, 64, &first), AMDF_STATUS_OK);
  uint64_t second = UINT64_MAX;
  EXPECT_EQ(SubmitCommand(queue_, 1, 65536, 64, &second),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EIO));
  EXPECT_EQ(second, UINT64_MAX);
  EXPECT_EQ(context_.last_native_sequence, first);
  EXPECT_EQ(native_.submission_attempt_count, 4u);
  EXPECT_EQ(native_.submission_count, 1u);
  EXPECT_EQ(native_.accepted_handles, std::vector<uint32_t>({9}));
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_progress(queue_), 0u);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_terminal_status(queue_),
            AMDF_STATUS_OK);
  ASSERT_EQ(SubmitCommand(queue_, 1, 65536, 64, &second), AMDF_STATUS_OK);
  EXPECT_EQ(second, first + 1);
  EXPECT_EQ(native_.submission_attempt_count, 5u);
  EXPECT_EQ(native_.submission_count, 2u);
  EXPECT_EQ(native_.accepted_handles, std::vector<uint32_t>({9, 10}));
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, second, &deadline_),
            AMDF_STATUS_OK);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 0);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 1);
}

TEST_F(LinuxXdnaKernelQueueTest, WaitFailurePreservesPendingProgress) {
  uint64_t sequence = 0;
  ASSERT_EQ(SubmitCommand(queue_, 0, 32768, 64, &sequence), AMDF_STATUS_OK);
  native_.wait_error = EIO;
  EXPECT_NE(amdf_xdna_umd_kernel_queue_wait(queue_, sequence, &deadline_),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_progress(queue_), 0u);
  native_.wait_error = 0;
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, sequence, &deadline_),
            AMDF_STATUS_OK);
  native_.packets[0].words[0] = (native_.packets[0].words[0] & ~15u) | 6u;
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 0);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_terminal_status(queue_),
            amdf_make_status(AMDF_STATUS_DOMAIN_FIRMWARE, 6));
  uint64_t rejected = UINT64_MAX;
  EXPECT_EQ(SubmitCommand(queue_, 1, 65536, 64, &rejected),
            amdf_make_status(AMDF_STATUS_DOMAIN_FIRMWARE, 6));
  EXPECT_EQ(rejected, UINT64_MAX);
}

TEST_F(LinuxXdnaKernelQueueTest, SnapshotFailureRejectsOnlyTheNextSubmission) {
  uint64_t first = 0;
  ASSERT_EQ(SubmitCommand(queue_, 0, 32768, 64, &first), AMDF_STATUS_OK);
  native_.capture_error = ENOMEM;
  uint64_t rejected = UINT64_MAX;
  EXPECT_EQ(SubmitCommand(queue_, 1, 65536, 64, &rejected),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, ENOMEM));
  EXPECT_EQ(rejected, UINT64_MAX);
  EXPECT_EQ(native_.submission_count, 1u);
  EXPECT_EQ(context_.last_native_sequence, first);
  native_.capture_error = 0;
  ASSERT_EQ(SubmitCommand(queue_, 1, 65536, 64, &rejected), AMDF_STATUS_OK);
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, first, &deadline_),
            AMDF_STATUS_OK);
  EXPECT_EQ(native_.waited_handle, 100u);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_progress(queue_), first);
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, rejected, &deadline_),
            AMDF_STATUS_OK);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 0);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 1);
}

TEST_F(LinuxXdnaKernelQueueTest, ZeroQueryRequiresExactFirstFenceProof) {
  uint64_t first = 0;
  ASSERT_EQ(SubmitCommand(queue_, 0, 32768, 64, &first), AMDF_STATUS_OK);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_refresh_progress(queue_),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_progress(queue_), 0u);
  EXPECT_EQ(native_.captured_count, 1u);
  native_.completed_count = 1;
  native_.packets[0].words[0] = (native_.packets[0].words[0] & ~15u) | 4u;
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_refresh_progress(queue_),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_progress(queue_), first);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 0);
}

TEST_F(LinuxXdnaKernelQueueTest, QueryRecoversACompletedPrefixWithoutWait) {
  uint64_t submission = 0;
  for (uint32_t i = 0; i < 3; ++i) {
    ASSERT_EQ(SubmitCommand(queue_, i, 32768 + i * 64, 64, &submission),
              AMDF_STATUS_OK);
  }
  native_.completed_count = 2;
  for (uint32_t i = 0; i < 2; ++i) {
    native_.packets[i].words[0] = (native_.packets[i].words[0] & ~15u) | 4u;
  }
  amdf_wait_deadline_t immediate;
  ASSERT_EQ(amdf_wait_deadline_initialize(0, 0, &immediate), AMDF_STATUS_OK);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, submission, &immediate),
            amdf_make_api_status(AMDF_STATUS_CODE_DEADLINE_EXCEEDED));
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_progress(queue_), 0u);
  const uint32_t wait_count = native_.wait_count;
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_refresh_progress(queue_),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_progress(queue_), 2u);
  EXPECT_EQ(native_.wait_count, wait_count);
  for (uint32_t i = 0; i < 2; ++i) {
    amdf_xdna_umd_kernel_queue_retire_command(queue_, i);
  }
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, submission, &deadline_),
            AMDF_STATUS_OK);
  amdf_xdna_umd_kernel_queue_retire_command(queue_, 2);
}

TEST_F(LinuxXdnaKernelQueueTest,
       AdmissionFailureLeavesNoPublishedQueueOrNativePackets) {
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_destroy(queue_), AMDF_STATUS_OK);
  queue_ = nullptr;
  const uint32_t packet_count = native_.packet_count;
  const auto unsupported = amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  amdf_atomic_uint64_store_release(&context_.terminal_status, unsupported);
  amdf_xdna_umd_kernel_queue_t* output =
      reinterpret_cast<amdf_xdna_umd_kernel_queue_t*>(uintptr_t{1});
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_create(&context_, 3, 0, &output),
            unsupported);
  EXPECT_EQ(output,
            reinterpret_cast<amdf_xdna_umd_kernel_queue_t*>(uintptr_t{1}));
  EXPECT_EQ(native_.packet_count, packet_count);
  EXPECT_EQ(amdf_atomic_uint32_load_acquire(&context_.queue_leased), 0u);
}

TEST_F(LinuxXdnaKernelQueueTest,
       ConstructionFailureReleasesOnlyAcquiredPackets) {
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_destroy(queue_), AMDF_STATUS_OK);
  queue_ = nullptr;
  native_.failed_packet = native_.packet_count + 1;
  amdf_xdna_umd_kernel_queue_t* output =
      reinterpret_cast<amdf_xdna_umd_kernel_queue_t*>(uintptr_t{1});
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_create(&context_, 3, 0, &output),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, ENOMEM));
  EXPECT_EQ(output,
            reinterpret_cast<amdf_xdna_umd_kernel_queue_t*>(uintptr_t{1}));
  EXPECT_EQ(native_.packet_release_count, 4u);
  EXPECT_EQ(native_.snapshot_release_count, 2u);
  EXPECT_EQ(amdf_atomic_uint32_load_acquire(&context_.queue_leased), 0u);
  native_.failed_packet = UINT32_MAX;
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_create(&context_, 3, 0, &queue_),
            AMDF_STATUS_OK);
}

class LinuxXdnaControllerQueueTest : public LinuxXdnaKernelQueueTest {
 protected:
  void SetUp() override {
    native_.controller.capacity = 4;
    LinuxXdnaKernelQueueTest::SetUp();
  }

  amdf_status_t SubmitPair(uint32_t slot, uint64_t* out_submission) {
    const amdf_xdna_umd_kernel_command_t commands[] = {{8192, 8192},
                                                       {16384, 8192}};
    return amdf_xdna_umd_kernel_queue_submit(queue_, slot, 2, commands,
                                             out_submission);
  }
};

TEST_F(LinuxXdnaControllerQueueTest, FinitePollNeverBecomesInfiniteDriverWait) {
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_capacity(&context_, 128), 4u);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_capacity(&context_, 2), 2u);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_notification_types(queue_), 0u);
  uint64_t first = 0;
  ASSERT_EQ(SubmitCommand(queue_, 0, 8192, 8192, &first), AMDF_STATUS_OK);
  amdf_wait_deadline_t poll;
  ASSERT_EQ(amdf_wait_deadline_initialize(0, 0, &poll), AMDF_STATUS_OK);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, first, &poll),
            amdf_make_api_status(AMDF_STATUS_CODE_DEADLINE_EXCEEDED));
  EXPECT_EQ(native_.wait_count, 0u);
  native_.wait_error = EAGAIN;
  ASSERT_EQ(amdf_wait_deadline_initialize(UINT64_C(10000000000), 0, &poll),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, first, &poll),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EAGAIN));
  EXPECT_GT(native_.wait_milliseconds, 0u);
  EXPECT_LE(native_.wait_milliseconds, 10000u);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_progress(queue_), 0u);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_terminal_status(queue_),
            AMDF_STATUS_OK);
  native_.wait_error = 0;
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_wait(queue_, first, &deadline_),
            AMDF_STATUS_OK);
  EXPECT_EQ(native_.wait_milliseconds, 0u);
  EXPECT_EQ(native_.waited_sequence, 0u);
  EXPECT_TRUE(amdf_xdna_umd_kernel_queue_retire_command(queue_, 0));
}

TEST_F(LinuxXdnaControllerQueueTest, TornRolloverCannotAdvanceRetirement) {
  auto& header = native_.controller;
  header.read_index = header.write_index = UINT32_MAX;
  context_.last_native_sequence = UINT32_MAX;
  uint64_t point = 0;
  ASSERT_EQ(SubmitCommand(queue_, 0, 8192, 8192, &point), AMDF_STATUS_OK);
  ASSERT_EQ(point, UINT64_C(1) << 32);
  header.read_index = point | UINT32_MAX;
  EXPECT_LT(amdf_xdna_umd_kernel_queue_query_progress(queue_), point);
  header.read_index = 0;
  EXPECT_LT(amdf_xdna_umd_kernel_queue_query_progress(queue_), point);
  native_.packets[0].words[0] = 4;
  header.read_index = point;
  ASSERT_EQ(amdf_xdna_umd_kernel_queue_refresh_progress(queue_),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_progress(queue_), point);
  EXPECT_TRUE(amdf_xdna_umd_kernel_queue_retire_command(queue_, 0));
  EXPECT_EQ(native_.wait_count, 0u);
}

TEST_F(LinuxXdnaControllerQueueTest,
       AbortWithholdsCreditsDespiteTailCompletion) {
  uint64_t point = 0;
  ASSERT_EQ(SubmitPair(0, &point), AMDF_STATUS_OK);
  auto& root = native_.packets[0].words[0];
  const uint32_t original = root;
  root = (root & ~15u) | 6u;
  native_.packets[2].words[0] = 4;
  native_.controller.read_index = point;
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_progress(queue_), point);
  EXPECT_FALSE(amdf_xdna_umd_kernel_queue_retire_command(queue_, 0));
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_terminal_status(queue_),
            amdf_make_status(AMDF_STATUS_DOMAIN_FIRMWARE, 6));
  root = original;
  EXPECT_FALSE(amdf_xdna_umd_kernel_queue_retire_command(queue_, 0));
  EXPECT_FALSE(amdf_xdna_umd_kernel_queue_has_capacity(queue_, 2));
}

TEST_F(LinuxXdnaControllerQueueTest, EarlierFailureRetainsFullControllerError) {
  uint64_t point = 0;
  ASSERT_EQ(SubmitPair(0, &point), AMDF_STATUS_OK);
  const uint32_t error = (105u << 4) | 5u;
  native_.packets[1].words[0] = error;
  native_.packets[2].words[0] = 4;
  native_.controller.read_index = point;
  EXPECT_FALSE(amdf_xdna_umd_kernel_queue_retire_command(queue_, 0));
  EXPECT_EQ(amdf_xdna_umd_kernel_queue_query_terminal_status(queue_),
            amdf_make_status(AMDF_STATUS_DOMAIN_FIRMWARE, error));
}

TEST_F(LinuxXdnaControllerQueueTest,
       PublishedPrefixCannotBeReplayedOrRecycled) {
  uint64_t first = 0, partial = 0;
  ASSERT_EQ(SubmitCommand(queue_, 0, 8192, 8192, &first), AMDF_STATUS_OK);
  native_.partial_chain = true;
  ASSERT_EQ(SubmitPair(1, &partial), AMDF_STATUS_OK);
  EXPECT_EQ(partial, first + 1);
  const auto failure = amdf_xdna_umd_kernel_queue_query_terminal_status(queue_);
  ASSERT_NE(failure, AMDF_STATUS_OK);
  uint64_t rejected = UINT64_MAX;
  EXPECT_EQ(SubmitCommand(queue_, 2, 8192, 8192, &rejected), failure);
  EXPECT_EQ(rejected, UINT64_MAX);
  EXPECT_EQ(native_.submission_attempt_count, 2u);
  native_.packets[0].words[0] = 4;
  native_.controller.read_index = partial;
  EXPECT_TRUE(amdf_xdna_umd_kernel_queue_retire_command(queue_, 0));
  EXPECT_FALSE(amdf_xdna_umd_kernel_queue_retire_command(queue_, 1));
}

}  // namespace

extern "C" amdf_status_t amdf_linux_xdna_context_prepare_execution(
    amdf_xdna_umd_context_t* context) {
  // Context admission is a separate dependency; these cases exercise queue
  // transport, including native providers whose first sequence is zero.
  return amdf_atomic_uint64_load_acquire(&context->terminal_status);
}

extern "C" amdf_status_t amdf_linux_xdna_buffer_create(
    int descriptor, uint32_t type, size_t byte_length,
    amdf_linux_xdna_buffer_t* out_buffer) {
  EXPECT_EQ(descriptor, 42);
  EXPECT_EQ(type, AMDXDNA_BO_CMD);
  EXPECT_EQ(byte_length, 4096u);
  if (native_state->packet_count == native_state->failed_packet) {
    return amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, ENOMEM);
  }
  *out_buffer = {};
  out_buffer->handle = 9 + native_state->packet_count++;
  out_buffer->byte_length = byte_length;
  return AMDF_STATUS_OK;
}

extern "C" amdf_status_t amdf_linux_xdna_buffer_attach(
    const amdf_xdna_umd_device_t* device, size_t alignment,
    amdf_linux_xdna_buffer_t* buffer) {
  EXPECT_EQ(alignment, device->page_size);
  buffer->host_pointer = native_state->packets[buffer->handle - 9].words.data();
  return AMDF_STATUS_OK;
}

extern "C" amdf_status_t amdf_linux_xdna_buffer_deinitialize(
    int descriptor, amdf_linux_xdna_buffer_t* buffer) {
  EXPECT_FALSE(native_state->packets[buffer->handle - 9].released);
  native_state->packets[buffer->handle - 9].released = true;
  ++native_state->packet_release_count;
  buffer->host_pointer = nullptr;
  if (native_state->packet_release_error != 0) {
    return amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO,
                            native_state->packet_release_error);
  }
  *buffer = {};
  return AMDF_STATUS_OK;
}

extern "C" int __wrap_ioctl(int descriptor, unsigned long request, ...) {
  va_list arguments;
  va_start(arguments, request);
  void* argument = va_arg(arguments, void*);
  va_end(arguments);
  EXPECT_EQ(descriptor, 42);
  NativeState& native = *native_state;
  if (request == DRM_IOCTL_SYNCOBJ_EVENTFD) {
    const auto* notify = static_cast<const drm_syncobj_eventfd*>(argument);
    EXPECT_EQ(notify->flags, 0u);
    EXPECT_EQ(notify->pad, 0u);
    if (notify->handle == 0) {
      EXPECT_EQ(notify->fd, -1);
      errno = native.notification_probe_error;
      return -1;
    }
    ++native.notification_count;
    native.notification.handle = notify->handle;
    native.notification.point = notify->point;
    if (native.notification_error != 0) {
      errno = native.notification_error;
      return -1;
    }
    return 0;
  }
  if (request == DRM_IOCTL_SYNCOBJ_CREATE) {
    static_cast<drm_syncobj_create*>(argument)->handle = 100;
    return 0;
  }
  if (request == DRM_IOCTL_SYNCOBJ_DESTROY) {
    EXPECT_EQ(static_cast<drm_syncobj_destroy*>(argument)->handle, 100u);
    ++native.snapshot_release_count;
    return 0;
  }
  if (request == DRM_IOCTL_SYNCOBJ_TRANSFER) {
    std::unique_lock<std::mutex> lock(native.mutex);
    const auto* transfer = static_cast<const drm_syncobj_transfer*>(argument);
    EXPECT_EQ(transfer->src_handle, 8u);
    EXPECT_EQ(transfer->dst_handle, 100u);
    EXPECT_EQ(transfer->src_point, 0u);
    EXPECT_EQ(transfer->dst_point, 0u);
    ++native.capture_count;
    native.capture_entered = true;
    native.changed.notify_all();
    EXPECT_TRUE(native.changed.wait_for(lock, std::chrono::seconds(10), [&] {
      return native.complete_capture;
    }));
    if (native.capture_error) {
      errno = native.capture_error;
      return -1;
    }
    native.captured_count = native.submission_count;
    return 0;
  }
  if (request == DRM_IOCTL_SYNCOBJ_QUERY) {
    auto* query = static_cast<drm_syncobj_timeline_array*>(argument);
    EXPECT_EQ(query->flags, 0u);
    *reinterpret_cast<uint64_t*>(query->points) =
        native.completed_count ? native.completed_count - 1 : 0;
    return 0;
  }
  if (request == DRM_IOCTL_AMDXDNA_EXEC_CMD) {
    auto* submit = static_cast<amdxdna_drm_exec_cmd*>(argument);
    EXPECT_EQ(submit->hwctx, 7u);
    EXPECT_EQ(submit->type, AMDXDNA_CMD_SUBMIT_EXEC_BUF);
    EXPECT_EQ(submit->cmd_count, 1u);
    EXPECT_EQ(submit->args, 0u);
    EXPECT_EQ(submit->arg_count, 0u);
    const uint32_t attempt = native.submission_attempt_count++;
    const int error = attempt < native.submission_results.size()
                          ? native.submission_results[attempt]
                          : 0;
    if (error != 0) {
      errno = error;
      return -1;
    }
    std::memcpy(native.submitted_packet.data(),
                native.packets[submit->cmd_handles - 9].words.data(),
                sizeof(amdf_xdna_elf_packet_t));
    native.accepted_handles.push_back(
        static_cast<uint32_t>(submit->cmd_handles));
    if (native.controller.capacity != 0) {
      const auto& packet = native.submitted_packet;
      const bool chain = ((packet[0] >> 23) & 31u) == 19;
      native.controller.write_index +=
          chain && !native.partial_chain ? packet[1] : 1;
      submit->seq = native.controller.write_index - 1;
    } else {
      submit->seq = native.submission_count++;
    }
    return 0;
  }
  if (request == DRM_IOCTL_AMDXDNA_WAIT_CMD) {
    const auto* wait = static_cast<const amdxdna_drm_wait_cmd*>(argument);
    EXPECT_EQ(wait->hwctx, 7u);
    ++native.wait_count;
    native.wait_milliseconds = wait->timeout;
    native.waited_sequence = wait->seq;
    if (native.wait_error) {
      errno = native.wait_error;
      return -1;
    }
    native.packets[native.accepted_handles.back() - 9].words[0] = 4;
    native.controller.read_index = wait->seq + 1;
    return 0;
  }
  if (request == DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT) {
    auto* wait = static_cast<drm_syncobj_timeline_wait*>(argument);
    std::unique_lock<std::mutex> lock(native.mutex);
    native.waited_sequence = *reinterpret_cast<uint64_t*>(wait->points);
    native.waited_handle = *reinterpret_cast<uint32_t*>(wait->handles);
    const uint64_t target = native.waited_handle == 100
                                ? native.captured_count
                                : native.waited_sequence + 1;
    ++native.wait_count;
    if (wait->timeout_nsec == 0 && native.completed_count < target) {
      errno = ETIME;
      return -1;
    }
    native.wait_entered = true;
    native.changed.notify_all();
    EXPECT_TRUE(native.changed.wait_for(lock, std::chrono::seconds(10),
                                        [&] { return native.complete_wait; }));
    if (native.wait_error != 0) {
      errno = native.wait_error;
      return -1;
    }
    for (uint64_t i = native.completed_count; i < target; ++i) {
      auto& packet = native.packets[native.accepted_handles[i] - 9].words;
      packet[0] = (packet[0] & ~15u) | 4u;
    }
    if (target > native.completed_count) {
      native.completed_count = target;
    }
    return 0;
  }
  ADD_FAILURE() << "Unexpected ioctl " << request;
  errno = EINVAL;
  return -1;
}
