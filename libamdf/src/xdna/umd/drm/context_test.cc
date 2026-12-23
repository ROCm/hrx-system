// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/xdna/umd/drm/context.h"

#include <drm/drm.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdarg>
#include <vector>

#include "gtest/gtest.h"
#include "libamdf/src/allocator.h"
#include "libamdf/src/xdna/umd/drm/controller_queue.h"

namespace {

// The classic heap starts at file offset zero and the command follows it.
// Controller contexts instead use this file for their shared queue.
constexpr size_t kHeapBytes = 32768;
constexpr uint64_t kHeapAddress = 0x10000;
constexpr uint64_t kQueueAddress = (UINT64_C(1) << 48) + 0x1000;

// Only driver ioctls are modeled. Buffer attachment uses real mappings.
struct NativeState {
  // Backing file shared with the provider through GEM mmap offsets.
  int descriptor = -1;
  // Native contexts created after buffer admission.
  uint32_t context_count = 0;
  // Capacity published by the driver; zero leaves the mapping untouched.
  uint32_t controller_capacity = 0;
  // A valid doorbell selects user publication.
  uint32_t doorbell = AMDXDNA_INVALID_DOORBELL_OFFSET;
  // Number of successfully created temporary BOs.
  uint32_t created_count = 0;
  // Number of successfully released temporary BOs.
  uint32_t released_count = 0;
  // Scripted submission errno values, followed by successful acceptance.
  std::vector<int> submit_errors;
  // Number of native submission attempts.
  uint32_t submit_count = 0;
  // Scripted wait errno values, followed by successful completion.
  std::vector<int> wait_errors;
  // Number of completion waits.
  uint32_t wait_count = 0;
  // ERT state written when the completion wait succeeds.
  uint32_t completion_state = 4;
  // Whether native submission accepted the admission command.
  bool accepted = false;
  // Whether native completion proved the command retired.
  bool retired = false;
  // Whether native context destruction proved every command canceled/drained.
  bool destroyed = false;
  // Native context destruction failure, or zero for successful destruction.
  int destroy_error = 0;
  // Temporary command BO release failure, or zero for successful release.
  int release_error = 0;
};

// Each test owns the native dependency state through context destruction.
NativeState* native_state = nullptr;

class LinuxXdnaContextAdmissionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    native_state = &native_;
    device_info_.array.row_count = 6;
    device_info_.array.column_count = 8;
    device_info_.instruction.address_alignment = kHeapBytes;
    profile_.info = &device_info_;
    profile_.execution_capabilities =
        AMDF_XDNA_EXECUTION_CAPABILITY_TRANSACTION_INTERPRETER_V1 |
        AMDF_XDNA_EXECUTION_CAPABILITY_ELF_INSTRUCTIONS;
    profile_.dma = {.byte_offset = 0x80000000u, .address_bit_count = 48};
    profile_.rows.core_count = 4;
    profile_.rows.memory_count = 1;
    profile_.transaction.device_generation = 4;
    device_.profile = &profile_;
    device_.host_allocator = amdf_allocator_system();
    native_.descriptor = memfd_create("amdf-context", MFD_CLOEXEC);
    ASSERT_GE(native_.descriptor, 0);
    device_.descriptor = native_.descriptor;
    device_.page_size = 4096;
    device_.cache_line_size = 64;
  }

  amdf_status_t CreateContext() {
    const amdf_xdna_context_create_info_t create_info = {
        .logical_column_count = 1,
        .physical_column_origin = AMDF_XDNA_PHYSICAL_COLUMN_ORIGIN_ANY,
        .acceptable_scheduling_modes = AMDF_XDNA_SCHEDULING_MODE_TIME_SLICED,
    };
    amdf_xdna_umd_context_result_t result = {};
    return amdf_xdna_umd_context_create(&device_, &create_info, &context_,
                                        &result);
  }

  void TearDown() override {
    native_.destroy_error = 0;
    native_.release_error = 0;
    if (context_) {
      EXPECT_EQ(amdf_xdna_umd_context_destroy(context_), AMDF_STATUS_OK);
    }
    EXPECT_EQ(native_.released_count, native_.created_count);
    EXPECT_EQ(
        amdf_linux_xdna_buffer_deinitialize(device_.descriptor, &device_.heap),
        AMDF_STATUS_OK);
    native_state = nullptr;
    if (native_.descriptor >= 0) {
      EXPECT_EQ(close(native_.descriptor), 0);
    }
  }

  // Native dependency fault controls and lifetime observations.
  NativeState native_;
  // Activated device facts borrowed by the execution profile.
  amdf_xdna_device_info_t device_info_ = {};
  // Hardware execution encoding and native array geometry.
  amdf_xdna_device_profile_t profile_ = {};
  // Live native device borrowed by the production context.
  amdf_xdna_umd_device_t device_ = {};
  // Production context owning admission resources across failures.
  amdf_xdna_umd_context_t* context_ = nullptr;
};

TEST_F(LinuxXdnaContextAdmissionTest, RequiresASharedKernelRing) {
  profile_.execution_capabilities = AMDF_XDNA_EXECUTION_CAPABILITY_CONTROLLER;
  profile_.dma.address_bit_count = 57;
  const auto unsupported = amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  // An explicit device address with no CPU address must reach native
  // context creation. An untouched ring lacks a readable completion index.
  EXPECT_EQ(CreateContext(), unsupported);
  EXPECT_EQ(context_, nullptr);
  EXPECT_EQ(native_.context_count, 1u);
  EXPECT_TRUE(native_.destroyed);
  EXPECT_EQ(native_.released_count, 1u);
  native_.controller_capacity = 8;
  native_.doorbell = 0;
  EXPECT_EQ(CreateContext(), unsupported);
  EXPECT_EQ(context_, nullptr);
  native_.doorbell = AMDXDNA_INVALID_DOORBELL_OFFSET;
  native_.controller_capacity = 7;
  EXPECT_EQ(CreateContext(), amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL));
  EXPECT_EQ(context_, nullptr);
  EXPECT_EQ(native_.submit_count, 0u);
}

TEST_F(LinuxXdnaContextAdmissionTest, HoldsTheRingThroughNativeDestruction) {
  profile_.execution_capabilities = AMDF_XDNA_EXECUTION_CAPABILITY_CONTROLLER;
  profile_.dma.address_bit_count = 57;
  native_.controller_capacity = 8;
  ASSERT_EQ(CreateContext(), AMDF_STATUS_OK);
  EXPECT_EQ(context_->controller_capacity, 8u);
  EXPECT_EQ(context_->controller_queue.device_address, kQueueAddress);
  ASSERT_EQ(amdf_linux_xdna_context_prepare_execution(context_),
            AMDF_STATUS_OK);
  EXPECT_EQ(native_.submit_count, 0u);
  native_.destroy_error = EIO;
  EXPECT_EQ(amdf_xdna_umd_context_destroy(context_),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EIO));
  EXPECT_EQ(native_.released_count, 0u);
}

class LinuxXdnaContextTest : public LinuxXdnaContextAdmissionTest {
 protected:
  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(LinuxXdnaContextAdmissionTest::SetUp());
    ASSERT_EQ(
        amdf_linux_xdna_buffer_create(device_.descriptor, AMDXDNA_BO_DEV_HEAP,
                                      kHeapBytes, &device_.heap),
        AMDF_STATUS_OK);
    ASSERT_EQ(
        amdf_linux_xdna_buffer_attach(&device_, kHeapBytes, &device_.heap),
        AMDF_STATUS_OK);
    ASSERT_EQ(CreateContext(), AMDF_STATUS_OK);
    // The preparing queue owns this exclusive lease.
    amdf_atomic_uint32_store_release(&context_->queue_leased, 1);
  }
};

TEST_F(LinuxXdnaContextTest, MemoryOnlyContextDoesNotSubmitWork) {
  EXPECT_EQ(native_.created_count, 0u);
  EXPECT_EQ(native_.submit_count, 0u);
  EXPECT_EQ(context_->last_native_sequence, 0u);
}

TEST_F(LinuxXdnaContextTest, RetiresAdmissionBeforeReusingTheContext) {
  ASSERT_EQ(amdf_linux_xdna_context_prepare_execution(context_),
            AMDF_STATUS_OK);
  EXPECT_TRUE(native_.retired);
  EXPECT_EQ(context_->last_native_sequence, 1u);
  EXPECT_EQ(native_.released_count, 2u);
  // Reacquiring a queue does not submit more startup work.
  ASSERT_EQ(amdf_linux_xdna_context_prepare_execution(context_),
            AMDF_STATUS_OK);
  EXPECT_EQ(native_.submit_count, 1u);
  EXPECT_EQ(native_.wait_count, 1u);
  EXPECT_EQ(native_.created_count, 2u);
}

class LinuxXdnaContextRejectionTest
    : public LinuxXdnaContextTest,
      public ::testing::WithParamInterface<int> {};

TEST_P(LinuxXdnaContextRejectionTest, RejectsUnsupportedTransportBeforeWork) {
  native_.submit_errors = {GetParam()};
  const auto unsupported = amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  EXPECT_EQ(amdf_linux_xdna_context_prepare_execution(context_), unsupported);
  EXPECT_FALSE(native_.accepted);
  EXPECT_EQ(native_.wait_count, 0u);
  EXPECT_EQ(native_.released_count, 2u);
  EXPECT_EQ(amdf_linux_xdna_context_prepare_execution(context_), unsupported);
  EXPECT_EQ(native_.submit_count, 1u);
}

INSTANTIATE_TEST_SUITE_P(RequiredInterface, LinuxXdnaContextRejectionTest,
                         ::testing::Values(EINVAL, ENOTTY, EOPNOTSUPP));

class LinuxXdnaContextNativeErrorTest
    : public LinuxXdnaContextTest,
      public ::testing::WithParamInterface<int> {};

TEST_P(LinuxXdnaContextNativeErrorTest, PreservesOperationalErrors) {
  native_.submit_errors = {GetParam()};
  EXPECT_EQ(amdf_linux_xdna_context_prepare_execution(context_),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, GetParam()));
  EXPECT_FALSE(native_.accepted);
  EXPECT_EQ(native_.released_count, 2u);
}

INSTANTIATE_TEST_SUITE_P(NativeFailure, LinuxXdnaContextNativeErrorTest,
                         ::testing::Values(EACCES, ENOMEM, EBUSY, ENODEV));

TEST_F(LinuxXdnaContextTest, InterruptedWaitDoesNotResubmitAcceptedWork) {
  native_.submit_errors = {EINTR};
  native_.wait_errors = {EINTR};
  EXPECT_EQ(amdf_linux_xdna_context_prepare_execution(context_),
            AMDF_STATUS_OK);
  EXPECT_EQ(native_.submit_count, 2u);
  EXPECT_EQ(native_.wait_count, 2u);
  EXPECT_TRUE(native_.retired);
}

TEST_F(LinuxXdnaContextTest, FailedWaitRetainsBackingUntilNativeDestruction) {
  native_.wait_errors = {EIO};
  const auto failure = amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EIO);
  EXPECT_EQ(amdf_linux_xdna_context_prepare_execution(context_), failure);
  EXPECT_TRUE(native_.accepted);
  EXPECT_FALSE(native_.retired);
  EXPECT_EQ(native_.released_count, 0u);
  EXPECT_EQ(amdf_linux_xdna_context_prepare_execution(context_), failure);
  EXPECT_EQ(native_.submit_count, 1u);
  native_.destroy_error = EIO;
  EXPECT_EQ(amdf_xdna_umd_context_destroy(context_), failure);
  EXPECT_EQ(native_.released_count, 0u);
  native_.destroy_error = 0;
  ASSERT_EQ(amdf_xdna_umd_context_destroy(context_), AMDF_STATUS_OK);
  context_ = nullptr;
  EXPECT_EQ(native_.released_count, 2u);
}

TEST_F(LinuxXdnaContextTest, FirmwareFailureRequiresRetirementBeforeRelease) {
  native_.completion_state = 5;
  EXPECT_EQ(amdf_linux_xdna_context_prepare_execution(context_),
            amdf_make_status(AMDF_STATUS_DOMAIN_FIRMWARE, 5));
  EXPECT_TRUE(native_.retired);
  EXPECT_EQ(native_.released_count, 2u);
}

TEST_F(LinuxXdnaContextTest, FailedReleaseRetainsItsHandleForDestruction) {
  native_.release_error = EIO;
  EXPECT_EQ(amdf_linux_xdna_context_prepare_execution(context_),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EIO));
  EXPECT_TRUE(native_.retired);
  EXPECT_EQ(native_.released_count, 1u);
  EXPECT_NE(context_->admission.packet.handle, 0u);
  EXPECT_EQ(context_->admission.instructions.handle, 0u);
}

}  // namespace

extern "C" int __wrap_ioctl(int descriptor, unsigned long request, ...) {
  va_list arguments;
  va_start(arguments, request);
  void* argument = va_arg(arguments, void*);
  va_end(arguments);
  NativeState& native = *native_state;
  EXPECT_EQ(descriptor, native.descriptor);
  if (request == DRM_IOCTL_AMDXDNA_CREATE_BO) {
    auto* create = static_cast<amdxdna_drm_create_bo*>(argument);
    // At most one buffer of each type is live. Use the type as its handle.
    create->handle = create->type;
    if (create->type == AMDXDNA_BO_DEV_HEAP) {
      EXPECT_EQ(create->size, kHeapBytes);
      return ftruncate(descriptor, kHeapBytes + 4096);
    }
    if (create->type == AMDXDNA_BO_SHARE) {
      EXPECT_GE(create->size, sizeof(amdf_linux_xdna_controller_header_t));
      if (ftruncate(descriptor, create->size) != 0) {
        return -1;
      }
    } else {
      EXPECT_EQ(create->type,
                native.created_count == 0 ? AMDXDNA_BO_DEV : AMDXDNA_BO_CMD);
      EXPECT_EQ(create->size,
                create->type == AMDXDNA_BO_DEV ? kHeapBytes : 4096u);
    }
    ++native.created_count;
    return 0;
  }
  if (request == DRM_IOCTL_AMDXDNA_GET_BO_INFO) {
    auto* info = static_cast<amdxdna_drm_get_bo_info*>(argument);
    info->map_offset = info->handle == AMDXDNA_BO_CMD ? kHeapBytes : 0;
    info->vaddr = AMDXDNA_INVALID_ADDR;
    if (info->handle == AMDXDNA_BO_CMD) {
      info->xdna_addr = AMDXDNA_INVALID_ADDR;
    } else {
      info->xdna_addr =
          info->handle == AMDXDNA_BO_SHARE ? kQueueAddress : kHeapAddress;
    }
    return 0;
  }
  if (request == DRM_IOCTL_GEM_CLOSE) {
    const auto handle = static_cast<drm_gem_close*>(argument)->handle;
    EXPECT_TRUE(!native.accepted || native.retired || native.destroyed);
    if (handle == AMDXDNA_BO_SHARE && native.context_count != 0) {
      EXPECT_TRUE(native.destroyed);
    }
    if (handle == AMDXDNA_BO_CMD && native.release_error != 0) {
      errno = native.release_error;
      return -1;
    }
    if (handle != AMDXDNA_BO_DEV_HEAP) {
      ++native.released_count;
    }
    return 0;
  }
  if (request == DRM_IOCTL_AMDXDNA_CREATE_HWCTX) {
    auto* create = static_cast<amdxdna_drm_create_hwctx*>(argument);
    const auto* qos = reinterpret_cast<const amdxdna_qos_info*>(create->qos_p);
    EXPECT_EQ(qos->user_start_col, USER_START_COL_NOT_REQUESTED);
    EXPECT_EQ(qos->reserved, 0u);
    create->handle = 7;
    ++native.context_count;
    if (create->umq_bo != 0) {
      EXPECT_EQ(create->umq_bo, AMDXDNA_BO_SHARE);
      native.destroyed = false;
      create->umq_doorbell = native.doorbell;
      if (native.controller_capacity != 0) {
        const amdf_linux_xdna_controller_header_t header = {
            .major = 1,
            .capacity = native.controller_capacity,
            .data_address = kQueueAddress + sizeof(header),
        };
        EXPECT_EQ(pwrite(descriptor, &header, sizeof(header), 0),
                  sizeof(header));
      }
    } else {
      create->syncobj_handle = 8;
    }
    return 0;
  }
  if (request == DRM_IOCTL_AMDXDNA_DESTROY_HWCTX) {
    if (native.destroy_error) {
      errno = native.destroy_error;
      return -1;
    }
    native.destroyed = true;
    return 0;
  }
  if (request == DRM_IOCTL_SYNCOBJ_DESTROY) {
    EXPECT_TRUE(native.destroyed);
    return 0;
  }
  if (request == DRM_IOCTL_AMDXDNA_EXEC_CMD) {
    auto* submit = static_cast<amdxdna_drm_exec_cmd*>(argument);
    EXPECT_EQ(submit->hwctx, 7u);
    EXPECT_EQ(submit->cmd_handles, AMDXDNA_BO_CMD);
    EXPECT_EQ(submit->cmd_count, 1u);
    EXPECT_EQ(submit->arg_count, 0u);
    std::array<uint32_t, 16> packet = {};
    EXPECT_EQ(pread(descriptor, packet.data(), sizeof(packet), kHeapBytes),
              sizeof(packet));
    EXPECT_EQ(packet[0], 0x3B00B001u);
    EXPECT_EQ(packet[2], kHeapAddress);
    EXPECT_EQ(packet[8], 64u);
    std::array<uint32_t, 16> instructions = {};
    EXPECT_EQ(pread(descriptor, instructions.data(), sizeof(instructions), 0),
              sizeof(instructions));
    EXPECT_EQ(instructions[0], 0x06040100u);
    EXPECT_EQ(instructions[1], 0x00000108u);
    EXPECT_EQ(instructions[2], 12u);
    EXPECT_EQ(instructions[3], 64u);
    for (size_t i = 4; i < instructions.size(); ++i) {
      EXPECT_EQ(instructions[i], 5u);
    }
    const uint32_t attempt = native.submit_count++;
    if (attempt < native.submit_errors.size()) {
      errno = native.submit_errors[attempt];
      return -1;
    }
    native.accepted = true;
    submit->seq = 0;
    return 0;
  }
  if (request == DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT) {
    const auto* wait = static_cast<const drm_syncobj_timeline_wait*>(argument);
    EXPECT_TRUE(native.accepted);
    EXPECT_EQ(*reinterpret_cast<const uint32_t*>(wait->handles), 8u);
    EXPECT_EQ(*reinterpret_cast<const uint64_t*>(wait->points), 0u);
    EXPECT_EQ(wait->timeout_nsec, INT64_MAX);
    const uint32_t attempt = native.wait_count++;
    if (attempt < native.wait_errors.size()) {
      errno = native.wait_errors[attempt];
      return -1;
    }
    EXPECT_EQ(pwrite(descriptor, &native.completion_state,
                     sizeof(native.completion_state), kHeapBytes),
              sizeof(native.completion_state));
    native.retired = true;
    return 0;
  }
  ADD_FAILURE() << "Unexpected ioctl " << request;
  errno = EINVAL;
  return -1;
}
