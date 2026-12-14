// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/kfd/svm_registration.h"

#include <errno.h>
#include <linux/kfd_ioctl.h>
#include <sys/ioctl.h>

#include <cstdarg>
#include <iterator>
#include <vector>

#include "gtest/gtest.h"
#include "libamdf/src/allocator.h"
#include "libamdf/src/gpu/umd/kfd/memory.h"
#include "libamdf/src/gpu/umd/kfd/memory_profile.h"
#include "libamdf/src/platform/linux/file.h"

namespace {

struct NativeSvmCall {
  // KFD descriptor receiving the request.
  int descriptor;
  // Complete variable-length ioctl request number.
  unsigned long request;
  // Page-aligned first byte supplied to KFD.
  uint64_t start_address;
  // Page-covered request length supplied to KFD.
  uint64_t byte_length;
  // Native SVM operation selector.
  uint32_t operation;
  // Complete copied attribute sequence.
  std::vector<kfd_ioctl_svm_attribute> attributes;
};

struct NativeSvmState {
  // Most recent native request.
  NativeSvmCall call;
  // Number of native requests observed.
  size_t call_count = 0;
  // Per-call errno values; zero completes the corresponding request.
  std::vector<int> errors;
};

thread_local NativeSvmState* native_state = nullptr;

bool IsSvmRequest(unsigned long request) {
  const unsigned long size_mask = (unsigned long)_IOC_SIZEMASK
                                  << _IOC_SIZESHIFT;
  return (request & ~size_mask) == (AMDKFD_IOC_SVM & ~size_mask);
}

}  // namespace

extern "C" int __real_ioctl(int descriptor, unsigned long request, ...);

extern "C" int __wrap_ioctl(int descriptor, unsigned long request, ...) {
  va_list arguments;
  va_start(arguments, request);
  auto* payload = va_arg(arguments, void*);
  va_end(arguments);
  if (native_state == nullptr || !IsSvmRequest(request)) {
    return __real_ioctl(descriptor, request, payload);
  }

  auto* svm = static_cast<kfd_ioctl_svm_args*>(payload);
  const size_t call_ordinal = native_state->call_count++;
  native_state->call = {
      .descriptor = descriptor,
      .request = request,
      .start_address = svm->start_addr,
      .byte_length = svm->size,
      .operation = svm->op,
  };
  native_state->call.attributes.assign(svm->attrs, svm->attrs + svm->nattr);
  const int error = call_ordinal < native_state->errors.size()
                        ? native_state->errors[call_ordinal]
                        : 0;
  if (error != 0) {
    errno = error;
    return -1;
  }
  return 0;
}

namespace {

class KfdSvmRegistrationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(amdf_gpu_kfd_memory_lock_initialize(&memory_lock_), 0);
    device_.host_allocator = amdf_allocator_system();
    device_.descriptor = 59;
    device_.memory_lock = &memory_lock_;
    device_.native_lifetime = AMDF_NATIVE_LIFETIME_PROCESS;
    device_.page_size = 4096;
    device_.topology.gpu_id = 19;
    device_.topology.supports_svm_api = true;
    device_.topology.virtual_address.begin = UINT64_C(0x10000);
    device_.topology.virtual_address.end = UINT64_C(1) << 48;
    native_state = &native_;
  }

  void TearDown() override {
    native_state = nullptr;
    EXPECT_FALSE(memory_lock_.occupied);
    EXPECT_EQ(memory_lock_.pending_mask, 0u);
    amdf_gpu_kfd_memory_lock_deinitialize(&memory_lock_);
  }

  amdf_gpu_kfd_svm_registration_info_t MakeInfo() {
    return {
        .page_pointer = reinterpret_cast<void*>(uintptr_t{0x400000}),
        .page_byte_length = 8192,
        .device_access = AMDF_MEMORY_ACCESS_READ,
        .flags = AMDF_MEMORY_FLAG_HOST_COHERENT,
    };
  }

  amdf_gpu_kfd_memory_lock_t memory_lock_ = {};
  amdf_gpu_umd_device_t device_ = {};
  NativeSvmState native_;
};

TEST_F(KfdSvmRegistrationTest,
       RestartedReadOnlyRegistrationMapsEachUniqueDevice) {
  native_.errors = {EAGAIN, EINTR, EAGAIN, 0};
  amdf_gpu_umd_device_t peer = device_;
  peer.topology.gpu_id = 73;
  amdf_gpu_umd_device_t duplicate_owner = device_;
  amdf_gpu_umd_device_t duplicate_peer = peer;
  amdf_gpu_umd_device_t* peers[] = {&peer, &duplicate_owner, &duplicate_peer};
  auto info = MakeInfo();
  info.peer_count = std::size(peers);
  info.peer_devices = peers;

  ASSERT_EQ(amdf_gpu_kfd_svm_register_host_memory(&device_, &info),
            AMDF_STATUS_OK);
  ASSERT_EQ(native_.call_count, 4u);
  const auto& call = native_.call;
  EXPECT_EQ(call.descriptor, 59);
  EXPECT_EQ(call.start_address, UINT64_C(0x400000));
  EXPECT_EQ(call.byte_length, 8192u);
  EXPECT_EQ(call.operation, KFD_IOCTL_SVM_OP_SET_ATTR);
  ASSERT_EQ(call.attributes.size(), 4u);
  EXPECT_EQ(call.attributes[0].type, KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE);
  EXPECT_EQ(call.attributes[0].value, 19u);
  EXPECT_EQ(call.attributes[1].type, KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE);
  EXPECT_EQ(call.attributes[1].value, 73u);
  EXPECT_EQ(call.attributes[2].type, KFD_IOCTL_SVM_ATTR_SET_FLAGS);
  EXPECT_EQ(call.attributes[2].value, KFD_IOCTL_SVM_FLAG_HOST_ACCESS |
                                          KFD_IOCTL_SVM_FLAG_COHERENT |
                                          KFD_IOCTL_SVM_FLAG_GPU_RO);
  EXPECT_EQ(call.attributes[3].type, KFD_IOCTL_SVM_ATTR_CLR_FLAGS);
  EXPECT_EQ(call.attributes[3].value,
            KFD_IOCTL_SVM_FLAG_EXT_COHERENT | KFD_IOCTL_SVM_FLAG_GPU_EXEC);
  EXPECT_EQ(_IOC_SIZE(call.request),
            sizeof(kfd_ioctl_svm_args) +
                call.attributes.size() * sizeof(kfd_ioctl_svm_attribute));
}

TEST_F(KfdSvmRegistrationTest,
       CoarseReadWriteExecuteClearsConflictingPersistentAttributes) {
  auto info = MakeInfo();
  info.device_access = AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE |
                       AMDF_MEMORY_ACCESS_EXECUTE;
  info.flags = 0;
  ASSERT_EQ(amdf_gpu_kfd_svm_register_host_memory(&device_, &info),
            AMDF_STATUS_OK);
  ASSERT_EQ(native_.call_count, 1u);
  const auto& attributes = native_.call.attributes;
  ASSERT_EQ(attributes.size(), 3u);
  EXPECT_EQ(attributes[1].type, KFD_IOCTL_SVM_ATTR_SET_FLAGS);
  EXPECT_EQ(attributes[1].value,
            KFD_IOCTL_SVM_FLAG_HOST_ACCESS | KFD_IOCTL_SVM_FLAG_GPU_EXEC);
  EXPECT_EQ(attributes[2].type, KFD_IOCTL_SVM_ATTR_CLR_FLAGS);
  EXPECT_EQ(attributes[2].value, KFD_IOCTL_SVM_FLAG_COHERENT |
                                     KFD_IOCTL_SVM_FLAG_EXT_COHERENT |
                                     KFD_IOCTL_SVM_FLAG_GPU_RO);
}

TEST_F(KfdSvmRegistrationTest, PersistentInvalidationReturnsToCaller) {
  native_.errors.assign(64, EAGAIN);
  auto info = MakeInfo();
  EXPECT_EQ(amdf_gpu_kfd_svm_register_host_memory(&device_, &info),
            amdf_linux_error(EAGAIN));
  EXPECT_GT(native_.call_count, 1u);
  EXPECT_LE(native_.call_count, native_.errors.size());
}

TEST_F(KfdSvmRegistrationTest, TerminalNativeFailureRetainsExactStatus) {
  native_.errors = {EAGAIN, EACCES};
  auto info = MakeInfo();
  EXPECT_EQ(amdf_gpu_kfd_svm_register_host_memory(&device_, &info),
            amdf_linux_error(EACCES));
  EXPECT_EQ(native_.call_count, 2u);
}

TEST_F(KfdSvmRegistrationTest, RejectsAnUnencodableDeviceSet) {
  auto info = MakeInfo();
  info.peer_count = 2048;
  EXPECT_EQ(
      amdf_status_code(amdf_gpu_kfd_svm_register_host_memory(&device_, &info)),
      AMDF_STATUS_CODE_OUT_OF_RANGE);
  EXPECT_EQ(native_.call_count, 0u);
}

TEST_F(KfdSvmRegistrationTest,
       MemoryPreparationPublishesTheCallerAddressAndPageCover) {
  amdf_memory_native_profile_t profile = {};
  ASSERT_EQ(amdf_gpu_kfd_query_memory_profile(
                &device_.topology, device_.page_size, device_.native_lifetime,
                AMDF_GPU_KFD_MEMORY_PROFILE_SYSTEM_COUNT, &profile),
            AMDF_STATUS_OK);
  const amdf_memory_native_create_info_t create_info = {
      .device_access = AMDF_MEMORY_ACCESS_READ,
      .required_flags = AMDF_MEMORY_FLAG_HOST_COHERENT,
      .byte_length = 5000,
      .registered_host_pointer = reinterpret_cast<void*>(uintptr_t{0x400080}),
  };
  amdf_gpu_umd_memory_t* memory = nullptr;
  amdf_gpu_umd_memory_result_t result = {};
  ASSERT_EQ(amdf_gpu_umd_memory_prepare(&device_, 0, nullptr, &profile,
                                        &create_info, &memory, &result),
            AMDF_STATUS_OK);
  ASSERT_NE(memory, nullptr);
  ASSERT_EQ(native_.call_count, 1u);
  EXPECT_EQ(native_.call.start_address, UINT64_C(0x400000));
  EXPECT_EQ(native_.call.byte_length, 8192u);
  EXPECT_EQ(result.flags, AMDF_MEMORY_FLAG_HOST_VISIBLE |
                              AMDF_MEMORY_FLAG_DEVICE_ADDRESS |
                              AMDF_MEMORY_FLAG_HOST_ADDRESS_IDENTITY |
                              AMDF_MEMORY_FLAG_HOST_COHERENT);
  EXPECT_EQ(result.source_byte_offset, 128u);
  EXPECT_EQ(result.byte_length, 5000u);
  EXPECT_EQ(result.alignment, 128u);
  EXPECT_EQ(result.native_allocation_byte_length, 8192u);
  EXPECT_EQ(result.native_allocation_granularity, 4096u);
  EXPECT_EQ(result.physical_backing_id.words[0], UINT64_C(0x400000));
  EXPECT_EQ(result.physical_backing_id.words[1], 8192u);
  EXPECT_EQ(result.device_address, UINT64_C(0x400080));
  EXPECT_EQ(amdf_gpu_umd_memory_remaining_backing_byte_length(memory), 0u);

  EXPECT_EQ(amdf_gpu_umd_memory_destroy(memory), AMDF_STATUS_OK);
  EXPECT_EQ(native_.call_count, 1u);
}

}  // namespace
