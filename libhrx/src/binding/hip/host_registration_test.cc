// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "binding/hip/host_registration.h"

#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

class HostRegistrationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const long page_size = sysconf(_SC_PAGESIZE);
    ASSERT_GT(page_size, 0);
    page_size_ = static_cast<size_t>(page_size);
    mapping_ = mmap(nullptr, 3 * page_size_, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(mapping_, MAP_FAILED);
  }

  void TearDown() override {
    iree_hip_host_registration_trim();
    if (mapping_ != MAP_FAILED) {
      EXPECT_EQ(munmap(mapping_, 3 * page_size_), 0);
    }
  }

  uint8_t* pointer(size_t offset = 0) {
    return static_cast<uint8_t*>(mapping_) + offset;
  }

  size_t page_size_ = 0;
  void* mapping_ = MAP_FAILED;
};

TEST_F(HostRegistrationTest, IntersectsAccessAcrossCoveringMappings) {
  iree_hal_memory_access_t access = IREE_HAL_MEMORY_ACCESS_NONE;
  IREE_ASSERT_OK(iree_hip_host_registration_reserve(
      mapping_, 3 * page_size_, IREE_HAL_STREAMING_HOST_REGISTER_FLAG_DEFAULT,
      &access));
  EXPECT_EQ(access, IREE_HAL_MEMORY_ACCESS_ALL);
  iree_hip_host_registration_release(mapping_);

  ASSERT_EQ(mprotect(pointer(page_size_), page_size_, PROT_READ), 0);
  IREE_ASSERT_OK(iree_hip_host_registration_reserve(
      mapping_, 3 * page_size_, IREE_HAL_STREAMING_HOST_REGISTER_FLAG_DEFAULT,
      &access));
  EXPECT_EQ(access, IREE_HAL_MEMORY_ACCESS_READ);
  iree_hip_host_registration_release(mapping_);
}

TEST_F(HostRegistrationTest, RejectsInvalidOrUnreadableRanges) {
  iree_hal_memory_access_t access = IREE_HAL_MEMORY_ACCESS_NONE;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hip_host_registration_reserve(
          nullptr, 1, IREE_HAL_STREAMING_HOST_REGISTER_FLAG_DEFAULT, &access));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hip_host_registration_reserve(
          mapping_, 0, IREE_HAL_STREAMING_HOST_REGISTER_FLAG_DEFAULT, &access));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_hip_host_registration_reserve(
          reinterpret_cast<void*>(UINTPTR_MAX - 1), 4,
          IREE_HAL_STREAMING_HOST_REGISTER_FLAG_DEFAULT, &access));

  ASSERT_EQ(mprotect(pointer(page_size_), page_size_, PROT_NONE), 0);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hip_host_registration_reserve(
          mapping_, 3 * page_size_,
          IREE_HAL_STREAMING_HOST_REGISTER_FLAG_DEFAULT, &access));
  ASSERT_EQ(munmap(pointer(page_size_), page_size_), 0);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hip_host_registration_reserve(
          mapping_, 3 * page_size_,
          IREE_HAL_STREAMING_HOST_REGISTER_FLAG_DEFAULT, &access));
}

TEST_F(HostRegistrationTest, RejectsLogicalOverlapAcrossTheProcess) {
  iree_hal_memory_access_t access = IREE_HAL_MEMORY_ACCESS_NONE;
  IREE_ASSERT_OK(iree_hip_host_registration_reserve(
      pointer(64), 256, IREE_HAL_STREAMING_HOST_REGISTER_FLAG_DEFAULT,
      &access));

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ALREADY_EXISTS,
      iree_hip_host_registration_reserve(
          pointer(128), 256,
          IREE_HAL_STREAMING_HOST_REGISTER_FLAG_HIP_COARSE_GRAINED, &access));

  IREE_ASSERT_OK(iree_hip_host_registration_reserve(
      pointer(page_size_), 256, IREE_HAL_STREAMING_HOST_REGISTER_FLAG_DEFAULT,
      &access));
  iree_hip_host_registration_release(pointer(page_size_));
  iree_hip_host_registration_release(pointer(64));
}

TEST_F(HostRegistrationTest, PageSharingRequiresAnIdenticalPolicy) {
  const size_t quarter_page = page_size_ / 4;
  iree_hal_memory_access_t access = IREE_HAL_MEMORY_ACCESS_NONE;
  IREE_ASSERT_OK(iree_hip_host_registration_reserve(
      mapping_, quarter_page, IREE_HAL_STREAMING_HOST_REGISTER_FLAG_DEFAULT,
      &access));
  IREE_ASSERT_OK(iree_hip_host_registration_reserve(
      pointer(quarter_page), quarter_page,
      IREE_HAL_STREAMING_HOST_REGISTER_FLAG_DEFAULT, &access));

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ALREADY_EXISTS,
      iree_hip_host_registration_reserve(
          pointer(2 * quarter_page), quarter_page,
          IREE_HAL_STREAMING_HOST_REGISTER_FLAG_HIP_COARSE_GRAINED, &access));
  ASSERT_EQ(mprotect(mapping_, page_size_, PROT_READ), 0);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ALREADY_EXISTS,
      iree_hip_host_registration_reserve(
          pointer(2 * quarter_page), quarter_page,
          IREE_HAL_STREAMING_HOST_REGISTER_FLAG_DEFAULT, &access));

  iree_hip_host_registration_release(pointer(quarter_page));
  iree_hip_host_registration_release(mapping_);
  IREE_ASSERT_OK(iree_hip_host_registration_reserve(
      pointer(2 * quarter_page), quarter_page,
      IREE_HAL_STREAMING_HOST_REGISTER_FLAG_DEFAULT, &access));
  EXPECT_EQ(access, IREE_HAL_MEMORY_ACCESS_READ);
  iree_hip_host_registration_release(pointer(2 * quarter_page));
}

}  // namespace
