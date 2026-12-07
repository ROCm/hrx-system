// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include "hrx_internal.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

class DeviceTrimGpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    hrx_runtime_t runtime = nullptr;
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_runtime_create(nullptr, hrx_host_allocator_system(), &runtime)));
    const hrx_device_create_params_t params = {.uri = "amdgpu://0"};
    hrx_status_t status = hrx_device_group_create(runtime, 1, &params, &group_);
    hrx_runtime_release(runtime);
    IREE_ASSERT_OK(hrx_status_to_iree(status));
    device_ = hrx_device_group_get_device(group_, 0);
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_stream_create(hrx_device_get_queue(device_, 0, 0), 0, &stream_)));
  }

  void TearDown() override {
    hrx_stream_release(stream_);
    hrx_device_group_release(group_);
  }

  size_t FreeBytes() {
    size_t free_bytes = 0, total_bytes = 0;
    IREE_EXPECT_OK(hrx_status_to_iree(
        hrx_device_memory_info(device_, &free_bytes, &total_bytes)));
    return free_bytes;
  }

  // Owns the GPU device and its runtime through fixture cleanup.
  hrx_device_group_t group_ = nullptr;
  // First GPU device, borrowed from the group.
  hrx_device_t device_ = nullptr;
  // Stream ordering the allocation.
  hrx_stream_t stream_ = nullptr;
};

// The native backing of a released buffer is freed on the allocation worker.
// After hrx_device_trim returns, the free size reported by the device includes
// the backing of every buffer released before the call.
TEST_F(DeviceTrimGpuTest, FreeSizeIncludesReleasedBackingAfterTrim) {
  constexpr size_t kSize = size_t{1} << 30;
  hrx_buffer_t buffer = nullptr;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_buffer_allocate(stream_, kSize, HRX_MEMORY_TYPE_DEVICE_LOCAL,
                          HRX_BUFFER_USAGE_DEFAULT, &buffer)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  const size_t held = FreeBytes();
  hrx_buffer_release(buffer);
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_device_trim(device_)));
  const size_t after = FreeBytes();
  // The release and the trim take a short window; where device memory is
  // shared with the host, other processes may move the free size by less than
  // half the allocation within it.
  EXPECT_GE(after, held + kSize / 2);
}

}  // namespace
