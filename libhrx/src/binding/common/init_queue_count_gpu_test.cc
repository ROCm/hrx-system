// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>

#include "common/device.h"
#include "common/init.h"
#include "hrx_internal.h"
#include "hrx_runtime_cxx.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

class StreamingQueueCountGpuTest : public testing::Test {
 protected:
  void SetUp() override {
    if (const char* value = std::getenv("HRX_GPU_QUEUE_COUNT")) {
      old_queue_count_ = value;
    }
  }

  void TearDown() override {
    iree_hal_streaming_cleanup_global();
    EXPECT_EQ(old_queue_count_
                  ? setenv("HRX_GPU_QUEUE_COUNT", old_queue_count_->c_str(), 1)
                  : unsetenv("HRX_GPU_QUEUE_COUNT"),
              0);
  }

  static iree_status_t Initialize(const char* queue_count) {
    if (queue_count) {
      IREE_RETURN_IF_ERROR(
          setenv("HRX_GPU_QUEUE_COUNT", queue_count, 1) == 0
              ? iree_ok_status()
              : iree_make_status(IREE_STATUS_INTERNAL, "setenv failed"));
    } else if (unsetenv("HRX_GPU_QUEUE_COUNT") != 0) {
      return iree_make_status(IREE_STATUS_INTERNAL, "unsetenv failed");
    }
    const iree_hal_streaming_init_options_t options = {};
    return iree_hal_streaming_init_global(&options, iree_allocator_system());
  }

  // Returns the provisioned queue count of the first family that executes
  // dispatches, and checks that each provisioned queue completes a fill.
  static uint32_t ProvisionedDispatchQueueCount() {
    hrx_device_t device = iree_hal_streaming_device_entry(0)->hrx_device;
    for (uint32_t i = 0; i < hrx_device_queue_family_count(device); ++i) {
      hrx_queue_family_info_t family;
      IREE_EXPECT_OK(hrx_status_to_iree(
          hrx_device_query_queue_family(device, i, &family)));
      if (!(family.roles & HRX_QUEUE_ROLE_DISPATCH) ||
          !family.provisioned_queue_count) {
        continue;
      }
      for (uint32_t j = 0; j < family.provisioned_queue_count; ++j) {
        ExpectQueueCompletesFill(device, hrx_device_get_queue(device, i, j));
      }
      return family.provisioned_queue_count;
    }
    return 0;
  }

  static void ExpectQueueCompletesFill(hrx_device_t device, hrx_queue_t queue) {
    ASSERT_NE(queue, nullptr);
    hrx::runtime::buffer_ptr buffer;
    const hrx_buffer_params_t buffer_params = {
        .type = HRX_MEMORY_TYPE_HOST_LOCAL,
        .access = HRX_MEMORY_ACCESS_ALL,
        .usage = HRX_BUFFER_USAGE_DEFAULT,
    };
    IREE_ASSERT_OK(hrx_status_to_iree(hrx_allocator_allocate_buffer(
        hrx_device_allocator(device), buffer_params, 64, buffer.for_output())));
    hrx::runtime::semaphore_ptr semaphore;
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_semaphore_create(device, 0, semaphore.for_output())));
    hrx_semaphore_t signal = semaphore;
    uint64_t value = 1;
    const hrx_semaphore_list_t signals = {&signal, &value, 1};
    const uint32_t pattern = 0x5A5A5A5A;
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_queue_fill_linear(queue, nullptr, &signals, buffer, 0, 64, &pattern,
                              sizeof(pattern), nullptr)));
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_semaphore_wait(semaphore, value, UINT64_MAX, HRX_WAIT_FLAG_NONE)));
    void* data = nullptr;
    IREE_ASSERT_OK(
        hrx_status_to_iree(hrx_buffer_map(buffer, HRX_MAP_READ, 0, 64, &data)));
    for (size_t i = 0; i < 16; ++i) {
      EXPECT_EQ(static_cast<uint32_t*>(data)[i], pattern);
    }
    IREE_ASSERT_OK(hrx_status_to_iree(hrx_buffer_unmap(buffer)));
  }

  // Original environment restored after the test.
  std::optional<std::string> old_queue_count_;
};

TEST_F(StreamingQueueCountGpuTest, ProvisionsTheRequestedQueueCount) {
  for (const char* queue_count : {"1", "2"}) {
    SCOPED_TRACE(queue_count);
    IREE_ASSERT_OK(Initialize(queue_count));
    EXPECT_EQ(ProvisionedDispatchQueueCount(),
              static_cast<uint32_t>(std::atoi(queue_count)));
    iree_hal_streaming_cleanup_global();
  }
  // Unset keeps the driver's default inventory.
  IREE_ASSERT_OK(Initialize(nullptr));
  EXPECT_GT(ProvisionedDispatchQueueCount(), 0u);
}

TEST_F(StreamingQueueCountGpuTest, RejectsInvalidQueueCountsBeforeActivation) {
  for (const char* queue_count :
       {"0", "-1", "+1", " 1", "four", "1x", "4294967296"}) {
    SCOPED_TRACE(queue_count);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          Initialize(queue_count));
    EXPECT_EQ(iree_hal_streaming_device_registry(), nullptr);
    iree_hal_streaming_cleanup_global();
  }
}

}  // namespace
