// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstring>

#include "iree/hal/api.h"
#include "iree/hal/command_buffer.h"
#include "iree/hal/testing/mock_device.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

static constexpr iree_hal_queue_priority_t kQueuePriority =
    IREE_HAL_QUEUE_PRIORITY_NORMAL;
static const iree_hal_queue_family_spec_t kQueueFamilySpec = [] {
  iree_hal_queue_family_spec_t spec = {
      .name = IREE_SV("test"),
      .priority_count = 1,
      .priorities = &kQueuePriority,
      .supported_queue_features =
          IREE_HAL_QUEUE_FEATURE_FLAG_COOPERATIVE_DISPATCH,
      .physical_device_affinity = 1,
      .role_flags = IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH,
  };
  return spec;
}();

typedef struct test_command_buffer_t {
  iree_hal_command_buffer_t base;
  uint32_t dispatch_count;
} test_command_buffer_t;

typedef struct test_queue_t {
  iree_hal_queue_t base;
  uint32_t dispatch_count;
} test_queue_t;

static void NoopCommandBufferDestroy(
    iree_hal_command_buffer_t* command_buffer) {}

static iree_status_t NoopCommandBufferBegin(
    iree_hal_command_buffer_t* command_buffer) {
  return iree_ok_status();
}

static iree_status_t NoopCommandBufferEnd(
    iree_hal_command_buffer_t* command_buffer) {
  return iree_ok_status();
}

static iree_status_t NoopCommandBufferDispatch(
    iree_hal_command_buffer_t* base_command_buffer,
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    const iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
    iree_hal_buffer_ref_list_t bindings, iree_hal_dispatch_flags_t flags) {
  test_command_buffer_t* command_buffer =
      (test_command_buffer_t*)base_command_buffer;
  ++command_buffer->dispatch_count;
  return iree_ok_status();
}

static void NoopQueueDestroy(iree_hal_queue_t* queue) {}

static iree_status_t NoopQueueDispatch(
    iree_hal_queue_t* base_queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    const iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
    const iree_hal_buffer_ref_list_t bindings,
    const iree_hal_queue_barriers_t* barriers,
    iree_hal_dispatch_flags_t flags) {
  test_queue_t* queue = (test_queue_t*)base_queue;
  ++queue->dispatch_count;
  return iree_ok_status();
}

static void NoopExecutableDestroy(iree_hal_executable_t* executable) {}

class DispatchValidationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_hal_device_queue_spec_t queues = {
        .family_count = 1,
        .families = &kQueueFamilySpec,
    };
    iree_hal_device_spec_params_t spec_params = {.queues = &queues};
    iree_hal_device_spec_t* device_spec = nullptr;
    IREE_ASSERT_OK(iree_hal_device_spec_create(
        &spec_params, iree_allocator_system(), &device_spec));
    iree_hal_mock_device_options_t device_options;
    iree_hal_mock_device_options_initialize(&device_options);
    device_options.device_spec = device_spec;
    iree_status_t status = iree_hal_mock_device_create(
        &device_options, iree_allocator_system(), &device_);
    iree_hal_device_spec_release(device_spec);
    IREE_ASSERT_OK(status);
    queue_family_ = iree_hal_device_queue_family(device_, 0);

    IREE_ASSERT_OK(iree_hal_heap_buffer_wrap(
        iree_hal_buffer_placement_undefined(),
        IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
        IREE_HAL_MEMORY_ACCESS_READ,
        IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS,
        sizeof(parameter_storage_),
        iree_make_byte_span(parameter_storage_, sizeof(parameter_storage_)),
        iree_hal_buffer_release_callback_null(), iree_allocator_system(),
        &parameter_buffer_));

    const iree_host_size_t validation_state_size =
        iree_hal_command_buffer_validation_state_size(/*mode=*/0,
                                                      /*binding_capacity=*/1);
    ASSERT_GT(validation_state_size, 0u);
    IREE_ASSERT_OK(iree_allocator_malloc(
        iree_allocator_system(), validation_state_size, &validation_state_));
    std::memset(validation_state_, 0, validation_state_size);
    command_buffer_vtable_.destroy = NoopCommandBufferDestroy;
    command_buffer_vtable_.begin = NoopCommandBufferBegin;
    command_buffer_vtable_.end = NoopCommandBufferEnd;
    command_buffer_vtable_.dispatch = NoopCommandBufferDispatch;
    iree_hal_command_buffer_initialize(
        queue_family_, /*mode=*/0, IREE_HAL_COMMAND_CATEGORY_DISPATCH,
        /*binding_capacity=*/1, validation_state_, &command_buffer_vtable_,
        &command_buffer_.base);
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(&command_buffer_.base));

    iree_hal_queue_params_t queue_params;
    iree_hal_queue_params_initialize(&queue_params);
    queue_params.features = IREE_HAL_QUEUE_FEATURE_FLAG_COOPERATIVE_DISPATCH;
    queue_vtable_.destroy = NoopQueueDestroy;
    queue_vtable_.dispatch = NoopQueueDispatch;
    iree_hal_queue_initialize(queue_family_, &queue_params, &queue_vtable_,
                              &queue_.base);

    executable_vtable_.destroy = NoopExecutableDestroy;
    iree_hal_executable_initialize(queue_family_, &executable_vtable_,
                                   &executable_);
  }

  void TearDown() override {
    iree_hal_executable_release(&executable_);
    iree_hal_queue_release(&queue_.base);
    iree_hal_command_buffer_release(&command_buffer_.base);
    iree_allocator_free(iree_allocator_system(), validation_state_);
    iree_hal_buffer_release(parameter_buffer_);
    iree_hal_device_release(device_);
  }

  iree_hal_dispatch_config_t IndirectConfig(iree_device_size_t offset,
                                            iree_device_size_t length) {
    return {
        .workgroup_count_ref =
            iree_hal_make_buffer_ref(parameter_buffer_, offset, length),
    };
  }

  iree_hal_dispatch_config_t IndirectSlotConfig(iree_device_size_t offset,
                                                iree_device_size_t length) {
    return {
        .workgroup_count_ref = iree_hal_make_indirect_buffer_ref(
            /*buffer_slot=*/0, offset, length),
    };
  }

  iree_status_t Record(iree_hal_dispatch_config_t config,
                       iree_hal_dispatch_flags_t flags) {
    return iree_hal_command_buffer_dispatch(
        &command_buffer_.base, &executable_, iree_hal_executable_function_t{},
        config, iree_const_byte_span_empty(), iree_hal_buffer_ref_list_empty(),
        flags);
  }

  iree_status_t Submit(iree_hal_dispatch_config_t config,
                       iree_hal_dispatch_flags_t flags) {
    return iree_hal_queue_dispatch(
        &queue_.base, iree_hal_semaphore_list_empty(),
        iree_hal_semaphore_list_empty(), &executable_,
        iree_hal_executable_function_t{}, config, iree_const_byte_span_empty(),
        iree_hal_buffer_ref_list_empty(),
        /*barriers=*/nullptr, flags);
  }

  alignas(8) uint8_t parameter_storage_[64] = {};
  iree_hal_buffer_t* parameter_buffer_ = nullptr;
  iree_hal_device_t* device_ = nullptr;
  const iree_hal_queue_family_t* queue_family_ = nullptr;
  void* validation_state_ = nullptr;
  iree_hal_command_buffer_vtable_t command_buffer_vtable_ = {};
  test_command_buffer_t command_buffer_ = {};
  iree_hal_queue_vtable_t queue_vtable_ = {};
  test_queue_t queue_ = {};
  iree_hal_executable_vtable_t executable_vtable_ = {};
  iree_hal_executable_t executable_ = {};
};

TEST_F(DispatchValidationTest, OrdinaryIndirectParametersUseTwelveByteRows) {
  const auto config = IndirectConfig(/*offset=*/4, /*length=*/12);
  IREE_ASSERT_OK(
      Record(config, IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS));
  IREE_ASSERT_OK(
      Submit(config, IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_PARAMETERS));
  EXPECT_EQ(command_buffer_.dispatch_count, 1u);
  EXPECT_EQ(queue_.dispatch_count, 1u);
}

TEST_F(DispatchValidationTest, CooperativeIndirectParametersUseAlignedRows) {
  const auto config = IndirectConfig(/*offset=*/8, /*length=*/24);
  const auto flags = IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS |
                     IREE_HAL_DISPATCH_FLAG_COOPERATIVE;
  IREE_ASSERT_OK(Record(config, flags));
  IREE_ASSERT_OK(Submit(config, flags));
  EXPECT_EQ(command_buffer_.dispatch_count, 1u);
  EXPECT_EQ(queue_.dispatch_count, 1u);
}

TEST_F(DispatchValidationTest, CooperativeIndirectParametersRequireAlignment) {
  const auto config = IndirectConfig(/*offset=*/4, /*length=*/24);
  const auto flags = IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS |
                     IREE_HAL_DISPATCH_FLAG_COOPERATIVE;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Record(config, flags));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Submit(config, flags));
  EXPECT_EQ(command_buffer_.dispatch_count, 0u);
  EXPECT_EQ(queue_.dispatch_count, 0u);
}

TEST_F(DispatchValidationTest, CooperativeIndirectParametersRequireFullRow) {
  const auto config = IndirectConfig(/*offset=*/8, /*length=*/23);
  const auto flags = IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_PARAMETERS |
                     IREE_HAL_DISPATCH_FLAG_COOPERATIVE;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, Record(config, flags));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, Submit(config, flags));
  EXPECT_EQ(command_buffer_.dispatch_count, 0u);
  EXPECT_EQ(queue_.dispatch_count, 0u);
}

TEST_F(DispatchValidationTest,
       CooperativeIndirectParametersPreserveDeferredAlignment) {
  const auto flags = IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS |
                     IREE_HAL_DISPATCH_FLAG_COOPERATIVE;
  IREE_ASSERT_OK(
      Record(IndirectSlotConfig(/*offset=*/0, /*length=*/24), flags));
  IREE_ASSERT_OK(iree_hal_command_buffer_end(&command_buffer_.base));

  iree_hal_buffer_binding_t binding = {
      .buffer = parameter_buffer_,
      .offset = 8,
      .length = 24,
  };
  const iree_hal_buffer_binding_table_t binding_table = {
      .count = 1,
      .bindings = &binding,
  };
  IREE_ASSERT_OK(iree_hal_command_buffer_validate_submission(
      &command_buffer_.base, binding_table));

  binding.offset = 4;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_command_buffer_validate_submission(
                            &command_buffer_.base, binding_table));
}

TEST_F(DispatchValidationTest, IndirectParameterModesAreExclusive) {
  const auto config = IndirectConfig(/*offset=*/8, /*length=*/24);
  const auto flags = IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_PARAMETERS |
                     IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Record(config, flags));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Submit(config, flags));
  EXPECT_EQ(command_buffer_.dispatch_count, 0u);
  EXPECT_EQ(queue_.dispatch_count, 0u);
}

TEST_F(DispatchValidationTest, ExactAndIndirectGeometryAreExclusive) {
  const auto config = IndirectConfig(/*offset=*/8, /*length=*/24);
  const auto flags = IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS |
                     IREE_HAL_DISPATCH_FLAG_EXACT_WORKITEM_COUNT;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Record(config, flags));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Submit(config, flags));
  EXPECT_EQ(command_buffer_.dispatch_count, 0u);
  EXPECT_EQ(queue_.dispatch_count, 0u);
}

TEST_F(DispatchValidationTest, StaticNoopUsesActiveGeometry) {
  IREE_ASSERT_OK(Record(iree_hal_make_static_dispatch_config(1, 0, 1),
                        IREE_HAL_DISPATCH_FLAG_NONE));
  EXPECT_EQ(command_buffer_.dispatch_count, 1u);

  IREE_ASSERT_OK(Record(iree_hal_make_static_dispatch_config(0, 0, 0),
                        IREE_HAL_DISPATCH_FLAG_NONE));
  EXPECT_EQ(command_buffer_.dispatch_count, 1u);

  iree_hal_dispatch_config_t exact = {};
  exact.workitem_count[0] = 1;
  exact.workitem_count[1] = 1;
  exact.workitem_count[2] = 1;
  IREE_ASSERT_OK(Record(exact, IREE_HAL_DISPATCH_FLAG_EXACT_WORKITEM_COUNT));
  EXPECT_EQ(command_buffer_.dispatch_count, 2u);

  IREE_ASSERT_OK(Record(IndirectConfig(/*offset=*/4, /*length=*/12),
                        IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS));
  EXPECT_EQ(command_buffer_.dispatch_count, 3u);
}

}  // namespace
