// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <cstring>
#include <string>
#include <thread>
#include <tuple>

#include "iree/hal/api.h"
#include "iree/hal/cts/util/pool_test_util.h"
#include "iree/hal/cts/util/test_base.h"
#include "iree/hal/driver/amd/gpu/cts/test_device.h"
#include "iree/hal/driver/amd/gpu/cts/testdata.h"
#include "iree/hal/driver/amd/gpu/image/cooperative_images.h"
#include "iree/hal/driver/amd/gpu/queue/aql/queue.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/queue.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree::hal::amd::gpu::cts {
namespace {

using iree::hal::cts::Ref;

enum class GridBarrier { kCombined, kSplit };

class GpuCooperativeTest
    : public GpuNativeTest,
      public ::testing::WithParamInterface<
          std::tuple<amdf_queue_command_type_t, GridBarrier>> {
 protected:
  amdf_queue_command_type_t command_type() const override {
    return std::get<0>(GetParam());
  }
};

TEST_P(GpuCooperativeTest, QueueStateSurvivesMixedReplaysAndQueueReplacement) {
  options_.queue.ring_byte_length = 4096;
  options_.queue.retirement_capacity = 4;
  Create();
  if (HasFatalFailure() || IsSkipped()) {
    return;
  }
  const auto* family = iree_hal_queue_family(queues_[0]);
  if (!(iree_hal_queue_family_spec(family)->supported_queue_features &
        IREE_HAL_QUEUE_FEATURE_FLAG_COOPERATIVE_DISPATCH)) {
    GTEST_SKIP() << "Native family has no cooperative launch support";
  }

  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  params.features = IREE_HAL_QUEUE_FEATURE_FLAG_COOPERATIVE_DISPATCH;
  Ref<iree_hal_queue_t> queue;
  IREE_ASSERT_OK(iree_hal_queue_acquire(family, &params, queue.out()));
  {
    Ref<iree_hal_queue_t> alias;
    IREE_ASSERT_OK(iree_hal_device_trim(device_));
    IREE_ASSERT_OK(iree_hal_queue_acquire(family, &params, alias.out()));
    EXPECT_EQ(queue.get(), alias.get());
  }
  const auto alternate_placement =
      iree_hal_queue_placement(queue) == IREE_HAL_QUEUE_PLACEMENT_HOST_LOCAL
          ? IREE_HAL_QUEUE_PLACEMENT_DEVICE_LOCAL
          : IREE_HAL_QUEUE_PLACEMENT_HOST_LOCAL;
  if (iree_hal_queue_family_spec(family)->placement_capabilities &
      (1u << alternate_placement)) {
    params.placement = alternate_placement;
    Ref<iree_hal_queue_t> conflicting;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_UNAVAILABLE,
        iree_hal_queue_acquire(family, &params, conflicting.out()));
  }
  // Trim evicts the idle cache entry. Replacement waits for the completion
  // owner to return native capacity without draining other queues.
  queue.reset();
  IREE_ASSERT_OK(iree_hal_device_trim(device_));
  IREE_ASSERT_OK(iree_hal_queue_acquire_with_flags(
      family, &params, IREE_HAL_QUEUE_ACQUIRE_FLAG_WAIT_FOR_RETIRING_CAPACITY,
      queue.out()));
  if (params.placement != IREE_HAL_QUEUE_PLACEMENT_DEFAULT) {
    EXPECT_EQ(iree_hal_queue_placement(queue), params.placement);
  }
  const auto* target =
      &iree_hal_device_spec_executables(iree_hal_device_spec(device_))
           ->targets[0];
  iree_hal_executable_load_params_t load;
  iree_hal_executable_load_params_initialize(&load);
  IREE_ASSERT_OK(LookupCodeObject(iree_hal_amd_gpu_cooperative_images_create(),
                                  iree_hal_amd_gpu_cooperative_images_size(),
                                  target->target_key, &load.executable_data));
  Ref<iree_hal_executable_t> executable;
  IREE_ASSERT_OK(
      iree_hal_executable_load(family, target, &load, executable.out()));
  iree_hal_executable_function_t function;
  IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
      executable,
      std::get<1>(GetParam()) == GridBarrier::kSplit
          ? IREE_SV("hrx_cooperative_grid_sync_split")
          : IREE_SV("hrx_cooperative_grid_sync"),
      &function));

  Ref<iree_hal_pool_t> pool;
  IREE_ASSERT_OK(iree::hal::cts::CreateQueueSlabPool(
      group_, family, IREE_HAL_BUFFER_USAGE_STORAGE,
      {IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
       IREE_HAL_MAPPING_MODE_SCOPED},
      iree_allocator_system(), pool.out()));
  constexpr uint32_t kGroups = 4;
  constexpr uint32_t kReplays = 3;
  constexpr uint32_t kBytes = kGroups * sizeof(uint32_t);
  Ref<iree_hal_buffer_t> scratch, output;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(kBytes, 4),
      iree_infinite_timeout(), scratch.out()));
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(kBytes * kReplays, 4),
      iree_infinite_timeout(), output.out()));
  Ref<iree_hal_semaphore_t> timeline;
  CreateSemaphore(timeline.out());
  if (HasFatalFailure()) {
    return;
  }
  auto* semaphore = timeline.get();
  uint64_t completed = 0;
  const std::array<uint32_t, 2> constants = {17, kGroups};
  const uint32_t sum = 17 * kGroups + kGroups * (kGroups - 1) / 2;
  auto config = iree_hal_make_static_dispatch_config(kGroups, 1, 1);
  config.workgroup_size[0] = 64;
  config.workgroup_size[1] = config.workgroup_size[2] = 1;
  // The public query and direct launch must agree even when the requested
  // LDS lies between physical allocation boundaries.
  auto oversized = config;
  oversized.dynamic_workgroup_local_memory = 4608;
  iree_hal_queue_dispatch_concurrency_t concurrency;
  IREE_ASSERT_OK(iree_hal_queue_query_dispatch_concurrency(
      queue, executable, function,
      {{64, 1, 1}, oversized.dynamic_workgroup_local_memory}, 0, &concurrency));
  oversized.workgroup_count[0] = (uint32_t)iree_min(
      iree_hal_queue_dispatch_concurrency_total_workgroup_count(concurrency) +
          1,
      uint64_t{UINT16_MAX} + 1);
  const iree_hal_buffer_ref_t direct_bindings[] = {
      iree_hal_make_buffer_ref(scratch, 0, kBytes),
      iree_hal_make_buffer_ref(output, 0, kBytes),
  };
  auto empty = config;
  empty.workgroup_count[0] = 0;
  uint64_t empty_done = 1;
  IREE_ASSERT_OK(iree_hal_queue_dispatch(
      queue, {}, {1, &semaphore, &empty_done}, executable, function, empty,
      iree_make_const_byte_span(constants.data(), sizeof(constants)),
      {IREE_ARRAYSIZE(direct_bindings), direct_bindings}, nullptr,
      IREE_HAL_DISPATCH_FLAG_COOPERATIVE));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_hal_queue_dispatch(
          queue, {}, {}, executable, function, oversized,
          iree_make_const_byte_span(constants.data(), sizeof(constants)),
          {IREE_ARRAYSIZE(direct_bindings), direct_bindings}, nullptr,
          IREE_HAL_DISPATCH_FLAG_COOPERATIVE));
  std::array<uint32_t, kGroups> direct_values = {};
  IREE_ASSERT_OK(iree_hal_buffer_map_write(output, 0, direct_values.data(),
                                           sizeof(direct_values)));
  uint64_t direct_done = 2;
  IREE_ASSERT_OK(iree_hal_queue_dispatch(
      queue, {}, {1, &semaphore, &direct_done}, executable, function, config,
      iree_make_const_byte_span(constants.data(), sizeof(constants)),
      {IREE_ARRAYSIZE(direct_bindings), direct_bindings}, nullptr,
      IREE_HAL_DISPATCH_FLAG_COOPERATIVE));
  IREE_ASSERT_OK(iree_hal_semaphore_wait(semaphore, direct_done,
                                         iree_infinite_timeout(),
                                         IREE_ASYNC_WAIT_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_buffer_map_read(output, 0, direct_values.data(),
                                          sizeof(direct_values)));
  for (auto value : direct_values) {
    EXPECT_EQ(value, sum);
  }
  completed = direct_done;
  // Queue different grid extents without a host completion between them. The
  // shared direct-dispatch barrier record must be initialized in device order,
  // including when the caller supplies no optional payload cache operations.
  std::array<uint32_t, kGroups * kReplays> queued_values = {};
  IREE_ASSERT_OK(iree_hal_buffer_map_write(output, 0, queued_values.data(),
                                           sizeof(queued_values)));
  const iree_hal_queue_barriers_t no_payload_barriers = {};
  for (uint32_t replay = 0; replay < kReplays; ++replay) {
    const uint32_t groups = kGroups - replay;
    auto queued_config = config;
    queued_config.workgroup_count[0] = groups;
    const std::array<uint32_t, 2> queued_constants = {17 + replay, groups};
    const iree_hal_buffer_ref_t queued_bindings[] = {
        iree_hal_make_buffer_ref(scratch, 0, kBytes),
        iree_hal_make_buffer_ref(output, replay * kBytes, kBytes),
    };
    uint64_t next = completed + 1;
    IREE_ASSERT_OK(iree_hal_queue_dispatch(
        queue, {1, &semaphore, &completed}, {1, &semaphore, &next}, executable,
        function, queued_config,
        iree_make_const_byte_span(queued_constants.data(),
                                  sizeof(queued_constants)),
        {IREE_ARRAYSIZE(queued_bindings), queued_bindings},
        replay == 1 ? &no_payload_barriers : nullptr,
        IREE_HAL_DISPATCH_FLAG_COOPERATIVE));
    completed = next;
  }
  IREE_ASSERT_OK(iree_hal_semaphore_wait(semaphore, completed,
                                         iree_infinite_timeout(),
                                         IREE_ASYNC_WAIT_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_buffer_map_read(output, 0, queued_values.data(),
                                          sizeof(queued_values)));
  for (uint32_t replay = 0; replay < kReplays; ++replay) {
    const uint32_t groups = kGroups - replay;
    const uint32_t expected =
        (17 + replay) * groups + groups * (groups - 1) / 2;
    for (uint32_t group = 0; group < kGroups; ++group) {
      EXPECT_EQ(queued_values[replay * kGroups + group],
                group < groups ? expected : 0u);
    }
  }
  const iree_hal_buffer_ref_t bindings[] = {
      iree_hal_make_indirect_buffer_ref(0, 0, kBytes),
      iree_hal_make_indirect_buffer_ref(1, 0, kBytes),
  };
  const iree_hal_barrier_t acquire = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_HOST,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .flags = IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE,
  };
  const iree_hal_memory_barrier_t memory = {
      IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
      IREE_HAL_ACCESS_SCOPE_DISPATCH_READ |
          IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
  };
  const iree_hal_barrier_t dependency = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .memory_barrier_count = 1,
      .memory_barriers = &memory,
  };
  const iree_hal_barrier_t release = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
      .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
  };
  // Exercise bounded host preparation, resident storage, and multiple native
  // blocks. Direct and recorded launches share state and change geometry on
  // the same queue without an intervening CPU completion wait.
  for (uint32_t dispatches : {1u, 8u, 129u}) {
    SCOPED_TRACE(dispatches);
    std::array<uint32_t, kGroups * kReplays> values = {};
    IREE_ASSERT_OK(
        iree_hal_buffer_map_write(output, 0, values.data(), sizeof(values)));
    Ref<iree_hal_command_buffer_t> recording;
    IREE_ASSERT_OK(iree_hal_command_buffer_create(
        family, 0, IREE_HAL_COMMAND_CATEGORY_DISPATCH, 2, recording.out()));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &acquire));
    for (uint32_t i = 0; i < dispatches; ++i) {
      if (i) {
        IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &dependency));
      }
      IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
          recording, executable, function, config,
          iree_make_const_byte_span(constants.data(), sizeof(constants)),
          {IREE_ARRAYSIZE(bindings), bindings},
          IREE_HAL_DISPATCH_FLAG_COOPERATIVE));
    }
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &release));
    IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));
    std::array<iree_hal_buffer_binding_t, 2> table = {
        iree_hal_buffer_binding_t{scratch, 0, kBytes},
        iree_hal_buffer_binding_t{output, 0, kBytes},
    };
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_FAILED_PRECONDITION,
        iree_hal_queue_execute(queues_[0], {}, {}, recording,
                               {table.size(), table.data()}, 0));
    // A deferred invocation must release its captures without touching the
    // shared state or output when its dependency fails. The same recording
    // and queue remain usable for the successful replays below.
    Ref<iree_hal_semaphore_t> dependency_gate, rejected_completion;
    CreateSemaphore(dependency_gate.out());
    CreateSemaphore(rejected_completion.out());
    if (HasFatalFailure()) {
      return;
    }
    auto* dependency_semaphore = dependency_gate.get();
    auto* rejected_semaphore = rejected_completion.get();
    uint64_t rejected_value = 1;
    IREE_ASSERT_OK(iree_hal_queue_execute(
        queue, {1, &dependency_semaphore, &rejected_value},
        {1, &rejected_semaphore, &rejected_value}, recording,
        {table.size(), table.data()}, 0));
    iree_hal_semaphore_fail(dependency_semaphore,
                            iree_status_from_code(IREE_STATUS_ABORTED));
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_ABORTED,
        iree_hal_semaphore_wait(rejected_semaphore, rejected_value,
                                iree_infinite_timeout(),
                                IREE_ASYNC_WAIT_FLAG_NONE));
    for (uint32_t replay = 0; replay < kReplays; ++replay) {
      table[1].offset = replay * kBytes;
      uint64_t next = completed + 1;
      IREE_ASSERT_OK(iree_hal_queue_execute(
          queue, {completed ? 1u : 0u, &semaphore, &completed},
          {1, &semaphore, &next}, recording, {table.size(), table.data()}, 0));
      completed = next;
      const uint32_t groups = kGroups - replay;
      auto mixed_config = config;
      mixed_config.workgroup_count[0] = groups;
      const std::array<uint32_t, 2> mixed_constants = {17 + replay, groups};
      const iree_hal_buffer_ref_t mixed_bindings[] = {
          iree_hal_make_buffer_ref(scratch, 0, kBytes),
          iree_hal_make_buffer_ref(output, replay * kBytes, kBytes),
      };
      next = completed + 1;
      IREE_ASSERT_OK(iree_hal_queue_dispatch(
          queue, {1, &semaphore, &completed}, {1, &semaphore, &next},
          executable, function, mixed_config,
          iree_make_const_byte_span(mixed_constants.data(),
                                    sizeof(mixed_constants)),
          {IREE_ARRAYSIZE(mixed_bindings), mixed_bindings}, nullptr,
          IREE_HAL_DISPATCH_FLAG_COOPERATIVE));
      completed = next;
    }
    IREE_ASSERT_OK(iree_hal_semaphore_wait(semaphore, completed,
                                           iree_infinite_timeout(),
                                           IREE_ASYNC_WAIT_FLAG_NONE));
    IREE_ASSERT_OK(
        iree_hal_buffer_map_read(output, 0, values.data(), sizeof(values)));
    for (uint32_t replay = 0; replay < kReplays; ++replay) {
      const uint32_t groups = kGroups - replay;
      const uint32_t extra = (17 + replay) * groups + groups * (groups - 1) / 2;
      for (uint32_t group = 0; group < kGroups; ++group) {
        EXPECT_EQ(values[replay * kGroups + group],
                  dispatches * sum + (group < groups ? extra : 0u));
      }
    }

    // The recording survives native queue teardown. Changing an available
    // placement requires a new cached queue and catches a retained old owner.
    const auto replacement_placement =
        iree_hal_queue_placement(queue) == IREE_HAL_QUEUE_PLACEMENT_HOST_LOCAL
            ? IREE_HAL_QUEUE_PLACEMENT_DEVICE_LOCAL
            : IREE_HAL_QUEUE_PLACEMENT_HOST_LOCAL;
    if (iree_hal_queue_family_spec(family)->placement_capabilities &
        (1u << replacement_placement)) {
      params.placement = replacement_placement;
    }
    // Public completion ends payload borrows before the worker's final
    // retirement bookkeeping. Trim can replace the queue only after that
    // separate idle predicate holds.
    const auto is_idle = command_type() == AMDF_QUEUE_COMMAND_TYPE_GPU_PM4
                             ? iree_hal_amd_gpu_pm4_queue_is_idle
                             : iree_hal_amd_gpu_aql_queue_is_idle;
    while (!is_idle(queue)) {
      std::this_thread::yield();
    }
    queue.reset();
    IREE_ASSERT_OK(iree_hal_device_trim(device_));
    IREE_ASSERT_OK(iree_hal_queue_acquire_with_flags(
        family, &params, IREE_HAL_QUEUE_ACQUIRE_FLAG_WAIT_FOR_RETIRING_CAPACITY,
        queue.out()));
    if (params.placement != IREE_HAL_QUEUE_PLACEMENT_DEFAULT) {
      EXPECT_EQ(iree_hal_queue_placement(queue), params.placement);
    }
    table[1].offset = 0;
    uint64_t next = completed + 1;
    IREE_ASSERT_OK(iree_hal_queue_execute(queue, {1, &semaphore, &completed},
                                          {1, &semaphore, &next}, recording,
                                          {table.size(), table.data()}, 0));
    completed = next;
    IREE_ASSERT_OK(iree_hal_semaphore_wait(semaphore, completed,
                                           iree_infinite_timeout(),
                                           IREE_ASYNC_WAIT_FLAG_NONE));
    IREE_ASSERT_OK(iree_hal_buffer_map_read(output, 0, direct_values.data(),
                                            sizeof(direct_values)));
    for (uint32_t group = 0; group < kGroups; ++group) {
      EXPECT_EQ(direct_values[group], values[group] + dispatches * sum);
    }
  }
}

TEST_P(GpuCooperativeTest,
       DeviceProducedGeometryInitializesDirectAndRecordedGridState) {
  options_.queue.ring_byte_length = 4096;
  options_.queue.retirement_capacity = 8;
  Create();
  if (HasFatalFailure() || IsSkipped()) {
    return;
  }
  const auto* family = iree_hal_queue_family(queues_[0]);
  if (!(iree_hal_queue_family_spec(family)->supported_queue_features &
        IREE_HAL_QUEUE_FEATURE_FLAG_COOPERATIVE_DISPATCH)) {
    GTEST_SKIP() << "Native family has no cooperative launch support";
  }

  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  params.features = IREE_HAL_QUEUE_FEATURE_FLAG_COOPERATIVE_DISPATCH;
  Ref<iree_hal_queue_t> queue;
  IREE_ASSERT_OK(iree_hal_queue_acquire(family, &params, queue.out()));
  const auto* target =
      &iree_hal_device_spec_executables(iree_hal_device_spec(device_))
           ->targets[0];
  iree_hal_executable_load_params_t load;
  iree_hal_executable_load_params_initialize(&load);
  IREE_ASSERT_OK(LookupCodeObject(iree_hal_amd_gpu_cooperative_images_create(),
                                  iree_hal_amd_gpu_cooperative_images_size(),
                                  target->target_key, &load.executable_data));
  Ref<iree_hal_executable_t> executable;
  IREE_ASSERT_OK(
      iree_hal_executable_load(family, target, &load, executable.out()));
  iree_hal_executable_function_t producer, consumer;
  IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
      executable, IREE_SV("hrx_cooperative_indirect_parameters"), &producer));
  IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
      executable,
      std::get<1>(GetParam()) == GridBarrier::kSplit
          ? IREE_SV("hrx_cooperative_grid_sync_split")
          : IREE_SV("hrx_cooperative_grid_sync"),
      &consumer));

  constexpr uint32_t kMaximumGroups = 4;
  constexpr uint32_t kWorkgroupSize = 64;
  iree_hal_queue_dispatch_concurrency_t concurrency;
  IREE_ASSERT_OK(iree_hal_queue_query_dispatch_concurrency(
      queue, executable, consumer, {{kWorkgroupSize, 1, 1}, 0}, 0,
      &concurrency));
  if (iree_hal_queue_dispatch_concurrency_total_workgroup_count(concurrency) <
      kMaximumGroups) {
    GTEST_SKIP() << "Cooperative queue cannot admit the test grid";
  }

  Ref<iree_hal_pool_t> pool;
  IREE_ASSERT_OK(iree::hal::cts::CreateQueueSlabPool(
      group_, family,
      IREE_HAL_BUFFER_USAGE_STORAGE |
          IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS,
      {IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
       IREE_HAL_MAPPING_MODE_SCOPED},
      iree_allocator_system(), pool.out()));
  constexpr uint32_t kParameterBytes =
      sizeof(iree_hal_dispatch_cooperative_indirect_parameters_t);
  constexpr uint32_t kOutputBytes = kMaximumGroups * sizeof(uint32_t);
  const auto allocate = [&](uint32_t length, uint32_t alignment,
                            Ref<iree_hal_buffer_t>* out_buffer) {
    return iree_hal_pool_allocate_buffer(
        pool, iree_hal_make_pool_reservation_request(length, alignment),
        iree_infinite_timeout(), out_buffer->out());
  };

  // Reuse one device-authored row through changing and empty direct launches.
  // No host completion separates the producer/consumer pairs, so state and
  // parameter visibility must be established entirely by queue ordering.
  constexpr uint32_t kDirectCases = 3;
  const std::array<std::array<uint32_t, 3>, kDirectCases> direct_shapes = {
      {{kMaximumGroups, 1, 1}, {0, 1, 1}, {2, 1, 1}}};
  Ref<iree_hal_buffer_t> direct_parameters, direct_scratch, direct_output;
  IREE_ASSERT_OK(allocate(kParameterBytes, 8, &direct_parameters));
  IREE_ASSERT_OK(allocate(kOutputBytes, 4, &direct_scratch));
  IREE_ASSERT_OK(allocate(kDirectCases * kOutputBytes, 4, &direct_output));
  iree_hal_dispatch_cooperative_indirect_parameters_t poison;
  std::memset(&poison, 0xff, sizeof(poison));
  IREE_ASSERT_OK(
      iree_hal_buffer_map_write(direct_parameters, 0, &poison, sizeof(poison)));
  std::array<uint32_t, kDirectCases * kMaximumGroups> direct_values = {};
  IREE_ASSERT_OK(iree_hal_buffer_map_write(
      direct_output, 0, direct_values.data(), sizeof(direct_values)));

  Ref<iree_hal_semaphore_t> direct_done;
  CreateSemaphore(direct_done.out());
  if (HasFatalFailure()) {
    return;
  }
  auto* direct_semaphore = direct_done.get();
  auto producer_config = iree_hal_make_static_dispatch_config(1, 1, 1);
  producer_config.workgroup_size[0] = kWorkgroupSize;
  producer_config.workgroup_size[1] = producer_config.workgroup_size[2] = 1;
  auto consumer_config = iree_hal_make_static_dispatch_config(1, 1, 1);
  consumer_config.workgroup_size[0] = kWorkgroupSize;
  consumer_config.workgroup_size[1] = consumer_config.workgroup_size[2] = 1;
  consumer_config.workgroup_count_ref =
      iree_hal_make_buffer_ref(direct_parameters, 0, kParameterBytes);
  const auto indirect_flags = IREE_HAL_DISPATCH_FLAG_COOPERATIVE |
                              IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS;
  uint64_t completed = 0;
  for (uint32_t i = 0; i < kDirectCases; ++i) {
    const auto parameter_ref =
        iree_hal_make_buffer_ref(direct_parameters, 0, kParameterBytes);
    uint64_t produced = completed + 1;
    IREE_ASSERT_OK(iree_hal_queue_dispatch(
        queue, {completed ? 1u : 0u, &direct_semaphore, &completed},
        {1, &direct_semaphore, &produced}, executable, producer,
        producer_config,
        iree_make_const_byte_span(direct_shapes[i].data(),
                                  sizeof(direct_shapes[i])),
        {1, &parameter_ref}, nullptr, IREE_HAL_DISPATCH_FLAG_NONE));
    const uint32_t group_count = direct_shapes[i][0];
    const std::array<uint32_t, 2> constants = {17 + i, group_count};
    const iree_hal_buffer_ref_t bindings[] = {
        iree_hal_make_buffer_ref(direct_scratch, 0, kOutputBytes),
        iree_hal_make_buffer_ref(direct_output, i * kOutputBytes, kOutputBytes),
    };
    uint64_t consumed = produced + 1;
    IREE_ASSERT_OK(iree_hal_queue_dispatch(
        queue, {1, &direct_semaphore, &produced},
        {1, &direct_semaphore, &consumed}, executable, consumer,
        consumer_config,
        iree_make_const_byte_span(constants.data(), sizeof(constants)),
        {IREE_ARRAYSIZE(bindings), bindings}, nullptr, indirect_flags));
    completed = consumed;
  }
  IREE_ASSERT_OK(iree_hal_semaphore_wait(direct_semaphore, completed,
                                         iree_infinite_timeout(),
                                         IREE_ASYNC_WAIT_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_buffer_map_read(
      direct_output, 0, direct_values.data(), sizeof(direct_values)));
  for (uint32_t i = 0; i < kDirectCases; ++i) {
    const uint32_t groups = direct_shapes[i][0];
    const uint32_t expected = (17 + i) * groups + groups * (groups - 1) / 2;
    for (uint32_t group = 0; group < kMaximumGroups; ++group) {
      EXPECT_EQ(direct_values[i * kMaximumGroups + group],
                group < groups ? expected : 0u);
    }
  }
  iree_hal_dispatch_cooperative_indirect_parameters_t final_parameters;
  IREE_ASSERT_OK(iree_hal_buffer_map_read(
      direct_parameters, 0, &final_parameters, sizeof(final_parameters)));
  EXPECT_EQ(final_parameters.base.workgroup_count[0], 2u);
  EXPECT_EQ(final_parameters.base.workgroup_count[1], 1u);
  EXPECT_EQ(final_parameters.base.workgroup_count[2], 1u);
  EXPECT_EQ(final_parameters.reserved0, 0u);
  EXPECT_EQ(final_parameters.total_workgroup_count, 2u);
  EXPECT_EQ(final_parameters.reserved1, 0u);

  // Replay one producer/barrier/consumer program into independent bindings.
  // All invocations are outstanding together; each must consume its own row
  // and completely initialized synchronization state.
  constexpr uint32_t kRecordedCases = 3;
  Ref<iree_hal_buffer_t> recorded_parameters, recorded_scratch, recorded_output;
  IREE_ASSERT_OK(
      allocate(kRecordedCases * kParameterBytes, 8, &recorded_parameters));
  IREE_ASSERT_OK(allocate(kRecordedCases * kOutputBytes, 4, &recorded_scratch));
  IREE_ASSERT_OK(allocate(kRecordedCases * kOutputBytes, 4, &recorded_output));
  std::array<iree_hal_dispatch_cooperative_indirect_parameters_t,
             kRecordedCases>
      recorded_rows;
  std::memset(recorded_rows.data(), 0xff, sizeof(recorded_rows));
  IREE_ASSERT_OK(iree_hal_buffer_map_write(
      recorded_parameters, 0, recorded_rows.data(), sizeof(recorded_rows)));
  std::array<uint32_t, kRecordedCases * kMaximumGroups> recorded_values = {};
  IREE_ASSERT_OK(iree_hal_buffer_map_write(
      recorded_output, 0, recorded_values.data(), sizeof(recorded_values)));

  Ref<iree_hal_command_buffer_t> recording;
  IREE_ASSERT_OK(iree_hal_command_buffer_create(
      family, IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT,
      IREE_HAL_COMMAND_CATEGORY_DISPATCH, 3, recording.out()));
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
  const iree_hal_barrier_t acquire = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS |
                           IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .flags = IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE,
  };
  IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &acquire));
  const std::array<uint32_t, 3> recorded_shape = {3, 1, 1};
  const auto recorded_parameter_ref =
      iree_hal_make_indirect_buffer_ref(0, 0, kParameterBytes);
  IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
      recording, executable, producer, producer_config,
      iree_make_const_byte_span(recorded_shape.data(), sizeof(recorded_shape)),
      {1, &recorded_parameter_ref}, IREE_HAL_DISPATCH_FLAG_NONE));
  const iree_hal_memory_barrier_t indirect_memory = {
      .source_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
      .target_scope = IREE_HAL_ACCESS_SCOPE_INDIRECT_COMMAND_READ,
  };
  const iree_hal_barrier_t indirect_dependency = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS,
      .memory_barrier_count = 1,
      .memory_barriers = &indirect_memory,
  };
  IREE_ASSERT_OK(
      iree_hal_command_buffer_barrier(recording, &indirect_dependency));
  auto recorded_config = consumer_config;
  recorded_config.workgroup_count_ref = recorded_parameter_ref;
  const std::array<uint32_t, 2> recorded_constants = {29, 3};
  const iree_hal_buffer_ref_t recorded_bindings[] = {
      iree_hal_make_indirect_buffer_ref(1, 0, kOutputBytes),
      iree_hal_make_indirect_buffer_ref(2, 0, kOutputBytes),
  };
  IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
      recording, executable, consumer, recorded_config,
      iree_make_const_byte_span(recorded_constants.data(),
                                sizeof(recorded_constants)),
      {IREE_ARRAYSIZE(recorded_bindings), recorded_bindings}, indirect_flags));
  const iree_hal_barrier_t release = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
      .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
  };
  IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &release));
  IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));

  std::array<Ref<iree_hal_semaphore_t>, kRecordedCases> recorded_done;
  for (uint32_t i = 0; i < kRecordedCases; ++i) {
    CreateSemaphore(recorded_done[i].out());
    if (HasFatalFailure()) {
      return;
    }
    auto* done = recorded_done[i].get();
    uint64_t one = 1;
    const std::array<iree_hal_buffer_binding_t, 3> table = {{
        {recorded_parameters, i * kParameterBytes, kParameterBytes},
        {recorded_scratch, i * kOutputBytes, kOutputBytes},
        {recorded_output, i * kOutputBytes, kOutputBytes},
    }};
    IREE_ASSERT_OK(iree_hal_queue_execute(queue, {}, {1, &done, &one},
                                          recording,
                                          {table.size(), table.data()}, 0));
  }
  for (const auto& done : recorded_done) {
    IREE_ASSERT_OK(iree_hal_semaphore_wait(done, 1, iree_infinite_timeout(),
                                           IREE_ASYNC_WAIT_FLAG_NONE));
  }
  IREE_ASSERT_OK(iree_hal_buffer_map_read(
      recorded_parameters, 0, recorded_rows.data(), sizeof(recorded_rows)));
  for (uint32_t i = 0; i < kRecordedCases; ++i) {
    const auto& row = recorded_rows[i];
    EXPECT_EQ(row.base.workgroup_count[0], 3u);
    EXPECT_EQ(row.base.workgroup_count[1], 1u);
    EXPECT_EQ(row.base.workgroup_count[2], 1u);
    EXPECT_EQ(row.reserved0, 0u);
    EXPECT_EQ(row.total_workgroup_count, 3u);
    EXPECT_EQ(row.reserved1, 0u);
  }
  IREE_ASSERT_OK(iree_hal_buffer_map_read(
      recorded_output, 0, recorded_values.data(), sizeof(recorded_values)));
  constexpr uint32_t kRecordedSum = 29 * 3 + 3;
  for (uint32_t i = 0; i < kRecordedCases; ++i) {
    for (uint32_t group = 0; group < kMaximumGroups; ++group) {
      EXPECT_EQ(recorded_values[i * kMaximumGroups + group],
                group < 3 ? kRecordedSum : 0u);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Protocol, GpuCooperativeTest,
    ::testing::Combine(::testing::Values(AMDF_QUEUE_COMMAND_TYPE_GPU_PM4,
                                         AMDF_QUEUE_COMMAND_TYPE_GPU_AQL),
                       ::testing::Values(GridBarrier::kCombined,
                                         GridBarrier::kSplit)),
    [](const auto& info) {
      return std::string(std::get<0>(info.param) ==
                                 AMDF_QUEUE_COMMAND_TYPE_GPU_PM4
                             ? "Pm4"
                             : "Aql") +
             (std::get<1>(info.param) == GridBarrier::kSplit ? "Split"
                                                             : "Combined");
    });

}  // namespace
}  // namespace iree::hal::amd::gpu::cts
