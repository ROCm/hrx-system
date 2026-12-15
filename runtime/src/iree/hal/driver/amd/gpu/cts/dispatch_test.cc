// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "iree/async/frontier_tracker.h"
#include "iree/base/byte_sequence.h"
#include "iree/hal/api.h"
#include "iree/hal/cts/util/test_base.h"
#include "iree/hal/driver/amd/gpu/cts/test_device.h"
#include "iree/hal/driver/amd/gpu/cts/testdata.h"
#include "iree/hal/driver/amd/gpu/executable.h"
#include "iree/hal/driver/amd/gpu/image/hip_images.h"
#include "iree/hal/driver/amd/gpu/image/hsaco.h"
#include "iree/hal/driver/amd/gpu/kernarg.h"
#include "iree/hal/driver/amd/gpu/queue/aql/command_buffer.h"
#include "iree/hal/driver/amd/gpu/queue/aql/publication.h"
#include "iree/hal/driver/amd/gpu/queue/aql/state.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/command_buffer.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/state.h"
#include "iree/hal/slab_pool.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

IREE_ASYNC_FIXED_FRONTIER_TYPE(CompletedFrontier, 2);
using iree::hal::amd::gpu::cts::GpuNativeTest;
using iree::hal::cts::Ref;

struct DispatchPlacement {
  // Packet protocol selected independently of the physical target.
  amdf_queue_command_type_t command_type;
  // Number of queues participating in each workload.
  uint32_t queue_count;
  // Require the real cold-copy path even when the native CPU aperture works.
  bool staged;
  // Acquire one host-local and one device-local queue in the same family.
  bool mixed_placement = false;
};

class GpuNativeDispatchTest
    : public GpuNativeTest,
      public ::testing::WithParamInterface<DispatchPlacement> {
 protected:
  amdf_queue_command_type_t command_type() const override {
    return GetParam().command_type;
  }

  void SetUp() override {
    if (GetParam().staged) {
      IREE_ASSERT_OK(memory_gate_.CreateFabric(&fabric_));
      memory_gate_.RequireCodeUpload();
    }
    GpuNativeTest::SetUp();
  }

  void Create() {
    GpuNativeTest::Create();
    if (HasFatalFailure() || IsSkipped()) {
      return;
    }
    const auto* target =
        &iree_hal_device_spec_executables(iree_hal_device_spec(device_))
             ->targets[0];
    IREE_ASSERT_OK(iree::hal::amd::gpu::cts::LookupCodeObject(
        iree_hal_amd_gpu_hip_images_create(),
        iree_hal_amd_gpu_hip_images_size(), target->target_key, &artifact_));
    if (!GetParam().mixed_placement) {
      return;
    }
    const auto* family = iree_hal_queue_family(queues_[0]);
    const auto required = IREE_HAL_QUEUE_PLACEMENT_CAPABILITY_HOST_LOCAL |
                          IREE_HAL_QUEUE_PLACEMENT_CAPABILITY_DEVICE_LOCAL;
    if ((iree_hal_queue_family_spec(family)->placement_capabilities &
         required) != required) {
      GTEST_SKIP()
          << "Selected native family does not expose both ring placements";
    }
    for (uint32_t i = 0; i < 2; ++i) {
      iree_hal_queue_params_t params;
      iree_hal_queue_params_initialize(&params);
      params.placement = i == 0 ? IREE_HAL_QUEUE_PLACEMENT_HOST_LOCAL
                                : IREE_HAL_QUEUE_PLACEMENT_DEVICE_LOCAL;
      IREE_ASSERT_OK(
          iree_hal_queue_acquire(family, &params, placed_queues_[i].out()));
      queues_[i] = placed_queues_[i].get();
      EXPECT_EQ(iree_hal_queue_placement(queues_[i]), params.placement);
    }
  }

  void TearDown() override {
    for (auto& queue : placed_queues_) {
      queue.reset();
    }
    GpuNativeTest::TearDown();
  }

  iree_status_t Load(iree_const_byte_span_t image,
                     iree_hal_executable_t** out_executable) {
    const auto* target =
        &iree_hal_device_spec_executables(iree_hal_device_spec(device_))
             ->targets[0];
    iree_hal_executable_load_params_t load;
    iree_hal_executable_load_params_initialize(&load);
    load.executable_data = image;
    return iree_hal_executable_load(iree_hal_queue_family(queues_[0]), target,
                                    &load, out_executable);
  }

  iree_status_t CreateIndirectPool(iree_hal_pool_t** out_pool) {
    const auto* family = iree_hal_queue_family(queues_[0]);
    const iree_hal_pool_family_access_t access = {
        .family = family,
        .usage = IREE_HAL_BUFFER_USAGE_STORAGE |
                 IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS,
        .interfaces = UINT64_C(1) << IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS,
    };
    const iree_hal_pool_scope_t scope = {
        .family_count = 1,
        .families = &access,
        .host =
            {
                .access =
                    IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
                .modes = IREE_HAL_MAPPING_MODE_SCOPED,
            },
    };
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    return iree_hal_slab_pool_create(group_, scope, &options,
                                     iree_allocator_system(), out_pool);
  }

  void RunIndirect(bool recorded, bool repeated = false);
  void RunPublishedGrids(bool fixed);

  enum class ControlKind { kTimestamp, kWait, kStore, kRmw };
  void RunControlOrdering(
      ControlKind kind, iree_hal_atomic_width_t width,
      iree_hal_atomic_flags_t flags = IREE_HAL_ATOMIC_FLAG_NONE);

  // Native capability restriction; allocation and execution remain real.
  iree::hal::amd::gpu::cts::NativeMemoryGate memory_gate_;

  // Explicitly acquired queues, released before their borrowed device.
  std::array<Ref<iree_hal_queue_t>, 2> placed_queues_;

  // Complete compiler-produced image matching the selected physical target.
  iree_const_byte_span_t artifact_ = {};
};

TEST_P(GpuNativeDispatchTest, ExecutableGlobalsPreservePlacementAndVisibility) {
  Create();
  if (HasFatalFailure() || IsSkipped()) {
    return;
  }
  Ref<iree_hal_executable_t> executable;
  IREE_ASSERT_OK(Load(artifact_, executable.out()));
  iree_hal_executable_global_t token;
  IREE_ASSERT_OK(iree_hal_executable_lookup_global_by_name(
      executable, IREE_SV("image_value"), &token));
  iree_hal_buffer_t* global = nullptr;
  IREE_ASSERT_OK(iree_hal_executable_global_buffer(executable, token, &global));
  iree_hal_memory_scope_t queue_scope;
  IREE_ASSERT_OK(iree_hal_device_group_resolve_memory_scope(
      group_, {IREE_HAL_MEMORY_SITE_QUEUE, iree_hal_queue_family(queues_[0])},
      &queue_scope));
  EXPECT_TRUE(iree_all_bits_set(
      iree_hal_buffer_query_atomic_operations(global, queue_scope)
          .device_scope_32,
      IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_ADD));
  iree_hal_executable_function_t function;
  IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
      executable, IREE_SV("image_increment"), &function));
  Ref<iree_hal_semaphore_t> timeline;
  CreateSemaphore(timeline.out());
  if (HasFatalFailure() || IsSkipped()) {
    return;
  }
  auto* semaphore = timeline.get();
  auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
  config.workgroup_size[0] = 32;
  config.workgroup_size[1] = config.workgroup_size[2] = 1;
  iree_hal_queue_dispatch_concurrency_params_t concurrency_params = {
      .workgroup_size = {32, 1, 1},
  };
  iree_hal_queue_dispatch_concurrency_t expected_concurrency;
  IREE_ASSERT_OK(iree_hal_queue_query_dispatch_concurrency(
      queues_[0], executable, function, concurrency_params,
      IREE_HAL_QUEUE_DISPATCH_CONCURRENCY_FLAG_NONE, &expected_concurrency));
  EXPECT_GT(expected_concurrency.scheduling_domain_count, 0u);
  EXPECT_GT(expected_concurrency.maximum_concurrent_workgroup_count_per_domain,
            0u);
  const auto binding = iree_hal_make_buffer_ref(global, 0, sizeof(uint32_t));
  const uint32_t increment = 9;
  EXPECT_NE(
      iree_hal_buffer_memory_type(global) & IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
      0u);
  const bool mapped =
      iree_hal_buffer_memory_type(global) & IREE_HAL_MEMORY_TYPE_HOST_VISIBLE;
  if (GetParam().staged) {
    EXPECT_FALSE(mapped);
  }
  const uint32_t values[] = {31, 47, 83, 109};
  uint64_t completed = 0;
  for (uint64_t i = 0; i < IREE_ARRAYSIZE(values); ++i) {
    auto* queue = queues_[i % GetParam().queue_count];
    if (mapped) {
      IREE_ASSERT_OK(
          iree_hal_buffer_map_write(global, 0, &values[i], sizeof(values[i])));
    } else {
      const iree_hal_transfer_region_t update_region = {
          .row_length = sizeof(values[i]),
          .row_count = 1,
          .slice_count = 1,
      };
      const iree_hal_transfer_operation_t update = {
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE,
          .update =
              {
                  .source_buffer = &values[i],
                  .target_buffer = global,
                  .region = &update_region,
              },
      };
      uint64_t ready = completed + 1;
      IREE_ASSERT_OK(iree_hal_queue_transfer(
          queue, {completed ? 1u : 0u, &semaphore, &completed},
          {1, &semaphore, &ready}, 1, &update, nullptr));
      completed = ready;
    }
    const iree_hal_atomic_rmw_params_t add = {
        .operand = 3,
        .flags = IREE_HAL_ATOMIC_FLAG_RELEASE,
        .width = IREE_HAL_ATOMIC_WIDTH_32,
        .operation = IREE_HAL_ATOMIC_RMW_OPERATION_ADD,
    };
    uint64_t updated = completed + 1;
    IREE_ASSERT_OK(iree_hal_queue_atomic_rmw(
        queue, {completed ? 1u : 0u, &semaphore, &completed},
        {1, &semaphore, &updated}, global, 0, add, nullptr));
    completed = updated;
    uint64_t after = completed + 1;
    IREE_ASSERT_OK(iree_hal_queue_dispatch(
        queue, {completed ? 1u : 0u, &semaphore, &completed},
        {1, &semaphore, &after}, executable, function, config,
        iree_make_const_byte_span(&increment, sizeof(increment)), {1, &binding},
        nullptr, IREE_HAL_DISPATCH_FLAG_NONE));
    uint32_t observed = 0;
    if (mapped) {
      IREE_ASSERT_OK(iree_hal_semaphore_wait(semaphore, after,
                                             iree_infinite_timeout(),
                                             IREE_ASYNC_WAIT_FLAG_NONE));
      IREE_ASSERT_OK(
          iree_hal_buffer_map_read(global, 0, &observed, sizeof(observed)));
      completed = after;
    } else {
      const iree_hal_transfer_region_t download_region = {
          .row_length = sizeof(observed),
          .row_count = 1,
          .slice_count = 1,
      };
      const iree_hal_transfer_operation_t download = {
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
          .download =
              {
                  .source_buffer = global,
                  .target = &observed,
                  .region = &download_region,
              },
      };
      completed = after + 1;
      IREE_ASSERT_OK(iree_hal_queue_transfer(queue, {1, &semaphore, &after},
                                             {1, &semaphore, &completed}, 1,
                                             &download, nullptr));
      IREE_ASSERT_OK(iree_hal_semaphore_wait(semaphore, completed,
                                             iree_infinite_timeout(),
                                             IREE_ASYNC_WAIT_FLAG_NONE));
    }
    EXPECT_EQ(observed, values[i] + 3 + increment);
    iree_hal_queue_dispatch_concurrency_t concurrency;
    IREE_ASSERT_OK(iree_hal_queue_query_dispatch_concurrency(
        queue, executable, function, concurrency_params,
        IREE_HAL_QUEUE_DISPATCH_CONCURRENCY_FLAG_NONE, &concurrency));
    EXPECT_EQ(concurrency.scheduling_domain_count,
              expected_concurrency.scheduling_domain_count);
    EXPECT_EQ(
        concurrency.maximum_concurrent_workgroup_count_per_domain,
        expected_concurrency.maximum_concurrent_workgroup_count_per_domain);
  }
  concurrency_params.dynamic_workgroup_local_memory = UINT32_MAX;
  iree_hal_queue_dispatch_concurrency_t concurrency;
  IREE_ASSERT_OK(iree_hal_queue_query_dispatch_concurrency(
      queues_[0], executable, function, concurrency_params,
      IREE_HAL_QUEUE_DISPATCH_CONCURRENCY_FLAG_NONE, &concurrency));
  EXPECT_EQ(concurrency.scheduling_domain_count,
            expected_concurrency.scheduling_domain_count);
  EXPECT_EQ(concurrency.maximum_concurrent_workgroup_count_per_domain, 0u);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_hal_queue_query_dispatch_concurrency(
          queues_[0], executable,
          iree_hal_executable_function_from_index(UINT32_MAX),
          concurrency_params, IREE_HAL_QUEUE_DISPATCH_CONCURRENCY_FLAG_NONE,
          &concurrency));
  EXPECT_EQ(concurrency.scheduling_domain_count,
            expected_concurrency.scheduling_domain_count);
  EXPECT_EQ(concurrency.maximum_concurrent_workgroup_count_per_domain, 0u);
}

TEST_P(GpuNativeDispatchTest, HostStagesPublishRepeatedMappedUpdates) {
  Create();
  if (HasFatalFailure() || IsSkipped()) {
    return;
  }
  const auto* family = iree_hal_queue_family(queues_[0]);
  const iree_hal_pool_family_access_t access = {
      .family = family,
      .usage = IREE_HAL_BUFFER_USAGE_STORAGE,
      .interfaces = UINT64_C(1) << IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS,
  };
  const iree_hal_pool_scope_t scope = {
      .family_count = 1,
      .families = &access,
      .host = {IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
               IREE_HAL_MAPPING_MODE_SCOPED},
  };
  iree_hal_slab_pool_options_t options;
  iree_hal_slab_pool_options_initialize(&options);
  Ref<iree_hal_pool_t> pool;
  IREE_ASSERT_OK(iree_hal_slab_pool_create(
      group_, scope, &options, iree_allocator_system(), pool.out()));
  Ref<iree_hal_buffer_t> output;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(4, 4),
      iree_infinite_timeout(), output.out()));
  Ref<iree_hal_executable_t> executable;
  IREE_ASSERT_OK(Load(artifact_, executable.out()));
  iree_hal_executable_function_t function;
  IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
      executable, IREE_SV("image_accumulate"), &function));
  const iree_hal_barrier_t acquire = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_HOST,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
  };
  const iree_hal_barrier_t release = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_HOST,
  };
  const iree_hal_barrier_list_t before = {1, &acquire};
  const iree_hal_barrier_list_t after = {1, &release};
  const iree_hal_queue_barriers_t barriers = {&before, &after};
  const auto binding = iree_hal_make_buffer_ref(output, 0, 4);
  uint32_t addend = 7;
  const auto constants = iree_make_const_byte_span(&addend, sizeof(addend));
  auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
  config.workgroup_size[0] = 32;
  config.workgroup_size[1] = config.workgroup_size[2] = 1;
  Ref<iree_hal_command_buffer_t> recording;
  IREE_ASSERT_OK(iree_hal_command_buffer_create(
      family, 0, IREE_HAL_COMMAND_CATEGORY_DISPATCH, 0, recording.out()));
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
  IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &acquire));
  IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
      recording, executable, function, config, constants, {1, &binding}, 0));
  IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &release));
  IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));

  Ref<iree_hal_semaphore_t> timeline;
  CreateSemaphore(timeline.out());
  ASSERT_FALSE(HasFatalFailure());
  auto* semaphore = timeline.get();
  uint64_t value = 0;
  for (bool recorded : {false, true}) {
    SCOPED_TRACE(recorded);
    for (uint32_t i = 0; i < 4; ++i) {
      SCOPED_TRACE(i);
      // Reuse warm payload caches across both producers; the map helpers own
      // CPU maintenance and the HOST stages own the corresponding GPU effects.
      uint32_t payload = 37u + i * 11;
      IREE_ASSERT_OK(
          iree_hal_buffer_map_write(output, 0, &payload, sizeof(payload)));
      ++value;
      if (recorded) {
        IREE_ASSERT_OK(iree_hal_queue_execute(
            queues_[0], {}, {1, &semaphore, &value}, recording,
            iree_hal_buffer_binding_table_empty(), 0));
      } else {
        IREE_ASSERT_OK(iree_hal_queue_dispatch(
            queues_[0], {}, {1, &semaphore, &value}, executable, function,
            config, constants, {1, &binding}, &barriers, 0));
      }
      IREE_ASSERT_OK(iree_hal_semaphore_wait(semaphore, value,
                                             iree_infinite_timeout(),
                                             IREE_ASYNC_WAIT_FLAG_NONE));
      IREE_ASSERT_OK(
          iree_hal_buffer_map_read(output, 0, &payload, sizeof(payload)));
      EXPECT_EQ(payload, 37u + i * 11 + addend);
    }
  }
}

TEST_P(GpuNativeDispatchTest, DirectDispatchThroughExplicitPoolAndSealedGroup) {
  constexpr uint32_t kThreads = 4;
  constexpr uint32_t kSteps = 256;
  const uint32_t queue_count = GetParam().queue_count;
  options_.queue.ring_byte_length = 4096;
  options_.queue.argument_capacity = 8;
  options_.queue.retirement_capacity = 8;
  Create();
  if (HasFatalFailure() || IsSkipped()) {
    return;
  }

  const auto* family = iree_hal_queue_family(queues_[0]);
  const iree_hal_pool_family_access_t access = {
      .family = family,
      .usage = IREE_HAL_BUFFER_USAGE_STORAGE,
      .interfaces = UINT64_C(1) << IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS,
  };
  const iree_hal_pool_scope_t scope = {
      .family_count = 1,
      .families = &access,
      .host =
          {
              .access = IREE_HAL_MEMORY_ACCESS_READ,
              .modes = IREE_HAL_MAPPING_MODE_SCOPED,
          },
  };
  iree_hal_slab_pool_options_t pool_options;
  iree_hal_slab_pool_options_initialize(&pool_options);
  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(iree_hal_slab_pool_create(group_, scope, &pool_options,
                                           iree_allocator_system(), &pool));
  iree_hal_buffer_t* output = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(kThreads * kSteps * 4, 4),
      iree_infinite_timeout(), &output));
  iree_hal_memory_scope_t program_scope;
  IREE_ASSERT_OK(iree_hal_device_group_resolve_memory_scope(
      group_, {IREE_HAL_MEMORY_SITE_PROGRAM, family}, &program_scope));
  iree_hal_buffer_native_binding_slot_t address_slot;
  IREE_ASSERT_OK(iree_hal_pool_resolve_binding(
      pool, program_scope, IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS,
      &address_slot));
  const uint64_t address =
      iree_hal_buffer_native_binding(output, address_slot).device_address;

  std::array<iree_hal_executable_t*, kThreads> executables = {};
  std::array<iree_hal_executable_function_t, kThreads> functions = {};
  std::array<iree_hal_semaphore_t*, kThreads> timelines = {};
  for (uint32_t t = 0; t < kThreads; ++t) {
    IREE_ASSERT_OK(Load(artifact_, &executables[t]));
    IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
        executables[t], IREE_SV("image_increment"), &functions[t]));
    CreateSemaphore(&timelines[t]);
  }
  // An idle caller can discover failure before creating any capture. It still
  // completes the rejected operation through its output timeline and leaves
  // later independent dispatches runnable. Executing this dispatch by mistake
  // would also change image_increment's global and corrupt the checks below.
  iree_hal_semaphore_t* failed_input = nullptr;
  iree_hal_semaphore_t* failed_output = nullptr;
  CreateSemaphore(&failed_input);
  CreateSemaphore(&failed_output);
  iree_hal_semaphore_fail(
      failed_input, iree_make_status(IREE_STATUS_ABORTED, "producer failed"));
  uint64_t failed_value = 1;
  uint32_t increment = 1;
  auto failed_binding = iree_hal_make_buffer_ref(output, 0, sizeof(uint32_t));
  auto failed_config = iree_hal_make_static_dispatch_config(1, 1, 1);
  failed_config.workgroup_size[0] = 32;
  failed_config.workgroup_size[1] = failed_config.workgroup_size[2] = 1;
  IREE_ASSERT_OK(iree_hal_queue_dispatch(
      queues_[0], {1, &failed_input, &failed_value},
      {1, &failed_output, &failed_value}, executables[0], functions[0],
      failed_config, iree_make_const_byte_span(&increment, sizeof(increment)),
      {1, &failed_binding}, nullptr, 0));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED,
                        iree_hal_semaphore_wait(failed_output, failed_value,
                                                iree_infinite_timeout(),
                                                IREE_ASYNC_WAIT_FLAG_NONE));
  iree_hal_semaphore_release(failed_output);
  iree_hal_semaphore_release(failed_input);
  std::array<std::thread, kThreads> threads;
  for (uint32_t t = 0; t < kThreads; ++t) {
    threads[t] = std::thread([&, t] {
      auto submit = [&](uint32_t i) {
        struct {
          // Caller-authored pointer to this invocation's output.
          uint64_t output;
          // Explicit scalar following the native pointer.
          uint32_t value;
        } arguments = {address + (t * kSteps + i) * 4, 1};
        uint64_t before = i, after = i + 1;
        auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
        config.workgroup_size[0] = 32;
        config.workgroup_size[1] = config.workgroup_size[2] = 1;
        auto binding =
            iree_hal_make_buffer_ref(output, (t * kSteps + i) * 4, 4);
        IREE_ASSERT_OK(iree_hal_queue_dispatch(
            queues_[i % queue_count], {i ? 1u : 0u, &timelines[t], &before},
            {1, &timelines[t], &after}, executables[t], functions[t], config,
            t & 1 ? iree_make_const_byte_span(&arguments, 12)
                  : iree_make_const_byte_span(&arguments.value, 4),
            t & 1 ? iree_hal_buffer_ref_list_empty()
                  : iree_hal_buffer_ref_list_t{1, &binding},
            nullptr,
            t & 1 ? IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS : 0));
        std::memset(&arguments, 0xCD, sizeof(arguments));
      };
      // A consumer cannot occupy the native FIFO until its producer has been
      // published, including when both operations target the same queue.
      for (uint32_t i = 0; i < kSteps; i += 2) {
        submit(i + 1);
        submit(i);
      }
      iree_hal_executable_release(executables[t]);
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  // Trim can overlap native execution and retirement without taking storage
  // away from publishers or peer queues retaining binary-signal readers.
  IREE_ASSERT_OK(iree_hal_device_trim(device_));
  for (auto* timeline : timelines) {
    IREE_ASSERT_OK(iree_hal_semaphore_wait(
        timeline, kSteps, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
    CompletedFrontier frontier;
    const uint8_t count = iree_async_semaphore_query_frontier(
        reinterpret_cast<iree_async_semaphore_t*>(timeline), 2,
        iree_async_fixed_frontier_as_frontier(&frontier));
    ASSERT_EQ(count, queue_count);
    for (uint8_t i = 0; i < count; ++i) {
      EXPECT_TRUE(iree_async_frontier_tracker_query_epoch(
          tracker_, frontier.entries[i].axis, frontier.entries[i].epoch));
    }
    iree_hal_semaphore_release(timeline);
  }
  std::array<uint32_t, kThreads * kSteps> values;
  IREE_ASSERT_OK(
      iree_hal_buffer_map_read(output, 0, values.data(), sizeof(values)));
  for (uint32_t t = 0; t < kThreads; ++t) {
    for (uint32_t i = 0; i < kSteps; ++i) {
      EXPECT_EQ(values[t * kSteps + i], 20 + i) << t << ":" << i;
    }
  }
  iree_hal_buffer_release(output);
  iree_hal_pool_release(pool);
}

constexpr iree_hal_barrier_t kIndirectAcquire = {
    .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
    .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS |
                         IREE_HAL_EXECUTION_STAGE_DISPATCH,
    .flags = IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE,
};
constexpr iree_hal_barrier_t kIndirectRelease = {
    .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS |
                         IREE_HAL_EXECUTION_STAGE_DISPATCH,
    .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
    .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
};

void GpuNativeDispatchTest::RunIndirect(bool recorded, bool repeated) {
  constexpr uint32_t kInvocations = 96;
  constexpr uint32_t kOutputLength = 64 * 8 * sizeof(uint32_t);
  constexpr uint32_t kMarker = 0xA3725901;
  const std::array<std::array<uint32_t, 3>, 6> shapes = {
      {{3, 2, 2}, {2, 1, 1}, {2, 3, 1}, {0, 2, 2}, {2, 0, 2}, {2, 2, 0}}};
  options_.queue.ring_byte_length = 4096;
  options_.queue.argument_capacity = 8;
  options_.queue.retirement_capacity = 4;
  Create();
  if (HasFatalFailure() || IsSkipped()) {
    return;
  }

  // Retag the native Z slot as a second X destination without changing
  // the ELF shape or the consumer's instructions. The shader reads the
  // original XYZ slots independently. The caller-owned ABI below deliberately
  // uses the original metadata and must preserve a different value in Z.
  std::string repeated_image;
  auto image_bytes = artifact_;
  if (repeated) {
    repeated_image.assign(reinterpret_cast<const char*>(artifact_.data),
                          artifact_.data_length);
    constexpr char kField[] = "hidden_block_count_z";
    size_t offset = repeated_image.find(kField);
    ASSERT_NE(offset, std::string::npos);
    while (offset != std::string::npos) {
      repeated_image[offset + sizeof(kField) - 2] = 'x';
      offset = repeated_image.find(kField, offset + sizeof(kField) - 1);
    }
    image_bytes =
        iree_make_const_byte_span(repeated_image.data(), repeated_image.size());
  }
  iree_hal_executable_t* executable = nullptr;
  IREE_ASSERT_OK(Load(image_bytes, &executable));
  Ref<iree_hal_executable_t> executable_owner(executable);
  iree_hal_executable_function_t producer, consumer;
  IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
      executable, IREE_SV("image_counts"), &producer));
  IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
      executable, IREE_SV("image_geometry"), &consumer));

  // This caller authors complete native ABI objects as a HIP frontend does.
  // Deliberately different hidden counts detect any unwanted runtime writes.
  iree_byte_span_t bytes = {nullptr, artifact_.data_length};
  IREE_ASSERT_OK(iree_allocator_malloc(iree_allocator_system(),
                                       bytes.data_length,
                                       reinterpret_cast<void**>(&bytes.data)));
  memcpy(bytes.data, artifact_.data, bytes.data_length);
  iree_byte_sequence_t* sequence = nullptr;
  iree_status_t status = iree_byte_sequence_create_from_span_move(
      &bytes, iree_allocator_system(), &sequence);
  iree_allocator_free(iree_allocator_system(), bytes.data);
  IREE_ASSERT_OK(status);
  iree_hal_amd_gpu_image_t image = {};
  status = iree_hal_amd_gpu_hsaco_image_initialize(
      sequence, iree_allocator_system(), &image);
  iree_byte_sequence_release(sequence);
  IREE_ASSERT_OK(status);
  iree_hal_amd_gpu_kernarg_layout_t* layout = nullptr;
  for (size_t i = 0; i < image.metadata.kernel_count; ++i) {
    const auto& metadata = image.metadata.kernels[i];
    if (iree_string_view_equal(metadata.reflection_name,
                               IREE_SV("image_geometry"))) {
      IREE_ASSERT_OK(iree_hal_amd_gpu_kernarg_layout_allocate(
          &metadata, iree_allocator_system(), &layout));
    }
  }
  ASSERT_NE(layout, nullptr);
  iree_hal_amd_gpu_image_deinitialize(&image);
  const uint64_t argument_stride =
      iree_align_uint64(layout->byte_length, layout->alignment);
  const auto* family = iree_hal_queue_family(queues_[0]);
  Ref<iree_hal_pool_t> pool;
  IREE_ASSERT_OK(CreateIndirectPool(pool.out()));
  std::array<Ref<iree_hal_buffer_t>, 3> buffer_owners;
  std::array<iree_hal_buffer_t*, 3> buffers = {};
  const std::array<uint64_t, 3> lengths = {kInvocations * 32,
                                           kInvocations * argument_stride,
                                           kInvocations * kOutputLength};
  for (size_t i = 0; i < buffers.size(); ++i) {
    IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
        pool, iree_hal_make_pool_reservation_request(lengths[i], 64),
        iree_infinite_timeout(), &buffers[i]));
    buffer_owners[i].reset(buffers[i]);
  }
  iree_hal_memory_scope_t program_scope;
  IREE_ASSERT_OK(iree_hal_device_group_resolve_memory_scope(
      group_, {IREE_HAL_MEMORY_SITE_PROGRAM, family}, &program_scope));
  iree_hal_buffer_native_binding_slot_t slot;
  IREE_ASSERT_OK(iree_hal_pool_resolve_binding(
      pool, program_scope, IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS, &slot));
  const uint64_t output_address =
      iree_hal_buffer_native_binding(buffers[2], slot).device_address;
  std::vector<uint32_t> control(kInvocations * 8, 0xCDCDCDCD);
  std::vector<uint8_t> native(lengths[1]);
  std::vector<uint32_t> output(lengths[2] / 4, 0);
  for (uint32_t i = 0; i < kInvocations; ++i) {
    const auto& shape = shapes[(i / 3) % shapes.size()];
    memcpy(control.data() + i * 8 + 4, shape.data(), 12);
    if (recorded && (i & 1)) {
      // Alternate rows populated on entry with rows that retain poison
      // until the recorded producer runs.
      memcpy(control.data() + i * 8, shape.data(), 12);
    }
    const uint64_t address = output_address + i * kOutputLength;
    const iree_hal_amd_gpu_kernarg_inputs_t inputs = {
        .block_count = {7, 9, 11},
        .group_size = {8, 2, 2},
        .grid_dimensions = 3,
    };
    iree_hal_amd_gpu_kernarg_layout_emplace(
        layout, &kMarker, &address, &inputs,
        native.data() + i * argument_stride);
  }
  iree_hal_amd_gpu_kernarg_layout_free(layout);
  IREE_ASSERT_OK(iree_hal_buffer_map_write(buffers[0], 0, control.data(),
                                           control.size() * sizeof(uint32_t)));
  IREE_ASSERT_OK(
      iree_hal_buffer_map_write(buffers[1], 0, native.data(), native.size()));
  IREE_ASSERT_OK(iree_hal_buffer_map_write(buffers[2], 0, output.data(),
                                           output.size() * sizeof(uint32_t)));
  iree_hal_semaphore_t* gate = nullptr;
  iree_hal_semaphore_t* done = nullptr;
  CreateSemaphore(&gate);
  CreateSemaphore(&done);
  const auto release_gate = +[](iree_hal_semaphore_t* semaphore) {
    iree_hal_semaphore_fail(semaphore,
                            iree_status_from_code(IREE_STATUS_ABORTED));
    iree_hal_semaphore_release(semaphore);
  };
  std::unique_ptr<iree_hal_semaphore_t, decltype(release_gate)> gate_owner(
      gate, release_gate);
  Ref<iree_hal_semaphore_t> done_owner(done);
  Ref<iree_hal_command_buffer_t> recording;
  const iree_hal_memory_barrier_t publish = {
      .source_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
      .target_scope = IREE_HAL_ACCESS_SCOPE_INDIRECT_COMMAND_READ,
  };
  const iree_hal_barrier_t produced_grid = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS,
      .memory_barrier_count = 1,
      .memory_barriers = &publish,
  };
  if (recorded) {
    IREE_ASSERT_OK(iree_hal_command_buffer_create(
        family, 0, IREE_HAL_COMMAND_CATEGORY_DISPATCH, 0, recording.out()));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
    IREE_ASSERT_OK(
        iree_hal_command_buffer_barrier(recording, &kIndirectAcquire));
  }
  uint64_t one = 1;
  for (uint32_t i = 0; i < kInvocations; ++i) {
    const uint32_t mode = i % 3;
    auto config = iree_hal_make_static_dispatch_config(UINT32_MAX, UINT32_MAX,
                                                       UINT32_MAX);
    config.workgroup_size[0] = 8;
    config.workgroup_size[1] = config.workgroup_size[2] = 2;
    config.workgroup_count_ref =
        iree_hal_make_buffer_ref(buffers[0], i * 32, 12);
    const auto binding =
        mode == 2 ? iree_hal_make_buffer_ref(buffers[1], i * argument_stride,
                                             argument_stride)
                  : iree_hal_make_buffer_ref(buffers[2], i * kOutputLength,
                                             kOutputLength);
    const struct {
      // Caller-owned explicit pointer; the output stays alive through all uses.
      uint64_t output;
      // Scalar following the native pointer, with no implicit host padding.
      uint32_t marker;
    } arguments = {output_address + i * kOutputLength, kMarker};
    const auto constants = mode == 0 ? iree_make_const_byte_span(&kMarker, 4)
                           : mode == 1
                               ? iree_make_const_byte_span(&arguments, 12)
                               : iree_const_byte_span_empty();
    const iree_hal_buffer_ref_list_t bindings =
        mode == 1 ? iree_hal_buffer_ref_list_empty()
                  : iree_hal_buffer_ref_list_t{1, &binding};
    const auto flags =
        IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS |
        (mode == 1 ? IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS : 0) |
        (mode == 2 ? IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS : 0);
    uint64_t before = 2 * i, produced = before + 1, consumed = before + 2;
    if (!recorded) {
      IREE_ASSERT_OK(iree_hal_queue_dispatch(
          queues_[i % GetParam().queue_count], {1, &done, &produced},
          {1, &done, &consumed}, executable, consumer, config, constants,
          bindings, nullptr, flags));
    }
    // Consumer-before-producer is legal even on the same HAL queue. Native
    // publication must wait for the edge without occupying its producer's FIFO.
    auto producer_config = iree_hal_make_static_dispatch_config(1, 1, 1);
    producer_config.workgroup_size[0] = 32;
    producer_config.workgroup_size[1] = producer_config.workgroup_size[2] = 1;
    const std::array<iree_hal_buffer_ref_t, 2> references = {
        config.workgroup_count_ref,
        iree_hal_make_buffer_ref(buffers[0], i * 32 + 16, 12)};
    if (recorded) {
      if (!(i & 1)) {
        IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
            recording, executable, producer, producer_config, {},
            {references.size(), references.data()}, 0));
        IREE_ASSERT_OK(
            iree_hal_command_buffer_barrier(recording, &produced_grid));
      }
      IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
          recording, executable, consumer, config, constants, bindings, flags));
    } else {
      IREE_ASSERT_OK(iree_hal_queue_dispatch(
          queues_[0], {1, i ? &done : &gate, i ? &before : &one},
          {1, &done, &produced}, executable, producer, producer_config, {},
          {references.size(), references.data()}, nullptr, 0));
    }
  }
  if (recorded) {
    uint64_t completed = 2 * kInvocations;
    IREE_ASSERT_OK(
        iree_hal_command_buffer_barrier(recording, &kIndirectRelease));
    IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));
    IREE_ASSERT_OK(iree_hal_queue_execute(
        queues_[GetParam().queue_count - 1], {1, &gate, &one},
        {1, &done, &completed}, recording, {}, 0));
    recording.reset();
  }
  executable_owner.reset();
  buffer_owners[0].reset();
  IREE_ASSERT_OK(iree_hal_semaphore_signal(gate, 1, nullptr));
  IREE_ASSERT_OK(iree_hal_semaphore_wait(done, 2 * kInvocations,
                                         iree_infinite_timeout(), 0));
  IREE_ASSERT_OK(iree_hal_buffer_map_read(buffers[2], 0, output.data(),
                                          output.size() * sizeof(uint32_t)));
  for (uint32_t i = 0; i < kInvocations; ++i) {
    const auto& shape = shapes[(i / 3) % shapes.size()];
    for (uint32_t z = 0; z < 4; ++z) {
      for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
          const bool active = x < shape[0] && y < shape[1] && z < shape[2];
          auto counts = i % 3 == 2 ? std::array<uint32_t, 3>{7, 9, 11} : shape;
          if (repeated && i % 3 != 2) {
            counts[2] = counts[0];
          }
          const std::array<uint32_t, 8> expected =
              active
                  ? std::array<uint32_t, 8>{counts[0], counts[1], counts[2], 8,
                                            2,         2,         kMarker,   3}
                  : std::array<uint32_t, 8>{};
          const size_t base = i * kOutputLength / 4 + (x + 4 * y + 16 * z) * 8;
          for (size_t field = 0; field < expected.size(); ++field) {
            EXPECT_EQ(output[base + field], expected[field])
                << i << ":" << x << ":" << y << ":" << z << ":" << field;
          }
        }
      }
    }
  }
  std::vector<uint8_t> actual_native(native.size());
  IREE_ASSERT_OK(iree_hal_buffer_map_read(buffers[1], 0, actual_native.data(),
                                          actual_native.size()));
  EXPECT_EQ(actual_native, native);
}

TEST_P(GpuNativeDispatchTest, DeviceCountsPublishArgumentsAndPacketBeforeUse) {
  RunIndirect(false);
}

TEST_P(GpuNativeDispatchTest,
       RecordedIndirectGridsCrossChunksWithDeviceCounts) {
  RunIndirect(true);
}

TEST_P(GpuNativeDispatchTest, ImmediateGridsWriteEveryHiddenDestination) {
  RunIndirect(/*recorded=*/false, /*repeated=*/true);
}

TEST_P(GpuNativeDispatchTest, RecordedGridsWriteEveryHiddenDestination) {
  RunIndirect(/*recorded=*/true, /*repeated=*/true);
}

// Hoisted grids span shader waves. With two slots the alias is hidden
// until submission. With fixed addresses only the contents change on replay.
void GpuNativeDispatchTest::RunPublishedGrids(bool fixed) {
  options_.queue.ring_byte_length = 16384;
  Create();
  if (HasFatalFailure() || IsSkipped()) {
    return;
  }
  Ref<iree_hal_executable_t> executable;
  IREE_ASSERT_OK(Load(artifact_, executable.out()));
  iree_hal_executable_function_t copy, geometry;
  IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
      executable, IREE_SV("image_counts"), &copy));
  IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
      executable, IREE_SV("image_geometry"), &geometry));

  const auto* family = iree_hal_queue_family(queues_[0]);
  Ref<iree_hal_pool_t> pool;
  IREE_ASSERT_OK(CreateIndirectPool(pool.out()));
  constexpr uint32_t kTargets = 80;
  constexpr uint32_t kRecordBytes = 64;  // Two eight-word group records.
  constexpr uint32_t kBytes = (1 + 1 + kTargets + 1) * kRecordBytes;
  Ref<iree_hal_buffer_t> storage;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(kBytes, 64),
      iree_infinite_timeout(), storage.out()));

  auto reference = [&](uint32_t slot, uint32_t offset, uint32_t length) {
    return fixed ? iree_hal_make_buffer_ref(storage, (slot ? 0 : 4) + offset,
                                            length)
                 : iree_hal_make_indirect_buffer_ref(slot, offset, length);
  };
  Ref<iree_hal_command_buffer_t> recording;
  const iree_hal_command_buffer_mode_t mode =
      fixed ? IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT
            : IREE_HAL_COMMAND_BUFFER_MODE_RETAIN_DISPATCH_METADATA;
  IREE_ASSERT_OK(iree_hal_command_buffer_create(
      family, mode, IREE_HAL_COMMAND_CATEGORY_DISPATCH, fixed ? 0 : 2,
      recording.out()));
  auto direct = iree_hal_make_static_dispatch_config(1, 1, 1);
  direct.workgroup_size[0] = 32;
  direct.workgroup_size[1] = direct.workgroup_size[2] = 1;
  auto indirect = direct;
  indirect.workgroup_count_ref = reference(0, 0, 12);
  auto copy_row = [&](uint32_t source, uint32_t target) {
    const iree_hal_buffer_ref_t refs[] = {reference(1, target, 12),
                                          reference(1, source, 12)};
    return iree_hal_command_buffer_dispatch(recording, executable, copy, direct,
                                            {}, {2, refs}, 0);
  };
  auto consume = [&](uint32_t index) {
    const auto output = reference(1, (1 + index) * kRecordBytes, kRecordBytes);
    return iree_hal_command_buffer_dispatch(
        recording, executable, geometry, indirect,
        iree_make_const_byte_span(&index, sizeof(index)), {1, &output},
        IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS);
  };
  constexpr auto kProcess = IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS;
  constexpr auto kDispatch = IREE_HAL_EXECUTION_STAGE_DISPATCH;
  constexpr auto kGrid = IREE_HAL_ACCESS_SCOPE_INDIRECT_COMMAND_READ;
  constexpr auto kWrite = IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE;
  auto edge =
      [&](iree_hal_execution_stage_t before, iree_hal_execution_stage_t after,
          iree_hal_access_scope_t source, iree_hal_access_scope_t target) {
        const iree_hal_memory_barrier_t memory = {source, target};
        const iree_hal_barrier_t barrier = {
            .source_stage_mask = before,
            .target_stage_mask = after,
            .memory_barrier_count = 1,
            .memory_barriers = &memory,
        };
        return iree_hal_command_buffer_barrier(recording, &barrier);
      };

  IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
  IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &kIndirectAcquire));
  IREE_ASSERT_OK(consume(0));  // Ready at entry.
  IREE_ASSERT_OK(edge(kProcess, kDispatch, kGrid, kWrite));
  IREE_ASSERT_OK(copy_row(16, 4));
  const iree_hal_buffer_barrier_t row = {kWrite, kGrid, reference(1, 4, 12),
                                         nullptr};
  const iree_hal_barrier_t publish = {
      .source_stage_mask = kDispatch,
      .target_stage_mask = kProcess,
      .buffer_barrier_count = 1,
      .buffer_barriers = &row,
  };
  IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &publish));
  IREE_ASSERT_OK(copy_row(32, 48));  // Direct work consumes the pending fence.
  for (uint32_t i = 0; i < kTargets; ++i) {
    if (i < 64) {
      IREE_ASSERT_OK(edge(kDispatch, kDispatch, kWrite,
                          IREE_HAL_ACCESS_SCOPE_DISPATCH_READ | kWrite));
    }
    IREE_ASSERT_OK(consume(1 + i));
  }
  // The last launches are unordered. Join before recycling their row and
  // publish its new contents with a visibility-only barrier.
  IREE_ASSERT_OK(edge(kProcess, kDispatch, kGrid, kWrite));
  IREE_ASSERT_OK(copy_row(32, 4));
  IREE_ASSERT_OK(edge(0, 0, kWrite, kGrid));
  IREE_ASSERT_OK(consume(1 + kTargets));
  IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &kIndirectRelease));
  IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));

  if (command_type() == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL) {
    const auto* program =
        iree_hal_amd_gpu_aql_command_buffer_program(recording);
    ASSERT_EQ(program->block_count, 1u);
    const auto& block = program->blocks[0];
    EXPECT_EQ(block.dispatches.count, kTargets + 5);
    // Three entry dispatches and a continuation. The entire reservation
    // adds only two continuations and one unordered join to the public work.
    EXPECT_EQ(block.entry_count, 4u);
    EXPECT_EQ(block.packet_count, block.dispatches.count + 3);
  }
  const iree_hal_buffer_binding_t bindings[] = {{storage, 4, 12},
                                                {storage, 0, kBytes}};
  const iree_hal_buffer_binding_table_t table = {fixed ? 0u : 2u, bindings};
  if (command_type() == AMDF_QUEUE_COMMAND_TYPE_GPU_PM4) {
    iree_hal_amd_gpu_command_binding_t captured[2];
    iree_hal_amd_gpu_pm4_command_invocation_t invocation;
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_command_invocation_initialize(
        recording, table, captured, 0, &invocation));
    const auto& program = *invocation.program;
    const auto* words = reinterpret_cast<const uint32_t*>(
        program.resident.contents.data + program.entry.offset);
    const auto* queue =
        reinterpret_cast<iree_hal_amd_gpu_pm4_queue_t*>(queues_[0]);
    std::vector<uint32_t> direct_groups;
    uint32_t targets = 0;
    uint32_t shader_joins = 0;
    for (uint32_t i = 0; i < program.entry.word_count;) {
      const uint32_t opcode = (words[i] >> 8) & 0xff;
      if (opcode == 0x15) {
        direct_groups.push_back(words[i + 1]);
      } else if (opcode == 0x16) {
        ++targets;
      } else if (opcode == 0x58 && targets >= 2 && targets <= kTargets) {
        ++shader_joins;
        EXPECT_EQ(words[i + 7], queue->options.barriers.shader);
      }
      i += ((words[i] >> 16) & 0x3fff) + 2;
    }
    // Entry writer, two copies, the shared writer, final copy and writer.
    EXPECT_EQ(direct_groups, (std::vector<uint32_t>{1, 1, 1, kTargets, 1, 1}));
    EXPECT_EQ(targets, kTargets + 2);
    EXPECT_EQ(shader_joins, 63u);
    EXPECT_EQ(program.dispatch_count, kTargets + 5);
    EXPECT_TRUE(program.writes_private_data);
    const auto* pool = iree_containerof(
        program.resident.pool, iree_hal_amd_gpu_pm4_program_pool_t, storage);
    EXPECT_EQ(program.invariant_fixups, fixed && !pool->chain);
    iree_hal_amd_gpu_pm4_command_invocation_deinitialize(&invocation);
  }
  iree_hal_semaphore_t* done = nullptr;
  CreateSemaphore(&done);
  Ref<iree_hal_semaphore_t> done_owner(done);
  uint64_t value = 0;
  for (uint32_t i = 0; i < 8; ++i) {
    std::vector<uint32_t> expected(kBytes / 4, 0xCDCDCDCD);
    // Fixed replay restores its entry grid at exit, allowing a sequence
    // of ordered submissions with no host wait between private rewrites.
    const uint32_t counts[] = {fixed ? (i + 2) % 3 : i % 3, (i + 1) % 3,
                               (i + 2) % 3};
    expected[1] = counts[0];
    expected[4] = counts[1];
    expected[8] = counts[2];
    expected[2] = expected[3] = expected[5] = expected[6] = expected[9] =
        expected[10] = 1;
    IREE_ASSERT_OK(
        iree_hal_buffer_map_write(storage, 0, expected.data(), kBytes));
    expected[1] = expected[12] = counts[2];
    expected[13] = expected[14] = 1;
    for (uint32_t n = 0; n < kTargets + 2; ++n) {
      const uint32_t count = counts[n == 0 ? 0 : n <= kTargets ? 1 : 2];
      for (uint32_t x = 0; x < count; ++x) {
        const uint32_t group[] = {count, 1, 1, 32, 1, 1, n, 3};
        memcpy(expected.data() + (1 + n) * kRecordBytes / 4 + 8 * x, group,
               sizeof(group));
      }
    }
    for (int replay = 0; replay < (fixed ? 4 : 1); ++replay) {
      uint64_t previous = value++;
      IREE_ASSERT_OK(iree_hal_queue_execute(
          queues_[i % GetParam().queue_count], {1, &done, &previous},
          {1, &done, &value}, recording, table, 0));
    }
    IREE_ASSERT_OK(
        iree_hal_semaphore_wait(done, value, iree_infinite_timeout(), 0));
    std::vector<uint32_t> actual(kBytes / 4);
    IREE_ASSERT_OK(iree_hal_buffer_map_read(storage, 0, actual.data(), kBytes));
    ASSERT_EQ(expected, actual) << "replay " << i;
  }
}

TEST_P(GpuNativeDispatchTest, PublishedGridsSurviveWavesAndAliasedOverwrites) {
  RunPublishedGrids(/*fixed=*/false);
}

TEST_P(GpuNativeDispatchTest, PublishedGridsRefreshAtFixedAddresses) {
  RunPublishedGrids(/*fixed=*/true);
}

TEST_P(GpuNativeDispatchTest,
       RecordedProgramsRetainBindingsAcrossChunksAndQueues) {
  options_.queue.ring_byte_length = 4096;
  options_.queue.argument_capacity = 8;
  options_.queue.retirement_capacity = 4;
  Create();
  if (HasFatalFailure() || IsSkipped()) {
    return;
  }
  const auto check_arguments = [&]() {
    for (uint32_t i = 0; i < GetParam().queue_count; ++i) {
      const auto* aql_queue =
          command_type() == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL
              ? reinterpret_cast<iree_hal_amd_gpu_aql_queue_t*>(queues_[i])
              : nullptr;
      const bool local =
          aql_queue &&
          (aql_queue->storage.capabilities &
           AMDF_USER_QUEUE_CAPABILITY_HOST_NON_TEMPORAL_PUBLICATION) != 0;
      const auto* storage =
          aql_queue
              ? aql_queue->producer.arguments
              : reinterpret_cast<iree_hal_amd_gpu_pm4_queue_t*>(queues_[i])
                    ->producer.arguments;
      ASSERT_NE(storage, nullptr);
      EXPECT_EQ(storage->memory.host_access, AMDF_MEMORY_MAP_FLAG_WRITE);
      EXPECT_EQ(storage->memory.info.memory_class,
                local ? AMDF_MEMORY_CLASS_LOCAL : AMDF_MEMORY_CLASS_SYSTEM);
      if (!local) {
        EXPECT_TRUE(storage->memory.host_properties &
                    IREE_HAL_HOST_MEMORY_PROPERTY_WRITE_BACK);
      }
      amdf_memory_access_info_t info = {
          .type = AMDF_STRUCTURE_TYPE_MEMORY_ACCESS_INFO,
          .structure_size = sizeof(info),
      };
      ASSERT_EQ(fabric_->api->memory_query_access_info(storage->memory.handle,
                                                       0, &info),
                AMDF_STATUS_OK);
      EXPECT_EQ(info.access,
                AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE);
      EXPECT_FALSE(info.flags & AMDF_MEMORY_FLAG_DEVICE_UNCACHED);
      if (!local) {
        EXPECT_TRUE(info.flags & AMDF_MEMORY_FLAG_HOST_COHERENT);
      } else {
        EXPECT_TRUE(storage->memory.info.flags & AMDF_MEMORY_FLAG_DEVICE_LOCAL);
        EXPECT_TRUE(aql_queue->producer.argument_streaming);
      }
    }
  };
  check_arguments();
  const auto* family = iree_hal_queue_family(queues_[0]);
  const iree_hal_pool_family_access_t access = {
      .family = family,
      .usage = IREE_HAL_BUFFER_USAGE_STORAGE,
      .interfaces = UINT64_C(1) << IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS,
  };
  const iree_hal_pool_scope_t scope = {
      .family_count = 1,
      .families = &access,
      .host =
          {
              .access =
                  IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
              .modes = IREE_HAL_MAPPING_MODE_SCOPED,
          },
  };
  iree_hal_slab_pool_options_t options;
  iree_hal_slab_pool_options_initialize(&options);
  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(iree_hal_slab_pool_create(group_, scope, &options,
                                           iree_allocator_system(), &pool));
  Ref<iree_hal_pool_t> pool_owner(pool);
  constexpr uint32_t kInvocations = 16;
  iree_hal_buffer_t* output = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(kInvocations * 4, 4),
      iree_infinite_timeout(), &output));
  Ref<iree_hal_buffer_t> output_owner(output);
  iree_hal_executable_t* executable = nullptr;
  IREE_ASSERT_OK(Load(artifact_, &executable));
  Ref<iree_hal_executable_t> executable_owner(executable);
  iree_hal_executable_function_t function;
  IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
      executable, IREE_SV("image_accumulate"), &function));
  iree_hal_semaphore_t* gate = nullptr;
  CreateSemaphore(&gate);
  const auto release_gate = +[](iree_hal_semaphore_t* semaphore) {
    iree_hal_semaphore_fail(semaphore,
                            iree_status_from_code(IREE_STATUS_ABORTED));
    iree_hal_semaphore_release(semaphore);
  };
  std::unique_ptr<iree_hal_semaphore_t, decltype(release_gate)> gate_owner(
      gate, release_gate);
  std::vector<Ref<iree_hal_semaphore_t>> done_owners;
  std::array<iree_hal_semaphore_t*, kInvocations> done = {};
  for (auto& semaphore : done) {
    CreateSemaphore(&semaphore);
    done_owners.emplace_back(semaphore);
  }
  const iree_hal_barrier_t acquire = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_HOST,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .flags = IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE,
  };
  const iree_hal_memory_barrier_t dispatch_memory = {
      IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
      IREE_HAL_ACCESS_SCOPE_DISPATCH_READ |
          IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
  };
  const iree_hal_barrier_t dependency = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .memory_barrier_count = 1,
      .memory_barriers = &dispatch_memory,
  };
  const iree_hal_barrier_t release = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
      .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
  };
  auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
  config.workgroup_size[0] = 32;
  config.workgroup_size[1] = config.workgroup_size[2] = 1;
  // Small and multi-wrap recordings share exactly the same public lifecycle.
  // Repeated invocations contend for instances on two FIFOs, then idle trim
  // drops spare instances before the next epoch reuses the immutable program.
  for (uint32_t count : {1u, 6u, 7u, 16u, 32u, 33u, 97u}) {
    SCOPED_TRACE(count);
    iree_hal_command_buffer_t* recording = nullptr;
    IREE_ASSERT_OK(iree_hal_command_buffer_create(
        family, 0, IREE_HAL_COMMAND_CATEGORY_DISPATCH, 3, &recording));
    Ref<iree_hal_command_buffer_t> recording_owner(recording);
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
    const auto binding = iree_hal_make_indirect_buffer_ref(2, 0, 4);
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &acquire));
    for (uint32_t i = 0; i < count; ++i) {
      if (i) {
        IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &dependency));
      }
      uint32_t value = i + 1;
      IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
          recording, executable, function, config,
          iree_make_const_byte_span(&value, 4), {1, &binding}, 0));
    }
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &release));
    IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));
    if (command_type() == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL) {
      auto* program = iree_hal_amd_gpu_aql_command_buffer_program(recording);
      ASSERT_NE(program->host_template, nullptr);
      EXPECT_EQ(program->resident.pool, nullptr);
      const iree_hal_amd_gpu_aql_function_t* native_function = nullptr;
      IREE_ASSERT_OK(iree_hal_amd_gpu_executable_lookup_aql_for_queue(
          executable, function, 0, &native_function));
      const auto* layout = native_function->base.kernarg;
      const uint64_t expected_bytes =
          (program->blocks[0].packet_count - 1) *
              iree_align_uint64(layout->byte_length, layout->alignment) +
          layout->byte_length;
      // Packet preparation and dense CPU fixup values consume no GPU bytes.
      const iree_hal_amd_gpu_aql_command_invocation_t invocation = {
          .program = program,
      };
      EXPECT_EQ(iree_hal_amd_gpu_aql_execute_argument_length(&invocation),
                expected_bytes);
      EXPECT_EQ(program->host_template->data_offset, count * 64u);
      uint32_t dispatch_index = 0;
      for (uint32_t i = 0; i < program->block_count; ++i) {
        const auto& block = program->blocks[i];
        const auto* packets =
            reinterpret_cast<const iree_hal_amd_gpu_aql_packet_t*>(
                reinterpret_cast<const uint8_t*>(program->host_template + 1) +
                block.offset);
        for (uint32_t j = 0; j < block.packet_count; ++j, ++dispatch_index) {
          const uint32_t acquire_scope =
              j == 0 ? IREE_HAL_AMD_GPU_AQL_HEADER_ACQUIRE_SYSTEM
                     : IREE_HAL_AMD_GPU_AQL_HEADER_ACQUIRE_AGENT;
          const uint32_t release_scope =
              dispatch_index + 1 == count
                  ? IREE_HAL_AMD_GPU_AQL_HEADER_RELEASE_SYSTEM
                  : IREE_HAL_AMD_GPU_AQL_HEADER_RELEASE_AGENT;
          EXPECT_EQ(packets[j].words[0] & 0xFFFFu,
                    IREE_HAL_AMD_GPU_AQL_HEADER_DISPATCH |
                        IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED | acquire_scope |
                        release_scope);
        }
      }
      EXPECT_EQ(dispatch_index, count);
    }
    for (uint64_t epoch = 1; epoch <= 2; ++epoch) {
      std::array<uint32_t, kInvocations> initial;
      initial.fill(7);
      IREE_ASSERT_OK(iree_hal_buffer_map_write(output, 0, initial.data(),
                                               sizeof(initial)));
      uint64_t gate_value = count * 2 + epoch;
      for (uint32_t i = 0; i < kInvocations; ++i) {
        std::array<iree_hal_buffer_binding_t, 3> table = {};
        table[2] = {.buffer = output, .offset = i * 4, .length = 4};
        IREE_ASSERT_OK(iree_hal_queue_execute(
            queues_[i % GetParam().queue_count], {1, &gate, &gate_value},
            {1, &done[i], &gate_value}, recording, {table.size(), table.data()},
            0));
        table.fill({});
      }
      if (epoch == 2) {
        recording_owner.reset();
      }
      IREE_ASSERT_OK(iree_hal_semaphore_signal(gate, gate_value, nullptr));
      for (auto semaphore : done) {
        IREE_ASSERT_OK(iree_hal_semaphore_wait(semaphore, gate_value,
                                               iree_infinite_timeout(),
                                               IREE_ASYNC_WAIT_FLAG_NONE));
      }
      std::array<uint32_t, kInvocations> actual = {};
      IREE_ASSERT_OK(
          iree_hal_buffer_map_read(output, 0, actual.data(), sizeof(actual)));
      for (auto value : actual) {
        EXPECT_EQ(value, 7 + count * (count + 1) / 2);
      }
      IREE_ASSERT_OK(iree_hal_device_trim(device_));
      // The eight-byte initial capacity forces real native argument growth.
      check_arguments();
    }
    recording_owner.reset();
  }
  // Capture retains both the command buffer and its executable after the
  // caller releases them while the first dependency is still unavailable.
  iree_hal_command_buffer_t* recording = nullptr;
  IREE_ASSERT_OK(iree_hal_command_buffer_create(
      family, 0, IREE_HAL_COMMAND_CATEGORY_DISPATCH, 2, &recording));
  Ref<iree_hal_command_buffer_t> recording_owner(recording);
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
  IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &acquire));
  // Independent producers may overlap. Their release cannot be folded into
  // either dispatch, so the dependency must join the complete cohort.
  for (uint32_t i = 0; i < 2; ++i) {
    auto binding = iree_hal_make_indirect_buffer_ref(i, 0, 4);
    uint32_t value = i + 1;
    IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
        recording, executable, function, config,
        iree_make_const_byte_span(&value, 4), {1, &binding}, 0));
  }
  IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &dependency));
  auto binding = iree_hal_make_indirect_buffer_ref(0, 0, 4);
  uint32_t value = 11;
  IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
      recording, executable, function, config,
      iree_make_const_byte_span(&value, 4), {1, &binding}, 0));
  IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &release));
  IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));
  if (command_type() == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL) {
    const auto* program =
        iree_hal_amd_gpu_aql_command_buffer_program(recording);
    ASSERT_EQ(program->block_count, 1u);
    EXPECT_EQ(program->blocks[0].packet_count, 4u);
    const auto* packets =
        reinterpret_cast<const iree_hal_amd_gpu_aql_packet_t*>(
            (program->host_template
                 ? reinterpret_cast<const uint8_t*>(program->host_template + 1)
                 : program->resident.contents.data) +
            program->blocks[0].offset);
    const uint32_t expected[] = {
        IREE_HAL_AMD_GPU_AQL_HEADER_DISPATCH |
            IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED |
            IREE_HAL_AMD_GPU_AQL_HEADER_ACQUIRE_SYSTEM,
        IREE_HAL_AMD_GPU_AQL_HEADER_DISPATCH,
        IREE_HAL_AMD_GPU_AQL_HEADER_BARRIER_AND |
            IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED |
            IREE_HAL_AMD_GPU_AQL_HEADER_ACQUIRE_AGENT |
            IREE_HAL_AMD_GPU_AQL_HEADER_RELEASE_AGENT,
        IREE_HAL_AMD_GPU_AQL_HEADER_DISPATCH |
            IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED |
            IREE_HAL_AMD_GPU_AQL_HEADER_RELEASE_SYSTEM,
    };
    for (uint32_t i = 0; i < IREE_ARRAYSIZE(expected); ++i) {
      EXPECT_EQ(packets[i].words[0] & 0xFFFFu, expected[i]);
    }
  }
  uint64_t final_value = 1000;
  const iree_hal_buffer_binding_t table[] = {
      {.buffer = output, .offset = 0, .length = 4},
      {.buffer = output, .offset = 4, .length = 4},
  };
  IREE_ASSERT_OK(iree_hal_queue_execute(queues_[0], {1, &gate, &final_value},
                                        {1, &done[0], &final_value}, recording,
                                        {IREE_ARRAYSIZE(table), table}, 0));
  recording_owner.reset();
  executable_owner.reset();
  IREE_ASSERT_OK(iree_hal_semaphore_signal(gate, final_value, nullptr));
  IREE_ASSERT_OK(iree_hal_semaphore_wait(done[0], final_value,
                                         iree_infinite_timeout(),
                                         IREE_ASYNC_WAIT_FLAG_NONE));
  uint32_t actual[2] = {};
  IREE_ASSERT_OK(iree_hal_buffer_map_read(output, 0, actual, sizeof(actual)));
  EXPECT_EQ(actual[0], 7u + 97u * 98u / 2 + 12u);
  EXPECT_EQ(actual[1], 7u + 97u * 98u / 2 + 2u);
}

void GpuNativeDispatchTest::RunControlOrdering(ControlKind kind,
                                               iree_hal_atomic_width_t width,
                                               iree_hal_atomic_flags_t flags) {
  options_.queue.argument_capacity = 8;
  Create();
  if (HasFatalFailure() || IsSkipped()) {
    return;
  }
  const auto* family = iree_hal_queue_family(queues_[0]);
  iree_hal_atomic_operation_flags_t operation =
      IREE_HAL_ATOMIC_OPERATION_FLAG_NONE;
  switch (kind) {
    case ControlKind::kTimestamp:
      break;
    case ControlKind::kWait:
      operation = IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT;
      break;
    case ControlKind::kStore:
      operation = IREE_HAL_ATOMIC_OPERATION_FLAG_STORE;
      break;
    case ControlKind::kRmw:
      operation = IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_ADD;
      break;
  }
  const bool zero_compute = (flags & IREE_HAL_ATOMIC_FLAG_ZERO_COMPUTE) != 0;
  const iree_hal_atomic_operation_capabilities_t operations = {
      .device_scope_32 = width == IREE_HAL_ATOMIC_WIDTH_32 ? operation : 0,
      .device_scope_64 = width == IREE_HAL_ATOMIC_WIDTH_64 ? operation : 0,
  };
  const iree_hal_pool_family_access_t access = {
      .family = family,
      .usage = IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_TRANSFER,
      .atomics =
          {
              .queue = operations,
              .queue_zero_compute =
                  zero_compute ? operations : decltype(operations){},
          },
  };
  const iree_hal_pool_scope_t scope = {
      .family_count = 1,
      .families = &access,
  };
  iree_hal_slab_pool_options_t options;
  iree_hal_slab_pool_options_initialize(&options);
  Ref<iree_hal_pool_t> pool;
  iree_status_t status = iree_hal_slab_pool_create(
      group_, scope, &options, iree_allocator_system(), pool.out());
  if (kind != ControlKind::kTimestamp && iree_status_is_unavailable(status)) {
    iree_status_ignore(status);
    GTEST_SKIP() << "No memory route supports this atomic operation and width";
  }
  IREE_ASSERT_OK(status);
  Ref<iree_hal_buffer_t> output;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(32, 8),
      iree_infinite_timeout(), output.out()));
  Ref<iree_hal_executable_t> executable;
  IREE_ASSERT_OK(Load(artifact_, executable.out()));
  iree_hal_executable_function_t function;
  IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
      executable, IREE_SV("image_accumulate"), &function));
  Ref<iree_hal_semaphore_t> done;
  CreateSemaphore(done.out());
  auto* done_handle = done.get();
  uint64_t completion = 0;
  auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
  config.workgroup_size[0] = 32;
  config.workgroup_size[1] = config.workgroup_size[2] = 1;
  const auto shader_target = iree_hal_make_indirect_buffer_ref(0, 0, 4);
  constexpr uint64_t kGuard = UINT64_C(0xA5A5A5A5A5A5A5A5);
  const std::array<uint64_t, 4> initial = {kGuard, kGuard, kGuard, kGuard};
  const iree_hal_barrier_t release = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
      .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
  };
  const uint64_t mask =
      width == IREE_HAL_ATOMIC_WIDTH_64 ? UINT64_MAX : UINT32_MAX;
  const auto target = iree_hal_make_indirect_buffer_ref(0, 8, width / 8);
  enum class Position { kFirst, kBeforeDispatch, kConcurrent, kOrdered };
  for (auto position : {Position::kFirst, Position::kBeforeDispatch,
                        Position::kConcurrent, Position::kOrdered}) {
    SCOPED_TRACE(static_cast<int>(position));
    const bool dispatch = position != Position::kFirst;
    const bool before_dispatch = position == Position::kBeforeDispatch;
    const bool ordered = position == Position::kOrdered;
    Ref<iree_hal_command_buffer_t> recording;
    IREE_ASSERT_OK(iree_hal_command_buffer_create(
        family, 0,
        IREE_HAL_COMMAND_CATEGORY_ATOMIC | IREE_HAL_COMMAND_CATEGORY_DISPATCH |
            IREE_HAL_COMMAND_CATEGORY_TRANSFER,
        1, recording.out()));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
    const auto record_dispatch = [&]() {
      const uint32_t increment = 1;
      return iree_hal_command_buffer_dispatch(
          recording, executable, function, config,
          iree_make_const_byte_span(&increment, 4), {1, &shader_target}, 0);
    };
    if (dispatch && !before_dispatch) {
      IREE_ASSERT_OK(record_dispatch());
    }
    const iree_hal_execution_stage_t source =
        ordered ? IREE_HAL_EXECUTION_STAGE_DISPATCH : 0;
    uint64_t expected = kGuard;
    if (kind == ControlKind::kTimestamp) {
      IREE_ASSERT_OK(
          iree_hal_command_buffer_timestamp(recording, source, 0, target, 0));
    } else if (kind == ControlKind::kWait) {
      const iree_hal_atomic_wait_params_t params = {
          .value = kGuard & mask,
          .mask = mask,
          .flags = flags,
          .width = width,
          .condition = IREE_HAL_ATOMIC_WAIT_CONDITION_EQUAL,
      };
      IREE_ASSERT_OK(iree_hal_command_buffer_atomic_wait(recording, source, 0,
                                                         target, params));
    } else if (kind == ControlKind::kStore) {
      const iree_hal_atomic_store_params_t params = {
          .value = 7,
          .flags = flags,
          .width = width,
      };
      IREE_ASSERT_OK(iree_hal_command_buffer_atomic_store(recording, source, 0,
                                                          target, params));
      expected = (kGuard & ~mask) | 7;
    } else {
      const iree_hal_atomic_rmw_params_t params = {
          .operand = 1,
          .flags = flags,
          .width = width,
          .operation = IREE_HAL_ATOMIC_RMW_OPERATION_ADD,
      };
      IREE_ASSERT_OK(iree_hal_command_buffer_atomic_rmw(recording, source, 0,
                                                        target, params));
      expected = kGuard + 1;
    }
    if (before_dispatch) {
      IREE_ASSERT_OK(record_dispatch());
    }
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &release));
    IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));
    if (command_type() == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL) {
      const auto* program =
          iree_hal_amd_gpu_aql_command_buffer_program(recording);
      ASSERT_EQ(program->block_count, 1u);
      const bool timestamp = kind == ControlKind::kTimestamp;
      const bool shader = !timestamp && !zero_compute;
      // CPU-prepared native commands use retirement-owned command storage;
      // only actual dispatch/helper ABI occupies the kernarg range.
      ASSERT_NE(program->host_template, nullptr);
      EXPECT_EQ(program->host_template->command_data_offset <
                    program->host_template->byte_length,
                !shader);
      const bool standalone_release = dispatch && !ordered;
      EXPECT_EQ(program->blocks[0].packet_count,
                1u + dispatch + standalone_release);
      const auto* packets =
          reinterpret_cast<const iree_hal_amd_gpu_aql_packet_t*>(
              program->host_template
                  ? reinterpret_cast<const uint8_t*>(program->host_template + 1)
                  : program->resident.contents.data);
      if (dispatch) {
        EXPECT_EQ(packets[before_dispatch].words[0] & 0xFFFFu,
                  IREE_HAL_AMD_GPU_AQL_HEADER_DISPATCH);
      }
      EXPECT_EQ(packets[dispatch && !before_dispatch].words[0],
                (1u << 16) |
                    (shader ? IREE_HAL_AMD_GPU_AQL_HEADER_DISPATCH : 0) |
                    (ordered ? IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED : 0) |
                    (standalone_release
                         ? 0
                         : IREE_HAL_AMD_GPU_AQL_HEADER_RELEASE_SYSTEM));
      if (timestamp && before_dispatch) {
        // Work separates capture from delivery, so the write drain has its
        // own carrier at the authored publication boundary.
        EXPECT_EQ(packets[2].words[0],
                  (1u << 16) | IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED |
                      IREE_HAL_AMD_GPU_AQL_HEADER_RELEASE_SYSTEM);
      } else if (standalone_release) {
        EXPECT_EQ(packets[2].words[0],
                  IREE_HAL_AMD_GPU_AQL_HEADER_BARRIER_AND |
                      IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED |
                      IREE_HAL_AMD_GPU_AQL_HEADER_RELEASE_SYSTEM);
      }
    }
    const iree_hal_buffer_binding_t binding = {output, 0, 32};
    uint64_t initialized = ++completion;
    IREE_ASSERT_OK(iree_hal_queue_update_linear(
        queues_[0], {}, {1, &done_handle, &initialized}, initial.data(), 0,
        output, 0, sizeof(initial), nullptr, 0));
    uint64_t executed = ++completion;
    IREE_ASSERT_OK(iree_hal_queue_execute(
        queues_[0], {1, &done_handle, &initialized},
        {1, &done_handle, &executed}, recording, {1, &binding}, 0));
    std::array<uint64_t, 4> actual = {};
    ++completion;
    IREE_ASSERT_OK(iree_hal_queue_download_linear(
        queues_[0], {1, &done_handle, &executed},
        {1, &done_handle, &completion}, output, 0, actual.data(),
        sizeof(actual), nullptr));
    IREE_ASSERT_OK(
        iree_hal_semaphore_wait(done, completion, iree_infinite_timeout(), 0));
    // User and control writes are disjoint within one cache line. No padding
    // or payload dependency is required between concurrent siblings.
    EXPECT_EQ(actual[0], kGuard + dispatch);
    if (kind == ControlKind::kTimestamp) {
      EXPECT_NE(actual[1], kGuard);
    } else {
      EXPECT_EQ(actual[1], expected);
    }
    EXPECT_EQ(actual[2], kGuard);
    EXPECT_EQ(actual[3], kGuard);
  }
}

// Each emitter shares the same ordering contract, but its memory requirements
// are independent. An unavailable atomic width or operation must not suppress
// timestamp coverage or the other supported operations.
TEST_P(GpuNativeDispatchTest,
       TimestampOrderingPreservesIndependentShaderWrites) {
  RunControlOrdering(ControlKind::kTimestamp, IREE_HAL_ATOMIC_WIDTH_64);
}

TEST_P(GpuNativeDispatchTest, Wait32OrderingPreservesIndependentShaderWrites) {
  RunControlOrdering(ControlKind::kWait, IREE_HAL_ATOMIC_WIDTH_32);
}

TEST_P(GpuNativeDispatchTest, Wait64OrderingPreservesIndependentShaderWrites) {
  RunControlOrdering(ControlKind::kWait, IREE_HAL_ATOMIC_WIDTH_64);
}

TEST_P(GpuNativeDispatchTest, Store32OrderingPreservesIndependentShaderWrites) {
  RunControlOrdering(ControlKind::kStore, IREE_HAL_ATOMIC_WIDTH_32);
}

TEST_P(GpuNativeDispatchTest, Store64OrderingPreservesIndependentShaderWrites) {
  RunControlOrdering(ControlKind::kStore, IREE_HAL_ATOMIC_WIDTH_64);
}

TEST_P(GpuNativeDispatchTest, Rmw32OrderingPreservesIndependentShaderWrites) {
  RunControlOrdering(ControlKind::kRmw, IREE_HAL_ATOMIC_WIDTH_32);
}

TEST_P(GpuNativeDispatchTest, Rmw64OrderingPreservesIndependentShaderWrites) {
  RunControlOrdering(ControlKind::kRmw, IREE_HAL_ATOMIC_WIDTH_64);
}

TEST_P(GpuNativeDispatchTest,
       ZeroComputeWait32OrderingPreservesIndependentShaderWrites) {
  RunControlOrdering(ControlKind::kWait, IREE_HAL_ATOMIC_WIDTH_32,
                     IREE_HAL_ATOMIC_FLAG_ZERO_COMPUTE);
}

TEST_P(GpuNativeDispatchTest,
       ZeroComputeWait64OrderingPreservesIndependentShaderWrites) {
  RunControlOrdering(ControlKind::kWait, IREE_HAL_ATOMIC_WIDTH_64,
                     IREE_HAL_ATOMIC_FLAG_ZERO_COMPUTE);
}

TEST_P(GpuNativeDispatchTest,
       ZeroComputeStore32OrderingPreservesIndependentShaderWrites) {
  RunControlOrdering(ControlKind::kStore, IREE_HAL_ATOMIC_WIDTH_32,
                     IREE_HAL_ATOMIC_FLAG_ZERO_COMPUTE);
}

TEST_P(GpuNativeDispatchTest,
       ZeroComputeStore64OrderingPreservesIndependentShaderWrites) {
  RunControlOrdering(ControlKind::kStore, IREE_HAL_ATOMIC_WIDTH_64,
                     IREE_HAL_ATOMIC_FLAG_ZERO_COMPUTE);
}

TEST_P(GpuNativeDispatchTest,
       ZeroComputeRmw32OrderingPreservesIndependentShaderWrites) {
  RunControlOrdering(ControlKind::kRmw, IREE_HAL_ATOMIC_WIDTH_32,
                     IREE_HAL_ATOMIC_FLAG_ZERO_COMPUTE);
}

TEST_P(GpuNativeDispatchTest,
       ZeroComputeRmw64OrderingPreservesIndependentShaderWrites) {
  RunControlOrdering(ControlKind::kRmw, IREE_HAL_ATOMIC_WIDTH_64,
                     IREE_HAL_ATOMIC_FLAG_ZERO_COMPUTE);
}

TEST_P(GpuNativeDispatchTest, FlushPublishesRunsBeforePredecessorRetirement) {
  if (command_type() != AMDF_QUEUE_COMMAND_TYPE_GPU_AQL) {
    GTEST_SKIP() << "AQL finite publication runs";
  }
  Create();
  if (HasFatalFailure() || IsSkipped()) {
    return;
  }
  const auto* family = iree_hal_queue_family(queues_[0]);
  const iree_hal_pool_family_access_t access = {
      .family = family,
      .usage = IREE_HAL_BUFFER_USAGE_STORAGE,
  };
  const iree_hal_pool_scope_t scope = {
      .family_count = 1,
      .families = &access,
      .host = {IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
               IREE_HAL_MAPPING_MODE_SCOPED},
  };
  iree_hal_slab_pool_options_t options;
  iree_hal_slab_pool_options_initialize(&options);
  Ref<iree_hal_pool_t> pool;
  IREE_ASSERT_OK(iree_hal_slab_pool_create(
      group_, scope, &options, iree_allocator_system(), pool.out()));
  Ref<iree_hal_buffer_t> output;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(4, 4),
      iree_infinite_timeout(), output.out()));
  uint32_t expected = 7;
  IREE_ASSERT_OK(iree_hal_buffer_map_write(output, 0, &expected, 4));
  Ref<iree_hal_executable_t> executable;
  IREE_ASSERT_OK(Load(artifact_, executable.out()));
  iree_hal_executable_function_t function;
  IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
      executable, IREE_SV("image_accumulate"), &function));
  Ref<iree_hal_semaphore_t> predecessor, done;
  CreateSemaphore(predecessor.out());
  CreateSemaphore(done.out());
  ASSERT_FALSE(HasFatalFailure());
  auto* predecessor_handle = predecessor.get();
  auto* done_handle = done.get();
  auto* queue = reinterpret_cast<iree_hal_amd_gpu_aql_queue_t*>(queues_[0]);
  auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
  config.workgroup_size[0] = 32;
  config.workgroup_size[1] = config.workgroup_size[2] = 1;
  const auto binding = iree_hal_make_buffer_ref(output, 0, 4);
  const iree_hal_barrier_t acquire = {
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .flags = IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE,
  };
  const iree_hal_barrier_t release = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
  };
  const iree_hal_barrier_list_t before = {1, &acquire};
  const iree_hal_barrier_list_t after = {1, &release};
  const iree_hal_queue_barriers_t barriers = {&before, &after};
  uint64_t completed = 0;
  for (uint32_t caller_count : {1u, 4u}) {
    SCOPED_TRACE(caller_count);
    uint64_t predecessor_value = caller_count;
    iree::hal::amd::gpu::cts::CompletionPause pause{
        reinterpret_cast<iree_async_semaphore_t*>(predecessor_handle)};
    IREE_ASSERT_OK(pause.Arm(predecessor_value));
    IREE_ASSERT_OK(iree_hal_queue_barrier(
        queues_[0], {}, {1, &predecessor_handle, &predecessor_value}, nullptr,
        IREE_HAL_QUEUE_BARRIER_FLAG_NONE));
    pause.entered.acquire();
    // The native predecessor is complete, but its callback still owns host
    // retirement. The two later dispatches therefore share an open run that
    // the oldest-run progress rule cannot seal on its own.
    for (uint32_t increment : {1u, 2u}) {
      uint64_t previous = completed;
      ++completed;
      IREE_ASSERT_OK(iree_hal_queue_dispatch(
          queues_[0],
          previous ? iree_hal_semaphore_list_t{1, &done_handle, &previous}
                   : iree_hal_semaphore_list_t{},
          {1, &done_handle, &completed}, executable, function, config,
          iree_make_const_byte_span(&increment, sizeof(increment)),
          {1, &binding}, &barriers, IREE_HAL_DISPATCH_FLAG_NONE));
      expected += increment;
    }
    EXPECT_NE(iree_atomic_load(&queue->run.position, iree_memory_order_acquire),
              0);
    if (caller_count == 1) {
      IREE_ASSERT_OK(iree_hal_queue_flush(queues_[0]));
      EXPECT_EQ(
          iree_atomic_load(&queue->run.position, iree_memory_order_acquire), 0);
    } else {
      // Concurrent flushes share one stable mailbox entry. A repeated request
      // must neither relink that entry nor lose its unconditional seal.
      std::vector<std::thread> callers;
      for (uint32_t i = 0; i < caller_count; ++i) {
        callers.emplace_back([&] {
          for (uint32_t j = 0; j < 64; ++j) {
            IREE_EXPECT_OK(iree_hal_queue_flush(queues_[0]));
          }
        });
      }
      for (auto& caller : callers) {
        caller.join();
      }
    }
    pause.Join();
    IREE_ASSERT_OK(iree_hal_semaphore_wait(
        done, completed, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
    uint32_t actual = 0;
    IREE_ASSERT_OK(
        iree_hal_buffer_map_read(output, 0, &actual, sizeof(actual)));
    EXPECT_EQ(actual, expected);
    IREE_ASSERT_OK(iree_hal_queue_flush(queues_[0]));
  }
}

TEST_P(GpuNativeDispatchTest, FixedArgumentsSurviveQueuedReplayAndTrim) {
  options_.queue.ring_byte_length = 16384;
  options_.queue.argument_capacity = 8;
  options_.queue.retirement_capacity = 4;
  Create();
  if (HasFatalFailure() || IsSkipped()) {
    return;
  }
  const auto* family = iree_hal_queue_family(queues_[0]);
  const iree_hal_pool_family_access_t access = {
      .family = family,
      .usage = IREE_HAL_BUFFER_USAGE_STORAGE,
      .interfaces = UINT64_C(1) << IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS,
  };
  const iree_hal_pool_scope_t scope = {
      .family_count = 1,
      .families = &access,
      .host = {IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
               IREE_HAL_MAPPING_MODE_SCOPED},
  };
  iree_hal_slab_pool_options_t options;
  iree_hal_slab_pool_options_initialize(&options);
  Ref<iree_hal_pool_t> pool;
  IREE_ASSERT_OK(iree_hal_slab_pool_create(
      group_, scope, &options, iree_allocator_system(), pool.out()));
  Ref<iree_hal_buffer_t> output;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(4, 4),
      iree_infinite_timeout(), output.out()));
  uint32_t zero = 0;
  IREE_ASSERT_OK(iree_hal_buffer_map_write(output, 0, &zero, sizeof(zero)));
  iree_hal_memory_scope_t program_scope;
  IREE_ASSERT_OK(iree_hal_device_group_resolve_memory_scope(
      group_, {IREE_HAL_MEMORY_SITE_PROGRAM, family}, &program_scope));
  iree_hal_buffer_native_binding_slot_t slot;
  IREE_ASSERT_OK(iree_hal_pool_resolve_binding(
      pool, program_scope, IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS, &slot));
  struct {
    // The caller owns this fixed device address through every queued replay.
    uint64_t output;
    // Scalar copied into each dispatch's immutable native argument record.
    uint32_t increment;
  } arguments = {iree_hal_buffer_native_binding(output, slot).device_address,
                 1};
  Ref<iree_hal_executable_t> executable;
  IREE_ASSERT_OK(Load(artifact_, executable.out()));
  iree_hal_executable_function_t function;
  IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
      executable, IREE_SV("image_accumulate"), &function));
  uint64_t submitted = 0;
  auto join = [&submitted](iree_hal_semaphore_t* semaphore) {
    if (submitted) {
      IREE_EXPECT_OK(iree_hal_semaphore_wait(semaphore, submitted,
                                             iree_infinite_timeout(),
                                             IREE_ASYNC_WAIT_FLAG_NONE));
    }
    iree_hal_semaphore_release(semaphore);
  };
  iree_hal_semaphore_t* semaphore = nullptr;
  CreateSemaphore(&semaphore);
  std::unique_ptr<iree_hal_semaphore_t, decltype(join)> timeline(semaphore,
                                                                 join);
  ASSERT_FALSE(HasFatalFailure());
  iree_hal_semaphore_t* gate = nullptr;
  CreateSemaphore(&gate);
  const auto release_gate = +[](iree_hal_semaphore_t* value) {
    iree_hal_semaphore_fail(value, iree_status_from_code(IREE_STATUS_ABORTED));
    iree_hal_semaphore_release(value);
  };
  std::unique_ptr<iree_hal_semaphore_t, decltype(release_gate)> gate_owner(
      gate, release_gate);
  ASSERT_FALSE(HasFatalFailure());
  const iree_hal_barrier_t acquire = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_HOST,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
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
  auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
  config.workgroup_size[0] = 32;
  config.workgroup_size[1] = config.workgroup_size[2] = 1;
  const iree_hal_barrier_t release = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_HOST,
  };
  // The first recording identifies whether native publication permits immutable
  // argument placement through the CPU aperture. Both that path and staged code
  // retain the same queued ownership and trim contract at each byte boundary.
  bool immutable_arguments = false;
  for (uint32_t dispatch_count : {1u, 16u, 32u, 33u, 64u, 128u, 129u, 257u}) {
    SCOPED_TRACE(dispatch_count);
    IREE_ASSERT_OK(iree_hal_buffer_map_write(output, 0, &zero, sizeof(zero)));
    Ref<iree_hal_command_buffer_t> recording;
    IREE_ASSERT_OK(iree_hal_command_buffer_create(
        family, 0, IREE_HAL_COMMAND_CATEGORY_DISPATCH, 0, recording.out()));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &acquire));
    for (uint32_t i = 0; i < dispatch_count; ++i) {
      if (i) {
        IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &dependency));
      }
      IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
          recording, executable, function, config,
          iree_make_const_byte_span(&arguments, 12), {},
          IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS));
    }
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &release));
    IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));
    if (command_type() == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL) {
      const auto* program =
          iree_hal_amd_gpu_aql_command_buffer_program(recording);
      ASSERT_EQ(program->value_count, 1u);
      if (dispatch_count == 1) {
        immutable_arguments = program->constants.page != nullptr;
      }
      ASSERT_NE(program->host_template, nullptr);
      ASSERT_EQ(program->resident.pool, nullptr);
      ASSERT_EQ(program->constants.page != nullptr, immutable_arguments);
      if (dispatch_count == 257) {
        ASSERT_GT(program->block_count, 1u);
      }
      if (immutable_arguments) {
        EXPECT_EQ(program->host_template->fixup_count, 0u);
        EXPECT_EQ(program->host_template->byte_length, dispatch_count * 64);
        iree_hal_amd_gpu_aql_command_invocation_t invocation;
        IREE_ASSERT_OK(iree_hal_amd_gpu_aql_command_invocation_initialize(
            recording, {}, nullptr, 0, &invocation));
        EXPECT_EQ(iree_hal_amd_gpu_aql_execute_argument_length(&invocation),
                  0u);
        iree_hal_amd_gpu_aql_command_invocation_deinitialize(&invocation);
      }
    }
    if (command_type() == AMDF_QUEUE_COMMAND_TYPE_GPU_PM4) {
      iree_hal_amd_gpu_pm4_command_invocation_t invocation;
      IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_command_invocation_initialize(
          recording, {}, nullptr, 0, &invocation));
      const auto* pool =
          iree_containerof(invocation.program->resident.pool,
                           iree_hal_amd_gpu_pm4_program_pool_t, storage);
      // Both entry and exit count even when the primary supplies their
      // acquire and release on every replay.
      EXPECT_EQ(invocation.program->operation_count, 2 * dispatch_count + 1);
      EXPECT_NE(invocation.program->release_cache_control, 0u);
      // Table size changes the first-use repair mechanism, not the lifetime
      // of these fixed arguments. KERNEL exits still vary per invocation.
      EXPECT_EQ(invocation.program->invariant_fixups, !pool->chain);
      if (dispatch_count >= 16) {
        EXPECT_EQ(invocation.program->fixup_word_count, 0u);
        EXPECT_GT(invocation.program->resident.fixup_count,
                  IREE_HAL_AMD_GPU_PM4_PACKET_FIXUP_CAPACITY);
      }
      iree_hal_amd_gpu_pm4_command_invocation_deinitialize(&invocation);
    }
    constexpr uint32_t kReplays = 8;
    for (uint32_t epoch = 0; epoch < 2; ++epoch) {
      const uint64_t gate_value = dispatch_count * 2 + epoch + 1;
      for (uint32_t i = 0; i < kReplays; ++i) {
        uint64_t next = submitted + 1;
        iree_hal_semaphore_t* waits[] = {gate, semaphore};
        uint64_t values[] = {gate_value, submitted};
        IREE_ASSERT_OK(
            iree_hal_queue_execute(queues_[i % GetParam().queue_count],
                                   {submitted ? 2u : 1u, waits, values},
                                   {1, &semaphore, &next}, recording, {}, 0));
        submitted = next;
      }
      // Invocations now own the recording while blocked on an explicit edge.
      // Returning the caller's reference and trimming must preserve their data.
      if (epoch == 1) {
        recording.reset();
      }
      IREE_ASSERT_OK(iree_hal_device_trim(device_));
      IREE_ASSERT_OK(iree_hal_semaphore_signal(gate, gate_value, nullptr));
      IREE_ASSERT_OK(iree_hal_semaphore_wait(semaphore, submitted,
                                             iree_infinite_timeout(),
                                             IREE_ASYNC_WAIT_FLAG_NONE));
      uint32_t actual = 0;
      IREE_ASSERT_OK(
          iree_hal_buffer_map_read(output, 0, &actual, sizeof(actual)));
      EXPECT_EQ(actual, (epoch + 1) * kReplays * dispatch_count);
      IREE_ASSERT_OK(iree_hal_device_trim(device_));
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    QueuePlacement, GpuNativeDispatchTest,
    ::testing::Values(
        DispatchPlacement{AMDF_QUEUE_COMMAND_TYPE_GPU_PM4, 1, false},
        DispatchPlacement{AMDF_QUEUE_COMMAND_TYPE_GPU_PM4, 2, false},
        DispatchPlacement{AMDF_QUEUE_COMMAND_TYPE_GPU_AQL, 1, false},
        DispatchPlacement{AMDF_QUEUE_COMMAND_TYPE_GPU_AQL, 2, false},
        DispatchPlacement{AMDF_QUEUE_COMMAND_TYPE_GPU_PM4, 1, true},
        DispatchPlacement{AMDF_QUEUE_COMMAND_TYPE_GPU_AQL, 1, true},
        DispatchPlacement{AMDF_QUEUE_COMMAND_TYPE_GPU_PM4, 2, false, true},
        DispatchPlacement{AMDF_QUEUE_COMMAND_TYPE_GPU_AQL, 2, false, true}),
    [](const auto& info) {
      return std::string(info.param.command_type ==
                                 AMDF_QUEUE_COMMAND_TYPE_GPU_AQL
                             ? "Aql"
                             : "Pm4") +
             (info.param.queue_count == 1 ? "SameQueue" : "CrossQueue") +
             (info.param.staged ? "StagedCode" : "") +
             (info.param.mixed_placement ? "MixedRingPlacement" : "");
    });

}  // namespace
