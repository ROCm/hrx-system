// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "iree/hal/api.h"
#include "iree/hal/cts/util/test_base.h"
#include "iree/hal/driver/amd/gpu/cts/test_device.h"
#include "iree/hal/driver/amd/gpu/cts/testdata.h"
#include "iree/hal/driver/amd/gpu/image/hip_images.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/command_buffer.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/state.h"
#include "iree/hal/slab_pool.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {
using iree::hal::amd::gpu::cts::GpuNativeTest;

class GpuNativeRecordingTest : public GpuNativeTest {
 protected:
  void SetUp() override {
    GpuNativeTest::SetUp();
    if (HasFatalFailure() || IsSkipped()) {
      return;
    }
    options_.queue.ring_byte_length = 4096;
    options_.queue.retirement_capacity = 4;
    options_.queue.argument_capacity = 32;
    Create();
    if (HasFatalFailure()) {
      return;
    }
    const auto* family = iree_hal_queue_family(queues_[0]);
    const iree_hal_pool_family_access_t access = {
        .family = family,
        .usage = IREE_HAL_BUFFER_USAGE_STORAGE |
                 IREE_HAL_BUFFER_USAGE_TRANSFER |
                 IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS,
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
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    IREE_ASSERT_OK(iree_hal_slab_pool_create(group_, scope, &options,
                                             iree_allocator_system(), &pool_));
    const auto* target =
        &iree_hal_device_spec_executables(iree_hal_device_spec(device_))
             ->targets[0];
    iree_hal_executable_load_params_t load;
    iree_hal_executable_load_params_initialize(&load);
    IREE_ASSERT_OK(iree::hal::amd::gpu::cts::LookupCodeObject(
        iree_hal_amd_gpu_hip_images_create(),
        iree_hal_amd_gpu_hip_images_size(), target->target_key,
        &load.executable_data));
    IREE_ASSERT_OK(
        iree_hal_executable_load(family, target, &load, &executable_));
    IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
        executable_, IREE_SV("image_accumulate"), &function_));
  }

  void TearDown() override {
    iree_hal_executable_release(executable_);
    iree_hal_pool_release(pool_);
    GpuNativeTest::TearDown();
  }

  void Record(iree_hal_buffer_ref_t reference, uint32_t count,
              iree_hal_command_buffer_mode_t mode,
              iree_hal_command_buffer_t** out_buffer) {
    IREE_ASSERT_OK(
        iree_hal_command_buffer_create(iree_hal_queue_family(queues_[0]), mode,
                                       IREE_HAL_COMMAND_CATEGORY_DISPATCH,
                                       reference.buffer ? 0 : 3, out_buffer));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(*out_buffer));
    const iree_hal_memory_barrier_t memory = {
        .source_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
        .target_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_READ |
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
    for (uint32_t i = 0; i < count; ++i) {
      if (i) {
        IREE_ASSERT_OK(
            iree_hal_command_buffer_barrier(*out_buffer, &dependency));
      }
      uint32_t value = 1;
      IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
          *out_buffer, executable_, function_, config,
          iree_make_const_byte_span(&value, sizeof(value)), {1, &reference},
          0));
      value = 0xCDCDCDCD;
    }
    const iree_hal_barrier_t release = {
        .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
        .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
        .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
    };
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(*out_buffer, &release));
    IREE_ASSERT_OK(iree_hal_command_buffer_end(*out_buffer));
  }

  // Explicit shared backing contract for payloads and queued reservations.
  iree_hal_pool_t* pool_ = nullptr;
  // Real HIP-produced executable shared by immutable recordings.
  iree_hal_executable_t* executable_ = nullptr;
  // Kernel whose only mutable state belongs to its invocation binding.
  iree_hal_executable_function_t function_ = {};
};

class GpuNativeBindingCaptureTest
    : public GpuNativeRecordingTest,
      public ::testing::WithParamInterface<iree_hal_command_buffer_mode_t> {};

TEST_P(GpuNativeBindingCaptureTest,
       BorrowedLifetimesCaptureTheTableBeforeWait) {
  const uint32_t count =
      GetParam() == IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT ? 1 : 1000;
  iree_hal_buffer_t* output = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool_, iree_hal_make_pool_reservation_request(64, 4),
      iree_infinite_timeout(), &output));
  iree_hal_semaphore_t* gate = nullptr;
  iree_hal_semaphore_t* done = nullptr;
  CreateSemaphore(&gate);
  CreateSemaphore(&done);
  iree_hal_command_buffer_t* recording = nullptr;
  Record(iree_hal_make_indirect_buffer_ref(2, 4, 4), count,
         GetParam() | IREE_HAL_COMMAND_BUFFER_MODE_UNRETAINED |
             IREE_HAL_COMMAND_BUFFER_MODE_UNVALIDATED,
         &recording);
  ASSERT_FALSE(HasFatalFailure());
  uint64_t one = 1, two = 2;
  uint32_t zero = 0;
  IREE_ASSERT_OK(iree_hal_queue_fill_linear(
      queues_[0], {1, &gate, &one}, {1, &done, &one}, output, 0, 64, &zero,
      sizeof(zero), nullptr, IREE_HAL_FILL_FLAG_NONE));
  std::array<iree_hal_buffer_binding_t, 3> table = {};
  table[2] = {.buffer = output, .offset = 16, .length = 16};
  IREE_ASSERT_OK(iree_hal_queue_execute(
      queues_[1], {1, &done, &one}, {1, &done, &two}, recording,
      {table.size(), table.data()},
      IREE_HAL_QUEUE_EXECUTE_FLAG_BORROW_BINDING_TABLE_LIFETIME));
  table.fill({});
  iree_hal_command_buffer_release(recording);
  IREE_ASSERT_OK(iree_hal_semaphore_signal(gate, one, nullptr));
  IREE_ASSERT_OK(iree_hal_semaphore_wait(done, two, iree_infinite_timeout(),
                                         IREE_ASYNC_WAIT_FLAG_NONE));
  uint32_t value = 0;
  IREE_ASSERT_OK(iree_hal_buffer_map_read(output, 20, &value, sizeof(value)));
  EXPECT_EQ(value, count);
  iree_hal_buffer_release(output);
  iree_hal_semaphore_release(done);
  iree_hal_semaphore_release(gate);
}

INSTANTIATE_TEST_SUITE_P(
    ProgramPlacement, GpuNativeBindingCaptureTest,
    ::testing::Values(IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT,
                      IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT));

TEST_F(GpuNativeRecordingTest, PrimaryAcquisitionCoversOnlyLeadingVisibility) {
  using iree::hal::cts::Ref;
  Ref<iree_hal_buffer_t> output;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool_, iree_hal_make_pool_reservation_request(4, 4),
      iree_infinite_timeout(), output.out()));
  Ref<iree_hal_semaphore_t> done;
  CreateSemaphore(done.out());
  auto* timeline = done.get();
  uint64_t epoch = 0;
  using Case = std::tuple<iree_hal_execution_stage_t, iree_hal_barrier_flags_t,
                          bool, std::vector<uint32_t>>;
  for (auto mode : {IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT,
                    IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT}) {
    for (const auto& [source, flags, preceding_fill, expected] : {
             Case{IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
                  IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE,
                  false,
                  {0x37}},
             Case{IREE_HAL_EXECUTION_STAGE_DISPATCH,
                  IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE,
                  false,
                  {0x46, 0x58, 0x37}},
             Case{IREE_HAL_EXECUTION_STAGE_DISPATCH,
                  IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
                  false,
                  {0x46, 0x58, 0x37}},
             Case{IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
                  IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE,
                  true,
                  {0x37, 0x58, 0x37}},
         }) {
      SCOPED_TRACE(::testing::Message() << mode << "/" << source << "/" << flags
                                        << "/" << preceding_fill);
      Ref<iree_hal_command_buffer_t> recording;
      IREE_ASSERT_OK(iree_hal_command_buffer_create(
          iree_hal_queue_family(queues_[0]), mode,
          IREE_HAL_COMMAND_CATEGORY_TRANSFER, 0, recording.out()));
      IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
      const auto reference = iree_hal_make_buffer_ref(output, 0, 4);
      uint32_t pattern = 0;
      if (preceding_fill) {
        IREE_ASSERT_OK(iree_hal_command_buffer_fill_buffer_linear(
            recording, reference, &pattern, sizeof(pattern), 0));
      }
      const iree_hal_barrier_t barrier = {
          .source_stage_mask = source,
          .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
          .flags = flags,
      };
      IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &barrier));
      pattern = static_cast<uint32_t>(epoch + 1);
      IREE_ASSERT_OK(iree_hal_command_buffer_fill_buffer_linear(
          recording, reference, &pattern, sizeof(pattern), 0));
      IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));

      iree_hal_amd_gpu_pm4_command_invocation_t invocation;
      IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_command_invocation_initialize(
          recording, {}, nullptr, 0, &invocation));
      const auto& program = *invocation.program;
      EXPECT_EQ(program.operation_count, preceding_fill ? 3u : 2u);
      std::array<uint32_t, IREE_HAL_AMD_GPU_PM4_INLINE_BYTE_CAPACITY / 4>
          inline_words;
      const uint32_t* words = nullptr;
      if (program.inline_program) {
        // Immediate fills contain no private argument data.
        EXPECT_EQ(program.argument_length, 0u);
        IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_command_invocation_inline(
            &invocation, 0, 0, 0, 0, 0, nullptr, inline_words.data()));
        words = inline_words.data();
      } else {
        words = reinterpret_cast<const uint32_t*>(
            program.resident.contents.data + program.entry.offset);
      }
      std::vector<uint32_t> opcodes;
      for (uint32_t offset = 0; offset < program.entry.word_count;) {
        const uint32_t header = words[offset];
        const uint32_t opcode = (header >> 8) & 0xff;
        if (opcode != 0x10 && opcode != 0x3f) {
          opcodes.push_back(opcode);
        }
        offset += ((header >> 16) & 0x3fff) + 2;
      }
      EXPECT_EQ(opcodes, expected);
      iree_hal_amd_gpu_pm4_command_invocation_deinitialize(&invocation);

      uint64_t executed = ++epoch, downloaded = ++epoch;
      IREE_ASSERT_OK(iree_hal_queue_execute(
          queues_[0], {}, {1, &timeline, &executed}, recording, {}, 0));
      uint32_t actual = 0;
      IREE_ASSERT_OK(iree_hal_queue_download_linear(
          queues_[0], {1, &timeline, &executed}, {1, &timeline, &downloaded},
          output, 0, &actual, sizeof(actual), nullptr));
      IREE_ASSERT_OK(iree_hal_semaphore_wait(done, downloaded,
                                             iree_infinite_timeout(), 0));
      EXPECT_EQ(actual, pattern);
    }
  }
}

TEST_F(GpuNativeRecordingTest, PrimarySubmissionBoundsPacketBytesAndFixups) {
  using iree::hal::cts::Ref;
  Ref<iree_hal_buffer_t> output;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool_, iree_hal_make_pool_reservation_request(512, 4),
      iree_infinite_timeout(), output.out()));
  Ref<iree_hal_semaphore_t> done;
  CreateSemaphore(done.out());
  auto* timeline = done.get();
  uint64_t epoch = 0;
  // Each aligned fill through 256 bytes uses one WRITE_DATA with a 16-byte
  // header and two DWORD replacements for its address.
  using Case = std::tuple<uint32_t, uint32_t, bool>;
  for (auto [count, bytes_per_write, inline_packets] : {
           Case{2, 240, true},   // Exactly 512 bytes.
           Case{2, 244, false},  // Same fixup count, too many packet bytes.
           Case{4, 4, true},     // Exactly eight DWORD replacements.
           Case{5, 4, false},    // Small packet body, too many replacements.
       }) {
    SCOPED_TRACE(::testing::Message() << count << " x " << bytes_per_write);
    Ref<iree_hal_command_buffer_t> recording;
    IREE_ASSERT_OK(iree_hal_command_buffer_create(
        iree_hal_queue_family(queues_[0]),
        IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT,
        IREE_HAL_COMMAND_CATEGORY_TRANSFER, 0, recording.out()));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
    const uint32_t seed = static_cast<uint32_t>(epoch + 1);
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t pattern = seed + i;
      IREE_ASSERT_OK(iree_hal_command_buffer_fill_buffer_linear(
          recording,
          iree_hal_make_buffer_ref(output, i * bytes_per_write,
                                   bytes_per_write),
          &pattern, sizeof(pattern), 0));
    }
    IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));
    iree_hal_amd_gpu_pm4_command_invocation_t invocation;
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_command_invocation_initialize(
        recording, {}, nullptr, 0, &invocation));
    EXPECT_EQ(invocation.program->resident.pool == nullptr, inline_packets);
    iree_hal_amd_gpu_pm4_command_invocation_deinitialize(&invocation);

    uint64_t executed = ++epoch;
    uint64_t downloaded = ++epoch;
    IREE_ASSERT_OK(iree_hal_queue_execute(
        queues_[0], {}, {1, &timeline, &executed}, recording, {}, 0));
    std::array<uint32_t, 128> values = {};
    IREE_ASSERT_OK(iree_hal_queue_download_linear(
        queues_[0], {1, &timeline, &executed}, {1, &timeline, &downloaded},
        output, 0, values.data(), count * bytes_per_write, nullptr));
    IREE_ASSERT_OK(
        iree_hal_semaphore_wait(done, downloaded, iree_infinite_timeout(), 0));
    for (uint32_t byte = 0; byte < count * bytes_per_write; byte += 4) {
      EXPECT_EQ(values[byte / 4], seed + byte / bytes_per_write);
    }
  }
}

TEST_F(GpuNativeRecordingTest, HostCallPublishesShaderAndHostWrites) {
  const iree_hal_pool_family_access_t access = {
      .family = iree_hal_queue_family(queues_[0]),
      .usage = IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_TRANSFER,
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
  iree_hal_buffer_t* output = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(4, 4),
      iree_infinite_timeout(), &output));
  iree_hal_semaphore_t* progress = nullptr;
  CreateSemaphore(&progress);
  uint64_t initialized = 1, produced = 2, called = 3, consumed = 4;
  uint32_t initial = 31, first_addend = 7, last_addend = 11;
  IREE_ASSERT_OK(
      iree_hal_queue_fill_linear(queues_[0], {}, {1, &progress, &initialized},
                                 output, 0, 4, &initial, 4, nullptr, 0));
  const iree_hal_barrier_list_t empty = {};
  const iree_hal_queue_barriers_t producer_barriers = {
      .before = nullptr,
      .after = &empty,
  };
  const iree_hal_queue_barriers_t consumer_barriers = {
      .before = &empty,
      .after = nullptr,
  };
  auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
  config.workgroup_size[0] = 32;
  config.workgroup_size[1] = config.workgroup_size[2] = 1;
  const auto binding = iree_hal_make_buffer_ref(output, 0, 4);
  IREE_ASSERT_OK(iree_hal_queue_dispatch(
      queues_[0], {1, &progress, &initialized}, {1, &progress, &produced},
      executable_, function_, config,
      iree_make_const_byte_span(&first_addend, 4), {1, &binding},
      &producer_barriers, 0));
  const auto call = iree_hal_make_host_call(
      +[](void* user_data, const uint64_t arguments[4],
          iree_hal_host_call_context_t* context) {
        auto* output = static_cast<iree_hal_buffer_t*>(user_data);
        uint32_t value = 0;
        IREE_RETURN_IF_ERROR(
            iree_hal_buffer_map_read(output, 0, &value, sizeof(value)));
        if (value != arguments[0]) {
          return iree_make_status(IREE_STATUS_DATA_LOSS,
                                  "shader writes were not visible to host");
        }
        value *= 2;
        return iree_hal_buffer_map_write(output, 0, &value, sizeof(value));
      },
      output);
  const uint64_t arguments[4] = {initial + first_addend};
  IREE_ASSERT_OK(iree_hal_queue_host_call(
      queues_[0], {1, &progress, &produced}, {1, &progress, &called}, call,
      arguments, IREE_HAL_HOST_CALL_FLAG_WAIT_ACTIVE));
  // Neither neighboring dispatch supplies the host-call cache boundary.
  IREE_ASSERT_OK(iree_hal_queue_dispatch(
      queues_[0], {1, &progress, &called}, {1, &progress, &consumed},
      executable_, function_, config,
      iree_make_const_byte_span(&last_addend, 4), {1, &binding},
      &consumer_barriers, 0));
  IREE_ASSERT_OK(
      iree_hal_semaphore_wait(progress, consumed, iree_infinite_timeout(), 0));
  uint32_t observed = 0;
  IREE_ASSERT_OK(iree_hal_buffer_map_read(output, 0, &observed, 4));
  EXPECT_EQ(observed, (initial + first_addend) * 2 + last_addend);
  iree_hal_semaphore_release(progress);
  iree_hal_buffer_release(output);
  iree_hal_pool_release(pool);
}

TEST_F(GpuNativeRecordingTest,
       NativeArgumentsRequireOnlyIndirectParameterUsage) {
  const auto* family = iree_hal_queue_family(queues_[0]);
  const iree_hal_pool_family_access_t access = {
      .family = family,
      .usage = IREE_HAL_BUFFER_USAGE_TRANSFER |
               IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS,
      .interfaces = UINT64_C(1) << IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS,
  };
  const iree_hal_pool_scope_t scope = {.family_count = 1, .families = &access};
  iree_hal_slab_pool_options_t options;
  iree_hal_slab_pool_options_initialize(&options);
  iree_hal_pool_t* argument_pool = nullptr;
  IREE_ASSERT_OK(iree_hal_slab_pool_create(
      group_, scope, &options, iree_allocator_system(), &argument_pool));
  iree_hal_buffer_t* arguments = nullptr;
  iree_hal_buffer_t* output = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      argument_pool, iree_hal_make_pool_reservation_request(32, 8),
      iree_infinite_timeout(), &arguments));
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool_, iree_hal_make_pool_reservation_request(4, 4),
      iree_infinite_timeout(), &output));
  iree_hal_memory_scope_t program_scope;
  IREE_ASSERT_OK(iree_hal_device_group_resolve_memory_scope(
      group_, {IREE_HAL_MEMORY_SITE_PROGRAM, family}, &program_scope));
  iree_hal_buffer_native_binding_slot_t slot;
  IREE_ASSERT_OK(iree_hal_pool_resolve_binding(
      pool_, program_scope, IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS, &slot));
  struct {
    // Native result address consumed by the HIP kernel.
    uint64_t output;
    // Added to the result by each direct or recorded dispatch.
    uint32_t value;
  } native = {iree_hal_buffer_native_binding(output, slot).device_address, 7};
  iree_hal_semaphore_t* done = nullptr;
  CreateSemaphore(&done);
  uint64_t value = 1;
  const uint32_t zero = 0;
  IREE_ASSERT_OK(iree_hal_queue_fill_linear(
      queues_[0], {}, {1, &done, &value}, output, 0, 4, &zero, 4, nullptr, 0));
  uint64_t previous = value++;
  IREE_ASSERT_OK(iree_hal_queue_update_linear(queues_[0], {1, &done, &previous},
                                              {1, &done, &value}, &native, 0,
                                              arguments, 0, 12, nullptr, 0));
  auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
  config.workgroup_size[0] = 32;
  config.workgroup_size[1] = config.workgroup_size[2] = 1;
  const std::array<uint32_t, 3> counts = {1, 1, 1};
  previous = value++;
  IREE_ASSERT_OK(iree_hal_queue_update_linear(
      queues_[0], {1, &done, &previous}, {1, &done, &value}, counts.data(), 0,
      arguments, 16, sizeof(counts), nullptr, 0));
  for (auto argument_flags :
       {IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_ARGUMENTS,
        IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS}) {
    for (auto parameter_flags : {IREE_HAL_DISPATCH_FLAG_NONE,
                                 IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS}) {
      const auto flags = argument_flags | parameter_flags;
      const auto direct = iree_hal_make_buffer_ref(arguments, 0, 12);
      config.workgroup_count_ref = iree_hal_make_buffer_ref(arguments, 16, 12);
      previous = value++;
      IREE_ASSERT_OK(iree_hal_queue_dispatch(
          queues_[0], {1, &done, &previous}, {1, &done, &value}, executable_,
          function_, config, {}, {1, &direct}, nullptr, flags));
      for (bool table_binding : {false, true}) {
        iree_hal_command_buffer_t* recording = nullptr;
        IREE_ASSERT_OK(iree_hal_command_buffer_create(
            family, IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT,
            IREE_HAL_COMMAND_CATEGORY_DISPATCH, table_binding ? 1 : 0,
            &recording));
        IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
        const iree_hal_barrier_t acquire = {
            .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
            .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS |
                                 IREE_HAL_EXECUTION_STAGE_DISPATCH,
            .flags = IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE,
        };
        IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &acquire));
        const auto reference = table_binding
                                   ? iree_hal_make_indirect_buffer_ref(0, 0, 12)
                                   : direct;
        config.workgroup_count_ref =
            table_binding ? iree_hal_make_indirect_buffer_ref(0, 16, 12)
                          : iree_hal_make_buffer_ref(arguments, 16, 12);
        IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
            recording, executable_, function_, config, {}, {1, &reference},
            flags));
        const iree_hal_barrier_t release = {
            .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
            .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
            .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
        };
        IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &release));
        IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));
        const iree_hal_buffer_binding_t table = {
            .buffer = arguments,
            .length = 32,
        };
        previous = value++;
        IREE_ASSERT_OK(iree_hal_queue_execute(
            queues_[0], {1, &done, &previous}, {1, &done, &value}, recording,
            {table_binding ? 1u : 0u, &table}, 0));
        iree_hal_command_buffer_release(recording);
      }
    }
  }
  IREE_ASSERT_OK(iree_hal_semaphore_wait(done, value, iree_infinite_timeout(),
                                         IREE_ASYNC_WAIT_FLAG_NONE));
  uint32_t result = 0;
  IREE_ASSERT_OK(iree_hal_buffer_map_read(output, 0, &result, sizeof(result)));
  EXPECT_EQ(result, 2u * 2u * 3u * native.value);
  iree_hal_semaphore_release(done);
  iree_hal_buffer_release(output);
  iree_hal_buffer_release(arguments);
  iree_hal_pool_release(argument_pool);
}

class GpuNativeRecordingSizeTest
    : public GpuNativeRecordingTest,
      public ::testing::WithParamInterface<uint32_t> {};

TEST_P(GpuNativeRecordingSizeTest,
       ConcurrentTablesRetainIndependentResidentInstances) {
  const uint32_t count = GetParam();
  iree_hal_command_buffer_t* recording = nullptr;
  Record(iree_hal_make_indirect_buffer_ref(2, 4, 4), count,
         IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT, &recording);
  ASSERT_FALSE(HasFatalFailure());
  std::array<iree_hal_buffer_t*, 2> outputs = {};
  std::array<iree_hal_semaphore_t*, 2> done = {};
  iree_hal_semaphore_t* gate = nullptr;
  CreateSemaphore(&gate);
  uint64_t one = 1;
  const uint32_t zero = 0;
  for (size_t i = 0; i < outputs.size(); ++i) {
    IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
        pool_, iree_hal_make_pool_reservation_request(64, 4),
        iree_infinite_timeout(), &outputs[i]));
    CreateSemaphore(&done[i]);
    IREE_ASSERT_OK(iree_hal_queue_fill_linear(
        queues_[i], {1, &gate, &one}, {1, &done[i], &one}, outputs[i], 0, 64,
        &zero, sizeof(zero), nullptr, IREE_HAL_FILL_FLAG_NONE));
  }
  std::array<iree_hal_buffer_binding_t, 3> table = {};
  table[2] = {outputs[0], 0, 64};
  std::array<iree_hal_amd_gpu_command_binding_t, 3> captured;
  iree_hal_amd_gpu_pm4_command_invocation_t invocation;
  IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_command_invocation_initialize(
      recording, {table.size(), table.data()}, captured.data(), 0,
      &invocation));
  // One buffer input, plus at most one executable base, serves every dispatch.
  // The same bound holds across native block boundaries in large recordings.
  EXPECT_LE(invocation.program->value_count, 5u);
  EXPECT_EQ(invocation.program->dispatch_count, count);
  EXPECT_FALSE(invocation.program->invariant_fixups);
  EXPECT_LE(invocation.program->entry.word_count, 0xfffffu);
  if (count == 65536) {
    EXPECT_GT(invocation.program->resident.byte_length, 0xfffffu * 4);
  }
  iree_hal_amd_gpu_pm4_command_invocation_deinitialize(&invocation);
  std::array<std::thread, 2> threads;
  for (size_t i = 0; i < threads.size(); ++i) {
    threads[i] = std::thread([&, i] {
      for (uint64_t value = 2; value <= 3; ++value) {
        uint64_t previous = value - 1;
        iree_hal_buffer_t* view = nullptr;
        IREE_ASSERT_OK(iree_hal_buffer_subspan(outputs[i], 8, 32,
                                               iree_allocator_system(), &view));
        std::array<iree_hal_buffer_binding_t, 3> table = {};
        table[2] = {.buffer = view, .offset = 8, .length = 16};
        IREE_ASSERT_OK(iree_hal_queue_execute(
            queues_[i], {1, &done[i], &previous}, {1, &done[i], &value},
            recording, {table.size(), table.data()}, 0));
        table.fill({});
        iree_hal_buffer_release(view);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  iree_hal_command_buffer_release(recording);
  iree_hal_executable_release(executable_);
  executable_ = nullptr;
  // Captures are the only owners of their distinct subspan handles, recording,
  // and executable after the callers' arrays and references disappear.
  IREE_ASSERT_OK(iree_hal_semaphore_signal(gate, 1, nullptr));
  for (size_t i = 0; i < outputs.size(); ++i) {
    IREE_ASSERT_OK(iree_hal_semaphore_wait(done[i], 3, iree_infinite_timeout(),
                                           IREE_ASYNC_WAIT_FLAG_NONE));
    std::array<uint32_t, 16> values;
    IREE_ASSERT_OK(
        iree_hal_buffer_map_read(outputs[i], 0, values.data(), sizeof(values)));
    for (size_t j = 0; j < values.size(); ++j) {
      EXPECT_EQ(values[j], j == 5 ? count * 2 : 0) << i << ":" << j;
    }
    iree_hal_buffer_release(outputs[i]);
    iree_hal_semaphore_release(done[i]);
  }
  iree_hal_semaphore_release(gate);
}

TEST_P(GpuNativeRecordingSizeTest,
       DirectRecordingPrecedesQueuedBackingCommitment) {
  iree_hal_semaphore_t* gate = nullptr;
  iree_hal_semaphore_t* done = nullptr;
  CreateSemaphore(&gate);
  CreateSemaphore(&done);
  uint64_t one = 1, two = 2, three = 3, four = 4, five = 5;
  const auto request = iree_hal_make_pool_reservation_request(64, 4);
  iree_hal_buffer_t* output = nullptr;
  IREE_ASSERT_OK(iree_hal_queue_alloca(queues_[0], {1, &gate, &one},
                                       {1, &done, &one}, pool_, 1, &request,
                                       &output));
  iree_hal_command_buffer_t* recording = nullptr;
  Record(iree_hal_make_buffer_ref(output, 4, 4), GetParam(),
         IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT, &recording);
  ASSERT_FALSE(HasFatalFailure());
  uint32_t value = 0;
  IREE_ASSERT_OK(iree_hal_queue_fill_linear(
      queues_[0], {1, &done, &one}, {1, &done, &two}, output, 0, 64, &value,
      sizeof(value), nullptr, IREE_HAL_FILL_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_queue_execute(queues_[1], {1, &done, &two},
                                        {1, &done, &three}, recording, {}, 0));
  iree_hal_command_buffer_release(recording);
  const iree_hal_transfer_region_t download_region = {
      .row_length = sizeof(value),
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_operation_t download = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
      .download =
          {
              .source_buffer = output,
              .source_offset = 4,
              .target = &value,
              .region = &download_region,
          },
  };
  IREE_ASSERT_OK(iree_hal_queue_transfer(queues_[0], {1, &done, &three},
                                         {1, &done, &four}, 1, &download,
                                         nullptr));
  IREE_ASSERT_OK(iree_hal_queue_dealloca(queues_[1], {1, &done, &four},
                                         {1, &done, &five}, 1, &output));
  iree_hal_buffer_release(output);
  IREE_ASSERT_OK(iree_hal_semaphore_signal(gate, 1, nullptr));
  IREE_ASSERT_OK(iree_hal_semaphore_wait(done, five, iree_infinite_timeout(),
                                         IREE_ASYNC_WAIT_FLAG_NONE));
  EXPECT_EQ(value, GetParam());
  iree_hal_pool_stats_t stats;
  iree_hal_pool_query_stats(pool_, &stats);
  EXPECT_EQ(stats.reservation_count, 0u);
  iree_hal_semaphore_release(done);
  iree_hal_semaphore_release(gate);
}

INSTANTIATE_TEST_SUITE_P(ProgramSize, GpuNativeRecordingSizeTest,
                         ::testing::Values(1u, 2u, 3u, 1000u, 8000u, 65536u));

TEST_F(GpuNativeRecordingTest, DependentDispatchOrdersSetupAndLaunch) {
  // The same extent needs two grids for a displaced fill, one for an
  // aligned copy, and a CP DMA join for a late-bound copy.
  constexpr uint32_t kLength = 16 * 1024 * 1024;
  iree::hal::cts::Ref<iree_hal_buffer_t> output;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool_, iree_hal_make_pool_reservation_request(2 * kLength, 1024),
      iree_infinite_timeout(), output.out()));
  const uint32_t value = 1;
  const auto constants = iree_make_const_byte_span(&value, sizeof(value));
  const iree_hal_memory_barrier_t memory = {
      .source_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
      .target_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_READ |
                      IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
  };
  const auto* queue =
      reinterpret_cast<iree_hal_amd_gpu_pm4_queue_t*>(queues_[0]);
  const auto& profile = queue->options.barriers;
  constexpr uint32_t kSetup = 0x76, kJoin = 0x46, kAcquire = 0x58, kDma = 0x50,
                     kClock = 0x40, kDirect = 0x15, kIndirect = 0x16;
  enum class Case {
    kShader,
    kExecution,
    kSystem,
    kFill,
    kCopy,
    kDma,
    kIndirect,
    kProfile
  };
  const std::pair<Case, std::vector<uint32_t>> cases[] = {
      {Case::kShader, {kSetup, kDirect, kSetup, kJoin, kAcquire, kDirect}},
      {Case::kExecution, {kSetup, kDirect, kSetup, kJoin, kDirect}},
      {Case::kSystem, {kSetup, kDirect, kJoin, kAcquire, kSetup, kDirect}},
      {Case::kFill, {kSetup, kDirect, kSetup, kDirect, kSetup, kJoin, kDirect}},
      {Case::kCopy, {kSetup, kDirect, kSetup, kJoin, kDirect}},
      {Case::kDma, {kDma, kJoin, kDma, kSetup, kDirect}},
      {Case::kIndirect, {kSetup, kDirect, kJoin, kAcquire, kSetup, kIndirect}},
      {Case::kProfile,
       {kSetup, kJoin, kClock, kDirect, kJoin, kClock, kJoin, kAcquire, kSetup,
        kJoin, kClock, kDirect, kJoin, kClock}},
  };
  for (const auto& [test, sequence] : cases) {
    SCOPED_TRACE(static_cast<int>(test));
    const uint32_t binding_count = test == Case::kDma ? 1 : 0;
    const auto reference =
        iree_hal_make_buffer_ref(output, test == Case::kFill ? 4 : 0, kLength);
    iree::hal::cts::Ref<iree_hal_command_buffer_t> recording;
    IREE_ASSERT_OK(iree_hal_command_buffer_create(
        iree_hal_queue_family(queues_[0]),
        test == Case::kProfile
            ? IREE_HAL_COMMAND_BUFFER_MODE_RETAIN_DISPATCH_METADATA
            : IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT,
        IREE_HAL_COMMAND_CATEGORY_TRANSFER | IREE_HAL_COMMAND_CATEGORY_DISPATCH,
        binding_count, recording.out()));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
    const auto dispatch = [&](uint32_t count, iree_hal_dispatch_flags_t flags) {
      auto config = iree_hal_make_static_dispatch_config(count, 1, 1);
      config.workgroup_size[0] = 32;
      config.workgroup_size[1] = config.workgroup_size[2] = 1;
      if (flags & IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS) {
        config.workgroup_count_ref = iree_hal_make_buffer_ref(output, 16, 12);
      }
      return iree_hal_command_buffer_dispatch(recording, executable_, function_,
                                              config, constants,
                                              {1, &reference}, flags);
    };
    if (test == Case::kFill) {
      IREE_ASSERT_OK(iree_hal_command_buffer_fill_buffer_linear(
          recording, reference, &value, sizeof(value), 0));
    } else if (test == Case::kCopy || test == Case::kDma) {
      const auto source =
          binding_count ? iree_hal_make_indirect_buffer_ref(0, 0, kLength)
                        : iree_hal_make_buffer_ref(output, kLength, kLength);
      IREE_ASSERT_OK(iree_hal_command_buffer_copy_buffer_linear(
          recording, source, reference, 0));
    } else {
      IREE_ASSERT_OK(dispatch(1, 0));
    }
    iree_hal_barrier_t dependency = {
        .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
        .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
    };
    if (test != Case::kExecution && test != Case::kFill &&
        test != Case::kCopy && test != Case::kDma) {
      dependency.memory_barrier_count = 1;
      dependency.memory_barriers = &memory;
    }
    if (test == Case::kSystem) {
      dependency.flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE;
    }
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &dependency));
    // An empty grid must leave the dependency pending for the real consumer.
    IREE_ASSERT_OK(dispatch(0, 0));
    IREE_ASSERT_OK(dispatch(1, test == Case::kIndirect
                                   ? IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS
                                   : 0));
    IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));

    const iree_hal_buffer_binding_t binding = {output, kLength, kLength};
    iree_hal_amd_gpu_command_binding_t captured;
    iree_hal_amd_gpu_pm4_command_invocation_t invocation;
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_command_invocation_initialize(
        recording, {binding_count, &binding}, &captured, 0, &invocation));
    const auto& program = *invocation.program;
    EXPECT_EQ(program.operation_count, 3u);
    const auto* words = reinterpret_cast<const uint32_t*>(
        program.resident.contents.data + program.entry.offset);
    // Compare the full opcode stream except resident block padding and return.
    std::vector<uint32_t> packets;
    for (uint32_t i = 0; i < program.entry.word_count;) {
      const uint32_t opcode = (words[i] >> 8) & 0xff;
      if (opcode == kJoin) {
        EXPECT_EQ(words[i + 1], 0x80000407u);
      } else if (opcode == kAcquire) {
        EXPECT_EQ(
            words[i + 7],
            profile.shader | (test == Case::kSystem ? profile.release : 0));
      }
      if (opcode != 0x10 && opcode != 0x3f) {
        packets.push_back(opcode);
      }
      i += ((words[i] >> 16) & 0x3fff) + 2;
    }
    iree_hal_amd_gpu_pm4_command_invocation_deinitialize(&invocation);

    // This kernel binds program, resources, resource3, limits, geometry, and
    // user data with six consecutive SET_SH_REG packets.
    std::vector<uint32_t> expected;
    for (auto opcode : sequence) {
      expected.insert(expected.end(), opcode == kSetup ? 6 : 1, opcode);
    }
    EXPECT_EQ(packets, expected);
  }
}

TEST_F(GpuNativeRecordingTest, TransferBarriersJoinOnlyPendingCopies) {
  // A large copy to a late-bound slot uses DMA. Shift the source by one
  // element at exit so a lost or reordered second copy changes every word.
  constexpr uint32_t kLength = 2 * 1024 * 1024;
  std::vector<uint32_t> source(kLength / sizeof(uint32_t) + 1);
  for (size_t i = 0; i < source.size(); ++i) {
    source[i] = 0x12345678u + i;
  }
  enum class Exit { kBarrier, kCopy, kCopyAndRelease };
  for (auto exit : {Exit::kBarrier, Exit::kCopy, Exit::kCopyAndRelease}) {
    SCOPED_TRACE(static_cast<int>(exit));
    const bool copy_at_exit = exit != Exit::kBarrier;
    iree_hal_buffer_t* output = nullptr;
    IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
        pool_, iree_hal_make_pool_reservation_request(2 * kLength + 4, 4),
        iree_infinite_timeout(), &output));
    iree_hal_command_buffer_t* recording = nullptr;
    IREE_ASSERT_OK(iree_hal_command_buffer_create(
        iree_hal_queue_family(queues_[0]), IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT,
        IREE_HAL_COMMAND_CATEGORY_TRANSFER, 1, &recording));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
    const iree_hal_barrier_t barrier = {
        .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
        .target_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
    };
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &barrier));
    const auto target = iree_hal_make_indirect_buffer_ref(0, 0, kLength);
    IREE_ASSERT_OK(iree_hal_command_buffer_copy_buffer_linear(
        recording, iree_hal_make_buffer_ref(output, kLength, kLength), target,
        0));
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &barrier));
    if (copy_at_exit) {
      IREE_ASSERT_OK(iree_hal_command_buffer_copy_buffer_linear(
          recording, iree_hal_make_buffer_ref(output, kLength + 4, kLength),
          target, 0));
    }
    if (exit == Exit::kCopyAndRelease) {
      const iree_hal_barrier_t release = {
          .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
          .target_stage_mask = IREE_HAL_EXECUTION_STAGE_HOST,
      };
      IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &release));
    }
    IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));

    const iree_hal_buffer_binding_t binding = {output, 0, kLength};
    const iree_hal_buffer_binding_table_t table = {1, &binding};
    iree_hal_amd_gpu_command_binding_t captured;
    iree_hal_amd_gpu_pm4_command_invocation_t invocation;
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_command_invocation_initialize(
        recording, table, &captured, 0, &invocation));
    const auto& program = *invocation.program;
    const auto* words = reinterpret_cast<const uint32_t*>(
        program.resident.contents.data + program.entry.offset);
    EXPECT_EQ(program.release_cache_control != 0,
              exit == Exit::kCopyAndRelease);
    EXPECT_EQ(program.operation_count, copy_at_exit ? 5u : 3u);
    uint32_t compute_joins = 0;
    std::vector<uint32_t> dma_lengths;
    for (uint32_t offset = 0; offset < program.entry.word_count;) {
      const uint32_t header = words[offset];
      const uint32_t opcode = (header >> 8) & 0xff;
      if (opcode == 0x46) {
        ++compute_joins;
      } else if (opcode == 0x50) {
        dma_lengths.push_back(words[offset + 6]);
      }
      offset += ((header >> 16) & 0x3fff) + 2;
    }
    // Each interior transfer barrier covers compute, but only pending
    // copies require a DMA join. Exit can fold compute and must retain DMA.
    EXPECT_EQ(compute_joins, copy_at_exit ? 2u : 1u);
    EXPECT_EQ(dma_lengths, copy_at_exit
                               ? (std::vector<uint32_t>{kLength, 0, kLength, 0})
                               : (std::vector<uint32_t>{kLength, 0}));
    iree_hal_amd_gpu_pm4_command_invocation_deinitialize(&invocation);

    iree_hal_semaphore_t* done = nullptr;
    CreateSemaphore(&done);
    uint64_t uploaded = 1, executed = 2, downloaded = 3;
    IREE_ASSERT_OK(iree_hal_queue_upload_linear(
        queues_[0], {}, {1, &done, &uploaded}, source.data(), output, kLength,
        kLength + 4, nullptr));
    IREE_ASSERT_OK(iree_hal_queue_execute(
        queues_[0], {1, &done, &uploaded}, {1, &done, &executed}, recording,
        table, IREE_HAL_QUEUE_EXECUTE_FLAG_NONE));
    iree_hal_command_buffer_release(recording);
    std::vector<uint32_t> actual(kLength / sizeof(uint32_t));
    IREE_ASSERT_OK(iree_hal_queue_download_linear(
        queues_[1], {1, &done, &executed}, {1, &done, &downloaded}, output, 0,
        actual.data(), kLength, nullptr));
    iree_hal_buffer_release(output);
    IREE_ASSERT_OK(iree_hal_semaphore_wait(
        done, downloaded, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
    iree_hal_semaphore_release(done);
    for (size_t i = 0; i < actual.size(); ++i) {
      ASSERT_EQ(actual[i], source[i + (copy_at_exit ? 1 : 0)]) << i;
    }
  }
}

TEST_F(GpuNativeRecordingTest,
       RecordedTransfersPreserveDependenciesAndNeighbors) {
  using iree::hal::cts::Ref;
  constexpr uint32_t kRegionStride = 128 * 1024;
  constexpr uint32_t kBufferLength = 3 * kRegionStride;
  Ref<iree_hal_buffer_t> output;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool_, iree_hal_make_pool_reservation_request(kBufferLength, 8),
      iree_infinite_timeout(), output.out()));
  Ref<iree_hal_buffer_t> view;
  IREE_ASSERT_OK(iree_hal_buffer_subspan(output, 4, 2 * kRegionStride,
                                         iree_allocator_system(), view.out()));
  Ref<iree_hal_semaphore_t> done;
  CreateSemaphore(done.out());
  auto* timeline = done.get();
  uint64_t epoch = 0;
  const uint32_t guard = 0xCCCCCCCC;
  const uint8_t pattern = 0xA5;
  const iree_hal_memory_barrier_t memory = {
      .source_scope = IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE |
                      IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
      .target_scope = IREE_HAL_ACCESS_SCOPE_TRANSFER_READ |
                      IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE |
                      IREE_HAL_ACCESS_SCOPE_DISPATCH_READ |
                      IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
  };
  const iree_hal_barrier_t dependency = {
      .source_stage_mask =
          IREE_HAL_EXECUTION_STAGE_TRANSFER | IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .target_stage_mask =
          IREE_HAL_EXECUTION_STAGE_TRANSFER | IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .memory_barrier_count = 1,
      .memory_barriers = &memory,
  };
  for (bool indirect : {false, true}) {
    for (uint32_t length :
         {1u,   2u,   3u,   4u,   5u,   6u,    7u,    8u,    9u,     10u,
          11u,  12u,  13u,  14u,  15u,  16u,   24u,   32u,   64u,    128u,
          255u, 256u, 257u, 264u, 512u, 1024u, 4096u, 4100u, 65536u, 65537u}) {
      for (uint32_t offset : {0u, 1u, 4u}) {
        SCOPED_TRACE(::testing::Message()
                     << "indirect=" << indirect << " length=" << length
                     << " offset=" << offset);
        uint64_t initialized = ++epoch;
        IREE_ASSERT_OK(iree_hal_queue_fill_linear(
            queues_[0], {}, {1, &timeline, &initialized}, output, 0,
            kBufferLength, &guard, sizeof(guard), nullptr, 0));
        Ref<iree_hal_command_buffer_t> recording;
        IREE_ASSERT_OK(iree_hal_command_buffer_create(
            iree_hal_queue_family(queues_[0]), 0,
            IREE_HAL_COMMAND_CATEGORY_TRANSFER |
                IREE_HAL_COMMAND_CATEGORY_DISPATCH,
            indirect ? 1 : 0, recording.out()));
        IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
        const auto reference = [&](uint32_t displacement) {
          return indirect
                     ? iree_hal_make_indirect_buffer_ref(0, displacement,
                                                         length)
                     : iree_hal_make_buffer_ref(view, displacement, length);
        };
        std::vector<uint8_t> source(length);
        for (uint32_t i = 0; i < length; ++i) {
          source[i] = static_cast<uint8_t>(i * 3 + 1);
        }
        std::vector<uint8_t> expected(kBufferLength, 0xCC);
        std::memcpy(expected.data() + 4 + offset + kRegionStride, source.data(),
                    length);
        std::memset(expected.data() + 4 + offset, pattern, length);
        // Capture chunks within the public update limit while allowing the
        // dependent copy/fill to cross the bulk-transfer boundary.
        for (uint32_t position = 0; position < length;) {
          auto target = reference(offset + position);
          target.length = std::min<uint32_t>(
              length - position, IREE_HAL_COMMAND_BUFFER_MAX_UPDATE_SIZE);
          IREE_ASSERT_OK(iree_hal_command_buffer_update_buffer_linear(
              recording, source.data(), position, target, 0));
          position += static_cast<uint32_t>(target.length);
        }
        // Recorded updates own their captured input bytes.
        std::fill(source.begin(), source.end(), 0xDD);
        IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &dependency));
        if (length >= sizeof(uint32_t) && !(offset & 3)) {
          // The shader consumes the update and produces the copy input.
          const uint32_t increment = 17;
          auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
          config.workgroup_size[0] = 32;
          config.workgroup_size[1] = config.workgroup_size[2] = 1;
          const auto input = reference(offset);
          IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
              recording, executable_, function_, config,
              iree_make_const_byte_span(&increment, sizeof(increment)),
              {1, &input}, 0));
          IREE_ASSERT_OK(
              iree_hal_command_buffer_barrier(recording, &dependency));
          uint32_t first_word = 0;
          std::memcpy(&first_word, expected.data() + 4 + offset + kRegionStride,
                      sizeof(first_word));
          first_word += increment;
          std::memcpy(expected.data() + 4 + offset + kRegionStride, &first_word,
                      sizeof(first_word));
        }
        IREE_ASSERT_OK(iree_hal_command_buffer_copy_buffer_linear(
            recording, reference(offset), reference(offset + kRegionStride),
            0));
        IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &dependency));
        IREE_ASSERT_OK(iree_hal_command_buffer_fill_buffer_linear(
            recording, reference(offset), &pattern, sizeof(pattern), 0));
        const iree_hal_barrier_t release = {
            .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
            .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
            .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
        };
        IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &release));
        IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));
        const iree_hal_buffer_binding_t binding = {view, 0, 2 * kRegionStride};
        uint64_t executed = ++epoch;
        IREE_ASSERT_OK(iree_hal_queue_execute(
            queues_[0], {1, &timeline, &initialized}, {1, &timeline, &executed},
            recording, {indirect ? 1u : 0u, &binding}, 0));
        std::vector<uint8_t> actual(kBufferLength);
        uint64_t downloaded = ++epoch;
        IREE_ASSERT_OK(iree_hal_queue_download_linear(
            queues_[1], {1, &timeline, &executed}, {1, &timeline, &downloaded},
            output, 0, actual.data(), actual.size(), nullptr));
        IREE_ASSERT_OK(iree_hal_semaphore_wait(done, downloaded,
                                               iree_infinite_timeout(), 0));
        EXPECT_EQ(actual, expected);
      }
    }
  }
}

TEST_F(GpuNativeRecordingTest, CopyPacketsRespectPublicSourceExtent) {
  using iree::hal::cts::Ref;
  Ref<iree_hal_buffer_t> output;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool_, iree_hal_make_pool_reservation_request(4096, 8),
      iree_infinite_timeout(), output.out()));
  struct Copy {
    // Source ends exactly at the public range boundary where possible.
    uint32_t source_offset;
    // Destination alignment is independently required by the wide packet.
    uint32_t target_offset;
    // Publicly accessible bytes, without an implicit trailing source grant.
    uint32_t length;
    // Both operands admit one exact eight-byte scalar packet.
    bool wide;
  };
  for (const Copy copy : {Copy{4092, 0, 4, false},
                          {4088, 0, 8, true},
                          {4084, 0, 8, false},
                          {4088, 4, 8, false},
                          {4084, 0, 12, false},
                          {4080, 0, 16, false},
                          {4064, 0, 32, false},
                          {3840, 0, 256, false},
                          {3832, 0, 264, false}}) {
    SCOPED_TRACE(::testing::Message()
                 << copy.source_offset << " -> " << copy.target_offset
                 << " length=" << copy.length);
    Ref<iree_hal_command_buffer_t> recording;
    IREE_ASSERT_OK(iree_hal_command_buffer_create(
        iree_hal_queue_family(queues_[0]), 0,
        IREE_HAL_COMMAND_CATEGORY_TRANSFER, 0, recording.out()));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
    IREE_ASSERT_OK(iree_hal_command_buffer_copy_buffer_linear(
        recording,
        iree_hal_make_buffer_ref(output, copy.source_offset, copy.length),
        iree_hal_make_buffer_ref(output, copy.target_offset, copy.length), 0));
    IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));

    // Inspect before execution: an incorrect 32-bit packet can access another
    // page and fault the device instead of producing a recoverable test error.
    iree_hal_amd_gpu_pm4_command_invocation_t invocation;
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_command_invocation_initialize(
        recording, {}, nullptr, 0, &invocation));
    const auto& program = *invocation.program;
    const auto* words = reinterpret_cast<const uint32_t*>(
        program.resident.contents.data + program.entry.offset);
    uint32_t wide_count = 0;
    uint32_t dma_count = 0;
    uint32_t dispatch_count = 0;
    for (uint32_t offset = 0; offset < program.entry.word_count;) {
      const uint32_t header = words[offset];
      if (((header >> 8) & 0xff) == 0x40) {
        EXPECT_NE(words[offset + 1] & (1u << 16), 0u);
        ++wide_count;
      } else if (((header >> 8) & 0xff) == 0x50 && words[offset + 6]) {
        EXPECT_EQ(words[offset + 6], copy.length);
        ++dma_count;
      } else if (((header >> 8) & 0xff) == 0x15) {
        EXPECT_EQ(words[offset + 1], 1u);
        ++dispatch_count;
      }
      offset += ((header >> 16) & 0x3fff) + 2;
    }
    EXPECT_EQ(wide_count, copy.wide ? 1u : 0u);
    EXPECT_EQ(dma_count, 0u);
    EXPECT_EQ(dispatch_count, copy.wide ? 0u : 1u);
    iree_hal_amd_gpu_pm4_command_invocation_deinitialize(&invocation);
  }
}

TEST_F(GpuNativeRecordingTest, TransfersAndDispatchSharePendingNativeBindings) {
  // Keep the allocation pending while recording and submitting scalar work,
  // displaced bulk blits, and a fixed-size late-bound copy.
  constexpr std::pair<bool, size_t> cases[] = {{false, 4},
                                               {true, 4},
                                               {false, 16 * 1024 * 1024 + 8},
                                               {true, 1024 * 1024 + 8}};
  for (const auto& [indirect, copy_length] : cases) {
    SCOPED_TRACE(indirect);
    SCOPED_TRACE(copy_length);
    const size_t source_offset = 8;
    const size_t target_offset = source_offset + copy_length + 4;
    const size_t binding_length = target_offset + copy_length + 12;
    iree_hal_semaphore_t* gate = nullptr;
    iree_hal_semaphore_t* done = nullptr;
    CreateSemaphore(&gate);
    CreateSemaphore(&done);
    uint64_t one = 1, two = 2, three = 3;
    const auto request =
        iree_hal_make_pool_reservation_request(8 + binding_length, 1024);
    iree_hal_buffer_t* output = nullptr;
    IREE_ASSERT_OK(iree_hal_queue_alloca(queues_[0], {1, &gate, &one},
                                         {1, &done, &one}, pool_, 1, &request,
                                         &output));
    iree_hal_command_buffer_t* recording = nullptr;
    IREE_ASSERT_OK(iree_hal_command_buffer_create(
        iree_hal_queue_family(queues_[0]),
        IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT,
        IREE_HAL_COMMAND_CATEGORY_DISPATCH | IREE_HAL_COMMAND_CATEGORY_TRANSFER,
        indirect ? 3 : 0, &recording));
    const auto reference = [&](uint64_t offset, uint64_t length) {
      return indirect ? iree_hal_make_indirect_buffer_ref(2, offset, length)
                      : iree_hal_make_buffer_ref(output, 8 + offset, length);
    };
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
    const uint32_t guard = 0x31415926, pattern = 0xDEADC0DE;
    const uint32_t initial = 10, increment = 17;
    IREE_ASSERT_OK(iree_hal_command_buffer_fill_buffer_linear(
        recording, reference(0, IREE_HAL_WHOLE_BUFFER), &guard, sizeof(guard),
        0));
    // The fill can use a shader while the update uses a CP write. Their
    // overlapping writes need a memory dependency across those cache paths.
    const iree_hal_memory_barrier_t transfer_memory = {
        .source_scope = IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE,
        .target_scope = IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE,
    };
    const iree_hal_barrier_t transfer_dependency = {
        .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
        .target_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
        .memory_barrier_count = 1,
        .memory_barriers = &transfer_memory,
    };
    IREE_ASSERT_OK(
        iree_hal_command_buffer_barrier(recording, &transfer_dependency));
    IREE_ASSERT_OK(iree_hal_command_buffer_update_buffer_linear(
        recording, &initial, 0, reference(source_offset, 4), 0));
    if (copy_length > 4) {
      IREE_ASSERT_OK(iree_hal_command_buffer_fill_buffer_linear(
          recording, reference(source_offset + 4, copy_length - 4), &pattern,
          sizeof(pattern), 0));
    }
    const iree_hal_memory_barrier_t to_shader_memory = {
        .source_scope = IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE,
        .target_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_READ |
                        IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
    };
    const iree_hal_barrier_t to_shader = {
        .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
        .target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
        .memory_barrier_count = 1,
        .memory_barriers = &to_shader_memory,
    };
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &to_shader));
    auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
    config.workgroup_size[0] = 32;
    config.workgroup_size[1] = config.workgroup_size[2] = 1;
    const auto binding = reference(source_offset, 4);
    IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
        recording, executable_, function_, config,
        iree_make_const_byte_span(&increment, sizeof(increment)), {1, &binding},
        0));
    const iree_hal_memory_barrier_t to_transfer_memory = {
        .source_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
        .target_scope = IREE_HAL_ACCESS_SCOPE_TRANSFER_READ,
    };
    const iree_hal_barrier_t to_transfer = {
        .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
        .target_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
        .memory_barrier_count = 1,
        .memory_barriers = &to_transfer_memory,
    };
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &to_transfer));
    IREE_ASSERT_OK(iree_hal_command_buffer_copy_buffer_linear(
        recording, reference(source_offset, copy_length),
        reference(target_offset, copy_length), 0));
    const iree_hal_barrier_t release = {
        .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
        .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
        .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
    };
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &release));
    IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));
    std::array<iree_hal_buffer_binding_t, 3> table = {};
    table[2] = {output, 8, binding_length};
    IREE_ASSERT_OK(iree_hal_queue_execute(
        queues_[1], {1, &done, &one}, {1, &done, &two}, recording,
        {indirect ? table.size() : 0, table.data()}, 0));
    table.fill({});
    iree_hal_command_buffer_release(recording);
    std::vector<uint32_t> actual(binding_length / 4);
    IREE_ASSERT_OK(iree_hal_queue_download_linear(
        queues_[0], {1, &done, &two}, {1, &done, &three}, output, 8,
        actual.data(), binding_length, nullptr));
    iree_hal_buffer_release(output);
    IREE_ASSERT_OK(iree_hal_semaphore_signal(gate, one, nullptr));
    IREE_ASSERT_OK(iree_hal_semaphore_wait(done, three, iree_infinite_timeout(),
                                           IREE_ASYNC_WAIT_FLAG_NONE));
    std::vector<uint32_t> expected(actual.size(), guard);
    for (size_t offset : {source_offset, target_offset}) {
      std::fill_n(expected.begin() + offset / 4, copy_length / 4, pattern);
      expected[offset / 4] = initial + increment;
    }
    EXPECT_EQ(actual, expected);
    iree_hal_pool_stats_t statistics;
    iree_hal_pool_query_stats(pool_, &statistics);
    EXPECT_EQ(statistics.reservation_count, 0u);
    iree_hal_semaphore_release(done);
    iree_hal_semaphore_release(gate);
  }
}

// Public direct dispatch, direct-buffer recording, and reusable table recording
// share the same device-produced tuple and hidden native ABI expectations.
class GpuNativeInvocationTest : public GpuNativeRecordingTest {
 protected:
  void TearDown() override {
    if (HasFatalFailure()) {
      if (gate_) {
        IREE_EXPECT_OK(iree_hal_semaphore_signal(gate_, 1, nullptr));
      }
      // A synchronous admission failure leaves earlier accepted operations
      // valid. Join their actual last signals before returning pool storage.
      for (size_t i = 0; i < done_.size(); ++i) {
        if (submitted_values_[i]) {
          IREE_EXPECT_OK(iree_hal_semaphore_wait(done_[i], submitted_values_[i],
                                                 iree_infinite_timeout(), 0));
        }
      }
    }
    recordings_.clear();
    buffers_.clear();
    for (auto* semaphore : done_) {
      iree_hal_semaphore_release(semaphore);
    }
    iree_hal_semaphore_release(gate_);
    // Readback destinations remain members until every native use has joined.
    GpuNativeRecordingTest::TearDown();
  }
  // Storage survives assertion failure and the joined device teardown.
  std::array<std::array<uint32_t, 64 * 8>, 6> actual_ = {};
  // Captured timeline owners for each independent invocation.
  std::array<iree_hal_semaphore_t*, 6> done_ = {};
  // Last successfully accepted signal; teardown joins only submitted work.
  std::array<uint64_t, 6> submitted_values_ = {};
  // Holds asynchronous submissions until every caller capture is complete.
  iree_hal_semaphore_t* gate_ = nullptr;
  // Caller resources released early after their last submission captures them.
  std::vector<
      std::unique_ptr<iree_hal_buffer_t, decltype(&iree_hal_buffer_release)>>
      buffers_;
  // Immutable recordings retained until all intended invocations are submitted.
  std::vector<std::unique_ptr<iree_hal_command_buffer_t,
                              decltype(&iree_hal_command_buffer_release)>>
      recordings_;
};

TEST_F(GpuNativeInvocationTest, WholeCopyConstraintsCoverTransitiveBindings) {
  std::array<iree_hal_buffer_t*, 4> buffers;
  const uint64_t lengths[] = {64, 80, 96, 128};
  for (size_t i = 0; i < buffers.size(); ++i) {
    IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
        pool_, iree_hal_make_pool_reservation_request(lengths[i], 4),
        iree_infinite_timeout(), &buffers[i]));
    buffers_.emplace_back(buffers[i], iree_hal_buffer_release);
  }
  iree_hal_command_buffer_t* recording = nullptr;
  IREE_ASSERT_OK(iree_hal_command_buffer_create(
      iree_hal_queue_family(queues_[0]), IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT,
      IREE_HAL_COMMAND_CATEGORY_TRANSFER, 2, &recording));
  recordings_.emplace_back(recording, iree_hal_command_buffer_release);
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
  std::array<uint8_t, 64> source;
  for (size_t i = 0; i < source.size(); ++i) {
    source[i] = (uint8_t)(i * 7 + 3);
  }
  IREE_ASSERT_OK(iree_hal_command_buffer_update_buffer_linear(
      recording, source.data(), 0, iree_hal_make_buffer_ref(buffers[0], 0, 64),
      0));
  const iree_hal_memory_barrier_t memory = {
      .source_scope = IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE,
      .target_scope = IREE_HAL_ACCESS_SCOPE_TRANSFER_READ,
  };
  const iree_hal_barrier_t dependency = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
      .memory_barrier_count = 1,
      .memory_barriers = &memory,
  };
  const iree_hal_buffer_ref_t references[] = {
      iree_hal_make_buffer_ref(buffers[0], 7, IREE_HAL_WHOLE_BUFFER),
      iree_hal_make_indirect_buffer_ref(0, 23, IREE_HAL_WHOLE_BUFFER),
      iree_hal_make_indirect_buffer_ref(1, 39, IREE_HAL_WHOLE_BUFFER),
      iree_hal_make_buffer_ref(buffers[3], 71, IREE_HAL_WHOLE_BUFFER),
  };
  for (size_t i = 0; i < 3; ++i) {
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &dependency));
    IREE_ASSERT_OK(iree_hal_command_buffer_copy_buffer_linear(
        recording, references[i], references[i + 1], 0));
  }
  const iree_hal_barrier_t release = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
      .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
  };
  IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &release));
  IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));
  std::array<iree_hal_buffer_binding_t, 2> table = {
      {{buffers[1], 0, 80}, {buffers[2], 0, 92}}};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_queue_execute(queues_[0], {}, {}, recording,
                             {table.size(), table.data()}, 0));
  table[1].length = 96;
  CreateSemaphore(&done_[0]);
  uint64_t one = 1;
  IREE_ASSERT_OK(iree_hal_queue_execute(queues_[0], {}, {1, &done_[0], &one},
                                        recording, {table.size(), table.data()},
                                        0));
  submitted_values_[0] = one;
  IREE_ASSERT_OK(iree_hal_semaphore_wait(done_[0], one, iree_infinite_timeout(),
                                         IREE_ASYNC_WAIT_FLAG_NONE));
  std::array<uint8_t, 57> actual;
  IREE_ASSERT_OK(
      iree_hal_buffer_map_read(buffers[3], 71, actual.data(), actual.size()));
  EXPECT_EQ(memcmp(actual.data(), source.data() + 7, actual.size()), 0);
}

TEST_F(GpuNativeInvocationTest,
       InconsistentRecordingCannotSealPartialCommands) {
  iree_hal_command_buffer_t* recording = nullptr;
  IREE_ASSERT_OK(iree_hal_command_buffer_create(
      iree_hal_queue_family(queues_[0]), IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT,
      IREE_HAL_COMMAND_CATEGORY_TRANSFER, 2, &recording));
  recordings_.emplace_back(recording, iree_hal_command_buffer_release);
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
  IREE_ASSERT_OK(iree_hal_command_buffer_copy_buffer_linear(
      recording, iree_hal_make_indirect_buffer_ref(0, 0, IREE_HAL_WHOLE_BUFFER),
      iree_hal_make_indirect_buffer_ref(1, 8, IREE_HAL_WHOLE_BUFFER), 0));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_command_buffer_copy_buffer_linear(
          recording,
          iree_hal_make_indirect_buffer_ref(1, 0, IREE_HAL_WHOLE_BUFFER),
          iree_hal_make_indirect_buffer_ref(0, 0, IREE_HAL_WHOLE_BUFFER), 0));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_command_buffer_end(recording));
  std::array<iree_hal_amd_gpu_command_binding_t, 2> captured;
  iree_hal_amd_gpu_pm4_command_invocation_t invocation;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_amd_gpu_pm4_command_invocation_initialize(
                            recording, {}, captured.data(), 0, &invocation));
  iree_hal_amd_gpu_pm4_command_invocation_deinitialize(&invocation);
}

class GpuNativeIndirectTest
    : public GpuNativeInvocationTest,
      public ::testing::WithParamInterface<std::tuple<int, bool, bool>> {};

TEST_P(GpuNativeIndirectTest,
       DeviceCountsAndHiddenGeometryShareInvocationLifetime) {
  const auto [mode, dispatch_produced, native] = GetParam();
  iree_hal_executable_function_t producer, consumer;
  IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
      executable_, IREE_SV("image_counts"), &producer));
  IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
      executable_, IREE_SV("image_geometry"), &consumer));
  const auto flags =
      IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS |
      (native ? IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS : 0);
  constexpr size_t kLength = 64 * 8 * sizeof(uint32_t);
  constexpr uint32_t kMarker = 0xC1247A93;
  const uint32_t zero = 0;
  const std::array<std::array<uint32_t, 3>, 6> shapes = {
      {{3, 2, 2}, {2, 1, 1}, {2, 3, 1}, {0, 2, 2}, {2, 0, 2}, {2, 2, 0}}};
  CreateSemaphore(&gate_);
  ASSERT_FALSE(HasFatalFailure());
  iree_hal_command_buffer_t* shared_recording = nullptr;
  for (size_t invocation = 0; invocation < shapes.size(); ++invocation) {
    SCOPED_TRACE(invocation);
    const auto* family = iree_hal_queue_family(queues_[0]);
    auto* queue = queues_[invocation % queues_.size()];
    CreateSemaphore(&done_[invocation]);
    ASSERT_FALSE(HasFatalFailure());
    auto* timeline = done_[invocation];
    uint64_t one = 1, two = 2, three = 3, four = 4, five = 5;
    std::array<iree_hal_buffer_t*, 2> buffers = {};
    const auto request = iree_hal_make_pool_reservation_request(4096, 8);
    if (native) {
      // Native pointer bytes are authored by the caller and need known backing.
      for (auto& buffer : buffers) {
        IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
            pool_, request, iree_infinite_timeout(), &buffer));
        buffers_.emplace_back(buffer, iree_hal_buffer_release);
      }
      IREE_ASSERT_OK(iree_hal_queue_barrier(queue, {1, &gate_, &one},
                                            {1, &timeline, &one}, nullptr, 0));
    } else {
      const std::array<iree_hal_pool_reservation_request_t, 2> requests = {
          request, request};
      IREE_ASSERT_OK(iree_hal_queue_alloca(
          queue, {1, &gate_, &one}, {1, &timeline, &one}, pool_,
          requests.size(), requests.data(), buffers.data()));
      for (auto* buffer : buffers) {
        buffers_.emplace_back(buffer, iree_hal_buffer_release);
      }
    }
    submitted_values_[invocation] = one;
    const auto reference = [&](size_t index, uint64_t offset, uint64_t length) {
      return mode == 2
                 ? iree_hal_make_indirect_buffer_ref(index, offset, length)
                 : iree_hal_make_buffer_ref(buffers[index], 4 + offset, length);
    };
    auto config = iree_hal_make_static_dispatch_config(UINT32_MAX, UINT32_MAX,
                                                       UINT32_MAX);
    config.workgroup_size[0] = 8;
    config.workgroup_size[1] = config.workgroup_size[2] = 2;
    config.workgroup_count_ref = reference(0, 4080, 12);
    const auto output_ref = reference(1, 0, kLength);
    struct {
      // Caller-authored explicit native argument pointer.
      uint64_t output;
      // Caller-authored explicit native scalar.
      uint32_t marker;
    } native_arguments = {0, kMarker};
    if (native) {
      iree_hal_memory_scope_t scope;
      IREE_ASSERT_OK(iree_hal_device_group_resolve_memory_scope(
          group_, {IREE_HAL_MEMORY_SITE_PROGRAM, family}, &scope));
      iree_hal_buffer_native_binding_slot_t slot;
      IREE_ASSERT_OK(iree_hal_pool_resolve_binding(
          pool_, scope, IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS, &slot));
      native_arguments.output =
          iree_hal_buffer_native_binding(buffers[1], slot).device_address + 4;
    }
    const auto constants =
        native ? iree_make_const_byte_span(&native_arguments, 12)
               : iree_make_const_byte_span(&kMarker, 4);
    const iree_hal_buffer_ref_list_t bindings =
        native ? iree_hal_buffer_ref_list_empty()
               : iree_hal_buffer_ref_list_t{1, &output_ref};
    auto producer_config = iree_hal_make_static_dispatch_config(1, 1, 1);
    producer_config.workgroup_size[0] = 32;
    producer_config.workgroup_size[1] = producer_config.workgroup_size[2] = 1;
    const std::array<iree_hal_buffer_ref_t, 2> producer_refs = {
        reference(0, 4080, 12), reference(0, 0, 12)};
    iree_hal_command_buffer_t* recording = shared_recording;
    if (mode && !recording) {
      IREE_ASSERT_OK(iree_hal_command_buffer_create(
          family, 0, IREE_HAL_COMMAND_CATEGORY_DISPATCH, mode == 2 ? 2 : 0,
          &recording));
      recordings_.emplace_back(recording, iree_hal_command_buffer_release);
      IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
      const iree_hal_barrier_t acquire = {
          .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
          .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS |
                               IREE_HAL_EXECUTION_STAGE_DISPATCH,
          .flags = IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE,
      };
      IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &acquire));
      if (dispatch_produced) {
        IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
            recording, executable_, producer, producer_config, {},
            {producer_refs.size(), producer_refs.data()}, 0));
        const iree_hal_memory_barrier_t memory = {
            .source_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
            .target_scope = IREE_HAL_ACCESS_SCOPE_INDIRECT_COMMAND_READ,
        };
        const iree_hal_barrier_t dependency = {
            .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
            .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS,
            .memory_barrier_count = 1,
            .memory_barriers = &memory,
        };
        IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &dependency));
      }
      IREE_ASSERT_OK(
          iree_hal_command_buffer_dispatch(recording, executable_, consumer,
                                           config, constants, bindings, flags));
      const iree_hal_barrier_t release = {
          .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
          .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
          .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
      };
      IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &release));
      IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));
      if (mode == 2 && !native) {
        shared_recording = recording;
      }
    }
    const auto fill_region = iree_hal_fill_region_t{
        .row_length = 4096,
        .row_count = 1,
        .slice_count = 1,
    };
    const auto update_region = iree_hal_transfer_region_t{
        .row_length = 12,
        .row_count = 1,
        .slice_count = 1,
    };
    const std::array<iree_hal_transfer_operation_t, 2> initialize = {{
        {
            .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
            .fill =
                {
                    .target_buffer = buffers[1],
                    .region = &fill_region,
                    .pattern = &zero,
                    .pattern_length = 4,
                },
        },
        {
            .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE,
            .update =
                {
                    .source_buffer = shapes[invocation].data(),
                    .target_buffer = buffers[0],
                    .target_offset = 4,
                    .region = &update_region,
                },
        },
    }};
    IREE_ASSERT_OK(iree_hal_queue_transfer(
        queue, {1, &timeline, &one}, {1, &timeline, &two}, initialize.size(),
        initialize.data(), nullptr));
    submitted_values_[invocation] = two;
    uint64_t preceding = two;
    if (!mode || !dispatch_produced) {
      const std::array<iree_hal_buffer_ref_t, 2> direct_refs = {
          iree_hal_make_buffer_ref(buffers[0], 4084, 12),
          iree_hal_make_buffer_ref(buffers[0], 4, 12)};
      IREE_ASSERT_OK(iree_hal_queue_dispatch(
          queue, {1, &timeline, &two}, {1, &timeline, &three}, executable_,
          producer, producer_config, {},
          {direct_refs.size(), direct_refs.data()}, nullptr, 0));
      submitted_values_[invocation] = three;
      preceding = three;
    }
    if (mode) {
      std::array<iree_hal_buffer_binding_t, 2> table = {
          {{buffers[0], 4, 4092}, {buffers[1], 4, kLength}}};
      IREE_ASSERT_OK(iree_hal_queue_execute(
          queue, {1, &timeline, &preceding}, {1, &timeline, &four}, recording,
          {mode == 2 ? table.size() : 0, table.data()}, 0));
      table.fill({});
      if (recording != shared_recording) {
        recordings_.pop_back();
      }
    } else {
      IREE_ASSERT_OK(iree_hal_queue_dispatch(
          queue, {1, &timeline, &preceding}, {1, &timeline, &four}, executable_,
          consumer, config, constants, bindings, nullptr, flags));
    }
    submitted_values_[invocation] = four;
    const iree_hal_transfer_region_t download_region = {
        .row_length = kLength,
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t download = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download =
            {
                .source_buffer = buffers[1],
                .source_offset = 4,
                .target = actual_[invocation].data(),
                .region = &download_region,
            },
    };
    IREE_ASSERT_OK(iree_hal_queue_transfer(
        queues_[(invocation + 1) % queues_.size()], {1, &timeline, &four},
        {1, &timeline, &five}, 1, &download, nullptr));
    submitted_values_[invocation] = five;
    buffers_.clear();
  }
  recordings_.clear();
  IREE_ASSERT_OK(iree_hal_semaphore_signal(gate_, 1, nullptr));
  for (size_t invocation = 0; invocation < shapes.size(); ++invocation) {
    SCOPED_TRACE(invocation);
    IREE_ASSERT_OK(iree_hal_semaphore_wait(done_[invocation], 5,
                                           iree_infinite_timeout(),
                                           IREE_ASYNC_WAIT_FLAG_NONE));
    for (uint32_t z = 0; z < 4; ++z) {
      for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
          const bool launched = x < shapes[invocation][0] &&
                                y < shapes[invocation][1] &&
                                z < shapes[invocation][2];
          const std::array<uint32_t, 8> expected =
              launched ? std::array<uint32_t, 8>{shapes[invocation][0],
                                                 shapes[invocation][1],
                                                 shapes[invocation][2],
                                                 8,
                                                 2,
                                                 2,
                                                 kMarker,
                                                 3}
                       : std::array<uint32_t, 8>{};
          const size_t offset = (x + 4 * y + 16 * z) * 8;
          for (size_t field = 0; field < expected.size(); ++field) {
            EXPECT_EQ(actual_[invocation][offset + field], expected[field])
                << offset << ":" << field;
          }
        }
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(LaunchPaths, GpuNativeIndirectTest,
                         ::testing::Combine(::testing::Values(0, 1, 2),
                                            ::testing::Bool(),
                                            ::testing::Bool()));

class GpuNativePacketTest
    : public GpuNativeInvocationTest,
      public ::testing::WithParamInterface<std::tuple<int, int, int>> {};

TEST_P(GpuNativePacketTest, ShaderObservesCompleteInvocationOwnedPacket) {
  const auto [mode, count_mode, argument_mode] = GetParam();
  const bool indirect_counts = count_mode >= 2;
  const bool exact = count_mode == 1;
  const bool indirect_arguments = argument_mode >= 2;
  const auto* family = iree_hal_queue_family(queues_[0]);
  iree_hal_executable_function_t consumer, producer;
  IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
      executable_, IREE_SV("image_dispatch_packet"), &consumer));
  IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
      executable_, IREE_SV("image_counts"), &producer));
  iree_hal_memory_scope_t scope;
  IREE_ASSERT_OK(iree_hal_device_group_resolve_memory_scope(
      group_, {IREE_HAL_MEMORY_SITE_PROGRAM, family}, &scope));
  iree_hal_buffer_native_binding_slot_t slot;
  IREE_ASSERT_OK(iree_hal_pool_resolve_binding(
      pool_, scope, IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS, &slot));
  const iree_hal_dispatch_flags_t flags =
      (exact ? IREE_HAL_DISPATCH_FLAG_EXACT_WORKITEM_COUNT : 0) |
      (indirect_counts ? IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS : 0) |
      (argument_mode == 1 ? IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS
                          : 0) |
      (argument_mode == 2 ? IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_ARGUMENTS
                          : 0) |
      (argument_mode == 3 ? IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS
                          : 0);
  const std::array<std::array<uint32_t, 3>, 6> shapes = {
      {{3, 2, 2}, {2, 1, 1}, {2, 3, 1}, {0, 2, 2}, {2, 0, 2}, {2, 2, 0}}};
  const size_t invocation_count = indirect_counts ? shapes.size() : 3;
  constexpr uint32_t kMarker = 0xA319D457;
  constexpr size_t kResultLength = 24 * sizeof(uint32_t);
  std::array<uint64_t, 6> external_addresses = {};
  const uint32_t zero = 0;
  CreateSemaphore(&gate_);
  ASSERT_FALSE(HasFatalFailure());
  iree_hal_command_buffer_t* shared_recording = nullptr;
  for (size_t invocation = 0; invocation < invocation_count; ++invocation) {
    SCOPED_TRACE(invocation);
    auto* queue = queues_[invocation % queues_.size()];
    CreateSemaphore(&done_[invocation]);
    ASSERT_FALSE(HasFatalFailure());
    auto* timeline = done_[invocation];
    uint64_t one = 1, two = 2, three = 3, four = 4;
    std::array<iree_hal_buffer_t*, 2> buffers = {};
    for (auto& buffer : buffers) {
      IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
          pool_, iree_hal_make_pool_reservation_request(4096, 64),
          iree_infinite_timeout(), &buffer));
      buffers_.emplace_back(buffer, iree_hal_buffer_release);
    }
    const auto reference = [&](size_t index, uint64_t offset, uint64_t length) {
      return mode == 2
                 ? iree_hal_make_indirect_buffer_ref(index, offset, length)
                 : iree_hal_make_buffer_ref(buffers[index], offset, length);
    };
    struct {
      // Caller-supplied native shader pointer.
      uint64_t output;
      // Changing scalar proves external native arguments are bound per use.
      uint32_t marker;
    } native = {
        iree_hal_buffer_native_binding(buffers[1], slot).device_address,
        kMarker + (indirect_arguments ? (uint32_t)invocation : 0),
    };
    external_addresses[invocation] =
        iree_hal_buffer_native_binding(buffers[0], slot).device_address + 64;
    auto config = iree_hal_make_static_dispatch_config(
        shapes[invocation][0], shapes[invocation][1], shapes[invocation][2]);
    config.workgroup_size[0] = 8;
    config.workgroup_size[1] = 2;
    config.workgroup_size[2] = 1;
    config.dynamic_workgroup_local_memory = 512;
    if (exact) {
      config.workitem_count[0] = shapes[invocation][0] * 8 - 1;
      config.workitem_count[1] = shapes[invocation][1] * 2 - 1;
      config.workitem_count[2] = shapes[invocation][2];
    }
    if (indirect_counts) {
      config.workgroup_count_ref = reference(0, 4084, 12);
    }
    const auto binding = indirect_arguments ? reference(0, 64, 12)
                                            : reference(1, 0, kResultLength);
    const auto constants =
        argument_mode == 1   ? iree_make_const_byte_span(&native, 12)
        : indirect_arguments ? iree_const_byte_span_empty()
                             : iree_make_const_byte_span(&kMarker, 4);
    const iree_hal_buffer_ref_list_t bindings =
        argument_mode == 1 ? iree_hal_buffer_ref_list_empty()
                           : iree_hal_buffer_ref_list_t{1, &binding};
    const auto fill_region = iree_hal_fill_region_t{
        .row_length = kResultLength,
        .row_count = 1,
        .slice_count = 1,
    };
    const auto update_region = iree_hal_transfer_region_t{
        .row_length = 12,
        .row_count = 1,
        .slice_count = 1,
    };
    const std::array<iree_hal_transfer_operation_t, 3> initialize = {{
        {
            .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
            .fill =
                {
                    .target_buffer = buffers[1],
                    .region = &fill_region,
                    .pattern = &zero,
                    .pattern_length = 4,
                },
        },
        {
            .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE,
            .update =
                {
                    .source_buffer = shapes[invocation].data(),
                    .target_buffer = buffers[0],
                    .region = &update_region,
                },
        },
        {
            .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE,
            .update =
                {
                    .source_buffer = &native,
                    .target_buffer = buffers[0],
                    .target_offset = 64,
                    .region = &update_region,
                },
        },
    }};
    IREE_ASSERT_OK(
        iree_hal_queue_transfer(queue, {1, &gate_, &one}, {1, &timeline, &one},
                                initialize.size(), initialize.data(), nullptr));
    submitted_values_[invocation] = one;
    uint64_t preceding = one;
    if (indirect_counts && (!mode || count_mode == 2)) {
      const std::array<iree_hal_buffer_ref_t, 2> references = {
          iree_hal_make_buffer_ref(buffers[0], 4084, 12),
          iree_hal_make_buffer_ref(buffers[0], 0, 12)};
      auto produce_config = iree_hal_make_static_dispatch_config(1, 1, 1);
      produce_config.workgroup_size[0] = 32;
      produce_config.workgroup_size[1] = produce_config.workgroup_size[2] = 1;
      IREE_ASSERT_OK(iree_hal_queue_dispatch(
          queue, {1, &timeline, &one}, {1, &timeline, &two}, executable_,
          producer, produce_config, {}, {references.size(), references.data()},
          nullptr, 0));
      submitted_values_[invocation] = two;
      preceding = two;
    }
    if (mode) {
      auto* recording = shared_recording;
      if (!recording) {
        IREE_ASSERT_OK(iree_hal_command_buffer_create(
            family, 0,
            IREE_HAL_COMMAND_CATEGORY_DISPATCH |
                IREE_HAL_COMMAND_CATEGORY_TRANSFER,
            mode == 2 ? 2 : 0, &recording));
        recordings_.emplace_back(recording, iree_hal_command_buffer_release);
        IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
        const iree_hal_barrier_t acquire = {
            .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
            .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS |
                                 IREE_HAL_EXECUTION_STAGE_DISPATCH,
            .flags = IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE,
        };
        IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &acquire));
        if (count_mode >= 3) {
          const bool copy = count_mode == 4;
          if (copy) {
            IREE_ASSERT_OK(iree_hal_command_buffer_copy_buffer_linear(
                recording, reference(0, 0, 12), reference(0, 4084, 12), 0));
          } else {
            const std::array<iree_hal_buffer_ref_t, 2> references = {
                reference(0, 4084, 12), reference(0, 0, 12)};
            auto produce_config = iree_hal_make_static_dispatch_config(1, 1, 1);
            produce_config.workgroup_size[0] = 32;
            produce_config.workgroup_size[1] =
                produce_config.workgroup_size[2] = 1;
            IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
                recording, executable_, producer, produce_config, {},
                {references.size(), references.data()}, 0));
          }
          const iree_hal_memory_barrier_t memory = {
              .source_scope = static_cast<iree_hal_access_scope_t>(
                  copy ? IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE
                       : IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE),
              .target_scope = IREE_HAL_ACCESS_SCOPE_INDIRECT_COMMAND_READ,
          };
          const iree_hal_barrier_t dependency = {
              .source_stage_mask = static_cast<iree_hal_execution_stage_t>(
                  copy ? IREE_HAL_EXECUTION_STAGE_TRANSFER
                       : IREE_HAL_EXECUTION_STAGE_DISPATCH),
              .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS,
              .memory_barrier_count = 1,
              .memory_barriers = &memory,
          };
          IREE_ASSERT_OK(
              iree_hal_command_buffer_barrier(recording, &dependency));
        }
        IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
            recording, executable_, consumer, config, constants, bindings,
            flags));
        const iree_hal_barrier_t release = {
            .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
            .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
            .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
        };
        IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &release));
        IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));
        if (mode == 2 && indirect_counts && argument_mode != 1) {
          shared_recording = recording;
        }
      }
      std::array<iree_hal_buffer_binding_t, 2> table = {
          {{buffers[0], 0, 4096}, {buffers[1], 0, kResultLength}}};
      IREE_ASSERT_OK(iree_hal_queue_execute(
          queue, {1, &timeline, &preceding}, {1, &timeline, &three}, recording,
          {mode == 2 ? table.size() : 0, table.data()}, 0));
      table.fill({});
      if (recording != shared_recording) {
        recordings_.pop_back();
      }
    } else {
      IREE_ASSERT_OK(iree_hal_queue_dispatch(
          queue, {1, &timeline, &preceding}, {1, &timeline, &three},
          executable_, consumer, config, constants, bindings, nullptr, flags));
    }
    submitted_values_[invocation] = three;
    const iree_hal_transfer_region_t download_region = {
        .row_length = kResultLength,
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t download = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download =
            {
                .source_buffer = buffers[1],
                .target = actual_[invocation].data(),
                .region = &download_region,
            },
    };
    IREE_ASSERT_OK(iree_hal_queue_transfer(
        queues_[(invocation + 1) % queues_.size()], {1, &timeline, &three},
        {1, &timeline, &four}, 1, &download, nullptr));
    submitted_values_[invocation] = four;
    buffers_.clear();
  }
  recordings_.clear();
  iree_hal_executable_release(executable_);
  executable_ = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_signal(gate_, 1, nullptr));
  uint64_t kernel_object = 0;
  for (size_t invocation = 0; invocation < invocation_count; ++invocation) {
    SCOPED_TRACE(invocation);
    IREE_ASSERT_OK(iree_hal_semaphore_wait(done_[invocation], 4,
                                           iree_infinite_timeout(), 0));
    const auto& actual = actual_[invocation];
    if (!shapes[invocation][0] || !shapes[invocation][1] ||
        !shapes[invocation][2]) {
      for (size_t i = 0; i < kResultLength / sizeof(uint32_t); ++i) {
        EXPECT_EQ(actual[i], 0u);
      }
      continue;
    }
    const auto address = [&](size_t word) {
      return uint64_t{actual[word]} | (uint64_t{actual[word + 1]} << 32);
    };
    const uint16_t rank = indirect_counts || shapes[invocation][2] != 1 ? 3 : 2;
    EXPECT_EQ(actual[0], (uint32_t{rank} << 16) | 2u);
    EXPECT_EQ(actual[1], (2u << 16) | 8u);
    EXPECT_EQ(actual[2], 1u);
    EXPECT_EQ(actual[3], shapes[invocation][0] * 8 - (exact ? 1 : 0));
    EXPECT_EQ(actual[4], shapes[invocation][1] * 2 - (exact ? 1 : 0));
    EXPECT_EQ(actual[5], shapes[invocation][2]);
    EXPECT_EQ(actual[6], 0u);
    EXPECT_EQ(actual[7], 512u);
    if (!invocation) {
      kernel_object = address(8);
    }
    EXPECT_NE(kernel_object, 0u);
    EXPECT_EQ(kernel_object & 63u, 0u);
    EXPECT_EQ(address(8), kernel_object);
    EXPECT_NE(address(16), 0u);
    EXPECT_EQ(address(16) & 63u, 0u);
    EXPECT_NE(address(22), 0u);
    EXPECT_EQ(address(22) & 15u, 0u);
    EXPECT_EQ(address(10), address(22));
    EXPECT_NE(address(10), address(16));
    if (indirect_arguments) {
      EXPECT_EQ(address(10), external_addresses[invocation]);
    }
    for (size_t i = 12; i < 16; ++i) {
      EXPECT_EQ(actual[i], 0u);
    }
    EXPECT_EQ(actual[18], kMarker + (indirect_arguments ? invocation : 0));
    EXPECT_EQ(actual[19], 0u);
    EXPECT_EQ(actual[20], 0u);
    EXPECT_EQ(actual[21], 12u);
  }
}

INSTANTIATE_TEST_SUITE_P(PacketPaths, GpuNativePacketTest,
                         ::testing::Combine(::testing::Values(0, 1, 2),
                                            ::testing::Values(0, 1, 2, 3, 4),
                                            ::testing::Values(0, 1, 2, 3)));

class GpuCommandBufferTest : public GpuNativeTest,
                             public ::testing::WithParamInterface<bool> {};

TEST_P(GpuCommandBufferTest, SealedBlockPipelinesWithoutHostReplay) {
  Create();
  if (HasFatalFailure()) {
    return;
  }
  iree_hal_command_buffer_t* recording = nullptr;
  IREE_ASSERT_OK(iree_hal_command_buffer_create(
      iree_hal_queue_family(queues_[0]), IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT,
      IREE_HAL_COMMAND_CATEGORY_DISPATCH, 0, &recording));
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
  if (GetParam()) {
    const iree_hal_barrier_t barrier = {
        .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
        .target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
        .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
    };
    for (uint32_t i = 0; i < 10000; ++i) {
      IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &barrier));
    }
  }
  IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));
  iree_hal_amd_gpu_pm4_command_invocation_t invocation;
  IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_command_invocation_initialize(
      recording, {}, nullptr, 0, &invocation));
  EXPECT_LE(invocation.program->entry.word_count, 24u);
  EXPECT_EQ(invocation.program->dispatch_count, 0u);
  EXPECT_EQ(invocation.program->operation_count, GetParam() ? 1u : 0u);
  EXPECT_EQ(invocation.program->value_count, 3u);
  iree_hal_amd_gpu_pm4_command_invocation_deinitialize(&invocation);

  iree_hal_semaphore_t* done = nullptr;
  CreateSemaphore(&done);
  constexpr uint64_t kExecutions = 64;
  for (uint64_t value = 1; value <= kExecutions; ++value) {
    IREE_ASSERT_OK(iree_hal_queue_execute(
        queues_[0], iree_hal_semaphore_list_empty(), {1, &done, &value},
        recording, iree_hal_buffer_binding_table_empty(),
        IREE_HAL_QUEUE_EXECUTE_FLAG_NONE));
  }
  iree_hal_command_buffer_release(recording);
  IREE_ASSERT_OK(iree_hal_semaphore_wait(
      done, kExecutions, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
  iree_hal_semaphore_release(done);
  IREE_ASSERT_OK(iree_hal_device_trim(device_));
}

INSTANTIATE_TEST_SUITE_P(Recordings, GpuCommandBufferTest, ::testing::Bool());

}  // namespace
