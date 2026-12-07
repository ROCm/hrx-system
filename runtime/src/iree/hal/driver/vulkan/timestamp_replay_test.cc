// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "iree/hal/cts/util/test_base.h"
#include "iree/hal/driver/vulkan/queue.h"

namespace iree::hal::cts {

class TimestampReplayTest : public CtsTestBase<> {
 protected:
  // Match the shared CTS transfer consumer and guard layout.
  static constexpr iree_device_size_t kPayloadLength = 128 * 1024;
  static constexpr iree_device_size_t kRangeLength = 64 + kPayloadLength;
  static constexpr uint64_t kGuard = UINT64_C(0xCA7ECA7ECA7ECA7E);
  static constexpr uint32_t kPattern = 0x12345678;

  void SetUp() override {
    CtsTestBase::SetUp();
    if (HasFatalFailure() || IsSkipped()) {
      return;
    }
    const auto* queues =
        iree_hal_device_spec_queues(iree_hal_device_spec(device_));
    const auto required =
        IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_INDIRECT_COMMAND_TIMESTAMPS;
    for (iree_host_size_t i = 0; i < queues->family_count; ++i) {
      if (queues->families[i].provisioned_queue_count &&
          iree_all_bits_set(queues->families[i].flags, required) &&
          iree_all_bits_set(queues->families[i].role_flags,
                            IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER)) {
        queue_ = iree_hal_device_queue(device_, i, 0);
        break;
      }
    }
    if (!queue_) {
      GTEST_SKIP() << "No queue family supports these command timestamps";
    }
    const auto* spec =
        iree_hal_queue_family_spec(iree_hal_queue_family(queue_));
    ASSERT_GT(spec->timestamp_frequency_hz, 0u);
    ASSERT_GE(spec->timestamp_valid_bits, 1u);
    ASSERT_LE(spec->timestamp_valid_bits, 64u);
    tick_mask_ = UINT64_MAX >> (64 - spec->timestamp_valid_bits);
    // Pure transfer buffers must suffice, including for native polyfills.
    IREE_ASSERT_OK(
        CreateDevicePool(IREE_HAL_BUFFER_USAGE_TRANSFER, pool_.out()));
  }

  static iree_hal_buffer_ref_t RefAt(iree_device_size_t offset,
                                     iree_device_size_t length = 8) {
    return iree_hal_make_indirect_buffer_ref(0, offset, length);
  }

  void Allocate(iree_device_size_t length, iree_hal_buffer_t** out_buffer) {
    IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
        pool_, iree_hal_make_pool_reservation_request(length, 8),
        iree_infinite_timeout(), out_buffer));
    std::vector<uint64_t> initial(length / 8, kGuard);
    IREE_ASSERT_OK(UploadBufferData(initial.data(), *out_buffer, 0, length));
  }

  void Begin(iree_hal_command_buffer_mode_t mode,
             iree_hal_command_buffer_t** out_command_buffer) {
    IREE_ASSERT_OK(iree_hal_command_buffer_create(
        iree_hal_queue_family(queue_), mode, IREE_HAL_COMMAND_CATEGORY_TRANSFER,
        1, out_command_buffer));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(*out_command_buffer));
  }

  void Record(iree_hal_command_buffer_mode_t mode,
              iree_hal_command_buffer_t** out_command_buffer) {
    Begin(mode, out_command_buffer);
    if (HasFatalFailure()) {
      return;
    }
    auto* command_buffer = *out_command_buffer;
    IREE_ASSERT_OK(iree_hal_command_buffer_timestamp(
        command_buffer, IREE_HAL_EXECUTION_STAGE_TRANSFER,
        IREE_HAL_EXECUTION_STAGE_TRANSFER, RefAt(56), 0));
    IREE_ASSERT_OK(iree_hal_command_buffer_fill_buffer_linear(
        command_buffer, RefAt(64, kPayloadLength), &kPattern, sizeof(kPattern),
        IREE_HAL_FILL_FLAG_NONE));
    const iree_hal_memory_barrier_t overwrite_memory = {
        .source_scope = IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE,
        .target_scope = IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE,
    };
    const iree_hal_barrier_t overwrite = {
        .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
        .target_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
        .memory_barrier_count = 1,
        .memory_barriers = &overwrite_memory,
    };
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(command_buffer, &overwrite));
    IREE_ASSERT_OK(iree_hal_command_buffer_timestamp(
        command_buffer, IREE_HAL_EXECUTION_STAGE_TRANSFER,
        IREE_HAL_EXECUTION_STAGE_TRANSFER, RefAt(64), 0));
    const iree_hal_memory_barrier_t memory_barrier = {
        .source_scope = IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE,
        .target_scope = IREE_HAL_ACCESS_SCOPE_TRANSFER_READ,
    };
    const iree_hal_barrier_t consume = {
        .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
        .target_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
        .memory_barrier_count = 1,
        .memory_barriers = &memory_barrier,
    };
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(command_buffer, &consume));
    // The fill overwrites the end timestamp's location: capture must follow
    // its completion. Resolving only at command-buffer end would also make
    // this consumer stale.
    IREE_ASSERT_OK(iree_hal_command_buffer_copy_buffer_linear(
        command_buffer, RefAt(56, 16), RefAt(24, 16), 0));
    const iree_hal_barrier_t publish = {
        .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
        .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
        .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
    };
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(command_buffer, &publish));
    IREE_ASSERT_OK(iree_hal_command_buffer_end(command_buffer));
  }

  void ExecuteWithClockBounds(iree_hal_command_buffer_t* command_buffer,
                              iree_hal_buffer_binding_t binding,
                              std::array<uint64_t, 2>* out_bounds) {
    Ref<iree_hal_buffer_t> outer;
    Allocate(sizeof(*out_bounds), outer.out());
    ASSERT_FALSE(HasFatalFailure());
    SemaphoreList before(device_, {0}, {1});
    SemaphoreList after(device_, {0}, {1});
    SemaphoreList done(device_, {0}, {1});
    IREE_ASSERT_OK(
        iree_hal_queue_timestamp(queue_, {}, before, outer, 0, nullptr, 0));
    IREE_ASSERT_OK(iree_hal_queue_execute(queue_, before, after, command_buffer,
                                          {1, &binding}, 0));
    IREE_ASSERT_OK(
        iree_hal_queue_timestamp(queue_, after, done, outer, 8, nullptr, 0));
    IREE_ASSERT_OK(iree_hal_semaphore_list_wait(done, iree_infinite_timeout(),
                                                IREE_ASYNC_WAIT_FLAG_NONE));
    IREE_ASSERT_OK(
        DownloadBufferData(outer, 0, out_bounds->data(), sizeof(*out_bounds)));
  }

  // Pool backing retained until every test-local buffer is released.
  Ref<iree_hal_pool_t> pool_;
  // Borrowed provisioned queue in a timestamp-capable family.
  iree_hal_queue_t* queue_ = nullptr;
  // Valid bits used for modulo clock differences.
  uint64_t tick_mask_ = 0;
};

TEST_P(TimestampReplayTest, TraceQueryCopyAndScatter) {
  auto* queue = reinterpret_cast<iree_hal_vulkan_queue_t*>(queue_);
  const auto frequency =
      iree_hal_queue_family_spec(iree_hal_queue_family(queue_))
          ->timestamp_frequency_hz;
  auto& pipeline = queue->timestamp_pipeline;
  for (uint32_t shape : {0u, 2u, 64u, 65u}) {
    const bool split = shape == 0;
    const uint32_t count = split ? 2 : shape;
    SCOPED_TRACE(shape);
    // The operation and publication schedule is identical in every arm.
    // Only the producer scope of the private dependency changes.
    for (int mode : {0, 1, 0, 2, 0, 1}) {
      SCOPED_TRACE(mode);
      IREE_ASSERT_OK(iree_hal_device_trim(device_));
      iree_slim_mutex_lock(&queue->submission_mutex);
      pipeline.observed_state = nullptr;
      pipeline.probe = true;
      pipeline.probe_stages =
          mode >= 1 ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : 0;
      pipeline.probe_access = mode == 2 ? VK_ACCESS_2_SHADER_WRITE_BIT : 0;
      iree_slim_mutex_unlock(&queue->submission_mutex);
      const auto length = split ? kRangeLength : (count + 1) * 16;
      Ref<iree_hal_buffer_t> buffer;
      Allocate(split ? length : 3 * length, buffer.out());
      ASSERT_FALSE(HasFatalFailure());
      Ref<iree_hal_command_buffer_t> commands;
      if (split) {
        Record(0, commands.out());
      } else {
        Begin(0, commands.out());
        ASSERT_FALSE(HasFatalFailure());
        for (uint32_t i = 0; i < count; ++i) {
          IREE_ASSERT_OK(iree_hal_command_buffer_timestamp(
              commands, 0, 0, RefAt(8 + i * 16), 0));
        }
        IREE_ASSERT_OK(iree_hal_command_buffer_end(commands));
      }
      ASSERT_FALSE(HasFatalFailure());
      std::vector<uint64_t> native(count * 2);
      std::vector<uint64_t> resolved(count);
      std::vector<uint64_t> previous(count, kGuard);
      std::vector<uint64_t> actual(length / 8);
      std::vector<uint64_t> intervals;
      std::vector<uint64_t> windows;
      const uint32_t iterations = 384;
      uint32_t observed = 0;
      uint32_t invalid_native = 0;
      uint32_t bad_resolve = 0;
      uint32_t bad_scatter = 0;
      uint32_t prior_matches = 0;
      uint32_t failed = 0;
      for (uint32_t iteration = 0; iteration < iterations; ++iteration) {
        const auto offset = split ? 0 : (iteration % 3) * length;
        std::array<uint64_t, 2> bounds;
        ExecuteWithClockBounds(commands, {buffer, offset, length}, &bounds);
        ASSERT_FALSE(HasFatalFailure());
        const uint64_t duration = (bounds[1] - bounds[0]) & tick_mask_;
        windows.push_back(duration);
        IREE_ASSERT_OK(
            DownloadBufferData(buffer, offset, actual.data(), length));
        if (split) {
          ASSERT_EQ(actual[3], actual[7]);
          ASSERT_EQ(actual[4], actual[8]);
          ASSERT_EQ(actual[6], kGuard);
          ASSERT_EQ(actual[9], (uint64_t{kPattern} << 32) | kPattern);
        }
        // Native storage stays allocated until trim. Ignore a closing clock
        // that happened to reuse this uncached slot and reset its queries.
        iree_slim_mutex_lock(&queue->submission_mutex);
        const auto* state = pipeline.observed_state;
        iree_slim_mutex_unlock(&queue->submission_mutex);
        if (state) {
          ++observed;
          IREE_ASSERT_OK(iree_vkGetQueryPoolResults(
              IREE_VULKAN_DEVICE(&queue->syms), queue->logical_device,
              state->queries, 0, count, native.size() * sizeof(uint64_t),
              native.data(), 2 * sizeof(uint64_t),
              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT));
          IREE_ASSERT_OK(DownloadBufferData(state->resolve_buffer, 0,
                                            resolved.data(), count * 8));
          if (split) {
            intervals.push_back((native[2] - native[0]) & tick_mask_);
          }
        }
        bool mismatch = false;
        for (uint32_t i = 0; i < count; ++i) {
          const uint64_t value = actual[split ? 7 + i : i * 2 + 1];
          if (!split) {
            ASSERT_EQ(actual[i * 2], kGuard);
          }
          bool out_of_range = ((value - bounds[0]) & tick_mask_) > duration;
          if (state) {
            ASSERT_NE(native[i * 2 + 1], 0u);
            invalid_native +=
                ((native[i * 2] - bounds[0]) & tick_mask_) > duration;
            bad_resolve += resolved[i] != native[i * 2];
            bad_scatter += value != resolved[i];
            prior_matches += value != resolved[i] && value == previous[i];
            out_of_range |= value != resolved[i] || value != native[i * 2];
            previous[i] = resolved[i];
          }
          if (out_of_range && !mismatch && failed < 2) {
            std::printf(
                "witness shape=%u mode=%d iteration=%u slot=%u "
                "bounds=[%llu,%llu] observed=%d query=%llu private=%llu "
                "output=%llu\n",
                shape, mode, iteration, i, (unsigned long long)bounds[0],
                (unsigned long long)bounds[1], state != nullptr,
                (unsigned long long)native[i * 2],
                (unsigned long long)resolved[i], (unsigned long long)value);
          }
          mismatch |= out_of_range;
        }
        failed += mismatch;
      }
      ASSERT_GT(observed, 0u);
      std::sort(intervals.begin(), intervals.end());
      std::sort(windows.begin(), windows.end());
      std::printf(
          "trace shape=%u mode=%d iterations=%u observed=%u failed=%u "
          "invalid_native=%u bad_resolve=%u bad_scatter=%u prior_matches=%u "
          "split_median_us=%.3f window_median_us=%.3f\n",
          shape, mode, iterations, observed, failed, invalid_native,
          bad_resolve, bad_scatter, prior_matches,
          split ? (1e6 * intervals[intervals.size() / 2]) / frequency : 0.0,
          (1e6 * windows[windows.size() / 2]) / frequency);
    }
  }
}

CTS_REGISTER_TEST_SUITE(TimestampReplayTest);

}  // namespace iree::hal::cts
