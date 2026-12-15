// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

// The HAL executable registry also serves GTest suites. Keep Catch's assertion
// names while using that registry's linked Loom artifacts.
#define GTEST_DONT_DEFINE_FAIL 1
#define GTEST_DONT_DEFINE_SUCCEED 1

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "hrx_test_fixture.hpp"
#include "iree/hal/cts/util/registry.h"
#include "iree/hal/driver/amd/gpu/cts/testdata.h"
#include "iree/hal/driver/amd/gpu/target/identity.h"

namespace {

enum class Observation {
  kWait,
  kSynchronize,
  kSemaphore,
  kFence,
  kQuery,
  kEvent
};

class StreamVisibilityTest : public HrxTestFixture {
 protected:
  void Initialize() {
    std::array<char, 64> architecture = {};
    REQUIRE_OK(
        hrx().device_get_property(device_, HRX_DEVICE_PROPERTY_ARCHITECTURE,
                                  architecture.data(), architecture.size()));
    iree_hal_amd_gpu_target_identity_t identity;
    iree_status_t status = iree_hal_amd_gpu_target_identity_parse_artifact_key(
        iree_make_cstring_view(architecture.data()), &identity);
    if (!iree_status_is_ok(status)) {
      iree_status_fprint(stderr, status);
      iree_status_free(status);
      FAIL("cannot parse GPU artifact identity");
    }
    const auto images = iree::hal::cts::CtsRegistry::ListExecutableTargets(
        "hrx_dependent_chain");
    const auto* image =
        iree::hal::amd::gpu::cts::SelectExecutableTarget(images, identity);
    REQUIRE(image != nullptr);
    const auto data = image->data_fn(IREE_SV("dependent_chain.bin"));
    hrx_queue_t queue = FindProvisionedQueue(
        device_, HRX_QUEUE_ROLE_DISPATCH | HRX_QUEUE_ROLE_TRANSFER);
    hrx_executable_target_info_t target_info = {};
    REQUIRE_OK(hrx().queue_select_executable_target(
        queue, {.data = image->family, .size = std::strlen(image->family)},
        HRX_EXECUTABLE_TARGET_KIND_FLAG_EXACT, &target_info));
    const hrx_executable_load_options_t load_options = {
        .flags = HRX_EXECUTABLE_LOAD_FLAG_ALLOW_OPTIMIZATION,
    };
    REQUIRE_OK(hrx().executable_load_data(
        queue, target_info.target,
        {.data = data.data, .data_length = data.data_length}, &load_options,
        &executable_));
    REQUIRE_OK(hrx().executable_lookup_export_by_name(
        executable_, "dependent_chain", &ordinal_));
    REQUIRE_OK(hrx().stream_create(queue, 0, &streams_[0]));
    for (size_t i = 0; i < buffers_.size(); ++i) {
      const bool mapped = i != 1;
      REQUIRE_OK(hrx().mem_pool_allocate_buffer(
          mapped ? host_visible_source() : execution_source(), {kByteLength, 0},
          &buffers_[i]));
      if (mapped) {
        void* data = nullptr;
        REQUIRE_OK(hrx().buffer_map(buffers_[i], HRX_MAP_READ | HRX_MAP_WRITE,
                                    0, kByteLength, &data));
        mapped_[i] = static_cast<uint32_t*>(data);
      }
    }
    REQUIRE_OK(
        hrx().event_create(device_, HRX_EVENT_FLAG_DISABLE_TIMING, &event_));
  }

  ~StreamVisibilityTest() {
    // Assertion unwinding joins accepted work before mappings or code
    // disappear.
    for (hrx_stream_t stream : streams_) {
      if (stream) {
        ReportHrxTestFailure(
            "stream visibility completion",
            hrx().stream_synchronize(stream, HRX_WAIT_FLAG_NONE));
        hrx().stream_release(stream);
      }
    }
    hrx().queue_release(transfer_queue_);
    hrx().event_release(event_);
    for (size_t i = 0; i < buffers_.size(); ++i) {
      if (mapped_[i]) {
        ReportHrxTestFailure("stream visibility unmap",
                             hrx().buffer_unmap(buffers_[i]));
      }
      hrx().buffer_release(buffers_[i]);
    }
    hrx().executable_release(executable_);
  }

  void InitializeInput(uint32_t epoch) {
    for (uint32_t i = 0; i < kElementCount; ++i) {
      expected_[i] = mapped_[0][i] = epoch * 131 + i * 747796405u;
      mapped_[2][i] = ~expected_[i];
    }
  }

  void Dispatch(hrx_stream_t stream, size_t source, size_t target,
                uint32_t step, bool immediate = false) {
    const hrx_dispatch_config_t config = {
        .workgroup_count = {kElementCount / 256, 1, 1},
        .workgroup_size = {256, 1, 1},
    };
    const uint32_t constants[] = {kElementCount, step};
    const hrx_buffer_ref_t bindings[] = {
        {buffers_[source], 0, kByteLength},
        {buffers_[target], 0, kByteLength},
    };
    if (immediate) {
      REQUIRE_OK(hrx().stream_submit_dispatch(
          stream, hrx_stream_queue_follow(), executable_, ordinal_, &config,
          constants, sizeof(constants), bindings, 2,
          hrx().queue_barriers_system_acquire_release(),
          HRX_DISPATCH_FLAG_NONE));
    } else {
      REQUIRE_OK(hrx().stream_dispatch(stream, executable_, ordinal_, &config,
                                       constants, sizeof(constants), bindings,
                                       2, HRX_DISPATCH_FLAG_NONE));
    }
    std::array<uint32_t, kElementCount> next;
    for (uint32_t i = 0; i < kElementCount; ++i) {
      const uint32_t neighbor = expected_[(i + 257) & (kElementCount - 1)];
      next[i] = (expected_[i] ^ ((neighbor << 1) | (neighbor >> 31))) + step;
    }
    expected_ = next;
  }

  void Observe(hrx_stream_t stream, Observation observation,
               hrx_wait_flags_t flags = HRX_WAIT_FLAG_NONE) {
    if (observation != Observation::kSynchronize) {
      REQUIRE_OK(hrx().stream_flush(stream));
    }
    switch (observation) {
      case Observation::kWait:
        REQUIRE_OK(hrx().stream_wait(stream, flags));
        break;
      case Observation::kSynchronize:
        REQUIRE_OK(hrx().stream_synchronize(stream, flags));
        break;
      case Observation::kSemaphore: {
        hrx_timeline_point_t point;
        REQUIRE_OK(hrx().stream_get_timeline_position(stream, &point));
        REQUIRE_OK(hrx().semaphore_wait(point.semaphore, point.value,
                                        UINT64_MAX, flags));
        break;
      }
      case Observation::kFence: {
        hrx_timeline_point_t point;
        REQUIRE_OK(hrx().stream_get_timeline_position(stream, &point));
        hrx_fence_t fence = nullptr;
        REQUIRE_OK(hrx().fence_create_at(point.semaphore, point.value, &fence));
        const hrx_status_t status = hrx().fence_wait(fence, UINT64_MAX, flags);
        hrx().fence_release(fence);
        REQUIRE_OK(status);
        break;
      }
      case Observation::kQuery: {
        bool complete = false;
        while (!complete) {
          REQUIRE_OK(hrx().stream_query(stream, &complete));
        }
        break;
      }
      case Observation::kEvent:
        REQUIRE_OK(hrx().event_record(event_, stream));
        REQUIRE_OK(hrx().event_synchronize(event_, flags));
        break;
    }
    // No transfer or extra queue operation may repair the host visibility.
    for (uint32_t i = 0; i < kElementCount; ++i) {
      REQUIRE(mapped_[2][i] == expected_[i]);
    }
  }

  void CreateConsumer() {
    const uint32_t ordinal =
        hrx().queue_get_family_ordinal(hrx().stream_get_queue(streams_[0]));
    hrx_queue_family_info_t family;
    REQUIRE_OK(hrx().device_query_queue_family(device_, ordinal, &family));
    if (family.maximum_queue_count == family.provisioned_queue_count) {
      SKIP("selected family cannot acquire an independent consumer queue");
    }
    hrx_queue_t queue = nullptr;
    REQUIRE_OK(
        AcquireQueueWaitingForRetirement(device_, ordinal, nullptr, &queue));
    const hrx_status_t status = hrx().stream_create(queue, 0, &streams_[1]);
    hrx().queue_release(queue);
    REQUIRE_OK(status);
    REQUIRE(hrx().stream_get_queue(streams_[0]) !=
            hrx().stream_get_queue(streams_[1]));
  }

  static constexpr uint32_t kElementCount = 4096;
  static constexpr size_t kByteLength = kElementCount * sizeof(uint32_t);
  // Executable containing the same cross-workgroup recurrence as the benchmark.
  hrx_executable_t executable_ = nullptr;
  // Reflected recurrence export index.
  uint32_t ordinal_ = 0;
  // Producer and optional independently acquired consumer timelines.
  std::array<hrx_stream_t, 2> streams_ = {};
  // Acquired only for a transfer family without a provisioned queue.
  hrx_queue_t transfer_queue_ = nullptr;
  // Coherent input, device-local intermediate, and coherent output allocations.
  std::array<hrx_buffer_t, 3> buffers_ = {};
  // Persistent mappings kept alive through the final public observation.
  std::array<uint32_t*, 3> mapped_ = {};
  // Event capturing the producer or final consumer's flushed timeline.
  hrx_event_t event_ = nullptr;
  // Independent host recurrence; no device readback participates in this value.
  std::array<uint32_t, kElementCount> expected_ = {};
};

TEST_CASE_METHOD(StreamVisibilityTest,
                 "Stream boundaries publish mapped dispatch payloads",
                 "[stream][visibility]") {
  const auto observation = GENERATE(
      Observation::kWait, Observation::kSynchronize, Observation::kSemaphore,
      Observation::kFence, Observation::kQuery, Observation::kEvent);
  const hrx_wait_flags_t flags =
      GENERATE(HRX_WAIT_FLAG_NONE, HRX_WAIT_FLAG_YIELD, HRX_WAIT_FLAG_ACTIVE,
               HRX_WAIT_FLAG_YIELD | HRX_WAIT_FLAG_ACTIVE);
  CAPTURE(observation, flags);
  const bool explicit_barrier = GENERATE(false, true);
  Initialize();
  for (uint32_t epoch = 1; epoch <= 3; ++epoch) {
    InitializeInput(epoch);
    Dispatch(streams_[0], 0, 1, 1);
    Dispatch(streams_[0], 1, 2, 2);
    if (explicit_barrier) {
      REQUIRE_OK(hrx().stream_barrier(streams_[0], nullptr));
    }
    Dispatch(streams_[0], 2, 1, 3);
    Dispatch(streams_[0], 1, 2, 4);
    Observe(streams_[0], observation, flags);
  }
}

TEST_CASE_METHOD(StreamVisibilityTest,
                 "Stream dependencies order transfers and dispatches",
                 "[stream][visibility]") {
  Initialize();
  const uint32_t pattern = 0xABCD1234u;
  expected_.fill(pattern);
  REQUIRE_OK(hrx().stream_fill_buffer_linear(
      streams_[0], buffers_[1], 0, kByteLength, &pattern, sizeof(pattern)));
  Dispatch(streams_[0], 1, 2, 1);
  REQUIRE_OK(hrx().stream_copy_buffer_linear(streams_[0], buffers_[2], 0,
                                             buffers_[1], 0, kByteLength));
  Dispatch(streams_[0], 1, 2, 2);
  Observe(streams_[0], Observation::kQuery);
}

TEST_CASE_METHOD(StreamVisibilityTest,
                 "One stream event covers transfers on every copy engine",
                 "[stream][visibility][event]") {
  Initialize();
  hrx_stream_t stream = streams_[0];
  const auto primary_family =
      hrx().queue_get_family_ordinal(hrx().stream_get_queue(stream));
  const auto* barriers = hrx().queue_barriers_system_acquire_release();
  constexpr uint32_t kPadding = 0x1234ABCDu;
  constexpr size_t kRowBytes = 256 * sizeof(uint32_t);
  const hrx_transfer_region_t rows = {
      .row_length = kRowBytes - sizeof(kPadding),
      .row_count = kByteLength / kRowBytes,
      .slice_count = 1,
      .source_strides = {kRowBytes, 0},
      .target_strides = {kRowBytes, 0},
  };
  const hrx_fill_region_t padding = {
      .row_length = sizeof(kPadding),
      .row_count = rows.row_count,
      .slice_count = 1,
      .target_strides = rows.target_strides,
  };
  const hrx_transfer_operation_t upload[] = {
      {
          .type = HRX_TRANSFER_OPERATION_TYPE_COPY,
          .copy = {buffers_[0], 0, buffers_[1], 0, &rows},
      },
      {
          .type = HRX_TRANSFER_OPERATION_TYPE_FILL,
          .fill = {buffers_[1], kRowBytes - sizeof(kPadding), &padding,
                   &kPadding, sizeof(kPadding)},
      },
  };
  const hrx_transfer_region_t linear = {kByteLength, 1, 1, {}, {}};
  const hrx_transfer_operation_t download = {
      .type = HRX_TRANSFER_OPERATION_TYPE_COPY,
      .copy = {buffers_[1], 0, buffers_[2], 0, &linear},
  };
  for (uint32_t i = 0; i < hrx().device_queue_family_count(device_); ++i) {
    CAPTURE(i);
    hrx_queue_family_info_t family;
    REQUIRE_OK(hrx().device_query_queue_family(device_, i, &family));
    if (!(family.roles & HRX_QUEUE_ROLE_TRANSFER)) {
      continue;
    }
    auto selection = hrx_stream_queue_follow();
    if (i != primary_family) {
      hrx_queue_t queue = hrx().device_get_queue(device_, i, 0);
      if (!queue) {
        REQUIRE_OK(AcquireQueueWaitingForRetirement(device_, i, nullptr,
                                                    &transfer_queue_));
        queue = transfer_queue_;
      }
      selection = hrx_stream_queue_exact(queue);
    }
    InitializeInput(i + 1);
    for (size_t j = 255; j < kElementCount; j += 256) {
      expected_[j] = kPadding;
    }
    REQUIRE_OK(
        hrx().stream_submit_transfer(stream, selection, 2, upload, barriers));
    Dispatch(stream, 1, 2, 1, /*immediate=*/true);
    Dispatch(stream, 2, 1, 2, /*immediate=*/true);
    REQUIRE_OK(hrx().stream_submit_transfer(stream, selection, 1, &download,
                                            barriers));
    Observe(stream, Observation::kEvent);
    hrx().queue_release(transfer_queue_);
    transfer_queue_ = nullptr;
  }
}

TEST_CASE_METHOD(StreamVisibilityTest,
                 "A terminal barrier publishes writes on the stream timeline",
                 "[stream][visibility]") {
  Initialize();
  InitializeInput(1);
  hrx_stream_t stream = streams_[0];
  constexpr uint32_t pattern = 0x16A2BD7Cu;
  expected_.fill(pattern);
  const hrx_buffer_barrier_t range = {
      .source_scope = HRX_ACCESS_SCOPE_TRANSFER_WRITE,
      .target_scope = HRX_ACCESS_SCOPE_HOST_READ,
      .buffer_ref = {buffers_[2], 0, kByteLength},
  };
  const hrx_barrier_t barrier = {
      .source_stage_mask = HRX_EXECUTION_STAGE_TRANSFER,
      .target_stage_mask = HRX_EXECUTION_STAGE_HOST,
      .buffer_barrier_count = 1,
      .buffer_barriers = &range,
  };
  const bool immediate = GENERATE(false, true);
  if (immediate) {
    // The direct producer has its own completion point. The stream joins it
    // through ordinary admission instead of publishing an unaccepted tail.
    hrx_timeline_point_t point;
    REQUIRE_OK(hrx().stream_get_timeline_position(stream, &point));
    REQUIRE(point.value == 0);
    hrx_semaphore_t completion = nullptr;
    REQUIRE_OK(hrx().semaphore_create(device_, 0, &completion));
    uint64_t written = 1;
    const hrx_semaphore_list_t signals = {&completion, &written, 1};
    const hrx_barrier_list_t empty = {};
    const hrx_queue_barriers_t bare = {&empty, &empty};
    REQUIRE_OK(hrx().queue_fill_linear(hrx().stream_get_queue(stream), nullptr,
                                       &signals, buffers_[2], 0, kByteLength,
                                       &pattern, sizeof(pattern), &bare));
    REQUIRE_OK(hrx().stream_wait_on(stream, {completion, written}));
    hrx().semaphore_release(completion);
    REQUIRE_OK(hrx().stream_get_timeline_position(stream, &point));
    REQUIRE(point.value == written);
  } else {
    // A leading barrier and a following payload share the recording.
    REQUIRE_OK(hrx().stream_barrier(stream, nullptr));
    REQUIRE_OK(hrx().stream_fill_buffer_linear(
        stream, buffers_[2], 0, kByteLength, &pattern, sizeof(pattern)));
  }
  hrx_timeline_point_t before;
  REQUIRE_OK(hrx().stream_get_timeline_position(stream, &before));
  REQUIRE(before.value == (immediate ? 1u : 0u));
  SECTION("Deferred full barrier") {
    REQUIRE_OK(hrx().stream_barrier(stream, nullptr));
    REQUIRE_OK(hrx().stream_flush(stream));
  }
  SECTION("Full barrier at flush") {
    REQUIRE_OK(hrx().stream_barrier(stream, nullptr));
    REQUIRE_OK(hrx().stream_flush_with_barrier(stream, nullptr));
  }
  SECTION("Explicit terminal range") {
    REQUIRE_OK(hrx().stream_flush_with_barrier(stream, &barrier));
  }
  hrx_timeline_point_t after;
  REQUIRE_OK(hrx().stream_get_timeline_position(stream, &after));
  REQUIRE(after.value == before.value + 1);
  Observe(stream, Observation::kWait);
}

TEST_CASE_METHOD(StreamVisibilityTest,
                 "Stream event hands dispatch data to another queue",
                 "[stream][visibility][event]") {
  Initialize();
  CreateConsumer();
  for (uint32_t epoch = 1; epoch <= 3; ++epoch) {
    InitializeInput(epoch);
    Dispatch(streams_[0], 0, 1, 1);
    REQUIRE_OK(hrx().event_record(event_, streams_[0]));
    REQUIRE_OK(hrx().stream_wait_event(streams_[1], event_));
    Dispatch(streams_[1], 1, 2, 2);
    Observe(streams_[1], Observation::kWait);
  }
}

}  // namespace
