// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <semaphore>
#include <vector>

#include "binding/common/context.h"
#include "binding/common/stream.h"
#include "binding/hip/api.h"
#include "binding/hip/hip_dso_test_util.h"
#include "binding/hip/stream.h"
#include "iree/hal/cts/util/profile_test_util.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

// Fail only this stream's timeline. No GPU fault or outstanding device wait
// is needed to tell exactly which producers a public HIP operation observes.
void FailProducer(iree_hal_streaming_stream_t* stream) {
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_hal_streaming_execute_host_operation(
          stream,
          +[](void*) {
            return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
          },
          nullptr));
}

class HipMemoryInteropApiTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_TRUE(dso_.Open()) << dso_.error();
    const auto initialize = dso_.Resolve<decltype(&hipInit)>("hipInit");
    ASSERT_NE(initialize, nullptr);
    ASSERT_EQ(hipSuccess, initialize(0));
  }

  static void TearDownTestSuite() {
    if (dso_.is_open()) {
      const auto deinitialize =
          dso_.Resolve<decltype(&hipHALDeinit)>("hipHALDeinit");
      ASSERT_NE(deinitialize, nullptr);
      EXPECT_EQ(hipSuccess, deinitialize());
      EXPECT_TRUE(dso_.Close()) << dso_.error();
    }
  }

  void SetUp() override {
    allocate_ = dso_.Resolve<decltype(&hipMalloc)>("hipMalloc");
    allocate_async_ = dso_.Resolve<decltype(&hipMallocAsync)>("hipMallocAsync");
    free_ = dso_.Resolve<decltype(&hipFree)>("hipFree");
    allocate_host_ = dso_.Resolve<decltype(&hipHostAlloc)>("hipHostAlloc");
    free_host_ = dso_.Resolve<decltype(&hipFreeHost)>("hipFreeHost");
    register_host_ =
        dso_.Resolve<decltype(&hipHostRegister)>("hipHostRegister");
    unregister_host_ =
        dso_.Resolve<decltype(&hipHostUnregister)>("hipHostUnregister");
    host_device_pointer_ = dso_.Resolve<decltype(&hipHostGetDevicePointer)>(
        "hipHostGetDevicePointer");
    address_range_ =
        dso_.Resolve<decltype(&hipMemGetAddressRange)>("hipMemGetAddressRange");
    copy_ = dso_.Resolve<decltype(&hipMemcpy)>("hipMemcpy");
    synchronize_ =
        dso_.Resolve<decltype(&hipDeviceSynchronize)>("hipDeviceSynchronize");
    stream_destroy_ =
        dso_.Resolve<decltype(&hipStreamDestroy)>("hipStreamDestroy");
    event_destroy_ =
        dso_.Resolve<decltype(&hipEventDestroy)>("hipEventDestroy");
    graph_destroy_ =
        dso_.Resolve<decltype(&hipGraphDestroy)>("hipGraphDestroy");
    graph_exec_destroy_ =
        dso_.Resolve<decltype(&hipGraphExecDestroy)>("hipGraphExecDestroy");
    ASSERT_NE(allocate_, nullptr);
    ASSERT_NE(allocate_async_, nullptr);
    ASSERT_NE(free_, nullptr);
    ASSERT_NE(allocate_host_, nullptr);
    ASSERT_NE(free_host_, nullptr);
    ASSERT_NE(register_host_, nullptr);
    ASSERT_NE(unregister_host_, nullptr);
    ASSERT_NE(host_device_pointer_, nullptr);
    ASSERT_NE(address_range_, nullptr);
    ASSERT_NE(copy_, nullptr);
    ASSERT_NE(synchronize_, nullptr);
    ASSERT_NE(stream_destroy_, nullptr);
    ASSERT_NE(event_destroy_, nullptr);
    ASSERT_NE(graph_destroy_, nullptr);
    ASSERT_NE(graph_exec_destroy_, nullptr);
    ready_ = true;
  }

  void TearDown() override {
    if (ready_) {
      ReleaseCallback();
      EXPECT_EQ(hipSuccess, synchronize_());
      if (copy_event_) {
        EXPECT_EQ(hipSuccess, event_destroy_(copy_event_));
      }
      if (graph_executable_) {
        EXPECT_EQ(hipSuccess, graph_exec_destroy_(graph_executable_));
      }
      if (graph_) {
        EXPECT_EQ(hipSuccess, graph_destroy_(graph_));
      }
      if (copy_stream_) {
        EXPECT_EQ(hipSuccess, stream_destroy_(copy_stream_));
      }
      if (callback_stream_) {
        EXPECT_EQ(hipSuccess, stream_destroy_(callback_stream_));
      }
      if (copy_context_) {
        if (host_memory_) {
          EXPECT_EQ(hipSuccess, free_host_(host_memory_));
          host_memory_ = nullptr;
        }
        EXPECT_EQ(hipSuccess, set_context_(allocation_context_));
        EXPECT_EQ(hipSuccess, destroy_context_(copy_context_));
      }
      if (device_memory_) {
        EXPECT_EQ(hipSuccess, free_(device_memory_));
      }
      if (host_memory_) {
        EXPECT_EQ(hipSuccess, free_host_(host_memory_));
      }
      if (registered_) {
        EXPECT_EQ(hipSuccess, unregister_host_(storage_.data()));
      }
    }
  }

  static void HoldCallback(void* user_data) {
    auto* fixture = static_cast<HipMemoryInteropApiTest*>(user_data);
    fixture->callback_.entered.release();
    fixture->callback_.release.acquire();
    if (fixture->callback_.initialize_size) {
      std::memset(fixture->host_memory_, 0x7B,
                  fixture->callback_.initialize_size);
    }
    fixture->callback_.returned.store(true, std::memory_order_release);
  }

  void ReleaseCallback() {
    if (!callback_.released) {
      callback_.released = true;
      callback_.release.release();
    }
  }

  void CreateCopyContext() {
    const auto get_device =
        dso_.Resolve<decltype(&hipGetDevice)>("hipGetDevice");
    const auto get_context =
        dso_.Resolve<decltype(&hipCtxGetCurrent)>("hipCtxGetCurrent");
    const auto create_context =
        dso_.Resolve<decltype(&hipCtxCreate)>("hipCtxCreate");
    set_context_ =
        dso_.Resolve<decltype(&hipCtxSetCurrent)>("hipCtxSetCurrent");
    destroy_context_ = dso_.Resolve<decltype(&hipCtxDestroy)>("hipCtxDestroy");
    ASSERT_NE(get_device, nullptr);
    ASSERT_NE(get_context, nullptr);
    ASSERT_NE(create_context, nullptr);
    ASSERT_NE(set_context_, nullptr);
    ASSERT_NE(destroy_context_, nullptr);
    hipDevice_t device = 0;
    ASSERT_EQ(hipSuccess, get_device(&device));
    ASSERT_EQ(hipSuccess, get_context(&allocation_context_));
    ASSERT_EQ(hipSuccess, create_context(&copy_context_, 0, device));
  }

  void CheckHostRange(void* host_pointer, bool expect_common_address) {
    constexpr size_t kOffset = 13;
    constexpr size_t kLength = 257;
    auto* host_bytes = static_cast<uint8_t*>(host_pointer);
    for (size_t i = 0; i < storage_.size(); ++i) {
      host_bytes[i] = i * 17 + 3;
    }
    std::array<uint8_t, 4096> expected;
    memcpy(expected.data(), host_bytes, expected.size());

    hipDeviceptr_t base = nullptr;
    ASSERT_EQ(hipSuccess, host_device_pointer_(&base, host_pointer, 0));
    ASSERT_NE(base, nullptr);
    if (expect_common_address) {
      ASSERT_EQ(host_pointer, base);
    }
    hipDeviceptr_t interior = nullptr;
    ASSERT_EQ(hipSuccess,
              host_device_pointer_(&interior, host_bytes + kOffset, 0));
    EXPECT_EQ(static_cast<uint8_t*>(base) + kOffset, interior);
    EXPECT_EQ(0, memcmp(expected.data(), host_bytes, expected.size()));

    ASSERT_EQ(hipSuccess, allocate_(&device_memory_, kLength));
    ASSERT_EQ(hipSuccess, copy_(device_memory_, interior, kLength,
                                hipMemcpyDeviceToDevice));
    std::array<uint8_t, kLength> result = {};
    ASSERT_EQ(hipSuccess, copy_(result.data(), device_memory_, kLength,
                                hipMemcpyDeviceToHost));
    EXPECT_EQ(0, memcmp(result.data(), expected.data() + kOffset, kLength));

    result.fill(0xA7);
    ASSERT_EQ(hipSuccess, copy_(device_memory_, result.data(), kLength,
                                hipMemcpyHostToDevice));
    ASSERT_EQ(hipSuccess, copy_(interior, device_memory_, kLength,
                                hipMemcpyDeviceToDevice));
    ASSERT_EQ(hipSuccess, synchronize_());
    memset(expected.data() + kOffset, 0xA7, kLength);
    EXPECT_EQ(0, memcmp(expected.data(), host_bytes, expected.size()));
  }

  // One exact runtime incarnation shared through synchronous suite teardown.
  static inline hrx::hip::testing::HipDso dso_;
  // All per-case entry points are ready for checked resource cleanup.
  bool ready_ = false;
  // User-owned storage retained through unregister and all device accesses.
  alignas(4096) std::array<uint8_t, 4096> storage_ = {};
  // True while the runtime has registered |storage_|.
  bool registered_ = false;
  // Runtime-owned host allocation, released during teardown.
  void* host_memory_ = nullptr;
  // Runtime-owned device allocation, released after all copies complete.
  hipDeviceptr_t device_memory_ = nullptr;
  // Stream carrying bounded registered-host transfers and graph replay.
  hipStream_t copy_stream_ = nullptr;
  // Distinct nonblocking stream for dependencies and held callbacks.
  hipStream_t callback_stream_ = nullptr;
  // Transfer completion handed from the producer stream to another queue.
  hipEvent_t copy_event_ = nullptr;
  // Borrowed primary context owning the test's device allocation.
  hipCtx_t allocation_context_ = nullptr;
  // Compatibility context sharing the native device, released after its
  // streams.
  hipCtx_t copy_context_ = nullptr;
  // Restores the primary context before freeing its device allocation.
  decltype(&hipCtxSetCurrent) set_context_ = nullptr;
  // Releases only the compatibility context, without cycling the native device.
  decltype(&hipCtxDestroy) destroy_context_ = nullptr;
  // Captured native transfers, retained until all launches complete.
  hipGraph_t graph_ = nullptr;
  // Compiled capture released before its template and memory owners.
  hipGraphExec_t graph_executable_ = nullptr;
  // Host-only rendezvous released before teardown waits for any device work.
  struct {
    // Announces that the frontend worker is executing the callback.
    std::binary_semaphore entered{0};
    // Lets the held callback return on every exit from the test body.
    std::binary_semaphore release{0};
    // True after the test or teardown has released the callback.
    std::atomic<bool> returned{false};
    // Prevents duplicate releases on early test exits.
    bool released = false;
    // Registered input bytes produced before the callback completes, or zero.
    size_t initialize_size = 0;
  } callback_;
  // Allocates ordinary device memory.
  decltype(&hipMalloc) allocate_ = nullptr;
  // Allocates device memory from the selected stream-ordered pool.
  decltype(&hipMallocAsync) allocate_async_ = nullptr;
  // Releases device memory.
  decltype(&hipFree) free_ = nullptr;
  // Allocates pinned host memory.
  decltype(&hipHostAlloc) allocate_host_ = nullptr;
  // Releases owned host memory.
  decltype(&hipFreeHost) free_host_ = nullptr;
  // Imports user-owned host memory.
  decltype(&hipHostRegister) register_host_ = nullptr;
  // Removes the host registration without freeing user storage.
  decltype(&hipHostUnregister) unregister_host_ = nullptr;
  // Exports a native device address from a host allocation or registration.
  decltype(&hipHostGetDevicePointer) host_device_pointer_ = nullptr;
  // Queries the logical allocation containing an interior device address.
  decltype(&hipMemGetAddressRange) address_range_ = nullptr;
  // Copies bytes through the public synchronous API.
  decltype(&hipMemcpy) copy_ = nullptr;
  // Completes device accesses before direct CPU inspection or teardown.
  decltype(&hipDeviceSynchronize) synchronize_ = nullptr;
  // Releases streams only after the device has completed their work.
  decltype(&hipStreamDestroy) stream_destroy_ = nullptr;
  // Releases an event after all streams have completed their uses.
  decltype(&hipEventDestroy) event_destroy_ = nullptr;
  // Releases the captured native-copy template.
  decltype(&hipGraphDestroy) graph_destroy_ = nullptr;
  // Releases a compiled native-copy capture.
  decltype(&hipGraphExecDestroy) graph_exec_destroy_ = nullptr;
};

TEST_F(HipMemoryInteropApiTest,
       SynchronousCopiesPreserveProducerFailureAndDestinationBytes) {
  const auto current_context =
      dso_.Resolve<decltype(&hipCtxGetCurrent)>("hipCtxGetCurrent");
  const auto get_last_error =
      dso_.Resolve<decltype(&hipGetLastError)>("hipGetLastError");
  ASSERT_NE(nullptr, current_context) << dso_.error();
  ASSERT_NE(nullptr, get_last_error) << dso_.error();

  constexpr size_t kLength = 16;
  ASSERT_EQ(hipSuccess, allocate_(&device_memory_, 2 * kLength));
  auto* source = static_cast<uint8_t*>(device_memory_);
  auto* target = source + kLength;
  std::array<uint8_t, kLength> input;
  input.fill(0x37);
  std::array<uint8_t, kLength> initial_target;
  initial_target.fill(0xC7);
  std::array<uint8_t, kLength> output;
  output.fill(0xA3);
  ASSERT_EQ(hipSuccess,
            copy_(source, input.data(), kLength, hipMemcpyHostToDevice));
  ASSERT_EQ(hipSuccess, copy_(target, initial_target.data(), kLength,
                              hipMemcpyHostToDevice));
  ASSERT_EQ(hipSuccess, synchronize_());
  ASSERT_NO_FATAL_FAILURE(CreateCopyContext());

  hipCtx_t context_handle = nullptr;
  ASSERT_EQ(hipSuccess, current_context(&context_handle));
  auto* context =
      reinterpret_cast<iree_hal_streaming_context_t*>(context_handle);
  ASSERT_NE(nullptr, context);
  auto* stream = context->default_stream;
  ASSERT_NE(nullptr, stream);
  FailProducer(stream);
  EXPECT_EQ(hipErrorOutOfMemory,
            copy_(target, input.data(), kLength, hipMemcpyHostToDevice));
  EXPECT_EQ(hipErrorOutOfMemory,
            copy_(output.data(), source, kLength, hipMemcpyDeviceToHost));
  EXPECT_EQ(hipErrorOutOfMemory,
            copy_(target, source, kLength, hipMemcpyDeviceToDevice));
  std::array<uint8_t, kLength> untouched_output;
  untouched_output.fill(0xA3);
  EXPECT_EQ(untouched_output, output);

  // Inspect the destination from its owning context. Successful teardown and
  // inspection must preserve the originating thread's last error.
  ASSERT_EQ(hipSuccess, set_context_(allocation_context_));
  ASSERT_EQ(hipSuccess, destroy_context_(copy_context_));
  copy_context_ = nullptr;
  ASSERT_EQ(hipSuccess,
            copy_(output.data(), target, kLength, hipMemcpyDeviceToHost));
  EXPECT_EQ(initial_target, output);
  EXPECT_EQ(hipErrorOutOfMemory, get_last_error());
}

TEST_F(HipMemoryInteropApiTest, CopyPreferenceAppliesToOneTransfer) {
  const auto create = dso_.Resolve<decltype(&hipStreamCreateWithFlags)>(
      "hipStreamCreateWithFlags");
  const auto copy = dso_.Resolve<decltype(&hipMemcpyWithAttributesAsync)>(
      "hipMemcpyWithAttributesAsync");
  const auto fill = dso_.Resolve<decltype(&hipMemsetAsync)>("hipMemsetAsync");
  const auto batch =
      dso_.Resolve<decltype(&hipExtMemcpyBatchAsync)>("hipExtMemcpyBatchAsync");
  ASSERT_NE(create, nullptr);
  ASSERT_NE(copy, nullptr);
  ASSERT_NE(fill, nullptr);
  ASSERT_NE(batch, nullptr);
  ASSERT_EQ(hipSuccess, create(&copy_stream_, hipStreamNonBlocking));
  ASSERT_EQ(hipSuccess, create(&callback_stream_, hipStreamNonBlocking));
  ASSERT_EQ(hipSuccess,
            allocate_host_(&host_memory_, 320, hipHostMallocDefault));
  ASSERT_EQ(hipSuccess, allocate_(&device_memory_, 128));
  auto* host = static_cast<uint8_t*>(host_memory_);
  std::memset(host, 0xa5, 64);
  std::memset(host + 64, 0xcc, 256);
  auto* device = iree_hip_stream_handle_stream(copy_stream_)->context->device;
  const auto* queues =
      iree_hal_device_spec_queues(iree_hal_device_spec(device));
  bool has_transfer_engine = false;
  for (size_t i = 0; i < queues->family_count; ++i) {
    const auto& family = queues->families[i];
    has_transfer_engine |=
        (family.role_flags & IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER) &&
        !(family.role_flags & IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH) &&
        (family.flags & IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_DYNAMIC_ACQUISITION);
  }

  iree::hal::cts::TestProfileSink sink;
  iree::hal::cts::TestProfileSinkInitialize(&sink);
  iree::hal::cts::DeviceProfilingScope profile(device);
  IREE_ASSERT_OK(profile.Begin(IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS,
                               iree::hal::cts::TestProfileSinkAsBase(&sink)));
  hipMemcpyAttributes attr = {
      .srcAccessOrder = hipMemcpySrcAccessOrderStream,
      .flags = hipMemcpyFlagExtPreferCE,
  };
  ASSERT_EQ(hipSuccess, copy(device_memory_, host, 63, &attr, copy_stream_));
  ASSERT_EQ(hipSuccess, copy(static_cast<uint8_t*>(device_memory_) + 64, host,
                             58, &attr, callback_stream_));
  ASSERT_EQ(hipSuccess, fill(static_cast<uint8_t*>(device_memory_) + 63, 0, 1,
                             copy_stream_));
  attr.flags = hipMemcpyFlagDefault;
  ASSERT_EQ(hipSuccess,
            copy(host + 64, device_memory_, 64, &attr, copy_stream_));
  attr.flags = hipMemcpyFlagPreferOverlapWithCompute;
  ASSERT_EQ(hipSuccess,
            copy(host + 64, device_memory_, 62, &attr, copy_stream_));

  // The first attribute covers two copies. The explicit compute preference
  // on the last copy takes precedence over the general overlap hint.
  void* targets[] = {host + 128, host + 192, host + 256};
  void* sources[] = {device_memory_, device_memory_, device_memory_};
  size_t lengths[] = {59, 60, 61};
  size_t starts[] = {0, 2};
  hipExtMemcpyAttributes preferences[] = {
      {
          .srcAccessOrder = hipMemcpySrcAccessOrderStream,
          .flags = hipMemcpyFlagExtPreferCE,
      },
      {
          .srcAccessOrder = hipMemcpySrcAccessOrderStream,
          .flags = hipMemcpyFlagExtPreferComputeEngine |
                   hipMemcpyFlagPreferOverlapWithCompute,
      },
  };
  ASSERT_EQ(hipSuccess,
            batch(targets, sources, lengths, nullptr, nullptr, nullptr, 3,
                  preferences, starts, 2, copy_stream_));
  ASSERT_EQ(hipSuccess, synchronize_());
  IREE_ASSERT_OK(profile.End());
  EXPECT_EQ(0, std::memcmp(host, host + 64, 63));
  EXPECT_EQ(0, host[127]);
  for (size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(0, std::memcmp(host, targets[i], lengths[i]));
    EXPECT_EQ(0xcc, static_cast<uint8_t*>(targets[i])[lengths[i]]);
  }

  // Distinct lengths identify copies without depending on the order in
  // which the profile sink drains records from different physical queues.
  std::array<uint32_t, 65> ordinals;
  ordinals.fill(UINT32_MAX);
  uint32_t fill_queue = UINT32_MAX;
  for (const auto& event : sink.queue_events) {
    if (event.type == IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_COPY) {
      ASSERT_GE(event.payload_length, 58u);
      ASSERT_LE(event.payload_length, 64u);
      auto& ordinal = ordinals[event.payload_length];
      EXPECT_EQ(UINT32_MAX, ordinal);
      ordinal = event.queue_ordinal;
    } else if (event.type == IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_EXECUTE ||
               event.type == IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_FILL) {
      fill_queue = event.queue_ordinal;
    }
  }
  for (size_t length = 58; length <= 64; ++length) {
    EXPECT_NE(ordinals[length], UINT32_MAX) << length;
  }
  const uint32_t preferred = ordinals[63];
  const uint32_t ordinary = ordinals[64];
  EXPECT_EQ(has_transfer_engine, preferred != ordinary);
  EXPECT_EQ(preferred, ordinals[59]);
  EXPECT_EQ(preferred, ordinals[60]);
  EXPECT_EQ(ordinary, ordinals[61]);
  EXPECT_EQ(preferred, ordinals[62]);
  EXPECT_EQ(ordinary, fill_queue);
  // Independent primaries must never enqueue their predecessors into the
  // same transfer FIFO. Only streams sharing a primary share its copy queue.
  const auto primary =
      iree_hip_stream_handle_stream(copy_stream_)->queue_lease.slot_ordinal;
  const auto other =
      iree_hip_stream_handle_stream(callback_stream_)->queue_lease.slot_ordinal;
  EXPECT_EQ(primary == other, preferred == ordinals[58]);
}

TEST_F(HipMemoryInteropApiTest, CopyBatchValidatesBeforeSubmittingAnyEntry) {
  const auto batch =
      dso_.Resolve<decltype(&hipMemcpyBatchAsync)>("hipMemcpyBatchAsync");
  ASSERT_NE(batch, nullptr);
  uint8_t source[] = {4, 5, 6};
  uint8_t target[3] = {};
  void* sources[] = {source, source + 1, source + 2};
  void* targets[] = {target, target + 1, target + 2};
  size_t sizes[] = {1, 1, 1};
  hipMemcpyAttributes attrs[] = {
      {.srcAccessOrder = hipMemcpySrcAccessOrderStream},
      {.srcAccessOrder = hipMemcpySrcAccessOrderAny},
  };
  size_t starts[] = {0, 2};
  size_t failure = 0;
  const auto run = [&]() {
    return batch(targets, sources, sizes, 3, attrs, starts, 2, &failure,
                 nullptr);
  };

  for (size_t bad_start : {0u, 3u}) {
    starts[1] = bad_start;
    EXPECT_EQ(hipErrorInvalidValue, run());
    EXPECT_EQ(SIZE_MAX, failure);
  }
  starts[1] = 2;
  attrs[1].flags = hipMemcpyFlagExtPreferComputeEngine;
  EXPECT_EQ(hipErrorInvalidValue, run());
  EXPECT_EQ(SIZE_MAX, failure);
  attrs[1].flags = hipMemcpyFlagDefault;

  sizes[2] = 0;
  EXPECT_EQ(hipErrorInvalidValue, run());
  EXPECT_EQ(2u, failure);
  sizes[2] = 1;
  sources[2] = targets[2];
  EXPECT_EQ(hipErrorInvalidValue, run());
  EXPECT_EQ(2u, failure);
  sources[2] = source + 2;
  EXPECT_EQ(hipErrorInvalidValue,
            batch(targets, sources, sizes, SIZE_MAX, nullptr, nullptr, 0,
                  &failure, nullptr));
  EXPECT_EQ(SIZE_MAX, failure);
  for (uint8_t byte : target) {
    EXPECT_EQ(0, byte);
  }

  ASSERT_EQ(hipSuccess, run());
  EXPECT_EQ(SIZE_MAX, failure);
  EXPECT_EQ(0, std::memcmp(source, target, sizeof(target)));
}

TEST_F(HipMemoryInteropApiTest, CopyOperationsCannotBeMistakenForHints) {
  const auto batch =
      dso_.Resolve<decltype(&hipExtMemcpyBatchAsync)>("hipExtMemcpyBatchAsync");
  ASSERT_NE(batch, nullptr);
  uint8_t source = 7;
  uint8_t target = 0;
  void* src = &source;
  void* dst = &target;
  size_t size = 1, reverse = 0, start = 0;
  hipExtMemcpyAttributes attr = {.srcAccessOrder = hipMemcpySrcAccessOrderAny};
  const auto run = [&](unsigned flags) {
    attr.flags = flags;
    return batch(&dst, &src, &size, &reverse, nullptr, nullptr, 1, &attr,
                 &start, 1, nullptr);
  };
  for (auto op : {hipMemcpyFlagExtOpSwap, hipMemcpyFlagExtOpIndirectSrc,
                  hipMemcpyFlagExtOpIndirectDst}) {
    EXPECT_EQ(hipErrorNotSupported, run(op));
  }
  for (auto flags :
       {hipMemcpyFlagExtPreferCE | hipMemcpyFlagExtPreferComputeEngine,
        hipMemcpyFlagExtPreferLinear | hipMemcpyFlagExtPreferBroadcast,
        hipMemcpyFlagExtOpSwap | hipMemcpyFlagExtOpIndirectDst,
        hipMemcpyFlagExtPreferComputeEngine | hipMemcpyFlagExtOpIndirectSrc,
        0x8000}) {
    EXPECT_EQ(hipErrorInvalidValue, run(flags));
  }
  attr.reserved[7] = 1;
  EXPECT_EQ(hipErrorInvalidValue, run(0));
  attr.reserved[7] = 0;
  reverse = 1;
  EXPECT_EQ(hipErrorInvalidValue, run(0));
  reverse = 0;
  attr.srcAccessOrder = hipMemcpySrcAccessOrderInvalid;
  EXPECT_EQ(hipErrorInvalidValue, run(0));
  EXPECT_EQ(0, target);
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  ASSERT_EQ(hipSuccess, run(hipMemcpyFlagExtPreferBroadcast));
  EXPECT_EQ(source, target);
}

TEST_F(HipMemoryInteropApiTest, CopySourceLifetimeIsIndependentOfPlacement) {
  const auto create = dso_.Resolve<decltype(&hipStreamCreateWithFlags)>(
      "hipStreamCreateWithFlags");
  const auto launch_callback =
      dso_.Resolve<decltype(&hipLaunchHostFunc)>("hipLaunchHostFunc");
  const auto copy = dso_.Resolve<decltype(&hipMemcpyWithAttributesAsync)>(
      "hipMemcpyWithAttributesAsync");
  ASSERT_NE(create, nullptr);
  ASSERT_NE(launch_callback, nullptr);
  ASSERT_NE(copy, nullptr);
  ASSERT_EQ(hipSuccess, create(&copy_stream_, hipStreamNonBlocking));
  ASSERT_EQ(hipSuccess, allocate_host_(&host_memory_, 2, hipHostMallocDefault));
  ASSERT_EQ(hipSuccess, allocate_(&device_memory_, 2));
  auto* host = static_cast<uint8_t*>(host_memory_);
  auto* device = static_cast<uint8_t*>(device_memory_);
  host[0] = 0;
  host[1] = 0x5a;
  callback_.initialize_size = 1;
  ASSERT_EQ(hipSuccess, launch_callback(copy_stream_, HoldCallback, this));
  callback_.entered.acquire();

  hipMemcpyAttributes attr = {
      .srcAccessOrder = hipMemcpySrcAccessOrderDuringApiCall,
      .flags = hipMemcpyFlagExtPreferCE,
  };
  ASSERT_EQ(hipSuccess, copy(device + 1, host + 1, 1, &attr, copy_stream_));
  host[1] = 0;
  attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  ASSERT_EQ(hipSuccess, copy(device, host, 1, &attr, copy_stream_));
  ReleaseCallback();
  ASSERT_EQ(hipSuccess, synchronize_());
  uint8_t result[2] = {};
  ASSERT_EQ(hipSuccess,
            copy_(result, device, sizeof(result), hipMemcpyDeviceToHost));
  EXPECT_EQ(result[0], 0x7b);
  EXPECT_EQ(result[1], 0x5a);
}

TEST_F(HipMemoryInteropApiTest, ObservationsAndDestructionRespectStreamScope) {
  const auto create = dso_.Resolve<decltype(&hipStreamCreateWithFlags)>(
      "hipStreamCreateWithFlags");
  const auto query = dso_.Resolve<decltype(&hipStreamQuery)>("hipStreamQuery");
  const auto wait =
      dso_.Resolve<decltype(&hipStreamSynchronize)>("hipStreamSynchronize");
  const auto wait_context =
      dso_.Resolve<decltype(&hipCtxSynchronize)>("hipCtxSynchronize");
  const auto query_spt =
      dso_.Resolve<decltype(&hipStreamQuery)>("hipStreamQuery_spt");
  const auto wait_spt =
      dso_.Resolve<decltype(&hipStreamSynchronize)>("hipStreamSynchronize_spt");
  ASSERT_TRUE(create && query && wait && wait_context && query_spt && wait_spt);
  for (unsigned flags : {hipStreamDefault, hipStreamNonBlocking}) {
    SCOPED_TRACE(flags);
    ASSERT_EQ(hipSuccess, create(&copy_stream_, hipStreamNonBlocking));
    hipStream_t producer = nullptr;
    ASSERT_EQ(hipSuccess, create(&producer, flags));
    FailProducer(iree_hip_stream_handle_stream(producer));
    const hipError_t legacy =
        flags == hipStreamNonBlocking ? hipSuccess : hipErrorOutOfMemory;
    EXPECT_EQ(legacy, query(nullptr));
    EXPECT_EQ(legacy, wait(hipStreamLegacy));
    EXPECT_EQ(hipSuccess, query(hipStreamPerThread));
    EXPECT_EQ(hipSuccess, wait(hipStreamPerThread));
    EXPECT_EQ(hipSuccess, query_spt(nullptr));
    EXPECT_EQ(hipSuccess, wait_spt(hipStreamLegacy));
    EXPECT_EQ(hipErrorOutOfMemory, query_spt(producer));
    EXPECT_EQ(hipErrorOutOfMemory, wait_spt(producer));
    EXPECT_EQ(hipSuccess, query(copy_stream_));
    EXPECT_EQ(hipSuccess, wait(copy_stream_));
    EXPECT_EQ(hipSuccess, stream_destroy_(copy_stream_));
    copy_stream_ = nullptr;
    EXPECT_EQ(hipErrorOutOfMemory, query(producer));
    EXPECT_EQ(hipErrorOutOfMemory, wait(producer));
    EXPECT_EQ(hipErrorOutOfMemory, synchronize_());
    EXPECT_EQ(hipErrorOutOfMemory, wait_context());
    EXPECT_EQ(hipErrorOutOfMemory, stream_destroy_(producer));
  }
}

TEST_F(HipMemoryInteropApiTest, LegacyEventsCallbacksAndGraphsOrderProducers) {
  const auto create = dso_.Resolve<decltype(&hipStreamCreateWithFlags)>(
      "hipStreamCreateWithFlags");
  const auto event = dso_.Resolve<decltype(&hipEventCreateWithFlags)>(
      "hipEventCreateWithFlags");
  const auto record = dso_.Resolve<decltype(&hipEventRecord)>("hipEventRecord");
  const auto wait =
      dso_.Resolve<decltype(&hipStreamWaitEvent)>("hipStreamWaitEvent");
  const auto host_fn =
      dso_.Resolve<decltype(&hipLaunchHostFunc)>("hipLaunchHostFunc");
  const auto add =
      dso_.Resolve<decltype(&hipStreamAddCallback)>("hipStreamAddCallback");
  const auto begin =
      dso_.Resolve<decltype(&hipStreamBeginCapture)>("hipStreamBeginCapture");
  const auto end =
      dso_.Resolve<decltype(&hipStreamEndCapture)>("hipStreamEndCapture");
  const auto instantiate =
      dso_.Resolve<decltype(&hipGraphInstantiate)>("hipGraphInstantiate");
  const auto launch = dso_.Resolve<decltype(&hipGraphLaunch)>("hipGraphLaunch");
  ASSERT_TRUE(create && event && record && wait && host_fn && add && begin &&
              end && instantiate && launch);
  ASSERT_EQ(hipSuccess, create(&copy_stream_, hipStreamNonBlocking));
  ASSERT_EQ(hipSuccess, event(&copy_event_, hipEventDisableTiming));
  const auto increment =
      +[](void* data) { ++*static_cast<std::atomic<int>*>(data); };
  const auto callback = +[](hipStream_t stream, hipError_t status, void* data) {
    EXPECT_EQ(nullptr, stream);
    EXPECT_EQ(hipSuccess, status);
    ++*static_cast<std::atomic<int>*>(data);
  };
  std::atomic<int> one_shot_calls{0};
  std::atomic<int> immediate_calls{0};
  std::atomic<int> graph_calls{0};
  ASSERT_EQ(hipSuccess, begin(copy_stream_, hipStreamCaptureModeThreadLocal));
  EXPECT_EQ(hipSuccess, host_fn(copy_stream_, increment, &graph_calls));
  ASSERT_EQ(hipSuccess, end(copy_stream_, &graph_));
  ASSERT_EQ(hipSuccess,
            instantiate(&graph_executable_, graph_, nullptr, nullptr, 0));

  for (unsigned flags : {hipStreamDefault, hipStreamNonBlocking}) {
    SCOPED_TRACE(flags);
    hipStream_t producer = nullptr;
    ASSERT_EQ(hipSuccess, create(&producer, flags));
    FailProducer(iree_hip_stream_handle_stream(producer));
    const bool independent = flags == hipStreamNonBlocking;
    const hipError_t expected = independent ? hipSuccess : hipErrorOutOfMemory;
    // An unrecorded event contributes no point to order.
    if (!independent) {
      EXPECT_EQ(hipSuccess, wait(nullptr, copy_event_, 0));
    }
    EXPECT_EQ(hipSuccess, record(copy_event_, copy_stream_));
    EXPECT_EQ(expected, wait(nullptr, copy_event_, 0));
    EXPECT_EQ(expected, record(copy_event_, nullptr));
    EXPECT_EQ(expected, host_fn(nullptr, increment, &immediate_calls));
    EXPECT_EQ(expected, add(nullptr, callback, &one_shot_calls, 0));
    EXPECT_EQ(expected, launch(graph_executable_, nullptr));
    EXPECT_EQ(expected, launch(graph_executable_, nullptr));
    EXPECT_EQ(hipErrorOutOfMemory, stream_destroy_(producer));
    EXPECT_EQ(hipSuccess, synchronize_());
    EXPECT_EQ(independent ? 1 : 0, immediate_calls.exchange(0));
    EXPECT_EQ(independent ? 1 : 0, one_shot_calls.exchange(0));
    EXPECT_EQ(independent ? 2 : 0, graph_calls.exchange(0));
  }
}

TEST_F(HipMemoryInteropApiTest, LegacyObservationsRespectCaptureScope) {
  const auto create = dso_.Resolve<decltype(&hipStreamCreateWithFlags)>(
      "hipStreamCreateWithFlags");
  const auto begin =
      dso_.Resolve<decltype(&hipStreamBeginCapture)>("hipStreamBeginCapture");
  const auto end =
      dso_.Resolve<decltype(&hipStreamEndCapture)>("hipStreamEndCapture");
  const auto capturing =
      dso_.Resolve<decltype(&hipStreamIsCapturing)>("hipStreamIsCapturing");
  const auto info = dso_.Resolve<decltype(&hipStreamGetCaptureInfo)>(
      "hipStreamGetCaptureInfo");
  const auto info_v2 = dso_.Resolve<decltype(&hipStreamGetCaptureInfo_v2)>(
      "hipStreamGetCaptureInfo_v2");
  const auto query = dso_.Resolve<decltype(&hipStreamQuery)>("hipStreamQuery");
  const auto wait =
      dso_.Resolve<decltype(&hipStreamSynchronize)>("hipStreamSynchronize");
  const auto copy_on =
      dso_.Resolve<decltype(&hipMemcpyWithStream)>("hipMemcpyWithStream");
  ASSERT_TRUE(create && begin && end && capturing && info && info_v2 && query &&
              wait && copy_on);
  for (unsigned flags : {hipStreamDefault, hipStreamNonBlocking}) {
    SCOPED_TRACE(flags);
    ASSERT_EQ(hipSuccess, create(&copy_stream_, flags));
    ASSERT_EQ(hipSuccess, begin(copy_stream_, hipStreamCaptureModeGlobal));
    const bool independent = flags == hipStreamNonBlocking;
    const hipError_t expected =
        independent ? hipSuccess : hipErrorStreamCaptureImplicit;
    hipStreamCaptureStatus status = hipStreamCaptureStatusInvalidated;
    EXPECT_EQ(expected, capturing(hipStreamLegacy, &status));
    EXPECT_EQ(expected, info(nullptr, &status, nullptr));
    EXPECT_EQ(expected, info_v2(hipStreamLegacy, &status, nullptr, nullptr,
                                nullptr, nullptr));
    int input = 42;
    int output = 0;
    if (independent) {
      EXPECT_EQ(hipStreamCaptureStatusNone, status);
      EXPECT_EQ(hipSuccess, query(nullptr));
      EXPECT_EQ(hipSuccess, wait(hipStreamLegacy));
      EXPECT_EQ(hipSuccess, copy_on(&output, &input, sizeof(input),
                                    hipMemcpyHostToHost, hipStreamLegacy));
      EXPECT_EQ(input, output);
    }
    EXPECT_EQ(hipSuccess, capturing(copy_stream_, &status));
    EXPECT_EQ(hipStreamCaptureStatusActive, status);

    // The implicit synchronous memory API is unsafe during global capture
    // even when the legacy stream has no dependency on the capturing stream.
    output = 0;
    EXPECT_EQ(hipErrorStreamCaptureImplicit,
              copy_(&output, &input, sizeof(input), hipMemcpyHostToHost));
    EXPECT_EQ(0, output);
    EXPECT_EQ(hipErrorStreamCaptureInvalidated, end(copy_stream_, &graph_));
    ASSERT_EQ(nullptr, graph_);
    EXPECT_EQ(hipSuccess, stream_destroy_(copy_stream_));
    copy_stream_ = nullptr;
  }
}

TEST_F(HipMemoryInteropApiTest, OneShotCallbacksRespectCaptureScope) {
  const auto create = dso_.Resolve<decltype(&hipStreamCreateWithFlags)>(
      "hipStreamCreateWithFlags");
  const auto add =
      dso_.Resolve<decltype(&hipStreamAddCallback)>("hipStreamAddCallback");
  const auto begin =
      dso_.Resolve<decltype(&hipStreamBeginCapture)>("hipStreamBeginCapture");
  const auto end =
      dso_.Resolve<decltype(&hipStreamEndCapture)>("hipStreamEndCapture");
  ASSERT_TRUE(create && add && begin && end);
  const auto callback = +[](hipStream_t stream, hipError_t status, void* data) {
    EXPECT_EQ(hipStreamLegacy, stream);
    EXPECT_EQ(hipSuccess, status);
    ++*static_cast<std::atomic<int>*>(data);
  };
  std::atomic<int> calls{0};
  for (unsigned flags : {hipStreamNonBlocking, hipStreamDefault}) {
    SCOPED_TRACE(flags);
    ASSERT_EQ(hipSuccess, create(&copy_stream_, flags));
    ASSERT_EQ(hipSuccess, begin(copy_stream_, hipStreamCaptureModeThreadLocal));
    const bool independent = flags == hipStreamNonBlocking;
    EXPECT_EQ(independent ? hipSuccess : hipErrorStreamCaptureImplicit,
              add(hipStreamLegacy, callback, &calls, 0));
    if (independent) {
      // A one-shot invocation cannot become part of a replayable graph.
      EXPECT_EQ(hipErrorStreamCaptureUnsupported,
                add(copy_stream_, callback, &calls, 0));
    }
    EXPECT_EQ(hipErrorStreamCaptureInvalidated, end(copy_stream_, &graph_));
    EXPECT_EQ(hipSuccess, synchronize_());
    EXPECT_EQ(independent ? 1 : 0, calls.exchange(0));
    ASSERT_EQ(nullptr, graph_);
    EXPECT_EQ(hipSuccess, stream_destroy_(copy_stream_));
    copy_stream_ = nullptr;
  }
}

TEST_F(HipMemoryInteropApiTest, LegacyAllocationAndFreeOrderProducers) {
  const auto create = dso_.Resolve<decltype(&hipStreamCreateWithFlags)>(
      "hipStreamCreateWithFlags");
  const auto allocate_from =
      dso_.Resolve<decltype(&hipMallocFromPoolAsync)>("hipMallocFromPoolAsync");
  const auto release = dso_.Resolve<decltype(&hipFreeAsync)>("hipFreeAsync");
  const auto get_device = dso_.Resolve<decltype(&hipGetDevice)>("hipGetDevice");
  const auto get_pool = dso_.Resolve<decltype(&hipDeviceGetDefaultMemPool)>(
      "hipDeviceGetDefaultMemPool");
  ASSERT_TRUE(create && allocate_from && release && get_device && get_pool);
  int device = -1;
  hipMemPool_t pool = nullptr;
  ASSERT_EQ(hipSuccess, get_device(&device));
  ASSERT_EQ(hipSuccess, get_pool(&pool, device));
  for (unsigned flags : {hipStreamDefault, hipStreamNonBlocking}) {
    SCOPED_TRACE(flags);
    void* live = nullptr;
    ASSERT_EQ(hipSuccess, allocate_async_(&live, 16, nullptr));
    hipStream_t producer = nullptr;
    ASSERT_EQ(hipSuccess, create(&producer, flags));
    FailProducer(iree_hip_stream_handle_stream(producer));
    const bool independent = flags == hipStreamNonBlocking;
    const hipError_t expected = independent ? hipSuccess : hipErrorOutOfMemory;
    void* implicit_pool = nullptr;
    void* explicit_pool = nullptr;
    EXPECT_EQ(expected, allocate_async_(&implicit_pool, 16, nullptr));
    EXPECT_EQ(expected, allocate_from(&explicit_pool, 16, pool, nullptr));
    EXPECT_EQ(independent, implicit_pool != nullptr);
    EXPECT_EQ(independent, explicit_pool != nullptr);
    const hipError_t released = release(live, nullptr);
    EXPECT_EQ(expected, released);
    EXPECT_EQ(hipErrorOutOfMemory, stream_destroy_(producer));
    // Rejection must leave ownership with the caller.
    if (released != hipSuccess) {
      EXPECT_EQ(hipSuccess, free_(live));
    }
    EXPECT_EQ(hipSuccess, free_(implicit_pool));
    EXPECT_EQ(hipSuccess, free_(explicit_pool));
  }
}

TEST_F(HipMemoryInteropApiTest, LegacyCopiesObserveOnlyBlockingProducers) {
  const auto create_stream = dso_.Resolve<decltype(&hipStreamCreateWithFlags)>(
      "hipStreamCreateWithFlags");
  const auto rectangle = dso_.Resolve<decltype(&hipMemcpy2D)>("hipMemcpy2D");
  const auto peer = dso_.Resolve<decltype(&hipMemcpyPeer)>("hipMemcpyPeer");
  const auto get_device = dso_.Resolve<decltype(&hipGetDevice)>("hipGetDevice");
  const auto volume_spt =
      dso_.Resolve<decltype(&hipMemcpy3D)>("hipMemcpy3D_spt");
  const auto get_last_error =
      dso_.Resolve<decltype(&hipGetLastError)>("hipGetLastError");
  ASSERT_NE(nullptr, create_stream);
  ASSERT_TRUE(rectangle && peer && get_device && volume_spt);
  ASSERT_NE(nullptr, get_last_error);
  int device = -1;
  ASSERT_EQ(hipSuccess, get_device(&device));
  ASSERT_EQ(hipSuccess, allocate_(&device_memory_, 2 * sizeof(int)));
  auto* second = static_cast<int*>(device_memory_) + 1;
  for (unsigned flags : {hipStreamDefault, hipStreamNonBlocking}) {
    SCOPED_TRACE(flags);
    const int original = 17;
    const int replacement = 91;
    ASSERT_EQ(hipSuccess, copy_(device_memory_, &original, sizeof(original),
                                hipMemcpyHostToDevice));
    hipStream_t producer = nullptr;
    ASSERT_EQ(hipSuccess, create_stream(&producer, flags));
    FailProducer(iree_hip_stream_handle_stream(producer));

    const bool independent = flags == hipStreamNonBlocking;
    const hipError_t expected = independent ? hipSuccess : hipErrorOutOfMemory;
    EXPECT_EQ(expected, copy_(device_memory_, &replacement, sizeof(replacement),
                              hipMemcpyHostToDevice));
    int output = -1;
    EXPECT_EQ(expected, copy_(&output, device_memory_, sizeof(output),
                              hipMemcpyDeviceToHost));
    EXPECT_EQ(independent ? replacement : -1, output);
    EXPECT_EQ(expected,
              peer(second, device, device_memory_, device, sizeof(int)));
    std::array<int, 3> pitched = {-1, -2, -3};
    EXPECT_EQ(expected,
              rectangle(pitched.data(), 2 * sizeof(int), device_memory_,
                        sizeof(int), sizeof(int), 2, hipMemcpyDeviceToHost));
    EXPECT_EQ(independent ? replacement : -1, pitched[0]);
    EXPECT_EQ(-2, pitched[1]);
    EXPECT_EQ(independent ? replacement : -3, pitched[2]);

    // The per-thread default follows the legacy stream but has no direct
    // dependency on another ordinary stream.
    const hipMemcpy3DParms params = {
        .srcPtr = {device_memory_, sizeof(int), sizeof(int), 1},
        .dstPtr = {&output, sizeof(int), sizeof(int), 1},
        .extent = {sizeof(int), 1, 1},
        .kind = hipMemcpyDeviceToHost,
    };
    EXPECT_EQ(hipSuccess, volume_spt(&params));
    EXPECT_EQ(independent ? replacement : original, output);
    EXPECT_EQ(hipErrorOutOfMemory, synchronize_());
    EXPECT_EQ(hipErrorOutOfMemory, stream_destroy_(producer));
    EXPECT_EQ(hipErrorOutOfMemory, get_last_error());
    ASSERT_EQ(hipSuccess, copy_(&output, device_memory_, sizeof(output),
                                hipMemcpyDeviceToHost));
    EXPECT_EQ(independent ? replacement : original, output);
  }
}

TEST_F(HipMemoryInteropApiTest, LegacyFillsObserveOnlyBlockingProducers) {
  const auto create = dso_.Resolve<decltype(&hipStreamCreateWithFlags)>(
      "hipStreamCreateWithFlags");
  const auto bytes = dso_.Resolve<decltype(&hipMemset)>("hipMemset");
  const auto d8 = dso_.Resolve<decltype(&hipMemsetD8)>("hipMemsetD8");
  const auto d16 = dso_.Resolve<decltype(&hipMemsetD16)>("hipMemsetD16");
  const auto d32 = dso_.Resolve<decltype(&hipMemsetD32)>("hipMemsetD32");
  const auto rows = dso_.Resolve<decltype(&hipMemset2D)>("hipMemset2D");
  const auto rows8 = dso_.Resolve<decltype(&hipMemsetD2D8)>("hipMemsetD2D8");
  const auto rows16 = dso_.Resolve<decltype(&hipMemsetD2D16)>("hipMemsetD2D16");
  const auto rows32 = dso_.Resolve<decltype(&hipMemsetD2D32)>("hipMemsetD2D32");
  const auto volume = dso_.Resolve<decltype(&hipMemset3D)>("hipMemset3D");
  const auto volume_spt =
      dso_.Resolve<decltype(&hipMemset3D)>("hipMemset3D_spt");
  ASSERT_TRUE(create && bytes && d8 && d16 && d32 && rows && rows8 && rows16 &&
              rows32 && volume && volume_spt);
  std::array<uint32_t, 24> words = {};
  ASSERT_EQ(hipSuccess, allocate_(&device_memory_, sizeof(words)));
  auto* dst = static_cast<uint32_t*>(device_memory_);
  for (unsigned flags : {hipStreamDefault, hipStreamNonBlocking}) {
    SCOPED_TRACE(flags);
    words.fill(0);
    ASSERT_EQ(hipSuccess,
              copy_(dst, words.data(), sizeof(words), hipMemcpyHostToDevice));
    hipStream_t producer = nullptr;
    ASSERT_EQ(hipSuccess, create(&producer, flags));
    FailProducer(iree_hip_stream_handle_stream(producer));
    const bool independent = flags == hipStreamNonBlocking;
    const hipError_t expected = independent ? hipSuccess : hipErrorOutOfMemory;
    EXPECT_EQ(expected, bytes(dst, 0x11, 4));
    EXPECT_EQ(expected, d8(dst + 1, 0x22, 4));
    EXPECT_EQ(expected, d16(dst + 2, 0x3344, 2));
    EXPECT_EQ(expected, d32(dst + 3, 0x55667788, 1));
    // Interleave four pitched fills, leaving the last word of each row clear.
    EXPECT_EQ(expected, rows(dst + 4, 20, 0x11, 4, 2));
    EXPECT_EQ(expected, rows8(dst + 5, 20, 0x22, 4, 2));
    EXPECT_EQ(expected, rows16(dst + 6, 20, 0x3344, 4, 2));
    EXPECT_EQ(expected, rows32(dst + 7, 20, 0x55667788, 4, 2));
    EXPECT_EQ(expected, volume({dst + 14, 8, 4, 3}, 0xAA, {4, 2, 2}));
    EXPECT_EQ(hipSuccess, volume_spt({dst + 15, 8, 4, 3}, 0xBB, {4, 2, 2}));
    EXPECT_EQ(hipErrorOutOfMemory, stream_destroy_(producer));

    // A late failure after a fill was published would leave changed bytes.
    ASSERT_EQ(hipSuccess,
              copy_(words.data(), dst, sizeof(words), hipMemcpyDeviceToHost));
    std::array<uint32_t, 24> wanted = {};
    if (independent) {
      for (size_t base : {0, 4, 9}) {
        wanted[base] = 0x11111111;
        wanted[base + 1] = 0x22222222;
        wanted[base + 2] = 0x33443344;
        wanted[base + 3] = 0x55667788;
      }
    }
    for (size_t i : {14, 16, 20, 22}) {
      wanted[i] = independent ? 0xAAAAAAAA : 0;
      wanted[i + 1] = 0xBBBBBBBB;
    }
    EXPECT_EQ(wanted, words);
  }
}

TEST_F(HipMemoryInteropApiTest, TypedFillRejectsInvalidLaterRowBeforeWriting) {
  const auto fill =
      dso_.Resolve<decltype(&hipMemsetD2D32Async)>("hipMemsetD2D32Async");
  ASSERT_NE(nullptr, fill);
  const std::array<uint32_t, 4> input = {1, 2, 3, 4};
  ASSERT_EQ(hipSuccess, allocate_(&device_memory_, sizeof(input)));
  ASSERT_EQ(hipSuccess, copy_(device_memory_, input.data(), sizeof(input),
                              hipMemcpyHostToDevice));
  for (size_t pitch : {size_t{6}, sizeof(input), SIZE_MAX - 3}) {
    SCOPED_TRACE(pitch);
    EXPECT_EQ(hipErrorInvalidValue,
              fill(device_memory_, pitch, 0, 4, 2, nullptr));
  }
  std::array<uint32_t, 4> output = {};
  ASSERT_EQ(hipSuccess, copy_(output.data(), device_memory_, sizeof(output),
                              hipMemcpyDeviceToHost));
  EXPECT_EQ(input, output);
}

TEST_F(HipMemoryInteropApiTest, ForeignCopiesKeepCallerAndOwnerScopes) {
  const auto create = dso_.Resolve<decltype(&hipStreamCreateWithFlags)>(
      "hipStreamCreateWithFlags");
  const auto copy_on =
      dso_.Resolve<decltype(&hipMemcpyWithStream)>("hipMemcpyWithStream");
  ASSERT_TRUE(create && copy_on);
  constexpr int input = 42;
  ASSERT_EQ(hipSuccess, allocate_(&device_memory_, sizeof(input)));
  ASSERT_EQ(hipSuccess, copy_(device_memory_, &input, sizeof(input),
                              hipMemcpyHostToDevice));
  ASSERT_NO_FATAL_FAILURE(CreateCopyContext());
  ASSERT_EQ(hipSuccess, create(&copy_stream_, hipStreamNonBlocking));
  for (unsigned flags : {hipStreamDefault, hipStreamNonBlocking}) {
    SCOPED_TRACE(flags);
    ASSERT_EQ(hipSuccess, set_context_(allocation_context_));
    hipStream_t producer = nullptr;
    ASSERT_EQ(hipSuccess, create(&producer, flags));
    FailProducer(iree_hip_stream_handle_stream(producer));
    EXPECT_EQ(hipSuccess, set_context_(copy_context_));
    const bool independent = flags == hipStreamNonBlocking;
    int output = -1;
    EXPECT_EQ(
        independent ? hipSuccess : hipErrorOutOfMemory,
        copy_(&output, device_memory_, sizeof(output), hipMemcpyDeviceToHost));
    EXPECT_EQ(independent ? input : -1, output);
    EXPECT_EQ(hipSuccess, copy_on(&output, device_memory_, sizeof(output),
                                  hipMemcpyDeviceToHost, copy_stream_));
    EXPECT_EQ(input, output);
    EXPECT_EQ(hipErrorOutOfMemory, stream_destroy_(producer));
  }
}

TEST_F(HipMemoryInteropApiTest, ExplicitEventOrdersANonBlockingProducer) {
  const auto create = dso_.Resolve<decltype(&hipStreamCreateWithPriority)>(
      "hipStreamCreateWithPriority");
  const auto host_fn =
      dso_.Resolve<decltype(&hipLaunchHostFunc)>("hipLaunchHostFunc");
  const auto event = dso_.Resolve<decltype(&hipEventCreateWithFlags)>(
      "hipEventCreateWithFlags");
  const auto record = dso_.Resolve<decltype(&hipEventRecord)>("hipEventRecord");
  const auto wait =
      dso_.Resolve<decltype(&hipStreamWaitEvent)>("hipStreamWaitEvent");
  const auto query = dso_.Resolve<decltype(&hipEventQuery)>("hipEventQuery");
  const auto finish =
      dso_.Resolve<decltype(&hipEventSynchronize)>("hipEventSynchronize");
  const auto enqueue =
      dso_.Resolve<decltype(&hipMemcpyAsync)>("hipMemcpyAsync");
  const auto copy_on =
      dso_.Resolve<decltype(&hipMemcpyWithStream)>("hipMemcpyWithStream");
  ASSERT_TRUE(create && host_fn && event && record && wait && query && finish &&
              enqueue && copy_on);
  constexpr size_t kLength = 64;
  ASSERT_EQ(hipSuccess, allocate_(&device_memory_, kLength));
  ASSERT_EQ(hipSuccess,
            allocate_host_(&host_memory_, kLength, hipHostMallocMapped));
  std::memset(host_memory_, 0, kLength);
  ASSERT_EQ(hipSuccess, create(&callback_stream_, hipStreamNonBlocking, -1));
  ASSERT_EQ(hipSuccess, create(&copy_stream_, hipStreamDefault, 0));
  ASSERT_EQ(hipSuccess, event(&copy_event_, hipEventDisableTiming));

  // All four submissions must return while the registered input is still
  // unwritten. The first edge is explicit. The last event inherits the
  // legacy upload because it is recorded on an ordinary blocking stream.
  callback_.initialize_size = kLength;
  ASSERT_EQ(hipSuccess, host_fn(callback_stream_, HoldCallback, this));
  callback_.entered.acquire();
  ASSERT_EQ(hipSuccess, record(copy_event_, callback_stream_));
  ASSERT_EQ(hipSuccess, wait(hipStreamLegacy, copy_event_, 0));
  ASSERT_EQ(hipSuccess, enqueue(device_memory_, host_memory_, kLength,
                                hipMemcpyHostToDevice, hipStreamLegacy));
  ASSERT_EQ(hipSuccess, record(copy_event_, copy_stream_));
  EXPECT_EQ(hipErrorNotReady, query(copy_event_));
  ReleaseCallback();
  ASSERT_EQ(hipSuccess, finish(copy_event_));

  // Download on the independent stream. A second legacy join here could
  // conceal a missing edge at event record.
  std::array<uint8_t, kLength> output = {};
  ASSERT_EQ(hipSuccess, copy_on(output.data(), device_memory_, kLength,
                                hipMemcpyDeviceToHost, callback_stream_));
  for (uint8_t byte : output) {
    EXPECT_EQ(0x7B, byte);
  }
}

TEST_F(HipMemoryInteropApiTest, LegacyCopyProgressesPastNonBlockingWork) {
  const auto create_stream =
      dso_.Resolve<decltype(&hipStreamCreateWithPriority)>(
          "hipStreamCreateWithPriority");
  const auto launch_callback =
      dso_.Resolve<decltype(&hipLaunchHostFunc)>("hipLaunchHostFunc");
  ASSERT_NE(nullptr, create_stream);
  ASSERT_NE(nullptr, launch_callback);
  constexpr size_t kLength = 32 * 1024;
  ASSERT_EQ(hipSuccess, allocate_(&device_memory_, kLength));
  ASSERT_EQ(hipSuccess,
            create_stream(&callback_stream_, hipStreamNonBlocking, -1));
  std::array<uint8_t, kLength> input;
  std::array<uint8_t, kLength> output = {};
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<uint8_t>(i ^ (i >> 8));
  }

  ASSERT_EQ(hipSuccess, launch_callback(callback_stream_, HoldCallback, this));
  callback_.entered.acquire();
  ASSERT_EQ(hipSuccess, copy_(device_memory_, input.data(), input.size(),
                              hipMemcpyHostToDevice));
  ASSERT_EQ(hipSuccess, copy_(output.data(), device_memory_, output.size(),
                              hipMemcpyDeviceToHost));
  EXPECT_EQ(input, output);
  EXPECT_FALSE(callback_.returned.load(std::memory_order_acquire));
}

TEST_F(HipMemoryInteropApiTest, ManagedOperationsStayOnTheNonBlockingStream) {
  const auto create = dso_.Resolve<decltype(&hipStreamCreateWithFlags)>(
      "hipStreamCreateWithFlags");
  const auto managed =
      dso_.Resolve<decltype(&hipMallocManaged)>("hipMallocManaged");
  const auto enqueue =
      dso_.Resolve<decltype(&hipMemcpyAsync)>("hipMemcpyAsync");
  const auto copy_on =
      dso_.Resolve<decltype(&hipMemcpyWithStream)>("hipMemcpyWithStream");
  const auto fill =
      dso_.Resolve<decltype(&hipMemsetD32Async)>("hipMemsetD32Async");
  ASSERT_TRUE(create && managed && enqueue && copy_on && fill);
  ASSERT_EQ(hipSuccess, create(&copy_stream_, hipStreamNonBlocking));
  ASSERT_EQ(hipSuccess, create(&callback_stream_, hipStreamDefault));
  ASSERT_EQ(hipSuccess, allocate_(&device_memory_, sizeof(int)));
  void* allocation = nullptr;
  ASSERT_EQ(hipSuccess,
            managed(&allocation, 3 * sizeof(int), hipMemAttachGlobal));
  auto* words = static_cast<int*>(allocation);
  words[0] = words[1] = words[2] = 0;
  FailProducer(iree_hip_stream_handle_stream(callback_stream_));
  EXPECT_EQ(hipSuccess, fill(words, 123, 1, copy_stream_));

  EXPECT_EQ(hipSuccess, enqueue(device_memory_, words, sizeof(int),
                                hipMemcpyDefault, copy_stream_));
  EXPECT_EQ(hipSuccess, enqueue(words + 1, device_memory_, sizeof(int),
                                hipMemcpyDefault, copy_stream_));
  // The final host copy must observe both queued device copies.
  EXPECT_EQ(hipSuccess, copy_on(words + 2, words + 1, sizeof(int),
                                hipMemcpyDefault, copy_stream_));
  EXPECT_EQ(123, words[2]);
  EXPECT_EQ(hipErrorOutOfMemory, stream_destroy_(callback_stream_));
  callback_stream_ = nullptr;
  EXPECT_EQ(hipSuccess, free_(allocation));
}

TEST_F(HipMemoryInteropApiTest, RegisteredHostRangePreservesBytesAndOwnership) {
  ASSERT_EQ(hipSuccess, register_host_(storage_.data(), storage_.size(),
                                       hipHostRegisterMapped));
  registered_ = true;
  ASSERT_NO_FATAL_FAILURE(
      CheckHostRange(storage_.data(), /*expect_common_address=*/false));
  const auto expected = storage_;
  ASSERT_EQ(hipSuccess, unregister_host_(storage_.data()));
  registered_ = false;
  EXPECT_EQ(expected, storage_);
  storage_.fill(0x3C);
  EXPECT_EQ(0x3C, storage_.back());
}

TEST_F(HipMemoryInteropApiTest, HostRegistrationAdmissionIsProcessWide) {
  ASSERT_EQ(hipSuccess, register_host_(storage_.data(), storage_.size(),
                                       hipHostRegisterMapped));
  registered_ = true;
  ASSERT_NO_FATAL_FAILURE(CreateCopyContext());
  EXPECT_EQ(
      hipErrorHostMemoryAlreadyRegistered,
      register_host_(storage_.data(), storage_.size(),
                     hipHostRegisterMapped | hipExtHostRegisterCoarseGrained));
}

TEST_F(HipMemoryInteropApiTest, OwnedHostRangeExportsUsableInteriorAddress) {
  ASSERT_EQ(hipSuccess, allocate_host_(&host_memory_, storage_.size(),
                                       hipHostMallocMapped));
  ASSERT_NO_FATAL_FAILURE(
      CheckHostRange(host_memory_, /*expect_common_address=*/true));
}

TEST_F(HipMemoryInteropApiTest, PoolAllocationExportsLogicalRangeAndBytes) {
  constexpr size_t kLength = 257;
  ASSERT_EQ(hipSuccess, allocate_async_(&device_memory_, kLength, nullptr));
  ASSERT_EQ(hipSuccess, synchronize_());
  hipDeviceptr_t base = nullptr;
  size_t length = 0;
  ASSERT_EQ(hipSuccess,
            address_range_(&base, &length,
                           static_cast<uint8_t*>(device_memory_) + 13));
  EXPECT_EQ(device_memory_, base);
  EXPECT_EQ(kLength, length);
  std::array<uint8_t, kLength> expected;
  expected.fill(0x5A);
  ASSERT_EQ(hipSuccess, copy_(device_memory_, expected.data(), kLength,
                              hipMemcpyHostToDevice));
  std::array<uint8_t, kLength> result = {};
  ASSERT_EQ(hipSuccess, copy_(result.data(), device_memory_, kLength,
                              hipMemcpyDeviceToHost));
  EXPECT_EQ(expected, result);
}

TEST_F(HipMemoryInteropApiTest,
       RegisteredCopiesProgressWhileAnotherStreamCallbackIsBlocked) {
  constexpr size_t kLength = 16;
  const auto copy_async =
      dso_.Resolve<decltype(&hipMemcpyAsync)>("hipMemcpyAsync");
  const auto create_stream =
      dso_.Resolve<decltype(&hipStreamCreateWithPriority)>(
          "hipStreamCreateWithPriority");
  const auto synchronize_stream =
      dso_.Resolve<decltype(&hipStreamSynchronize)>("hipStreamSynchronize");
  const auto launch_callback =
      dso_.Resolve<decltype(&hipLaunchHostFunc)>("hipLaunchHostFunc");
  const auto begin_capture =
      dso_.Resolve<decltype(&hipStreamBeginCapture)>("hipStreamBeginCapture");
  const auto end_capture =
      dso_.Resolve<decltype(&hipStreamEndCapture)>("hipStreamEndCapture");
  const auto get_nodes =
      dso_.Resolve<decltype(&hipGraphGetNodes)>("hipGraphGetNodes");
  const auto instantiate =
      dso_.Resolve<decltype(&hipGraphInstantiate)>("hipGraphInstantiate");
  const auto launch_graph =
      dso_.Resolve<decltype(&hipGraphLaunch)>("hipGraphLaunch");
  ASSERT_NE(nullptr, copy_async);
  ASSERT_NE(nullptr, create_stream);
  ASSERT_NE(nullptr, synchronize_stream);
  ASSERT_NE(nullptr, launch_callback);
  ASSERT_NE(nullptr, begin_capture);
  ASSERT_NE(nullptr, end_capture);
  ASSERT_NE(nullptr, get_nodes);
  ASSERT_NE(nullptr, instantiate);
  ASSERT_NE(nullptr, launch_graph);

  ASSERT_EQ(hipSuccess, register_host_(storage_.data(), storage_.size(),
                                       hipHostRegisterMapped));
  registered_ = true;
  ASSERT_EQ(hipSuccess,
            allocate_host_(&host_memory_, 2 * kLength, hipHostMallocMapped));
  ASSERT_EQ(hipSuccess, allocate_(&device_memory_, kLength));
  ASSERT_EQ(hipSuccess, create_stream(&copy_stream_, hipStreamNonBlocking, 0));
  // A distinct priority selects another native queue, so a queued wait for the
  // held callback cannot physically obstruct this test's transfer queue.
  ASSERT_EQ(hipSuccess,
            create_stream(&callback_stream_, hipStreamNonBlocking, -1));
  auto* input = static_cast<uint8_t*>(host_memory_);
  auto* owned_output = input + kLength;

  ASSERT_EQ(hipSuccess,
            begin_capture(copy_stream_, hipStreamCaptureModeThreadLocal));
  hipError_t result = copy_async(device_memory_, input, kLength,
                                 hipMemcpyHostToDevice, copy_stream_);
  if (result == hipSuccess) {
    result = copy_async(owned_output, device_memory_, kLength,
                        hipMemcpyDeviceToHost, copy_stream_);
  }
  if (result == hipSuccess) {
    result = copy_async(storage_.data(), device_memory_, kLength,
                        hipMemcpyDeviceToHost, copy_stream_);
  }
  const hipError_t end_result = end_capture(copy_stream_, &graph_);
  ASSERT_EQ(hipSuccess, result);
  ASSERT_EQ(hipSuccess, end_result);
  size_t node_count = 0;
  ASSERT_EQ(hipSuccess, get_nodes(graph_, nullptr, &node_count));
  EXPECT_EQ(3u, node_count);
  ASSERT_EQ(hipSuccess,
            instantiate(&graph_executable_, graph_, nullptr, nullptr, 0));

  ASSERT_EQ(hipSuccess, launch_callback(callback_stream_, HoldCallback, this));
  callback_.entered.acquire();
  for (uint8_t iteration = 0; iteration < 3; ++iteration) {
    std::memset(input, 0x12 + iteration, kLength);
    std::memset(owned_output, 0xcd, kLength);
    storage_.fill(0xcd);
    if (iteration == 0) {
      ASSERT_EQ(hipSuccess, copy_async(device_memory_, input, kLength,
                                       hipMemcpyHostToDevice, copy_stream_));
      ASSERT_EQ(hipSuccess, copy_async(owned_output, device_memory_, kLength,
                                       hipMemcpyDeviceToHost, copy_stream_));
      ASSERT_EQ(hipSuccess, copy_async(storage_.data(), device_memory_, kLength,
                                       hipMemcpyDeviceToHost, copy_stream_));
    } else {
      ASSERT_EQ(hipSuccess, launch_graph(graph_executable_, copy_stream_));
    }
    ASSERT_EQ(hipSuccess, synchronize_stream(copy_stream_));
    EXPECT_FALSE(callback_.returned.load(std::memory_order_acquire));
    EXPECT_EQ(0, std::memcmp(input, owned_output, kLength));
    EXPECT_EQ(0, std::memcmp(input, storage_.data(), kLength));
    EXPECT_EQ(0xcd, storage_.back());
  }
}

TEST_F(HipMemoryInteropApiTest, CopyChainPublishesToAnotherQueueAndHost) {
  const auto create_stream =
      dso_.Resolve<decltype(&hipStreamCreateWithPriority)>(
          "hipStreamCreateWithPriority");
  const auto copy_async =
      dso_.Resolve<decltype(&hipMemcpyAsync)>("hipMemcpyAsync");
  const auto create_event = dso_.Resolve<decltype(&hipEventCreateWithFlags)>(
      "hipEventCreateWithFlags");
  const auto record_event =
      dso_.Resolve<decltype(&hipEventRecord)>("hipEventRecord");
  const auto wait_event =
      dso_.Resolve<decltype(&hipStreamWaitEvent)>("hipStreamWaitEvent");
  const auto synchronize_stream =
      dso_.Resolve<decltype(&hipStreamSynchronize)>("hipStreamSynchronize");
  ASSERT_NE(nullptr, create_stream);
  ASSERT_NE(nullptr, copy_async);
  ASSERT_NE(nullptr, create_event);
  ASSERT_NE(nullptr, record_event);
  ASSERT_NE(nullptr, wait_event);
  ASSERT_NE(nullptr, synchronize_stream);

  constexpr size_t kCopies = 32;
  constexpr size_t kLargeLength = 32 * 1024 + 1;
  constexpr size_t kPrefix = 7;
  constexpr size_t kSuffix = 8;
  constexpr size_t kCapacity =
      (kCopies + 1) * (kPrefix + kLargeLength + kSuffix);
  ASSERT_EQ(hipSuccess, allocate_(&device_memory_, kCapacity));
  ASSERT_EQ(hipSuccess,
            allocate_host_(&host_memory_, kCapacity, hipHostMallocMapped));
  ASSERT_EQ(hipSuccess, create_stream(&copy_stream_, hipStreamNonBlocking, 0));
  // Distinct priorities use different native queues; a shared FIFO cannot
  // supply the event dependency or make stale consumer cache lines harmless.
  ASSERT_EQ(hipSuccess,
            create_stream(&callback_stream_, hipStreamNonBlocking, -1));
  ASSERT_EQ(hipSuccess, create_event(&copy_event_, hipEventDisableTiming));
  auto* device = static_cast<uint8_t*>(device_memory_);
  auto* host = static_cast<uint8_t*>(host_memory_);
  // Alternate small and bulk pinned transfers. On discrete PM4 the larger
  // round trip hands CP DMA writes to local blits and their writes back to
  // CP DMA. Reuse the same untimed event for both ownership transfers.
  for (uint8_t iteration = 0; iteration < 6; ++iteration) {
    SCOPED_TRACE(iteration);
    const size_t length = iteration % 2 ? kLargeLength : 257;
    const size_t stride = kPrefix + length + kSuffix;
    const size_t storage_length = (kCopies + 1) * stride;
    std::vector<uint8_t> expected(stride, 0xCD);
    for (size_t i = 0; i < length; ++i) {
      expected[kPrefix + i] = static_cast<uint8_t>(i * 17 + iteration);
    }
    std::memset(host, 0xCD, storage_length);
    std::memcpy(host, expected.data(), stride);
    ASSERT_EQ(hipSuccess, copy_async(device, host, storage_length,
                                     hipMemcpyHostToDevice, callback_stream_));
    ASSERT_EQ(hipSuccess, record_event(copy_event_, callback_stream_));
    ASSERT_EQ(hipSuccess, wait_event(copy_stream_, copy_event_, 0));
    for (size_t i = 0; i < kCopies; ++i) {
      ASSERT_EQ(hipSuccess, copy_async(device + (i + 1) * stride + kPrefix,
                                       device + i * stride + kPrefix, length,
                                       hipMemcpyDeviceToDevice, copy_stream_));
    }
    ASSERT_EQ(hipSuccess, record_event(copy_event_, copy_stream_));
    ASSERT_EQ(hipSuccess, wait_event(callback_stream_, copy_event_, 0));
    ASSERT_EQ(hipSuccess, copy_async(host, device, storage_length,
                                     hipMemcpyDeviceToHost, callback_stream_));
    ASSERT_EQ(hipSuccess, synchronize_stream(callback_stream_));
    // Read registered host storage directly: no extra download or device-wide
    // synchronization can mask missing publication at the stream boundary.
    for (size_t i = 0; i <= kCopies; ++i) {
      ASSERT_EQ(0, std::memcmp(host + i * stride, expected.data(), stride))
          << "copy " << i;
    }
  }
}

// The allocation belongs to the primary context, but the producer, upload,
// and download belong to a second context's stream on the same native device.
// Registered input remains borrowed until the callback has produced its bytes.
TEST_F(HipMemoryInteropApiTest, CrossContextCopiesPreserveStreamOrder) {
  constexpr size_t kLength = 257;
  constexpr size_t kOffset = 13;
  constexpr size_t kAllocationSize = kLength + 2 * kOffset;
  const auto copy_async =
      dso_.Resolve<decltype(&hipMemcpyAsync)>("hipMemcpyAsync");
  const auto create_stream =
      dso_.Resolve<decltype(&hipStreamCreateWithPriority)>(
          "hipStreamCreateWithPriority");
  const auto synchronize_stream =
      dso_.Resolve<decltype(&hipStreamSynchronize)>("hipStreamSynchronize");
  const auto launch_callback =
      dso_.Resolve<decltype(&hipLaunchHostFunc)>("hipLaunchHostFunc");
  ASSERT_NE(copy_async, nullptr);
  ASSERT_NE(create_stream, nullptr);
  ASSERT_NE(synchronize_stream, nullptr);
  ASSERT_NE(launch_callback, nullptr);

  ASSERT_EQ(hipSuccess, allocate_(&device_memory_, kAllocationSize));
  std::array<uint8_t, kAllocationSize> expected;
  expected.fill(0xCD);
  ASSERT_EQ(hipSuccess, copy_(device_memory_, expected.data(), expected.size(),
                              hipMemcpyHostToDevice));
  ASSERT_NO_FATAL_FAILURE(CreateCopyContext());
  ASSERT_EQ(hipSuccess,
            allocate_host_(&host_memory_, 2 * kLength, hipHostMallocMapped));
  auto* input = static_cast<uint8_t*>(host_memory_);
  auto* output = input + kLength;
  std::memset(host_memory_, 0x11, 2 * kLength);
  // A separate priority keeps the held callback off the allocation context's
  // primary queue. Queue FIFO ordering cannot mask a missing stream dependency.
  ASSERT_EQ(hipSuccess, create_stream(&copy_stream_, hipStreamNonBlocking, -1));
  callback_.initialize_size = kLength;
  ASSERT_EQ(hipSuccess, launch_callback(copy_stream_, HoldCallback, this));
  callback_.entered.acquire();

  auto* target = static_cast<uint8_t*>(device_memory_) + kOffset;
  ASSERT_EQ(hipSuccess, copy_async(target, input, kLength,
                                   hipMemcpyHostToDevice, copy_stream_));
  ASSERT_EQ(hipSuccess, copy_async(output, target, kLength,
                                   hipMemcpyDeviceToHost, copy_stream_));
  EXPECT_FALSE(callback_.returned.load(std::memory_order_acquire));
  ReleaseCallback();
  ASSERT_EQ(hipSuccess, synchronize_stream(copy_stream_));
  for (size_t i = 0; i < kLength; ++i) {
    EXPECT_EQ(output[i], 0x7B) << i;
  }

  std::array<uint8_t, kAllocationSize> actual;
  ASSERT_EQ(hipSuccess, copy_(actual.data(), device_memory_, actual.size(),
                              hipMemcpyDeviceToHost));
  std::memset(expected.data() + kOffset, 0x7B, kLength);
  EXPECT_EQ(actual, expected);
}

TEST_F(HipMemoryInteropApiTest,
       CrossContextCopiesProgressPastUnrelatedOwnerWork) {
  constexpr size_t kLength = 257;
  const auto copy_async =
      dso_.Resolve<decltype(&hipMemcpyAsync)>("hipMemcpyAsync");
  const auto create_stream =
      dso_.Resolve<decltype(&hipStreamCreateWithPriority)>(
          "hipStreamCreateWithPriority");
  const auto synchronize_stream =
      dso_.Resolve<decltype(&hipStreamSynchronize)>("hipStreamSynchronize");
  const auto launch_callback =
      dso_.Resolve<decltype(&hipLaunchHostFunc)>("hipLaunchHostFunc");
  ASSERT_NE(copy_async, nullptr);
  ASSERT_NE(create_stream, nullptr);
  ASSERT_NE(synchronize_stream, nullptr);
  ASSERT_NE(launch_callback, nullptr);
  ASSERT_EQ(hipSuccess, allocate_(&device_memory_, kLength));
  ASSERT_EQ(hipSuccess,
            create_stream(&callback_stream_, hipStreamNonBlocking, -1));
  ASSERT_NO_FATAL_FAILURE(CreateCopyContext());
  ASSERT_EQ(hipSuccess, create_stream(&copy_stream_, hipStreamNonBlocking, 0));
  ASSERT_EQ(hipSuccess,
            allocate_host_(&host_memory_, 2 * kLength, hipHostMallocMapped));
  auto* input = static_cast<uint8_t*>(host_memory_);
  auto* output = input + kLength;
  std::memset(input, 0x41, kLength);
  std::memset(output, 0xCD, kLength);

  ASSERT_EQ(hipSuccess, launch_callback(callback_stream_, HoldCallback, this));
  callback_.entered.acquire();
  ASSERT_EQ(hipSuccess, copy_async(device_memory_, input, kLength,
                                   hipMemcpyHostToDevice, copy_stream_));
  ASSERT_EQ(hipSuccess, copy_async(output, device_memory_, kLength,
                                   hipMemcpyDeviceToHost, copy_stream_));
  ASSERT_EQ(hipSuccess, synchronize_stream(copy_stream_));
  EXPECT_FALSE(callback_.returned.load(std::memory_order_acquire));
  EXPECT_EQ(0, std::memcmp(input, output, kLength));
}

TEST_F(HipMemoryInteropApiTest, HostAndManagedUploadsPreserveMappedBytes) {
  constexpr size_t kLength = 257;
  constexpr size_t kOffset = 13;
  constexpr size_t kAllocationSize = kLength + 2 * kOffset;
  const auto allocate_managed =
      dso_.Resolve<decltype(&hipMallocManaged)>("hipMallocManaged");
  ASSERT_NE(allocate_managed, nullptr);
  ASSERT_EQ(hipSuccess, allocate_host_(&host_memory_, kAllocationSize,
                                       hipHostMallocMapped));
  ASSERT_EQ(hipSuccess, allocate_managed(&device_memory_, kAllocationSize,
                                         hipMemAttachGlobal));
  for (void* allocation : {host_memory_, device_memory_}) {
    SCOPED_TRACE(allocation == host_memory_ ? "host" : "managed");
    auto* bytes = static_cast<uint8_t*>(allocation);
    std::memset(bytes, 0xCD, kAllocationSize);
    std::array<uint8_t, kLength> input;
    for (size_t i = 0; i < input.size(); ++i) {
      input[i] = static_cast<uint8_t>(3 + 17 * i);
    }
    ASSERT_EQ(hipSuccess, copy_(bytes + kOffset, input.data(), input.size(),
                                hipMemcpyHostToDevice));
    for (size_t i = 0; i < kAllocationSize; ++i) {
      EXPECT_EQ(bytes[i], i >= kOffset && i < kOffset + kLength
                              ? input[i - kOffset]
                              : 0xCD)
          << i;
    }
  }
}

}  // namespace
