// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// hipHRXStreamCreateTransfer: a copy-only stream on a native transfer (SDMA)
// queue. Copies, fills and host functions run in stream order on it, and HIP
// events order it against ordinary compute streams in both directions.

#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#include "binding/hip/api.h"
#include "binding/hip/hip_dso_test_util.h"
#include "iree/testing/gtest.h"

namespace {

struct HipTransferApi {
  decltype(&hipInit) init = nullptr;
  decltype(&hipGetLastError) get_last_error = nullptr;
  decltype(&hipMalloc) malloc = nullptr;
  decltype(&hipFree) free = nullptr;
  decltype(&hipMallocHost) host_malloc = nullptr;
  decltype(&hipFreeHost) host_free = nullptr;
  decltype(&hipMemcpyAsync) memcpy_async = nullptr;
  decltype(&hipMemsetAsync) memset_async = nullptr;
  decltype(&hipStreamCreateWithFlags) stream_create_with_flags = nullptr;
  decltype(&hipStreamDestroy) stream_destroy = nullptr;
  decltype(&hipStreamSynchronize) stream_synchronize = nullptr;
  decltype(&hipStreamWaitEvent) stream_wait_event = nullptr;
  decltype(&hipEventCreateWithFlags) event_create_with_flags = nullptr;
  decltype(&hipEventRecord) event_record = nullptr;
  decltype(&hipEventDestroy) event_destroy = nullptr;
  decltype(&hipLaunchHostFunc) launch_host_func = nullptr;
  decltype(&hipHRXStreamCreateTransfer) stream_create_transfer = nullptr;
};

// Blocks a stream's host function until the test opens it.
struct Gate {
  std::mutex mutex;
  std::condition_variable condition;
  bool open = false;

  static void Wait(void* user_data) {
    Gate* gate = static_cast<Gate*>(user_data);
    std::unique_lock<std::mutex> lock(gate->mutex);
    gate->condition.wait(lock, [gate] { return gate->open; });
  }
  void Open() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      open = true;
    }
    condition.notify_all();
  }
};

// Reads a host buffer from a host function, in stream order.
struct Snapshot {
  const uint8_t* source = nullptr;
  std::vector<uint8_t> bytes;

  static void Take(void* user_data) {
    Snapshot* snapshot = static_cast<Snapshot*>(user_data);
    std::memcpy(snapshot->bytes.data(), snapshot->source,
                snapshot->bytes.size());
  }
};

class HipTransferStreamApiTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_TRUE(library_.Open()) << library_.error();
#define RESOLVE(field, name) \
  api_.field = library_.Resolve<decltype(api_.field)>(#name)
    RESOLVE(init, hipInit);
    RESOLVE(get_last_error, hipGetLastError);
    RESOLVE(malloc, hipMalloc);
    RESOLVE(free, hipFree);
    RESOLVE(host_malloc, hipMallocHost);
    RESOLVE(host_free, hipFreeHost);
    RESOLVE(memcpy_async, hipMemcpyAsync);
    RESOLVE(memset_async, hipMemsetAsync);
    RESOLVE(stream_create_with_flags, hipStreamCreateWithFlags);
    RESOLVE(stream_destroy, hipStreamDestroy);
    RESOLVE(stream_synchronize, hipStreamSynchronize);
    RESOLVE(stream_wait_event, hipStreamWaitEvent);
    RESOLVE(event_create_with_flags, hipEventCreateWithFlags);
    RESOLVE(event_record, hipEventRecord);
    RESOLVE(event_destroy, hipEventDestroy);
    RESOLVE(launch_host_func, hipLaunchHostFunc);
    RESOLVE(stream_create_transfer, hipHRXStreamCreateTransfer);
#undef RESOLVE
    ASSERT_NE(nullptr, api_.stream_create_transfer) << library_.error();
    ASSERT_EQ(hipSuccess, api_.init(0));
  }

  static void TearDownTestSuite() { EXPECT_TRUE(library_.Close()); }

  void TearDown() override {
    for (hipEvent_t event : events_) {
      EXPECT_EQ(hipSuccess, api_.event_destroy(event));
    }
    for (hipStream_t stream : streams_) {
      EXPECT_EQ(hipSuccess, api_.stream_destroy(stream));
    }
    for (void* allocation : allocations_) {
      EXPECT_EQ(hipSuccess, api_.free(allocation));
    }
    for (void* allocation : host_allocations_) {
      EXPECT_EQ(hipSuccess, api_.host_free(allocation));
    }
  }

  // Returns a transfer stream, or nullptr after skipping the test when the
  // device has no transfer-only queue family.
  hipStream_t CreateTransferStream() {
    hipStream_t stream = nullptr;
    const hipError_t result =
        api_.stream_create_transfer(&stream, hipStreamNonBlocking);
    if (result == hipErrorNotSupported) {
      (void)api_.get_last_error();
      return nullptr;
    }
    EXPECT_EQ(hipSuccess, result);
    if (stream) {
      streams_.push_back(stream);
    }
    return stream;
  }
  hipStream_t CreateComputeStream() {
    hipStream_t stream = nullptr;
    EXPECT_EQ(hipSuccess,
              api_.stream_create_with_flags(&stream, hipStreamNonBlocking));
    if (stream) {
      streams_.push_back(stream);
    }
    return stream;
  }
  hipEvent_t CreateEvent() {
    hipEvent_t event = nullptr;
    EXPECT_EQ(hipSuccess,
              api_.event_create_with_flags(&event, hipEventDisableTiming));
    if (event) {
      events_.push_back(event);
    }
    return event;
  }
  uint8_t* DeviceAlloc(size_t size) {
    void* pointer = nullptr;
    EXPECT_EQ(hipSuccess, api_.malloc(&pointer, size));
    if (pointer) {
      allocations_.push_back(pointer);
    }
    return static_cast<uint8_t*>(pointer);
  }
  uint8_t* HostAlloc(size_t size) {
    void* pointer = nullptr;
    EXPECT_EQ(hipSuccess, api_.host_malloc(&pointer, size));
    if (pointer) {
      host_allocations_.push_back(pointer);
    }
    return static_cast<uint8_t*>(pointer);
  }

  static hrx::hip::testing::HipDso library_;
  static HipTransferApi api_;
  std::vector<hipEvent_t> events_;
  std::vector<hipStream_t> streams_;
  std::vector<void*> allocations_;
  std::vector<void*> host_allocations_;
};

hrx::hip::testing::HipDso HipTransferStreamApiTest::library_;
HipTransferApi HipTransferStreamApiTest::api_;

TEST_F(HipTransferStreamApiTest, RejectsInvalidArguments) {
  EXPECT_EQ(hipErrorInvalidValue,
            api_.stream_create_transfer(nullptr, hipStreamNonBlocking));
  (void)api_.get_last_error();
  hipStream_t stream = nullptr;
  EXPECT_EQ(hipErrorInvalidValue, api_.stream_create_transfer(&stream, ~0u));
  (void)api_.get_last_error();
  EXPECT_EQ(nullptr, stream);
}

// Host to device, fills (aligned and unaligned), device to device and device to
// host, then a host function that must observe the final host bytes.
TEST_F(HipTransferStreamApiTest, CopiesFillsAndHostFunctionsInStreamOrder) {
  hipStream_t stream = CreateTransferStream();
  if (!stream) {
    GTEST_SKIP() << "device has no transfer-only queue family";
  }
  constexpr size_t kSize = 4 << 20;
  uint8_t* host_source = HostAlloc(kSize);
  uint8_t* host_target = HostAlloc(kSize);
  uint8_t* device_a = DeviceAlloc(kSize);
  uint8_t* device_b = DeviceAlloc(kSize);
  ASSERT_TRUE(host_source && host_target && device_a && device_b);
  std::vector<uint8_t> expected(kSize);
  for (size_t i = 0; i < kSize; ++i) {
    expected[i] = static_cast<uint8_t>((i * 2654435761u) >> 24);
  }
  std::memcpy(host_source, expected.data(), kSize);
  std::memset(host_target, 0, kSize);
  std::memset(expected.data() + 4096, 0x5A, 8192);
  std::memset(expected.data() + 65537, 0xC3, 3);

  Snapshot snapshot;
  snapshot.source = host_target;
  snapshot.bytes.resize(kSize);
  ASSERT_EQ(hipSuccess, api_.memcpy_async(device_a, host_source, kSize,
                                          hipMemcpyHostToDevice, stream));
  ASSERT_EQ(hipSuccess, api_.memset_async(device_a + 4096, 0x5A, 8192, stream));
  ASSERT_EQ(hipSuccess, api_.memset_async(device_a + 65537, 0xC3, 3, stream));
  ASSERT_EQ(hipSuccess, api_.memcpy_async(device_b, device_a, kSize,
                                          hipMemcpyDeviceToDevice, stream));
  ASSERT_EQ(hipSuccess, api_.memcpy_async(host_target, device_b, kSize,
                                          hipMemcpyDeviceToHost, stream));
  ASSERT_EQ(hipSuccess,
            api_.launch_host_func(stream, &Snapshot::Take, &snapshot));
  ASSERT_EQ(hipSuccess, api_.stream_synchronize(stream));
  EXPECT_EQ(0, std::memcmp(expected.data(), host_target, kSize));
  EXPECT_EQ(0, std::memcmp(expected.data(), snapshot.bytes.data(), kSize));
}

// compute: [gate] fill A -> event 1; transfer: wait 1, copy to host -> event 2;
// compute: wait 2, fill B. The host must hold A: the transfer stream waited for
// the first fill and the compute stream waited for the copy.
TEST_F(HipTransferStreamApiTest, OrdersWithComputeStreamsThroughEvents) {
  hipStream_t transfer = CreateTransferStream();
  if (!transfer) {
    GTEST_SKIP() << "device has no transfer-only queue family";
  }
  hipStream_t compute = CreateComputeStream();
  constexpr size_t kSize = 1 << 20;
  uint8_t* device = DeviceAlloc(kSize);
  uint8_t* host = HostAlloc(kSize);
  hipEvent_t filled = CreateEvent();
  hipEvent_t copied = CreateEvent();
  ASSERT_TRUE(compute && device && host && filled && copied);
  std::memset(host, 0, kSize);

  Gate gate;
  ASSERT_EQ(hipSuccess, api_.launch_host_func(compute, &Gate::Wait, &gate));
  ASSERT_EQ(hipSuccess, api_.memset_async(device, 0xA1, kSize, compute));
  ASSERT_EQ(hipSuccess, api_.event_record(filled, compute));
  ASSERT_EQ(hipSuccess, api_.stream_wait_event(transfer, filled, 0));
  ASSERT_EQ(hipSuccess, api_.memcpy_async(host, device, kSize,
                                          hipMemcpyDeviceToHost, transfer));
  ASSERT_EQ(hipSuccess, api_.event_record(copied, transfer));
  ASSERT_EQ(hipSuccess, api_.stream_wait_event(compute, copied, 0));
  ASSERT_EQ(hipSuccess, api_.memset_async(device, 0xB2, kSize, compute));
  gate.Open();
  ASSERT_EQ(hipSuccess, api_.stream_synchronize(compute));
  ASSERT_EQ(hipSuccess, api_.stream_synchronize(transfer));
  std::vector<uint8_t> expected(kSize, 0xA1);
  EXPECT_EQ(0, std::memcmp(expected.data(), host, kSize));
}

}  // namespace
