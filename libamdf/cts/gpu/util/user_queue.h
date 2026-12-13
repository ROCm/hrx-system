// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_CTS_GPU_UTIL_USER_QUEUE_H_
#define AMDF_CTS_GPU_UTIL_USER_QUEUE_H_

#include <emmintrin.h>

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>

#include "amdf/amdf.h"
#include "amdf/gpu.h"
#include "util/wait.h"

// These native producer witnesses require x86-64 and naturally aligned device
// memory. Lock-free acquire/release accesses preserve host-thread atomicity and
// lower to plain loads/stores. Doorbells never use locked read-modify-writes.
template <typename T>
T GpuLoadAcquire(uint64_t address) {
  static_assert(std::atomic_ref<T>::is_always_lock_free);
  return std::atomic_ref<T>(*reinterpret_cast<T*>(address))
      .load(std::memory_order_acquire);
}

template <typename T>
void GpuStoreRelease(uint64_t address, T value) {
  static_assert(std::atomic_ref<T>::is_always_lock_free);
  std::atomic_ref<T>(*reinterpret_cast<T*>(address))
      .store(value, std::memory_order_release);
}

// Orders command and index stores before the write-only MMIO doorbell. A C++
// release store alone does not supply this x86 host-to-device store fence.
inline void GpuRingDoorbell(uint64_t address, uint64_t value) {
  _mm_sfence();
  GpuStoreRelease(address, value);
}

// Waits on a coherent completion line without maintaining any payload cache.
// The command sequence defines what completion means; consumption is separate.
template <typename T>
[[nodiscard]] ::testing::AssertionResult GpuWaitEqual(uint64_t address,
                                                      T value) {
  const amdf::cts::WaitDeadline deadline;
  T observed = GpuLoadAcquire<T>(address);
  while (observed != value && deadline.remaining_ns() != 0) {
    // GPU completion markers have no host notification and normally arrive
    // below the host timer quantum. Yield without turning every observation
    // into a rounded scheduler sleep.
    std::this_thread::yield();
    observed = GpuLoadAcquire<T>(address);
  }
  if (observed != value) {
    return ::testing::AssertionFailure()
           << "timed out waiting for GPU completion at "
           << reinterpret_cast<const void*>(address) << ": expected " << value
           << ", observed " << observed;
  }
  return ::testing::AssertionSuccess();
}

// Case-owned native queue and its producer views. Packet encoding, index
// units, completion and cache operations belong to the individual engine case.
struct GpuUserQueue {
  GpuUserQueue() = default;
  GpuUserQueue(const GpuUserQueue&) = delete;
  GpuUserQueue& operator=(const GpuUserQueue&) = delete;
  void Initialize(
      const amdf_api_t* api, const amdf_gpu_api_t* gpu_api,
      amdf_device_t* device, const amdf_queue_family_info_t& family,
      amdf_queue_producer_mode_t producer_mode,
      const amdf_gpu_queue_scratch_t& scratch,
      amdf_user_queue_capabilities_t required_capabilities =
          AMDF_USER_QUEUE_CAPABILITY_HOST_PRODUCER,
      uint64_t ring_byte_length = 0, amdf_gpu_user_queue_flags_t flags = 0,
      const void* next = nullptr,
      amdf_queue_placement_t placement = AMDF_QUEUE_PLACEMENT_DEFAULT);
  bool Release(const amdf_api_t* api);

  // Completes ring-body stores before the format's header/index commitment.
  amdf_status_t Flush() const;
  // Publishes an already-written PM4/SDMA stream, with the engine's index
  // units. AQL instead reserves indices before publishing each packet's valid
  // header.
  void PublishStream(uint64_t producer_index);
  void WaitConsumed(const amdf_api_t* api, uint64_t producer_index);
  // Samples mapped indices and native status independently after a failed wait.
  std::string DescribeProgress() const;

  // Publication API borrowed for the lifetime of the mapped queue.
  const amdf_api_t* publication_api = nullptr;
  // Queue retained until all submitted work and borrowed memory uses complete.
  amdf_user_queue_t* queue = nullptr;
  // Host view released before queue destruction.
  amdf_user_queue_mapping_t* mapping = nullptr;
  // Native format, capabilities and ring geometry.
  amdf_user_queue_info_t info = {};
  // Borrowed producer addresses valid until mapping is destroyed.
  amdf_user_queue_mapping_info_t host = {};
  // Optional exact-owning-GPU view, retired before its queue can be destroyed.
  struct {
    // Borrow released only after the case's device publisher has stopped.
    amdf_user_queue_mapping_t* mapping = nullptr;
    // GPU addresses, independent of the host mapping's virtual addresses.
    amdf_user_queue_mapping_info_t info = {};
  } producer;
};

#endif  // AMDF_CTS_GPU_UTIL_USER_QUEUE_H_
