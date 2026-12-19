// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_TESTING_MAPPING_QUEUE_H_
#define LOOM_RUNTIME_TESTING_MAPPING_QUEUE_H_

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <utility>
#include <vector>

#include "iree/hal/device.h"
#include "iree/hal/virtual_buffer.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace loom_runtime::testing {

// Forwards a storage pool's allocations, barriers, and mapping submissions
// to its native queue. Only mappings can be delayed or rejected.
class MappingQueue : public iree_hal_queue_t {
 public:
  // Adds a prerequisite to the next mapping without parking its submitter.
  // Scopes end before any operation waiting on this gate is joined.
  class Gate {
   public:
    Gate() = default;
    Gate(const Gate&) = delete;
    Gate& operator=(const Gate&) = delete;
    ~Gate() { Open(); }

    // Only one unclaimed gate may be armed on a queue at a time.
    iree_status_t Arm(MappingQueue& queue) {
      IREE_ASSERT(!semaphore_ && !queue.next_gate_.load());
      IREE_RETURN_IF_ERROR(iree_hal_semaphore_create(
          iree_hal_queue_family_device(iree_hal_queue_family(&queue)),
          IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
          IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &semaphore_));
      queue_ = &queue;
      queue_->next_gate_ = semaphore_;
      return iree_ok_status();
    }

    // The consumer can fail before it submits a mapping, or complete
    // without one. Neither path can acknowledge capture.
    void WaitForCapture(iree_hal_semaphore_t* consumer, uint64_t value) const {
      iree_hal_semaphore_t* semaphores[] = {semaphore_, consumer};
      uint64_t values[] = {kCaptured, value};
      IREE_ASSERT_OK(iree_hal_device_wait_semaphores(
          iree_hal_queue_family_device(iree_hal_queue_family(queue_)),
          IREE_ASYNC_WAIT_MODE_ANY, {2, semaphores, values},
          iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
      uint64_t captured = 0;
      IREE_ASSERT_OK(iree_hal_semaphore_query(semaphore_, &captured));
      ASSERT_EQ(captured, kCaptured) << "Consumer completed without a mapping";
    }

    void Open() {
      if (!semaphore_) {
        return;
      }
      // Withdraw an unused gate on assertion exit. Once selected, let the
      // submitter publish capture before advancing the same timeline again.
      auto* expected = semaphore_;
      if (!queue_->next_gate_.compare_exchange_strong(expected, nullptr)) {
        auto status = iree_hal_semaphore_wait(semaphore_, kCaptured,
                                              iree_infinite_timeout(),
                                              IREE_ASYNC_WAIT_FLAG_NONE);
        if (iree_status_is_ok(status)) {
          status = iree_hal_semaphore_signal(semaphore_, kOpen, nullptr);
        }
        IREE_EXPECT_OK(status);
      }
      iree_hal_semaphore_release(semaphore_);
      semaphore_ = nullptr;
    }

   private:
    // Storage queue that may still borrow the unclaimed gate.
    MappingQueue* queue_ = nullptr;
    // The submitter signals capture and the test permits completion.
    iree_hal_semaphore_t* semaphore_ = nullptr;
  };

  ~MappingQueue() { Reset(); }

  void Initialize(iree_hal_queue_t* queue) {
    queue_ = queue;
    iree_hal_queue_retain(queue_);
    const iree_hal_queue_params_t params = {
        .priority = queue->priority,
        .features = queue->features,
        .execution_resources = queue->execution_resources,
    };
    static const iree_hal_queue_vtable_t vtable = {
        .destroy =
            [](iree_hal_queue_t* base) {
              auto* self = static_cast<MappingQueue*>(base);
              iree_hal_queue_release(self->queue_);
              self->queue_ = nullptr;
            },
        .barrier =
            [](iree_hal_queue_t* base, iree_hal_semaphore_list_t waits,
               iree_hal_semaphore_list_t signals,
               const iree_hal_queue_barriers_t* barriers,
               iree_hal_queue_barrier_flags_t flags) {
              return iree_hal_queue_barrier(
                  static_cast<MappingQueue*>(base)->queue_, waits, signals,
                  barriers, flags);
            },
        .alloca =
            [](iree_hal_queue_t* base, iree_hal_semaphore_list_t waits,
               iree_hal_semaphore_list_t signals, iree_hal_pool_t* pool,
               iree_host_size_t count,
               const iree_hal_pool_reservation_request_t* requests,
               iree_hal_buffer_t** buffers) {
              return iree_hal_queue_alloca(
                  static_cast<MappingQueue*>(base)->queue_, waits, signals,
                  pool, count, requests, buffers);
            },
        .dealloca =
            [](iree_hal_queue_t* base, iree_hal_semaphore_list_t waits,
               iree_hal_semaphore_list_t signals, iree_host_size_t count,
               iree_hal_buffer_t* const* buffers) {
              return iree_hal_queue_dealloca(
                  static_cast<MappingQueue*>(base)->queue_, waits, signals,
                  count, buffers);
            },
        .map = Map,
    };
    iree_hal_queue_initialize(iree_hal_queue_family(queue), &params, &vtable,
                              this);
  }

  void Reset() {
    if (queue_) {
      iree_hal_queue_release(this);
    }
  }

  struct Observation {
    // Borrowed wait identities, retained by the observed operations.
    std::vector<iree_hal_semaphore_t*> waits;
    // Borrowed mapping completion, retained by the observed operation.
    iree_hal_semaphore_t* signal = nullptr;
    // Captured descriptors; buffer identities borrow the test's reservations.
    std::vector<iree_hal_memory_mapping_t> updates;
  };

  std::vector<Observation> WaitForMappings(size_t count) {
    std::unique_lock<std::mutex> lock(mapping_mutex_);
    mapping_condition_.wait(lock, [&] { return mappings_.size() >= count; });
    return mappings_;
  }

  void ClearMappings() {
    std::lock_guard<std::mutex> lock(mapping_mutex_);
    mappings_.clear();
  }

  // Rejects one mapping submission without changing its signal semaphores.
  std::atomic<bool> fail_next_map{false};
  // Records ungated submissions in addition to the gated mapping batches.
  std::atomic<bool> observe_mappings{false};

 private:
  static constexpr uint64_t kCaptured = 1;
  static constexpr uint64_t kOpen = 2;

  static iree_status_t Map(iree_hal_queue_t* base,
                           iree_hal_semaphore_list_t waits,
                           iree_hal_semaphore_list_t signals,
                           iree_host_size_t count,
                           const iree_hal_memory_mapping_t* mappings,
                           iree_hal_queue_map_flags_t flags) {
    auto* self = static_cast<MappingQueue*>(base);
    auto* gate = self->next_gate_.exchange(nullptr);
    const bool observe = gate || self->observe_mappings.load();
    Observation observation;
    if (observe) {
      for (iree_host_size_t i = 0; i < waits.count; ++i) {
        observation.waits.push_back(waits.semaphores[i]);
        EXPECT_EQ(waits.payload_values[i], 1u);
      }
      EXPECT_EQ(signals.count, 1u);
      observation.signal = signals.semaphores[0];
      if (count) {
        observation.updates.assign(mappings, mappings + count);
      }
    }
    iree_status_t status = iree_ok_status();
    if (self->fail_next_map.exchange(false)) {
      status = iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
    } else if (gate) {
      std::vector<iree_hal_semaphore_t*> semaphores;
      std::vector<uint64_t> values;
      for (iree_host_size_t i = 0; i < waits.count; ++i) {
        semaphores.push_back(waits.semaphores[i]);
        values.push_back(waits.payload_values[i]);
      }
      semaphores.push_back(gate);
      values.push_back(kOpen);
      status = iree_hal_queue_map(
          self->queue_, {semaphores.size(), semaphores.data(), values.data()},
          signals, count, mappings, flags);
    } else {
      status = iree_hal_queue_map(self->queue_, waits, signals, count, mappings,
                                  flags);
    }
    if (observe) {
      std::lock_guard<std::mutex> lock(self->mapping_mutex_);
      self->mappings_.push_back(std::move(observation));
      self->mapping_condition_.notify_all();
    }
    if (gate) {
      // Open can release the owner's reference as soon as it wakes.
      iree_hal_semaphore_retain(gate);
      if (iree_status_is_ok(status)) {
        IREE_EXPECT_OK(iree_hal_semaphore_signal(gate, kCaptured, nullptr));
      } else {
        iree_hal_semaphore_fail(gate, iree_status_clone(status));
      }
      iree_hal_semaphore_release(gate);
    }
    return status;
  }

  // Borrowed until the next submitter claims it or its owner withdraws it.
  std::atomic<iree_hal_semaphore_t*> next_gate_{nullptr};
  // Protects mapping observations published by arbitrary native workers.
  std::mutex mapping_mutex_;
  // Signals completed capture without relying on native callback timing.
  std::condition_variable mapping_condition_;
  // Borrowed identities inspected while the test retains observed operations.
  std::vector<Observation> mappings_;
  // Retained native queue used for all accepted operations.
  iree_hal_queue_t* queue_ = nullptr;
};

}  // namespace loom_runtime::testing

#endif  // LOOM_RUNTIME_TESTING_MAPPING_QUEUE_H_
