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

#include "iree/hal/virtual_buffer.h"
#include "iree/testing/gtest.h"

namespace loom_runtime::testing {

// Observes and gates real mapping submissions, or rejects one before
// acceptance. The storage owner uses only allocation, deallocation, and mapping
// operations.
class MappingQueue : public iree_hal_queue_t {
 public:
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
        .map =
            [](iree_hal_queue_t* base, iree_hal_semaphore_list_t waits,
               iree_hal_semaphore_list_t signals, iree_host_size_t count,
               const iree_hal_memory_mapping_t* mappings,
               iree_hal_queue_map_flags_t flags) {
              auto* self = static_cast<MappingQueue*>(base);
              const bool observe = self->observe_mappings.load();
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
              } else if (auto* gate =
                             self->gate_next_mapping.exchange(nullptr)) {
                std::vector<iree_hal_semaphore_t*> semaphores;
                std::vector<uint64_t> values;
                for (iree_host_size_t i = 0; i < waits.count; ++i) {
                  semaphores.push_back(waits.semaphores[i]);
                  values.push_back(waits.payload_values[i]);
                }
                semaphores.push_back(gate);
                values.push_back(1);
                status = iree_hal_queue_map(
                    self->queue_,
                    {semaphores.size(), semaphores.data(), values.data()},
                    signals, count, mappings, flags);
              } else {
                status = iree_hal_queue_map(self->queue_, waits, signals, count,
                                            mappings, flags);
              }
              if (observe) {
                std::lock_guard<std::mutex> lock(self->mapping_mutex_);
                self->mappings_.push_back(std::move(observation));
                self->mapping_condition_.notify_all();
              }
              return status;
            },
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
  // Borrowed prerequisite added to exactly one real mapping submission.
  std::atomic<iree_hal_semaphore_t*> gate_next_mapping{nullptr};
  // Records dependencies after the real queue captures a mapping batch.
  std::atomic<bool> observe_mappings{false};

 private:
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
