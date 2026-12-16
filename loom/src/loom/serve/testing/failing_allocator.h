// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_TESTING_FAILING_ALLOCATOR_H_
#define LOOM_SERVE_TESTING_FAILING_ALLOCATOR_H_

#include <atomic>
#include <thread>
#include <utility>

#include "iree/base/api.h"

namespace loom_serve::testing {

// Targets the serialized owner's next allocation or a specific worker
// allocation without disturbing the other side of the handoff. Install it on
// the component under test before issuing a request.
class FailingAllocator {
 public:
  FailingAllocator() : owner_(std::this_thread::get_id()) {}

  iree_allocator_t allocator() { return {this, Control}; }

  void FailNextOwnerAllocation() { fail_owner_ = true; }
  size_t worker_allocations() const { return worker_allocations_.load(); }
  void FailWorkerAllocation(size_t ordinal) {
    fail_worker_at_ = worker_allocations() + ordinal;
  }
  bool armed() const {
    return fail_owner_ || fail_worker_at_.load() > worker_allocations();
  }

 private:
  bool ShouldFail() {
    if (std::this_thread::get_id() == owner_) {
      return std::exchange(fail_owner_, false);
    }
    return ++worker_allocations_ == fail_worker_at_.load();
  }

  static iree_status_t Control(void* self, iree_allocator_command_t command,
                               const void* parameters, void** inout_pointer) {
    auto* allocator = static_cast<FailingAllocator*>(self);
    const bool allocating = command == IREE_ALLOCATOR_COMMAND_MALLOC ||
                            command == IREE_ALLOCATOR_COMMAND_CALLOC ||
                            command == IREE_ALLOCATOR_COMMAND_REALLOC;
    if (allocating && allocator->ShouldFail()) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "response allocation witness");
    }
    return allocator->delegate_.ctl(allocator->delegate_.self, command,
                                    parameters, inout_pointer);
  }

  // Serialized service owner selected by the test fixture.
  std::thread::id owner_;
  // Touched only on the serialized owner thread.
  bool fail_owner_ = false;
  // Cumulative allocation attempts outside that owner.
  std::atomic<size_t> worker_allocations_{0};
  // Absolute worker allocation to refuse once, or zero for none.
  std::atomic<size_t> fail_worker_at_{0};
  // Real storage owner for every allocation not selected by the witness.
  iree_allocator_t delegate_ = iree_allocator_system();
};

}  // namespace loom_serve::testing

#endif  // LOOM_SERVE_TESTING_FAILING_ALLOCATOR_H_
