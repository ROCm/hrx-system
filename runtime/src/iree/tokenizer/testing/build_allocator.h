// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_TESTING_BUILD_ALLOCATOR_H_
#define IREE_TOKENIZER_TESTING_BUILD_ALLOCATOR_H_

#include <cstring>
#include <limits>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree::tokenizer::testing {

// Counts allocations during construction and poisons uninitialized storage.
// This allocator must outlive any objects built with it.
struct BuildAllocator {
  // Allocation and reallocation requests, including the injected failure.
  size_t allocation_count = 0;
  // Independently owned allocations still live.
  size_t live_count = 0;
  // Zero-based request to fail, or the maximum value to allow all requests.
  size_t fail_at = std::numeric_limits<size_t>::max();

  iree_allocator_t allocator() { return {this, Control}; }

 private:
  static iree_status_t Control(void* self, iree_allocator_command_t command,
                               const void* params, void** inout_pointer) {
    auto* state = static_cast<BuildAllocator*>(self);
    const bool allocates = command == IREE_ALLOCATOR_COMMAND_MALLOC ||
                           command == IREE_ALLOCATOR_COMMAND_CALLOC ||
                           command == IREE_ALLOCATOR_COMMAND_REALLOC;
    if (allocates && state->allocation_count++ == state->fail_at) {
      return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
    }
    const bool had_allocation = (command == IREE_ALLOCATOR_COMMAND_FREE ||
                                 command == IREE_ALLOCATOR_COMMAND_REALLOC) &&
                                *inout_pointer != nullptr;
    const iree_allocator_t system = iree_allocator_system();
    iree_status_t status =
        system.ctl(system.self, command, params, inout_pointer);
    if (iree_status_is_ok(status)) {
      state->live_count -= had_allocation;
      if (allocates && *inout_pointer) {
        ++state->live_count;
        if (command == IREE_ALLOCATOR_COMMAND_MALLOC) {
          const auto* allocation =
              static_cast<const iree_allocator_alloc_params_t*>(params);
          std::memset(*inout_pointer, 0xCD, allocation->byte_length);
        }
      }
    }
    return status;
  }
};

// Discover the requests made by a successful build, then fail each in turn.
// Nothing may escape a failed build, including storage transferred between
// partially constructed components.
template <typename Build, typename T>
void TestAllocationFailures(Build build, void (*destroy)(T*)) {
  BuildAllocator baseline;
  T* object = nullptr;
  IREE_ASSERT_OK(build(baseline.allocator(), &object));
  ASSERT_NE(object, nullptr);
  const size_t allocation_count = baseline.allocation_count;
  destroy(object);
  EXPECT_EQ(baseline.live_count, 0u);
  ASSERT_GT(allocation_count, 0u);

  for (size_t i = 0; i < allocation_count; ++i) {
    SCOPED_TRACE(i);
    BuildAllocator failing;
    failing.fail_at = i;
    object = nullptr;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                          build(failing.allocator(), &object));
    EXPECT_EQ(object, nullptr);
    EXPECT_EQ(failing.allocation_count, i + 1);
    EXPECT_EQ(failing.live_count, 0u);
  }
}

}  // namespace iree::tokenizer::testing

#endif  // IREE_TOKENIZER_TESTING_BUILD_ALLOCATOR_H_
