// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOMC_TEST_TARGET_IREE_HAL_SPARSE_TEST_BUFFER_H_
#define LOOMC_TEST_TARGET_IREE_HAL_SPARSE_TEST_BUFFER_H_

#include <array>
#include <cstdint>

#include "iree/hal/api.h"
#include "iree/testing/gtest.h"
#include "test/util.h"

namespace loomc::testing::target {

// Backs one distinct page for each successive high 32-bit address word.
// A truncated address remains mapped and produces an observable wrong result.
template <size_t PageCount>
class SparseTestBuffer {
 public:
  static constexpr iree_device_size_t kHighPageOffset = uint64_t{1} << 32;

  SparseTestBuffer() = default;
  SparseTestBuffer(const SparseTestBuffer&) = delete;
  SparseTestBuffer& operator=(const SparseTestBuffer&) = delete;

  ~SparseTestBuffer() {
    iree_status_t status = iree_ok_status();
    if (reservation_) {
      status = iree_hal_virtual_buffer_detach(reservation_, mapping_scope_);
    }
    iree_hal_buffer_release(reservation_);
    if (iree_status_is_ok(status)) {
      for (auto* backing : backing_) {
        iree_hal_buffer_release(backing);
      }
    }
    IREE_EXPECT_OK(status);
  }

  iree_status_t Initialize(iree_hal_device_group_t* group,
                           iree_hal_pool_scope_t scope,
                           iree_hal_pool_t* source_pool,
                           iree_hal_queue_t* queue,
                           iree_device_size_t page_size,
                           iree_hal_memory_scope_t mapping_scope) {
    mapping_scope_ = mapping_scope;
    const iree_hal_virtual_buffer_options_t options = {
        .byte_length = (PageCount - 1) * kHighPageOffset + page_size,
        .mapping_granularity = page_size,
    };
    IREE_RETURN_IF_ERROR(iree_hal_virtual_buffer_create(
        group, scope, {1, &source_pool}, &options, iree_allocator_system(),
        &reservation_));
    iree_status_t status = iree_ok_status();
    for (size_t i = 0; i < backing_.size() && iree_status_is_ok(status); ++i) {
      status = iree_hal_pool_allocate_buffer(
          source_pool,
          iree_hal_make_pool_reservation_request(page_size, page_size),
          iree_infinite_timeout(), &backing_[i]);
    }
    IREE_RETURN_IF_ERROR(status);
    iree_hal_semaphore_t* semaphore = nullptr;
    IREE_RETURN_IF_ERROR(iree_hal_semaphore_create(
        iree_hal_queue_family_device(iree_hal_queue_family(queue)),
        IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0, IREE_HAL_SEMAPHORE_FLAG_DEFAULT,
        &semaphore));
    loomc::testing::HandlePtr<iree_hal_semaphore_t, iree_hal_semaphore_release>
        semaphore_ptr(semaphore);
    uint64_t value = 1;
    const iree_hal_semaphore_list_t signal = {1, &semaphore, &value};
    std::array<iree_hal_memory_mapping_t, PageCount> mappings;
    for (size_t i = 0; i < mappings.size(); ++i) {
      mappings[i] = {
          .target = reservation_,
          .scope = mapping_scope,
          .target_range =
              iree_hal_make_buffer_range(i * kHighPageOffset, page_size),
          .source = backing_[i],
          .access = IREE_HAL_MEMORY_ACCESS_ALL,
          .operation = IREE_HAL_MEMORY_MAPPING_OPERATION_BIND,
      };
    }
    IREE_RETURN_IF_ERROR(iree_hal_queue_map(
        queue, iree_hal_semaphore_list_empty(), signal, mappings.size(),
        mappings.data(), IREE_HAL_QUEUE_MAP_FLAG_NONE));
    return iree_hal_semaphore_list_wait(signal, iree_infinite_timeout(),
                                        IREE_ASYNC_WAIT_FLAG_NONE);
  }

  iree_hal_buffer_t* get() const { return reservation_; }

  iree_hal_buffer_t* backing(size_t i) const { return backing_[i]; }

 private:
  // Scope of every installed mapping, retained for checked final detach.
  iree_hal_memory_scope_t mapping_scope_ = {};
  // Virtual buffer retaining the address interval until final release.
  iree_hal_buffer_t* reservation_ = nullptr;
  // Separate source allocations preserve distinct low/high contents on devices
  // whose native mappings require whole allocations.
  std::array<iree_hal_buffer_t*, PageCount> backing_ = {};
};

}  // namespace loomc::testing::target

#endif  // LOOMC_TEST_TARGET_IREE_HAL_SPARSE_TEST_BUFFER_H_
