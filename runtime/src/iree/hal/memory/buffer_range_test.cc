// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/memory/buffer_range.h"

#include <algorithm>
#include <array>
#include <vector>

#include "iree/async/frontier_tracker.h"
#include "iree/async/notification.h"
#include "iree/async/proactor_platform.h"
#include "iree/hal/memory/cpu_slab_provider.h"
#include "iree/hal/memory/fixed_block_pool.h"
#include "iree/hal/memory/passthrough_pool.h"
#include "iree/hal/memory/tlsf_pool.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

constexpr iree_hal_asan_pool_options_t kAsan = {
    .mode = IREE_HAL_ASAN_POOL_MODE_SHADOW,
    .shadow_granule_size = 8,
    .redzone_size = 16,
    .backing_alignment = 16,
};

enum AdviceEvent {
  kCheckPolicy,
  kDeny,
  kPrepare,
  kAllocate,
  kRelease,
  kReturnCapacity,
  kReturnBacking,
};

// A native provider with capacity for one prepared range at a time.
struct RangeAdvice : iree_hal_resource_t {
  // Borrowed copy of the admitted interval and its live capacity token.
  iree_hal_buffer_asan_preparation_t prepared = {};
  // Provider observations in callback order.
  std::vector<AdviceEvent> events;
  // Published with the native backing facts.
  const iree_hal_buffer_range_advice_t advice = {
      .user_data = this,
      .prepare_asan = Prepare,
      .advise_asan = Advise,
  };

  static iree_status_t Prepare(
      void* user_data, const iree_hal_asan_pool_options_t* options,
      iree_hal_buffer_asan_preparation_t* preparation) {
    auto* self = static_cast<RangeAdvice*>(user_data);
    EXPECT_EQ(options->mode, IREE_HAL_ASAN_POOL_MODE_SHADOW);
    if (!preparation) {
      self->events.push_back(kCheckPolicy);
      return iree_ok_status();
    }
    if (self->prepared.owner) {
      self->events.push_back(kDeny);
      return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
    }
    static const iree_hal_resource_vtable_t vtable = {
        .destroy =
            [](iree_hal_resource_t* resource) {
              auto* self = static_cast<RangeAdvice*>(resource);
              self->events.push_back(kReturnCapacity);
              self->prepared = {};
            },
    };
    iree_hal_resource_initialize(&vtable, self);
    preparation->owner = self;
    self->prepared = *preparation;
    self->events.push_back(kPrepare);
    return iree_ok_status();
  }

  static void Advise(void* user_data, iree_device_size_t offset,
                     iree_hal_asan_range_advice_flags_t flags,
                     const iree_hal_asan_allocation_layout_t* layout) {
    auto* self = static_cast<RangeAdvice*>(user_data);
    ASSERT_NE(self->prepared.owner, nullptr);
    const auto& range = self->prepared.range;
    if (self->prepared.flags == IREE_HAL_ASAN_PREPARE_FLAG_NONE) {
      EXPECT_EQ(offset, range.byte_offset);
      EXPECT_EQ(layout->backing_length, range.byte_length);
    } else {
      EXPECT_GE(offset, range.byte_offset);
      EXPECT_LE(offset + layout->backing_length,
                range.byte_offset + range.byte_length);
    }
    if (flags == IREE_HAL_ASAN_RANGE_ADVICE_FLAG_ALLOCATED) {
      self->events.push_back(kAllocate);
    } else {
      EXPECT_EQ(flags, IREE_HAL_ASAN_RANGE_ADVICE_FLAG_RELEASED);
      self->events.push_back(kRelease);
    }
  }

  static void ReturnBacking(void* user_data, iree_hal_buffer_t*) {
    auto* self = static_cast<RangeAdvice*>(user_data);
    EXPECT_EQ(self->prepared.owner, nullptr);
    self->events.push_back(kReturnBacking);
  }
};

class BufferRangeTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_async_proactor_create_platform(
        iree_async_proactor_options_default(), allocator_, &proactor_));
    IREE_ASSERT_OK(iree_async_notification_create(
        proactor_, IREE_ASYNC_NOTIFICATION_FLAG_NONE, &notification_));
    IREE_ASSERT_OK(iree_async_frontier_tracker_create(
        iree_async_frontier_tracker_options_default(), allocator_, &tracker_));
    for (uint8_t i = 0; i < 2; ++i) {
      IREE_ASSERT_OK(iree_async_frontier_tracker_register_axis(
          tracker_, Axis(i), nullptr));
    }
    IREE_ASSERT_OK(iree_hal_cpu_slab_provider_create(/*min_alignment=*/0,
                                                     allocator_, &provider_));
    iree_hal_fixed_block_pool_options_t options = {
        .block_size = 4096,
        .blocks_per_slab = 1,
        .frontier_capacity = 2,
    };
    iree_hal_pool_t* native_pool = nullptr;
    IREE_ASSERT_OK(iree_hal_passthrough_pool_create(
        {}, provider_, notification_, tracker_, allocator_, &native_pool));
    pools_.push_back(native_pool);
    iree_hal_pool_reservation_request_t backing_request;
    IREE_ASSERT_OK(iree_hal_fixed_block_pool_query_backing_request(
        native_pool, &options, &backing_request));
    iree_hal_buffer_t* backing_buffer = nullptr;
    IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(native_pool, backing_request,
                                                 iree_infinite_timeout(),
                                                 &backing_buffer));
    options.blocks_per_slab = 0;
    iree_status_t status = iree_hal_fixed_block_pool_create_from_buffer(
        backing_buffer, 0, IREE_HAL_WHOLE_BUFFER, &options, allocator_,
        &source_pool_);
    iree_hal_buffer_release(backing_buffer);
    IREE_ASSERT_OK(status);
    pools_.push_back(source_pool_);
    usage_ =
        IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_MAPPING_SCOPED;
  }

  void TearDown() override {
    for (auto* buffer : buffers_) {
      iree_hal_buffer_release(buffer);
    }
    for (auto i = pools_.rbegin(); i != pools_.rend(); ++i) {
      iree_hal_pool_release(*i);
    }
    iree_hal_slab_provider_release(provider_);
    iree_async_frontier_tracker_release(tracker_);
    iree_async_notification_release(notification_);
    iree_async_proactor_release(proactor_);
  }

  static iree_async_axis_t Axis(uint8_t index) {
    return iree_async_axis_make_queue(1, 0, 0, index, 0);
  }

  iree_status_t Allocate(iree_hal_pool_t* pool, iree_device_size_t size,
                         iree_hal_buffer_t** out_buffer) {
    iree_status_t status = iree_hal_pool_allocate_buffer(
        pool, iree_hal_make_pool_reservation_request(size, min_alignment_),
        iree_immediate_timeout(), out_buffer);
    if (iree_status_is_ok(status)) {
      buffers_.push_back(*out_buffer);
    }
    return status;
  }

  iree_status_t CreateChild(iree_hal_buffer_t* buffer,
                            iree_device_size_t offset,
                            iree_device_size_t length,
                            uint8_t frontier_capacity,
                            const iree_hal_asan_pool_options_t& asan,
                            iree_hal_pool_t** out_pool) {
    iree_status_t status = iree_ok_status();
    if (GetParam()) {
      iree_hal_tlsf_pool_options_t options = {};
      options.tlsf_options.frontier_capacity = frontier_capacity;
      options.asan = asan;
      status = iree_hal_tlsf_pool_create_from_buffer(
          buffer, offset, length, &options, allocator_, out_pool);
    } else {
      iree_hal_fixed_block_pool_options_t options = {
          .block_size = 256,
      };
      options.frontier_capacity = frontier_capacity;
      options.asan = asan;
      status = iree_hal_fixed_block_pool_create_from_buffer(
          buffer, offset, length, &options, allocator_, out_pool);
    }
    if (iree_status_is_ok(status)) {
      pools_.push_back(*out_pool);
    }
    return status;
  }

  // Prepares real host storage whose 256-byte maintenance coordinates have a
  // 64-byte residue in the native address space. Captured facts belong to this
  // native storage producer and remain alive until all views and pools retire.
  iree_status_t CreateMaintenanceBuffer(iree_hal_buffer_t** out_buffer) {
    maintenance_storage_.fill(0x11);
    maintenance_backing_.notification = notification_;
    maintenance_backing_.tracker = tracker_;
    maintenance_backing_.advice = &range_advice_.advice;
    maintenance_backing_.allocation_alignment = 64;
    maintenance_backing_.maintenance_alignment = 256;
    const iree_hal_buffer_placement_t placement = {
        nullptr, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
        IREE_HAL_BUFFER_PLACEMENT_FLAG_NONE};
    IREE_RETURN_IF_ERROR(iree_hal_heap_buffer_wrap(
        placement, IREE_HAL_CPU_SLAB_PROVIDER_MEMORY_TYPE,
        IREE_HAL_MEMORY_ACCESS_ALL, usage_, 4096,
        iree_make_byte_span(maintenance_storage_.data() + 64, 4096),
        {RangeAdvice::ReturnBacking, &range_advice_}, allocator_, out_buffer));
    (*out_buffer)->memory.backing = &maintenance_backing_;
    buffers_.push_back(*out_buffer);
    return iree_ok_status();
  }

  // Allocator for metadata and real CPU slab backing.
  iree_allocator_t allocator_ = iree_allocator_system();
  // Progress owner shared by the native source and child pools.
  iree_async_proactor_t* proactor_ = nullptr;
  // Capacity notification retained by the pools.
  iree_async_notification_t* notification_ = nullptr;
  // Completion tracker with two registered production queue axes.
  iree_async_frontier_tracker_t* tracker_ = nullptr;
  // Native CPU storage provider.
  iree_hal_slab_provider_t* provider_ = nullptr;
  // One native block used as the source for each test.
  iree_hal_pool_t* source_pool_ = nullptr;
  // Pools in construction order, released children first.
  std::vector<iree_hal_pool_t*> pools_;
  // Owned buffer references released before pool teardown.
  std::vector<iree_hal_buffer_t*> buffers_;
  // Common usage published by native and child allocations.
  iree_hal_buffer_usage_t usage_ = IREE_HAL_BUFFER_USAGE_NONE;
  // Requested alignment used by range-allocation cases.
  iree_device_size_t min_alignment_ = 0;
  // Imported native storage with explicit padding before byte zero.
  alignas(256) std::array<uint8_t, 4096 + 64> maintenance_storage_;
  // Native sanitizer capacity for the imported storage.
  RangeAdvice range_advice_;
  // Immutable native facts borrowed by the imported buffer and descendants.
  iree_hal_buffer_backing_facts_t maintenance_backing_ = {};
};

TEST_P(BufferRangeTest, InheritsExactHistoryThroughSplitsAndRollback) {
  alignas(iree_async_frontier_entry_t)
      uint8_t history_storage[sizeof(iree_async_frontier_t) +
                              2 * sizeof(iree_async_frontier_entry_t)] = {};
  auto* history = reinterpret_cast<iree_async_frontier_t*>(history_storage);
  iree_async_frontier_initialize(history, 2);
  history->entries[0] = {Axis(0), 7};
  history->entries[1] = {Axis(1), 11};
  const iree_hal_pool_reservation_request_t source_request =
      iree_hal_make_pool_reservation_request(4096, min_alignment_);
  iree_hal_pool_reservation_t source_reservation;
  iree_hal_pool_acquire_info_t source_info;
  iree_hal_pool_acquire_result_t result;
  IREE_ASSERT_OK(iree_hal_pool_acquire_reservations_sync(
      source_pool_, 1, &source_request, nullptr,
      IREE_HAL_POOL_RESERVE_FLAG_NONE, &source_reservation, &source_info,
      &result));
  ASSERT_EQ(IREE_HAL_POOL_ACQUIRE_OK_FRESH, result);
  iree_hal_pool_release_reservations(source_pool_, 1, &source_reservation,
                                     history);
  IREE_ASSERT_OK(iree_hal_pool_acquire_reservations_sync(
      source_pool_, 1, &source_request, history,
      IREE_HAL_POOL_RESERVE_FLAG_NONE, &source_reservation, &source_info,
      &result));
  ASSERT_EQ(IREE_HAL_POOL_ACQUIRE_OK, result);
  iree_hal_buffer_t* source = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_materialize_reservations(
      source_pool_, 1, &source_request, &source_reservation,
      IREE_HAL_POOL_MATERIALIZE_FLAG_TRANSFER_RESERVATION_OWNERSHIP, &source));
  buffers_.push_back(source);
  ASSERT_EQ(IREE_ASYNC_FRONTIER_EQUAL,
            iree_async_frontier_compare(
                history, iree_hal_buffer_memory_view(source).reuse_frontier));

  iree_hal_pool_t* child = nullptr;
  const iree_hal_pool_reservation_request_t request =
      iree_hal_make_pool_reservation_request(256, min_alignment_);
  iree_hal_pool_reservation_t reservation;
  iree_hal_pool_acquire_info_t info;
  IREE_ASSERT_OK(CreateChild(source, 128, 1024, 1, {}, &child));
  IREE_ASSERT_OK(iree_hal_pool_acquire_reservations_sync(
      child, 1, &request, nullptr,
      IREE_HAL_POOL_RESERVE_FLAG_ALLOW_WAIT_FRONTIER, &reservation, &info,
      &result));
  ASSERT_EQ(result, IREE_HAL_POOL_ACQUIRE_OK_NEEDS_WAIT);
  ASSERT_EQ(info.reuse_frontier->entry_count, 1u);
  iree_async_single_frontier_t compact;
  iree_async_single_frontier_initialize(&compact,
                                        info.reuse_frontier->entries[0].axis,
                                        info.reuse_frontier->entries[0].epoch);
  iree_hal_pool_release_reservations(child, 1, &reservation,
                                     info.reuse_frontier);
  iree_hal_pool_release(child);
  pools_.pop_back();
  bool satisfied = true;
  IREE_ASSERT_OK(iree_async_frontier_tracker_query(
      tracker_, iree_async_single_frontier_as_const_frontier(&compact),
      &satisfied));
  EXPECT_FALSE(satisfied);

  IREE_ASSERT_OK(CreateChild(source, 128, 1024, 2, {}, &child));
  IREE_ASSERT_OK(iree_hal_pool_acquire_reservations_sync(
      child, 1, &request, nullptr, IREE_HAL_POOL_RESERVE_FLAG_NONE,
      &reservation, &info, &result));
  EXPECT_EQ(IREE_HAL_POOL_ACQUIRE_EXHAUSTED, result);

  // Both the first range and the untouched remainder inherit the source axes.
  std::array<iree_hal_pool_reservation_t, 2> held;
  for (auto& element : held) {
    IREE_ASSERT_OK(iree_hal_pool_acquire_reservations_sync(
        child, 1, &request, nullptr,
        IREE_HAL_POOL_RESERVE_FLAG_ALLOW_WAIT_FRONTIER, &element, &info,
        &result));
    ASSERT_EQ(IREE_HAL_POOL_ACQUIRE_OK_NEEDS_WAIT, result);
    ASSERT_NE(nullptr, info.reuse_frontier);
    EXPECT_EQ(IREE_ASYNC_FRONTIER_EQUAL,
              iree_async_frontier_compare(history, info.reuse_frontier));
  }
  iree_hal_pool_release_reservations(child, held.size(), held.data(), history);

  // Exhausting a transaction and an immediate synchronous wait both restore
  // the exact prerequisite; neither can turn unconsumed storage into fresh
  // bytes.
  std::array<iree_hal_pool_reservation_request_t, 5> requests;
  requests.fill(request);
  std::array<iree_hal_pool_reservation_t, 5> reservations = {};
  std::array<iree_hal_pool_acquire_info_t, 5> infos;
  IREE_ASSERT_OK(iree_hal_pool_acquire_reservations_sync(
      child, requests.size(), requests.data(), nullptr,
      IREE_HAL_POOL_RESERVE_FLAG_ALLOW_WAIT_FRONTIER, reservations.data(),
      infos.data(), &result));
  EXPECT_EQ(IREE_HAL_POOL_ACQUIRE_EXHAUSTED, result);
  iree_hal_buffer_t* pending = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DEADLINE_EXCEEDED,
                        Allocate(child, 256, &pending));
  EXPECT_EQ(nullptr, pending);
  IREE_ASSERT_OK(iree_hal_pool_acquire_reservations_sync(
      child, 1, &request, nullptr,
      IREE_HAL_POOL_RESERVE_FLAG_ALLOW_WAIT_FRONTIER, &reservation, &info,
      &result));
  ASSERT_EQ(IREE_HAL_POOL_ACQUIRE_OK_NEEDS_WAIT, result);
  EXPECT_EQ(IREE_ASYNC_FRONTIER_EQUAL,
            iree_async_frontier_compare(history, info.reuse_frontier));
  iree_hal_pool_release_reservations(child, 1, &reservation, history);
  iree_async_frontier_tracker_advance(tracker_, Axis(0), 7);
  iree_async_frontier_tracker_advance(tracker_, Axis(1), 11);
  IREE_ASSERT_OK(iree_async_frontier_tracker_query(
      tracker_, iree_async_single_frontier_as_const_frontier(&compact),
      &satisfied));
  EXPECT_TRUE(satisfied);
  IREE_ASSERT_OK(Allocate(child, 256, &pending));
  uint32_t value = 0x12345678;
  IREE_ASSERT_OK(iree_hal_buffer_map_write(pending, 0, &value, sizeof(value)));
  uint32_t actual = 0;
  IREE_ASSERT_OK(iree_hal_buffer_map_read(pending, 0, &actual, sizeof(actual)));
  EXPECT_EQ(value, actual);
}

TEST_P(BufferRangeTest, EnforcesVisibleRange) {
  iree_hal_buffer_t* source = nullptr;
  IREE_ASSERT_OK(Allocate(source_pool_, 4096, &source));
  iree_hal_pool_t* child = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        CreateChild(source, 4000, 256, 2, {}, &child));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      CreateChild(source, 4096, IREE_HAL_WHOLE_BUFFER, 2, {}, &child));
  IREE_ASSERT_OK(CreateChild(source, 128, 512, 2, {}, &child));
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(Allocate(child, 64, &buffer));
  EXPECT_EQ(128u, iree_hal_buffer_memory_view(buffer).offset);
}

TEST_P(BufferRangeTest, CapturesExactPreparedRangeWithoutAnotherBuffer) {
  iree_hal_buffer_t* source = nullptr;
  IREE_ASSERT_OK(Allocate(source_pool_, 4096, &source));
  iree_hal_pool_t* child = nullptr;
  IREE_ASSERT_OK(CreateChild(source, 128, 1024, 2, {}, &child));
  const auto request = iree_hal_make_pool_reservation_request(73, 1);
  iree_hal_pool_reservation_t reservation;
  iree_hal_pool_acquire_info_t info;
  iree_hal_pool_acquire_result_t result;
  IREE_ASSERT_OK(iree_hal_pool_acquire_reservations_sync(
      child, 1, &request, nullptr, IREE_HAL_POOL_RESERVE_FLAG_NONE,
      &reservation, &info, &result));
  ASSERT_EQ(result, IREE_HAL_POOL_ACQUIRE_OK_FRESH);
  iree_hal_pool_reservation_view_t view;
  ASSERT_TRUE(
      iree_hal_pool_query_reservation_views(child, 1, &reservation, &view));

  iree_hal_pool_buffer_range_t range;
  IREE_ASSERT_OK(iree_hal_pool_buffer_range_capture(child, &request,
                                                    &reservation, &range));
  EXPECT_EQ(range.buffer, view.buffer);
  EXPECT_EQ(range.offset, 128u);
  EXPECT_EQ(range.length, 73u);
  EXPECT_EQ(range.memory.offset, view.memory.offset);
  EXPECT_EQ(range.memory.binding_offset, view.memory.binding_offset);
  EXPECT_EQ(range.memory.bindings, view.memory.bindings);
  EXPECT_EQ(range.memory.backing, view.memory.backing);
  EXPECT_EQ(range.memory.contract, view.memory.contract);
  EXPECT_EQ(range.memory.reuse_frontier, info.reuse_frontier);

  // Qualification may narrow an allocator's range, but exact capture must
  // preserve even the final byte of a non-aligned reservation.
  iree_hal_pool_buffer_range_t aligned_range;
  const iree_hal_asan_pool_options_t asan = {};
  IREE_ASSERT_OK(iree_hal_pool_buffer_range_prepare(
      child, &request, &reservation, 16, &asan,
      IREE_HAL_ASAN_PREPARE_FLAG_ALLOW_SUBRANGE_UPDATES, &aligned_range));
  EXPECT_EQ(aligned_range.length, 64u);
  EXPECT_EQ(aligned_range.asan_owner, nullptr);
  iree_hal_pool_buffer_range_deinitialize(&aligned_range);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_pool_buffer_range_prepare(
          child, &request, &reservation, 3, &asan,
          IREE_HAL_ASAN_PREPARE_FLAG_ALLOW_SUBRANGE_UPDATES, &aligned_range));
  EXPECT_EQ(aligned_range.buffer, nullptr);
  EXPECT_EQ(aligned_range.asan_owner, nullptr);
  EXPECT_EQ(range.asan_owner, nullptr);

  iree_hal_buffer_t* materialized = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_buffer_range_materialize(
      &range, 0, range.length, info.reuse_frontier, {}, allocator_,
      &materialized));
  const uint8_t expected = 0xA7;
  IREE_ASSERT_OK(iree_hal_buffer_map_write(materialized, 72, &expected, 1));
  uint8_t actual = 0;
  IREE_ASSERT_OK(iree_hal_buffer_map_read(source, 128 + 72, &actual, 1));
  EXPECT_EQ(actual, expected);
  iree_hal_pool_buffer_range_deinitialize(&range);
  iree_hal_pool_release_reservations(child, 1, &reservation, nullptr);
  IREE_ASSERT_OK(iree_hal_buffer_map_read(materialized, 72, &actual, 1));
  EXPECT_EQ(actual, expected);
  iree_hal_buffer_release(materialized);
}

TEST_P(BufferRangeTest, CapturesNativeReservationWithoutRoundingItsTail) {
  iree_hal_pool_t* native = pools_.front();
  const auto request = iree_hal_make_pool_reservation_request(73, 1);
  iree_hal_pool_reservation_t reservation;
  iree_hal_pool_acquire_info_t info;
  iree_hal_pool_acquire_result_t result;
  IREE_ASSERT_OK(iree_hal_pool_acquire_reservations_sync(
      native, 1, &request, nullptr, IREE_HAL_POOL_RESERVE_FLAG_NONE,
      &reservation, &info, &result));
  ASSERT_EQ(result, IREE_HAL_POOL_ACQUIRE_OK_FRESH);
  iree_hal_pool_buffer_range_t range;
  IREE_ASSERT_OK(iree_hal_pool_buffer_range_capture(native, &request,
                                                    &reservation, &range));
  EXPECT_EQ(range.offset, 0u);
  EXPECT_EQ(range.length, 73u);
  EXPECT_EQ(iree_hal_buffer_byte_length(range.buffer), range.length);
  const uint8_t expected = 0x7A;
  IREE_ASSERT_OK(iree_hal_buffer_map_write(range.buffer, 72, &expected, 1));
  uint8_t actual = 0;
  IREE_ASSERT_OK(iree_hal_buffer_map_read(range.buffer, 72, &actual, 1));
  EXPECT_EQ(actual, expected);
  iree_hal_pool_buffer_range_deinitialize(&range);
  iree_hal_pool_release_reservations(native, 1, &reservation, nullptr);
}

TEST_P(BufferRangeTest, AlignsNativeCoordinatesWithinVisibleRange) {
  iree_hal_buffer_t* source = nullptr;
  IREE_ASSERT_OK(Allocate(source_pool_, 4096, &source));
  std::array<uint8_t, 4096> expected = {};
  expected.fill(0x11);
  IREE_ASSERT_OK(
      iree_hal_buffer_map_write(source, 0, expected.data(), expected.size()));
  iree_hal_buffer_t* view = nullptr;
  IREE_ASSERT_OK(iree_hal_buffer_subspan(source, 3, 128, allocator_, &view));
  buffers_.push_back(view);

  iree_hal_pool_t* child = nullptr;
  if (GetParam()) {
    iree_hal_tlsf_pool_options_t options = {};
    options.tlsf_options.alignment = 24;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          iree_hal_tlsf_pool_create_from_buffer(
                              view, 2, 64, &options, allocator_, &child));
    options.tlsf_options.alignment =
        iree_hal_buffer_memory_view(source).backing->allocation_alignment * 2;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          iree_hal_tlsf_pool_create_from_buffer(
                              view, 2, 64, &options, allocator_, &child));
    options.tlsf_options.alignment = 16;
    IREE_ASSERT_OK(iree_hal_tlsf_pool_create_from_buffer(view, 2, 64, &options,
                                                         allocator_, &child));
  } else {
    iree_hal_fixed_block_pool_options_t options = {
        .block_size = 13,
        .alignment = 24,
    };
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          iree_hal_fixed_block_pool_create_from_buffer(
                              view, 2, 64, &options, allocator_, &child));
    options.alignment =
        iree_hal_buffer_memory_view(source).backing->allocation_alignment * 2;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          iree_hal_fixed_block_pool_create_from_buffer(
                              view, 2, 64, &options, allocator_, &child));
    options.alignment = 16;
    IREE_ASSERT_OK(iree_hal_fixed_block_pool_create_from_buffer(
        view, 2, 64, &options, allocator_, &child));
  }
  pools_.push_back(child);
  min_alignment_ = 16;
  for (iree_device_size_t offset : {16, 32, 48}) {
    iree_hal_buffer_t* allocation = nullptr;
    IREE_ASSERT_OK(Allocate(child, 13, &allocation));
    EXPECT_EQ(offset, iree_hal_buffer_memory_view(allocation).offset);
    std::array<uint8_t, 13> payload;
    payload.fill(static_cast<uint8_t>(offset));
    iree_byte_span_t native_span;
    IREE_ASSERT_OK(iree_hal_buffer_native_host_span(
        allocation, 0, IREE_HAL_WHOLE_BUFFER, &native_span));
    ASSERT_EQ(payload.size(), native_span.data_length);
    std::copy(payload.begin(), payload.end(), native_span.data);
    std::copy(payload.begin(), payload.end(), expected.begin() + offset);
  }
  iree_hal_buffer_t* exhausted = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DEADLINE_EXCEEDED,
                        Allocate(child, 13, &exhausted));
  std::array<uint8_t, 4096> actual;
  IREE_ASSERT_OK(
      iree_hal_buffer_map_read(source, 0, actual.data(), actual.size()));
  EXPECT_EQ(expected, actual);
}

TEST_P(BufferRangeTest, MaintenanceGranulesPreserveFiniteNativeAlignment) {
  iree_hal_buffer_t* source = nullptr;
  IREE_ASSERT_OK(CreateMaintenanceBuffer(&source));
  iree_hal_buffer_t* view = nullptr;
  IREE_ASSERT_OK(iree_hal_buffer_subspan(source, 3, 4093, allocator_, &view));
  buffers_.push_back(view);
  iree_hal_pool_t* child = nullptr;
  if (GetParam()) {
    iree_hal_tlsf_pool_options_t options = {};
    options.tlsf_options.alignment = 64;
    IREE_ASSERT_OK(iree_hal_tlsf_pool_create_from_buffer(
        view, 2, 1024, &options, allocator_, &child));
  } else {
    iree_hal_fixed_block_pool_options_t options = {
        .block_size = 13,
        .alignment = 64,
    };
    IREE_ASSERT_OK(iree_hal_fixed_block_pool_create_from_buffer(
        view, 2, 1024, &options, allocator_, &child));
  }
  pools_.push_back(child);
  iree_hal_pool_capabilities_t capabilities;
  iree_hal_pool_query_capabilities(child, &capabilities);
  EXPECT_EQ(capabilities.max_allocation_alignment, 64u);
  EXPECT_EQ(capabilities.maintenance_alignment, 256u);
  min_alignment_ = 128;
  iree_hal_buffer_t* invalid = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Allocate(child, 13, &invalid));
  EXPECT_EQ(invalid, nullptr);
  min_alignment_ = 64;
  std::array<uint8_t, 4096> expected;
  expected.fill(0x11);
  for (iree_device_size_t offset : {256, 512, 768}) {
    iree_hal_buffer_t* allocation = nullptr;
    IREE_ASSERT_OK(Allocate(child, 13, &allocation));
    EXPECT_EQ(iree_hal_buffer_memory_view(allocation).offset, offset);
    iree_byte_span_t native;
    IREE_ASSERT_OK(iree_hal_buffer_native_host_span(
        allocation, 0, IREE_HAL_WHOLE_BUFFER, &native));
    EXPECT_EQ(reinterpret_cast<uintptr_t>(native.data) % 256, 64u);
    std::fill_n(native.data, native.data_length, 0xD5);
    std::fill_n(expected.data() + offset, 13, 0xD5);
  }
  std::array<uint8_t, 4096> actual;
  IREE_ASSERT_OK(
      iree_hal_buffer_map_read(source, 0, actual.data(), actual.size()));
  EXPECT_EQ(actual, expected);
}

TEST_P(BufferRangeTest, MaintenanceGranulesSurviveGrowableChildren) {
  iree_hal_buffer_t* source = nullptr;
  IREE_ASSERT_OK(CreateMaintenanceBuffer(&source));
  iree_hal_fixed_block_pool_options_t parent_options = {.block_size = 1024};
  iree_hal_pool_t* parent = nullptr;
  IREE_ASSERT_OK(iree_hal_fixed_block_pool_create_from_buffer(
      source, 0, IREE_HAL_WHOLE_BUFFER, &parent_options, allocator_, &parent));
  pools_.push_back(parent);
  iree_hal_pool_t* child = nullptr;
  iree_hal_pool_reservation_request_t backing_request;
  if (GetParam()) {
    iree_hal_tlsf_pool_options_t options = {};
    options.tlsf_options.range_length = 512;
    IREE_ASSERT_OK(iree_hal_tlsf_pool_query_backing_request(parent, &options,
                                                            &backing_request));
    IREE_ASSERT_OK(
        iree_hal_tlsf_pool_create(parent, &options, allocator_, &child));
  } else {
    iree_hal_fixed_block_pool_options_t options = {
        .block_size = 13,
        .blocks_per_slab = 2,
    };
    IREE_ASSERT_OK(iree_hal_fixed_block_pool_query_backing_request(
        parent, &options, &backing_request));
    IREE_ASSERT_OK(
        iree_hal_fixed_block_pool_create(parent, &options, allocator_, &child));
  }
  pools_.push_back(child);
  EXPECT_EQ(backing_request.min_alignment, 64u);
  EXPECT_EQ(backing_request.allocation_size, 512u);
  min_alignment_ = 128;
  iree_hal_buffer_t* invalid = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Allocate(child, 13, &invalid));
  min_alignment_ = 64;
  std::array<uint8_t, 4096> expected;
  expected.fill(0x11);
  for (int i = 0; i < 6; ++i) {
    iree_hal_buffer_t* allocation = nullptr;
    IREE_ASSERT_OK(Allocate(child, 13, &allocation));
    const auto offset = iree_hal_buffer_memory_view(allocation).offset;
    EXPECT_EQ(offset % 256, 0u);
    iree_byte_span_t native;
    IREE_ASSERT_OK(iree_hal_buffer_native_host_span(
        allocation, 0, IREE_HAL_WHOLE_BUFFER, &native));
    EXPECT_EQ(reinterpret_cast<uintptr_t>(native.data) % 256, 64u);
    const uint8_t value = 0xD0 + i;
    std::fill_n(native.data, native.data_length, value);
    std::fill_n(expected.data() + offset, 13, value);
  }
  if (GetParam()) {
    // A larger allocation takes TLSF's dedicated reservation path through
    // the same backing pool and must preserve both coordinate guarantees.
    iree_hal_buffer_t* allocation = nullptr;
    IREE_ASSERT_OK(Allocate(child, 577, &allocation));
    const auto offset = iree_hal_buffer_memory_view(allocation).offset;
    EXPECT_EQ(offset % 256, 0u);
    std::array<uint8_t, 577> payload;
    payload.fill(0xE7);
    IREE_ASSERT_OK(iree_hal_buffer_map_write(allocation, 0, payload.data(),
                                             payload.size()));
    std::copy(payload.begin(), payload.end(), expected.begin() + offset);
  }
  std::array<uint8_t, 4096> actual;
  IREE_ASSERT_OK(
      iree_hal_buffer_map_read(source, 0, actual.data(), actual.size()));
  EXPECT_EQ(actual, expected);
}

TEST_P(BufferRangeTest, FiniteArenaPreparesAlignedNativeRangeOnce) {
  iree_hal_buffer_t* source = nullptr;
  IREE_ASSERT_OK(CreateMaintenanceBuffer(&source));
  // The imported binding starts 64 bytes into native storage.
  source->memory.offset = 64;
  iree_hal_buffer_t* view = nullptr;
  IREE_ASSERT_OK(iree_hal_buffer_subspan(source, 3, 4093, allocator_, &view));
  buffers_.push_back(view);
  iree_hal_pool_t* child = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        CreateChild(view, 2, 128, 2, kAsan, &child));
  EXPECT_TRUE(range_advice_.events.empty());
  IREE_ASSERT_OK(CreateChild(view, 2, 1536, 2, kAsan, &child));
  // View byte 2 is binding byte 5 and native byte 69. Only the complete
  // maintenance granules in [256, 1536) belong to this arena.
  EXPECT_EQ(range_advice_.prepared.range.byte_offset, 256u);
  EXPECT_EQ(range_advice_.prepared.range.byte_length, 1280u);
  EXPECT_EQ(range_advice_.prepared.flags,
            IREE_HAL_ASAN_PREPARE_FLAG_ALLOW_SUBRANGE_UPDATES);
  IREE_ASSERT_OK(iree_hal_pool_validate_asan_options(child, &kAsan));
  EXPECT_THAT(range_advice_.events,
              ::testing::ElementsAre(kPrepare, kCheckPolicy));
  iree_hal_buffer_release(view);
  buffers_.pop_back();
  iree_hal_buffer_release(source);
  buffers_.pop_back();

  iree_hal_buffer_t* allocation = nullptr;
  IREE_ASSERT_OK(Allocate(child, 13, &allocation));
  IREE_ASSERT_OK(Allocate(child, 11, &allocation));
  for (auto* buffer : buffers_) {
    iree_hal_buffer_release(buffer);
  }
  buffers_.clear();
  iree_hal_pool_trim(child, IREE_HAL_POOL_TRIM_FLAG_ALL, 0);
  EXPECT_NE(range_advice_.prepared.owner, nullptr);
  iree_hal_pool_release(child);
  pools_.pop_back();
  EXPECT_THAT(range_advice_.events,
              ::testing::ElementsAre(kPrepare, kCheckPolicy, kAllocate,
                                     kAllocate, kRelease, kRelease,
                                     kReturnCapacity, kReturnBacking));
}

TEST_P(BufferRangeTest, FailedConstructionReturnsUnusedCapacity) {
  iree_hal_buffer_t* source = nullptr;
  IREE_ASSERT_OK(CreateMaintenanceBuffer(&source));
  auto asan = kAsan;
  asan.redzone_size = 256;
  iree_hal_pool_t* child = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        CreateChild(source, 0, 256, 2, asan, &child));
  EXPECT_EQ(child, nullptr);
  EXPECT_THAT(range_advice_.events,
              ::testing::ElementsAre(kPrepare, kReturnCapacity));
}

TEST_P(BufferRangeTest, RejectedPreparationPreservesParentHistoryForRetry) {
  iree_hal_buffer_t* source = nullptr;
  IREE_ASSERT_OK(CreateMaintenanceBuffer(&source));
  iree_hal_fixed_block_pool_options_t parent_options = {.block_size = 1024};
  iree_hal_pool_t* parent = nullptr;
  IREE_ASSERT_OK(iree_hal_fixed_block_pool_create_from_buffer(
      source, 0, 1024, &parent_options, allocator_, &parent));
  pools_.push_back(parent);
  EXPECT_TRUE(range_advice_.events.empty());
  iree_hal_pool_t* child = nullptr;
  if (GetParam()) {
    iree_hal_tlsf_pool_options_t options = {};
    options.tlsf_options.range_length = 512;
    options.asan = kAsan;
    IREE_ASSERT_OK(
        iree_hal_tlsf_pool_create(parent, &options, allocator_, &child));
  } else {
    iree_hal_fixed_block_pool_options_t options = {
        .block_size = 13,
        .blocks_per_slab = 2,
        .asan = kAsan,
    };
    IREE_ASSERT_OK(
        iree_hal_fixed_block_pool_create(parent, &options, allocator_, &child));
  }
  pools_.push_back(child);
  EXPECT_THAT(range_advice_.events, ::testing::ElementsAre(kCheckPolicy));

  // Seed the sole parent block with an incomplete prerequisite.
  const auto request = iree_hal_make_pool_reservation_request(13, 0);
  iree_hal_pool_reservation_t reservation;
  iree_hal_pool_acquire_info_t info;
  iree_hal_pool_acquire_result_t result;
  IREE_ASSERT_OK(iree_hal_pool_acquire_reservations_sync(
      parent, 1, &request, nullptr, IREE_HAL_POOL_RESERVE_FLAG_NONE,
      &reservation, &info, &result));
  ASSERT_EQ(result, IREE_HAL_POOL_ACQUIRE_OK_FRESH);
  iree_async_single_frontier_t pending;
  iree_async_single_frontier_initialize(&pending, Axis(0), 7);
  const auto* history = iree_async_single_frontier_as_const_frontier(&pending);
  iree_hal_pool_release_reservations(parent, 1, &reservation, history);

  // A separate arena holds the provider's only capacity token.
  iree_hal_pool_t* sibling = nullptr;
  IREE_ASSERT_OK(CreateChild(source, 1024, 1024, 2, kAsan, &sibling));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_hal_pool_acquire_reservations_sync(
                            child, 1, &request, nullptr,
                            IREE_HAL_POOL_RESERVE_FLAG_ALLOW_WAIT_FRONTIER,
                            &reservation, &info, &result));
  EXPECT_EQ(range_advice_.prepared.range.byte_offset, 1024u);
  iree_hal_pool_release(sibling);
  pools_.pop_back();

  IREE_ASSERT_OK(iree_hal_pool_acquire_reservations_sync(
      child, 1, &request, nullptr,
      IREE_HAL_POOL_RESERVE_FLAG_ALLOW_WAIT_FRONTIER, &reservation, &info,
      &result));
  ASSERT_EQ(result, IREE_HAL_POOL_ACQUIRE_OK_NEEDS_WAIT);
  EXPECT_EQ(IREE_ASYNC_FRONTIER_EQUAL,
            iree_async_frontier_compare(history, info.reuse_frontier));
  iree_hal_pool_release_reservations(child, 1, &reservation,
                                     info.reuse_frontier);
  EXPECT_THAT(
      range_advice_.events,
      ::testing::ElementsAre(kCheckPolicy, kPrepare, kDeny, kReturnCapacity,
                             kPrepare, kReturnCapacity));
  iree_async_frontier_tracker_advance(tracker_, Axis(0), 7);

  // Reattaching idle slab metadata needs a new preparation. A larger TLSF
  // allocation gets a dedicated range and can promise whole-range updates.
  for (iree_device_size_t size : {13, 577}) {
    if (size == 577 && !GetParam()) {
      break;
    }
    range_advice_.events.clear();
    iree_hal_buffer_t* allocation = nullptr;
    IREE_ASSERT_OK(Allocate(child, size, &allocation));
    EXPECT_EQ(range_advice_.prepared.flags,
              size == 13 ? IREE_HAL_ASAN_PREPARE_FLAG_ALLOW_SUBRANGE_UPDATES
                         : IREE_HAL_ASAN_PREPARE_FLAG_NONE);
    iree_hal_buffer_release(allocation);
    buffers_.pop_back();
    EXPECT_THAT(
        range_advice_.events,
        ::testing::ElementsAre(kPrepare, kAllocate, kRelease, kReturnCapacity));
  }
}

INSTANTIATE_TEST_SUITE_P(Strategies, BufferRangeTest, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "TLSF" : "FixedBlock";
                         });

}  // namespace
