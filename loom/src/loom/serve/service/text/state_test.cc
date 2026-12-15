// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/state.h"

#include <memory>
#include <utility>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/vm/environment.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/testing/application.h"
#include "loom/runtime/testing/device.h"

namespace {

// Draft models independently choose a cache, origin table, and bounded carry.
// Sequence models retain the same opaque carry without speculative storage.
class TextStateTest : public ::testing::TestWithParam<uint32_t> {
 protected:
  void SetUp() override {
    const loom_serve_text_options_t options = {
        .mode = (GetParam() & 8) ? LOOM_SERVE_TEXT_MODE_ENCODE
                                 : LOOM_SERVE_TEXT_MODE_GENERATE,
        .context_capacity = 17,
        .pool_capacity = 32,
        .span_capacity = 2,
        .draft_depth = (GetParam() & 8) ? 0u : 5u,
        .row_count = 2,
        .checkpoint_capacity = 2,
    };
    loom_serve_text_state_initialize(&options, StateAllocator(), &state);
    auto application_options = loom_runtime_test_application_options_default();
    if (application_options.backing == LOOM_RUNTIME_POOL_BACKING_ELASTIC) {
      application_options.memory_limit = 64 * 1024 * 1024;
    }
    loom_runtime_test_application_t* application = nullptr;
    IREE_ASSERT_OK(loom_runtime_test_application_acquire(
        &application_options, host_allocator, &application));
    device = loom_runtime_test_application_device_at(application, 0);
    storage_owner = loom_runtime_device_group_pool_at(
        loom_runtime_test_application_device_group(application), 0);
    IREE_ASSERT_OK(loom_runtime_device_create_execution(device, storage_owner,
                                                        &execution));
    IREE_ASSERT_OK(iree_vm_environment_allocate(host_allocator, &environment));
    IREE_ASSERT_OK(iree_vm_ref_types_resolve(
        iree_vm_environment_lookup_ref_type_table(environment, IREE_SV("vm")),
        &types));

    ASSERT_NO_FATAL_FAILURE(MakeStorage(2));
  }

  void MakeStorage(size_t row_count, size_t workspace_bytes = 64) {
    const bool cache = (GetParam() & 1) != 0;
    const bool table = (GetParam() & 2) != 0;
    const uint64_t carry_stride = (GetParam() & 4) ? 198 * 1024 : 0;
    const uint64_t slot_count = 2 * row_count + 2;
    const uint64_t table_length = 16 + row_count * 5 * sizeof(uint32_t);
    const iree_host_size_t lengths[] = {11 * 24, row_count * 4 * 16, 16, 16,
                                        64 + (cache ? 2u : 1u) * 40};
    for (size_t i = 0; i < IREE_ARRAYSIZE(lengths); ++i) {
      iree_vm_buffer_t* buffer = nullptr;
      IREE_ASSERT_OK(
          iree_vm_buffer_create(lengths[i], 8, host_allocator, &buffer));
      IREE_ASSERT_OK(
          iree_vm_buffer_map_write(buffer, 0, lengths[i], &bytes[i]));
      memset(bytes[i].data, 0, lengths[i]);
      results[i] = iree_vm_buffer_variant_from_ptr_move(&types, &buffer);
    }
    const uint64_t allocations[] = {
        workspace_bytes, 128 + slot_count * 128, 64, table_length, 64, 64,
        // Spare carry capacity does not make the
        // checkpoint bank's old index stable.
        iree_max(row_count + 2, 16u) * carry_stride,
        (GetParam() & 8) ? 0u : 64u, (GetParam() & 8) ? 0u : 64u,
        cache ? 128u : 0u, table ? table_length : 0u};
    for (size_t i = 0; i < IREE_ARRAYSIZE(allocations); ++i) {
      iree_unaligned_store_le_u64(bytes[0].data + i * 24, allocations[i]);
      iree_unaligned_store_le_u64(bytes[0].data + i * 24 + 8, 256);
      iree_unaligned_store_le_u64(bytes[0].data + i * 24 + 16,
                                  i == 6 ? allocations[i] : 0);
    }
    for (size_t row = 0; row < row_count; ++row) {
      const uint64_t origin = 128 + row * 128;
      const uint64_t views[] = {origin + 32, 8,  0,           0,
                                origin + 48, 16, origin + 80, 32};
      StoreWords(bytes[1].data + row * 64, views, IREE_ARRAYSIZE(views));
    }
    // Unallocated tables may still have source payloads, but no upload
    // consumer. Allocated tables preserve these bytes before their page maps.
    memset(bytes[2].data, 0x31, 16);
    memset(bytes[3].data, 0x72, 16);
    const uint64_t geometry[] = {
        4, 16, carry_stride, 32, 128, 128, 16, slot_count, 1,
        0, 1,  128,          16, 9,   0,   1,  128,        16};
    StoreWords(bytes[4].data, geometry, lengths[4] / sizeof(uint64_t));
  }

  void TearDown() override {
    loom_serve_text_state_retire(&state, nullptr, nullptr);
    if (execution) {
      IREE_EXPECT_OK(loom_runtime_execution_drain(execution));
    }
    loom_serve_text_state_await_retirement(&state);
    IREE_EXPECT_OK(loom_serve_text_state_deinitialize(&state));
    loom_runtime_execution_release(execution);
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
    iree_vm_environment_free(environment);
  }

  static void StoreWords(uint8_t* target, const uint64_t* values,
                         size_t count) {
    for (size_t i = 0; i < count; ++i) {
      iree_unaligned_store_le_u64(target + i * sizeof(*values), values[i]);
    }
  }

  iree_status_t Allocate() {
    IREE_RETURN_IF_ERROR(loom_serve_text_storage_initialize(
        &types, results, 2, 17, 32, host_allocator, &state.storage));
    return loom_serve_text_state_allocate(&state, device, storage_owner,
                                          execution);
  }

  iree_status_t Upload(iree_hal_buffer_t* buffer, uint64_t offset,
                       const std::vector<uint8_t>& data) {
    const iree_hal_transfer_region_t upload_region = {
        .row_length = data.size(),
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t upload = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
        .upload =
            {
                .source = data.data(),
                .target_buffer = buffer,
                .target_offset = offset,
                .region = &upload_region,
            },
    };
    uint64_t completion = 0;
    IREE_RETURN_IF_ERROR(
        loom_runtime_execution_transfer(execution, 1, &upload, &completion));
    return loom_runtime_execution_wait(execution, completion);
  }

  void CheckBytes(iree_hal_buffer_t* buffer, uint64_t offset,
                  const std::vector<uint8_t>& expected) {
    std::vector<uint8_t> actual(expected.size());
    const iree_hal_transfer_region_t download_region = {
        .row_length = actual.size(),
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t download = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download =
            {
                .source_buffer = buffer,
                .source_offset = offset,
                .target = actual.data(),
                .region = &download_region,
            },
    };
    uint64_t completion = 0;
    IREE_ASSERT_OK(
        loom_runtime_execution_feedback(execution, 1, &download, &completion));
    IREE_ASSERT_OK(loom_runtime_execution_feedback_wait(execution, completion));
    EXPECT_EQ(actual, expected);
  }

  void CheckMaps() {
    for (iree_hal_buffer_t* table :
         {state.epoch.buffers[2], state.draft.row_table}) {
      if (!table) {
        continue;
      }
      for (size_t row = 0; row < state.row_count; ++row) {
        const size_t block_count = state.rows[row]->block_count;
        if (!block_count) {
          continue;
        }
        const size_t offset = row * state.storage.blocks_per_row;
        std::vector<uint8_t> expected(block_count * sizeof(uint32_t));
        for (size_t i = 0; i < block_count; ++i) {
          iree_unaligned_store_le_u32(expected.data() + i * sizeof(uint32_t),
                                      state.cache.maps[offset + i]);
        }
        ASSERT_NO_FATAL_FAILURE(CheckBytes(
            table, state.storage.map_origin + offset * sizeof(uint32_t),
            expected));
      }
    }
  }

  void CacheContents(loom_serve_text_state_row_t* row, bool upload,
                     uint32_t limit = UINT32_MAX) {
    const uint32_t* blocks =
        state.cache.maps + row->index * state.storage.blocks_per_row;
    for (size_t region = 0; region < state.storage.region_count; ++region) {
      const auto& layout = state.storage.regions[region];
      auto* buffer =
          layout.allocation == 1 ? state.row_arena : state.draft.cache;
      for (uint32_t block = 0; block < iree_min(row->block_count, limit);
           ++block) {
        const uint64_t offset = layout.blocks.origin + blocks[block] * 16;
        std::vector<uint8_t> data(16, 1 + region * 37 + block * 13);
        if (upload) {
          IREE_ASSERT_OK(Upload(buffer, offset, data));
        } else {
          ASSERT_NO_FATAL_FAILURE(CheckBytes(buffer, offset, data));
        }
      }
    }
  }

  void Trim() {
    loom_serve_text_trim_result_t result;
    IREE_ASSERT_OK(loom_serve_text_state_submit_trim(&state, &result));
    bool complete = false;
    while (!complete) {
      IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
      IREE_ASSERT_OK(
          loom_serve_text_state_complete_trim(&state, &result, &complete));
    }
  }

  iree_allocator_t StateAllocator() {
    return {
        this,
        [](void* self, iree_allocator_command_t command, const void* parameters,
           void** pointer) -> iree_status_t {
          auto* test = static_cast<TextStateTest*>(self);
          if ((command == IREE_ALLOCATOR_COMMAND_MALLOC ||
               command == IREE_ALLOCATOR_COMMAND_CALLOC ||
               command == IREE_ALLOCATOR_COMMAND_REALLOC) &&
              test->observe_allocations) {
            ++test->allocation_calls;
            const auto* request =
                static_cast<const iree_allocator_alloc_params_t*>(parameters);
            // A small release plan must remain bounded even in a broken
            // implementation; reject runaway growth before touching memory.
            if (request->byte_length > 64 * 1024) {
              return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                      "release metadata exceeds 64 KiB");
            }
          }
          return test->host_allocator.ctl(test->host_allocator.self, command,
                                          parameters, pointer);
        }};
  }

  // Observe only state-owned metadata allocations during explicit maintenance.
  bool observe_allocations = false;
  // Number of observed allocation requests, including reallocations.
  size_t allocation_calls = 0;
  // Allocator enclosing bootstrap metadata and state retirement.
  const iree_allocator_t host_allocator = iree_allocator_system();
  // Borrowed process-wide device used by this physical-target test suite.
  loom_runtime_device_t* device = nullptr;
  // Explicit storage selected for retained state and execution workspace.
  loom_runtime_pool_t* storage_owner = nullptr;
  // Owned serialized model execution domain.
  loom_runtime_execution_t* execution = nullptr;
  // VM buffer type owner for the source bootstrap values.
  iree_vm_environment_t* environment = nullptr;
  // Resolved canonical reference handles for bootstrap buffers.
  iree_vm_ref_types_t types = {};
  // Source bootstrap values moved into storage by Allocate.
  iree_vm_variant_t results[5] = {};
  // Borrowed mutable records used before crossing the storage boundary.
  iree_byte_span_t bytes[5] = {};
  // Production native state, including its actual pool and queue ownership.
  loom_serve_text_state_t state = {};
};

TEST_P(TextStateTest, OptionalRootsRetainOriginsMapsAndCheckpointCarry) {
  IREE_ASSERT_OK(Allocate());
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  EXPECT_EQ(state.draft.cache != nullptr, (GetParam() & 1) != 0);
  EXPECT_EQ(state.draft.row_table != nullptr, (GetParam() & 2) != 0);
  EXPECT_EQ(state.carry != nullptr, (GetParam() & 4) != 0);
  EXPECT_EQ(state.draft.committed != nullptr, (GetParam() & 8) == 0);
  EXPECT_EQ(state.draft.results != nullptr, (GetParam() & 8) == 0);
  ASSERT_NO_FATAL_FAILURE(
      CheckBytes(state.epoch.buffers[2], 0, std::vector<uint8_t>(16, 0x31)));
  if (state.draft.row_table) {
    ASSERT_NO_FATAL_FAILURE(
        CheckBytes(state.draft.row_table, 0, std::vector<uint8_t>(16, 0x72)));
  }
  loom_serve_text_storage_release_payloads(&state.storage);

  const int32_t tokens[] = {0, 1, 2, 1, 0};
  const loom_serve_text_span_t span = {0, 5, tokens};
  const uint32_t extent = 5;
  IREE_ASSERT_OK(loom_serve_text_state_grow(&state, 1, &span, &extent));
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  ASSERT_NO_FATAL_FAILURE(CheckMaps());
  auto* row = state.rows[0];
  ASSERT_NO_FATAL_FAILURE(CacheContents(row, true));
  const std::vector<uint8_t> recurrent(16, 0x58);
  IREE_ASSERT_OK(Upload(row->buffers[TEXT_RECURRENT], 0, recurrent));
  const std::vector<uint8_t> workspace_prefix(64, 0x79);
  IREE_ASSERT_OK(Upload(state.epoch.buffers[0], 0, workspace_prefix));
  std::vector<uint8_t> carry(state.storage.carry_stride);
  for (size_t i = 0; i < carry.size(); ++i) {
    carry[i] = static_cast<uint8_t>((i * 17 + i / 256 + 3) % 251);
  }
  if (!carry.empty()) {
    IREE_ASSERT_OK(Upload(state.carry, 0, carry));
  }
  // Publish a consumed frontier after its writes, as model_complete_epoch
  // does. Source position need not equal the number of consumed inputs.
  row->position = 5;
  row->source_position = 9;
  loom_serve_text_state_checkpoint_t* checkpoint = nullptr;
  IREE_ASSERT_OK(loom_serve_text_state_row_submit_pin(row, &checkpoint));
  ASSERT_NE(checkpoint, nullptr);
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  const std::vector<uint8_t> changed(carry.size(), 0xA5);
  if (!carry.empty()) {
    IREE_ASSERT_OK(Upload(state.carry, 0, changed));
  }
  // The pinned endpoint's carry follows the resident bank. Repeated capacity
  // growth moves that small bank while retaining recurrent/KV identities.
  for (size_t capacity : {5u, 9u}) {
    // A caller may retain the old bank through native resize completion.
    // Both generations then remain real competing physical allocations.
    iree_hal_buffer_retain(state.carry);
    std::unique_ptr<iree_hal_buffer_t, decltype(&iree_hal_buffer_release)>
        previous_carry(state.carry, iree_hal_buffer_release);
    const size_t workspace_bytes = capacity * workspace_prefix.size();
    ASSERT_NO_FATAL_FAILURE(MakeStorage(capacity, workspace_bytes));
    loom_serve_text_storage_t storage;
    IREE_ASSERT_OK(loom_serve_text_storage_initialize(
        &types, results, capacity, 17, 32, host_allocator, &storage));
    auto status = loom_serve_text_state_resize(&state, capacity, &storage);
    loom_serve_text_storage_deinitialize(&storage);
    IREE_ASSERT_OK(status);
    IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
    if (state.memory.pool && previous_carry) {
      EXPECT_GE(loom_runtime_memory_pool_live_bytes(state.memory.pool),
                iree_hal_buffer_byte_length(previous_carry.get()) +
                    iree_hal_buffer_byte_length(state.carry));
    }
    loom_serve_text_state_complete_resize(&state);
    EXPECT_EQ(state.rows[0], row);
    EXPECT_EQ(iree_hal_buffer_byte_length(state.residual), workspace_bytes);
    EXPECT_EQ(state.epoch.buffers[0], state.residual);
    EXPECT_EQ(row->buffers[TEXT_RESIDUAL], state.residual);
    EXPECT_EQ(state.rows[capacity - 1]->buffers[TEXT_RESIDUAL], state.residual);
    ASSERT_NO_FATAL_FAILURE(
        CheckBytes(state.epoch.buffers[0], 0, workspace_prefix));
    ASSERT_NO_FATAL_FAILURE(CheckMaps());
    ASSERT_NO_FATAL_FAILURE(CacheContents(row, false));
    ASSERT_NO_FATAL_FAILURE(
        CheckBytes(row->buffers[TEXT_RECURRENT], 0, recurrent));
  }
  auto* fork = state.rows[1];
  bool restored = false;
  IREE_ASSERT_OK(
      loom_serve_text_state_row_try_restore(fork, checkpoint, &restored));
  ASSERT_TRUE(restored);
  EXPECT_EQ(fork->position, 5u);
  EXPECT_EQ(fork->source_position, 9u);
  ASSERT_NO_FATAL_FAILURE(CheckMaps());
  ASSERT_NO_FATAL_FAILURE(CacheContents(fork, false));
  if (!carry.empty()) {
    ASSERT_NO_FATAL_FAILURE(CheckBytes(state.carry, 0, changed));
    ASSERT_NO_FATAL_FAILURE(
        CheckBytes(state.carry, state.storage.carry_stride, carry));
  }
  if (state.memory.pool) {
    IREE_ASSERT_OK(
        loom_serve_text_state_checkpoint_submit_suspend(checkpoint, false));
    IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
    loom_serve_text_state_checkpoint_complete_suspend(checkpoint);
    EXPECT_EQ(loom_runtime_snapshot_size(checkpoint->snapshot),
              16 + carry.size() + state.storage.region_count * 32);
    // Destroy the live endpoint copy so only the host snapshot can recover it.
    if (!carry.empty()) {
      const auto index =
          state.row_count + (checkpoint - state.checkpoints.values);
      IREE_ASSERT_OK(
          Upload(state.carry, index * state.storage.carry_stride, changed));
    }
    IREE_ASSERT_OK(
        loom_serve_text_state_row_try_restore(fork, checkpoint, &restored));
    ASSERT_TRUE(restored);
    ASSERT_NO_FATAL_FAILURE(CacheContents(fork, false));
    ASSERT_NO_FATAL_FAILURE(
        CheckBytes(fork->buffers[TEXT_RECURRENT], 0, recurrent));
    if (!carry.empty()) {
      ASSERT_NO_FATAL_FAILURE(
          CheckBytes(state.carry, state.storage.carry_stride, carry));
    }
    IREE_ASSERT_OK(loom_serve_text_state_row_suspend(fork));
    if (!carry.empty()) {
      IREE_ASSERT_OK(Upload(state.carry, state.storage.carry_stride, changed));
    }
    bool resumed = false;
    IREE_ASSERT_OK(loom_serve_text_state_row_try_resume(fork, &resumed));
    ASSERT_TRUE(resumed);
    ASSERT_NO_FATAL_FAILURE(CheckMaps());
    ASSERT_NO_FATAL_FAILURE(CacheContents(fork, false));
    if (!carry.empty()) {
      ASSERT_NO_FATAL_FAILURE(
          CheckBytes(state.carry, state.storage.carry_stride, carry));
    }
    // The restored endpoint uses newer block IDs within the same slab.
    // Retiring the original prefix leaves holes without releasing backing;
    // the endpoint must retain its payload and usable sparse maps.
    loom_serve_text_state_row_reset(row);
    loom_serve_text_trim_result_t result;
    IREE_ASSERT_OK(loom_serve_text_state_submit_trim(&state, &result));
    bool complete = false;
    while (!complete) {
      IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
      IREE_ASSERT_OK(
          loom_serve_text_state_complete_trim(&state, &result, &complete));
    }
    EXPECT_EQ(result.moved_blocks, 0u);
    EXPECT_EQ(result.copied_bytes, 0u);
    ASSERT_NO_FATAL_FAILURE(CheckMaps());
    ASSERT_NO_FATAL_FAILURE(CacheContents(fork, false));
  }
  // Capacity reservation detaches shared tails and publishes the same maps
  // to whichever origin tables the source actually allocated.
  loom_runtime_memory_admission_t admission;
  IREE_ASSERT_OK(loom_serve_text_state_row_submit_reserve(
      fork, LOOM_SERVE_TEXT_RESERVE_CONTINUE, nullptr, 9, nullptr, nullptr,
      &admission));
  ASSERT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  loom_serve_text_state_row_complete_reserve(fork);
  ASSERT_NO_FATAL_FAILURE(CheckMaps());
  loom_serve_text_state_row_release_reservation(fork);
  loom_serve_text_state_checkpoint_release(checkpoint);
}

TEST_P(TextStateTest, AReservedRowSuspendsAndResumesIntoItsReservation) {
  IREE_ASSERT_OK(Allocate());
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  loom_serve_text_storage_release_payloads(&state.storage);
  const int32_t tokens[] = {0, 1, 2, 1, 0};
  const loom_serve_text_span_t span = {0, 5, tokens};
  const uint32_t extent = 5;
  IREE_ASSERT_OK(loom_serve_text_state_grow(&state, 1, &span, &extent));
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  auto* row = state.rows[0];
  row->position = 5;
  row->source_position = 9;
  const uint32_t written = row->block_count;
  ASSERT_NO_FATAL_FAILURE(CacheContents(row, true));
  const std::vector<uint8_t> recurrent(16, 0x58);
  IREE_ASSERT_OK(Upload(row->buffers[TEXT_RECURRENT], 0, recurrent));
  std::vector<uint8_t> carry(state.storage.carry_stride);
  for (size_t i = 0; i < carry.size(); ++i) {
    carry[i] = static_cast<uint8_t>((i * 29 + i / 256 + 5) % 251);
  }
  if (!carry.empty()) {
    IREE_ASSERT_OK(Upload(state.carry, 0, carry));
  }
  loom_runtime_memory_admission_t admission;
  IREE_ASSERT_OK(loom_serve_text_state_row_submit_reserve(
      row, LOOM_SERVE_TEXT_RESERVE_CONTINUE, nullptr, 13, nullptr, nullptr,
      &admission));
  ASSERT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  loom_serve_text_state_row_complete_reserve(row);
  ASSERT_EQ(row->reserved_extent, 13u);
  const uint32_t reserved_blocks = row->block_count;
  ASSERT_GT(reserved_blocks, written);
  const std::vector<uint32_t> maps(
      state.cache.maps + row->index * state.storage.blocks_per_row,
      state.cache.maps + row->index * state.storage.blocks_per_row + written);

  loom_serve_text_state_row_release_reservation(row);
  EXPECT_EQ(row->reserved_extent, 0u);
  EXPECT_EQ(row->block_count, written);
  const uint32_t available = state.cache.pool.available;
  IREE_ASSERT_OK(loom_serve_text_state_row_suspend(row));
  ASSERT_NE(row->snapshot, nullptr);
  EXPECT_EQ(row->block_count, 0u);
  EXPECT_EQ(row->recurrent.slot, UINT32_MAX);
  EXPECT_EQ(state.cache.pool.available, available + written);
  // Overwrite every live copy the snapshot claims to hold, including the old
  // pages, so only the snapshot can restore them.
  for (uint32_t block : maps) {
    for (size_t region = 0; region < state.storage.region_count; ++region) {
      const auto& layout = state.storage.regions[region];
      auto* buffer =
          layout.allocation == 1 ? state.row_arena : state.draft.cache;
      IREE_ASSERT_OK(Upload(buffer, layout.blocks.origin + block * 16,
                            std::vector<uint8_t>(16, 0xEE)));
    }
  }
  if (!carry.empty()) {
    IREE_ASSERT_OK(
        Upload(state.carry, 0, std::vector<uint8_t>(carry.size(), 0xA5)));
  }

  bool resumed = false;
  IREE_ASSERT_OK(loom_serve_text_state_row_try_resume(row, &resumed));
  ASSERT_TRUE(resumed);
  EXPECT_EQ(row->snapshot, nullptr);
  EXPECT_EQ(row->position, 5u);
  EXPECT_EQ(row->source_position, 9u);
  EXPECT_EQ(row->block_count, written);
  ASSERT_NO_FATAL_FAILURE(CheckMaps());
  ASSERT_NO_FATAL_FAILURE(CacheContents(row, false));
  ASSERT_NO_FATAL_FAILURE(
      CheckBytes(row->buffers[TEXT_RECURRENT], 0, recurrent));
  if (!carry.empty()) {
    ASSERT_NO_FATAL_FAILURE(CheckBytes(state.carry, 0, carry));
  }

  IREE_ASSERT_OK(loom_serve_text_state_row_submit_reserve(
      row, LOOM_SERVE_TEXT_RESERVE_CONTINUE, nullptr, 13, nullptr, nullptr,
      &admission));
  ASSERT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  loom_serve_text_state_row_complete_reserve(row);
  EXPECT_EQ(row->reserved_extent, 13u);
  EXPECT_EQ(row->block_count, reserved_blocks);
  ASSERT_NO_FATAL_FAILURE(CheckMaps());
  ASSERT_NO_FATAL_FAILURE(CacheContents(row, false, written));
  ASSERT_NO_FATAL_FAILURE(
      CheckBytes(row->buffers[TEXT_RECURRENT], 0, recurrent));
  if (!carry.empty()) {
    ASSERT_NO_FATAL_FAILURE(CheckBytes(state.carry, 0, carry));
  }
  loom_serve_text_state_row_release_reservation(row);
}

TEST_P(TextStateTest, LargerDirectoryCannotShrinkTheModelWorkspace) {
  IREE_ASSERT_OK(Allocate());
  ASSERT_NO_FATAL_FAILURE(MakeStorage(5, 32));
  loom_serve_text_storage_t storage;
  IREE_ASSERT_OK(loom_serve_text_storage_initialize(&types, results, 5, 17, 32,
                                                    host_allocator, &storage));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_text_state_resize(&state, 5, &storage));
  loom_serve_text_storage_deinitialize(&storage);
  EXPECT_EQ(state.row_count, 2u);
}

TEST_P(TextStateTest, FinalReleasesRespectOverlappingPlanesAndPrivatePages) {
  const bool elastic = loom_runtime_pool_memory(storage_owner) != nullptr;
  const uint64_t page =
      elastic ? loom_runtime_pool_state_geometry(storage_owner).mapping_size
              : 4096;
  const uint64_t recurrent_origin = 9 * page + 128;
  iree_unaligned_store_le_u64(bytes[0].data + 24, recurrent_origin + 6 * 128);
  for (size_t row = 0; row < 2; ++row) {
    const uint64_t origin = recurrent_origin + row * 128;
    const uint64_t views[] = {origin + 32, 8,  0,           0,
                              origin + 48, 16, origin + 80, 32};
    StoreWords(bytes[1].data + row * 64, views, IREE_ARRAYSIZE(views));
  }
  // Two source planes alias bytes with different logical block identities.
  // Their half-page displacement also leaves a live boundary contribution
  // after one row releases its last reference to adjacent blocks.
  std::vector<uint8_t> geometry(bytes[4].data,
                                bytes[4].data + bytes[4].data_length);
  iree_unaligned_store_le_u64(geometry.data() + 32, recurrent_origin);
  const uint64_t first[] = {1, 0, 1, 8 * page, page};
  StoreWords(geometry.data() + 64, first, IREE_ARRAYSIZE(first));
  const size_t previous_length = geometry.size();
  geometry.resize(previous_length + 40);
  const uint64_t overlap[] = {1, page / 2, 1, 8 * page, page};
  StoreWords(geometry.data() + previous_length, overlap,
             IREE_ARRAYSIZE(overlap));
  iree_vm_variant_reset(&results[4]);
  iree_vm_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(
      iree_vm_buffer_create(geometry.size(), 8, host_allocator, &buffer));
  IREE_ASSERT_OK(
      iree_vm_buffer_map_write(buffer, 0, geometry.size(), &bytes[4]));
  memcpy(bytes[4].data, geometry.data(), geometry.size());
  results[4] = iree_vm_buffer_variant_from_ptr_move(&types, &buffer);
  IREE_ASSERT_OK(Allocate());
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  auto* const layout_index = state.memory.index;

  for (size_t row = 0; row < 2; ++row) {
    loom_runtime_memory_admission_t admission;
    IREE_ASSERT_OK(loom_serve_text_state_row_submit_reserve(
        state.rows[row], LOOM_SERVE_TEXT_RESERVE_FRESH, nullptr, 9, nullptr,
        nullptr, &admission));
    ASSERT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
    IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
    loom_serve_text_state_row_complete_reserve(state.rows[row]);
    state.rows[row]->position = 9;
    loom_serve_text_state_row_release_reservation(state.rows[row]);
  }
  loom_serve_text_state_checkpoint_t* checkpoint = nullptr;
  IREE_ASSERT_OK(
      loom_serve_text_state_row_submit_pin(state.rows[1], &checkpoint));
  ASSERT_NE(checkpoint, nullptr);
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  loom_serve_text_state_reservation_t* reservation = nullptr;
  IREE_ASSERT_OK(loom_serve_text_state_row_prepare_reserve(
      state.rows[0], LOOM_SERVE_TEXT_RESERVE_CONTINUE, nullptr, 9,
      &reservation));
  ASSERT_NE(reservation, nullptr);
  std::unique_ptr<loom_serve_text_state_reservation_t,
                  decltype(&loom_serve_text_state_reservation_free)>
      prepared(reservation, loom_serve_text_state_reservation_free);

  // Payload checks accompany the coverage oracle: preserving a mapping must
  // preserve its actual contents through both inline and asynchronous trim.
  for (uint64_t offset = 0; offset < 7 * page; offset += page) {
    IREE_ASSERT_OK(Upload(state.row_arena, offset,
                          std::vector<uint8_t>(16, 0x40 + offset / page)));
  }
  const auto check_coverage = [&]() {
    if (!elastic) {
      return;
    }
    for (uint32_t block = 0; block < state.cache.pool.capacity; ++block) {
      bool backed = true;
      for (size_t region = 0; region < state.storage.region_count; ++region) {
        const auto& layout = state.storage.regions[region];
        auto* buffer = state.memory.buffers[layout.allocation];
        if (!buffer) {
          continue;
        }
        for (size_t plane = 0; plane < layout.blocks.count; ++plane) {
          backed &= loom_runtime_virtual_buffer_is_backed(
              buffer,
              layout.blocks.origin + plane * layout.blocks.stride +
                  block * layout.blocks.block_bytes,
              layout.blocks.block_bytes);
        }
      }
      EXPECT_EQ(loom_runtime_block_pool_is_preferred(&state.cache.pool, block),
                backed)
          << "cache ID " << block;
    }
    for (uint32_t slot = 0; slot < state.recurrent.pool.capacity; ++slot) {
      EXPECT_EQ(
          loom_runtime_block_pool_is_preferred(&state.recurrent.pool, slot),
          loom_runtime_virtual_buffer_is_backed(
              state.memory.buffers[1],
              state.storage.recurrent.origin +
                  slot * state.storage.recurrent.stride,
              state.storage.recurrent.length))
          << "recurrent ID " << slot;
    }
    const uint64_t limit = iree_hal_buffer_byte_length(state.row_arena);
    for (uint64_t offset = 0; offset < limit; offset += page) {
      bool owned = false;
      const auto intersects = [&](uint64_t begin, uint64_t length) {
        return length && begin < offset + page && offset < begin + length;
      };
      for (size_t region = 0; region < state.storage.region_count; ++region) {
        const auto& layout = state.storage.regions[region];
        if (layout.allocation != 1) {
          continue;
        }
        for (uint32_t block = 0; block < state.cache.pool.capacity; ++block) {
          if (!state.cache.pool.references[block]) {
            continue;
          }
          for (size_t plane = 0; plane < layout.blocks.count; ++plane) {
            owned |=
                intersects(layout.blocks.origin + plane * layout.blocks.stride +
                               block * layout.blocks.block_bytes,
                           layout.blocks.block_bytes);
          }
        }
      }
      for (uint32_t slot = 0; slot < state.recurrent.pool.capacity; ++slot) {
        if (state.recurrent.pool.references[slot]) {
          owned |= intersects(state.storage.recurrent.origin +
                                  slot * state.storage.recurrent.stride,
                              state.storage.recurrent.length);
        }
      }
      for (size_t row = 0; row < state.row_count; ++row) {
        if (state.rows[row]->recurrent.slot == UINT32_MAX) {
          continue;
        }
        for (size_t binding = TEXT_CONTROL; binding <= TEXT_PROGRESS;
             ++binding) {
          auto* view = state.rows[row]->buffers[binding];
          if (binding != TEXT_RECURRENT && view) {
            owned |= intersects(iree_hal_buffer_byte_offset(view),
                                iree_hal_buffer_byte_length(view));
          }
        }
      }
      EXPECT_EQ(loom_runtime_virtual_buffer_is_backed(state.memory.buffers[1],
                                                      offset, 1),
                owned)
          << "mapping " << offset / page;
      if (owned && offset < 7 * page) {
        ASSERT_NO_FATAL_FAILURE(
            CheckBytes(state.row_arena, offset,
                       std::vector<uint8_t>(16, 0x40 + offset / page)));
      }
    }
  };
  loom_serve_text_state_row_reset(state.rows[1]);
  ASSERT_NO_FATAL_FAILURE(Trim());
  ASSERT_NO_FATAL_FAILURE(check_coverage());
  loom_serve_text_state_checkpoint_release(checkpoint);
  ASSERT_NO_FATAL_FAILURE(Trim());
  ASSERT_NO_FATAL_FAILURE(check_coverage());
  ASSERT_NO_FATAL_FAILURE(Trim());
  ASSERT_NO_FATAL_FAILURE(check_coverage());
  EXPECT_EQ(state.memory.index, layout_index);
  prepared.reset();
  loom_serve_text_state_row_reset(state.rows[0]);
  ASSERT_NO_FATAL_FAILURE(Trim());
  ASSERT_NO_FATAL_FAILURE(check_coverage());
}

TEST_P(TextStateTest, UnchangedBackingPreservesFreePlacement) {
  IREE_ASSERT_OK(Allocate());
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  auto* row = state.rows[0];
  loom_runtime_memory_admission_t admission;
  IREE_ASSERT_OK(loom_serve_text_state_row_submit_reserve(
      row, LOOM_SERVE_TEXT_RESERVE_FRESH, nullptr, 1, nullptr, nullptr,
      &admission));
  ASSERT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  loom_serve_text_state_row_complete_reserve(row);
  row->position = 1;
  loom_serve_text_state_row_release_reservation(row);
  ASSERT_NO_FATAL_FAILURE(Trim());
  // Free IDs share backing with this live row. Maintenance without a mapping
  // change must preserve their established reuse order, including after a
  // continuation that only borrows the row's already-admitted storage.
  const auto free_ids = [](const loom_runtime_block_pool_t& pool) {
    std::vector<std::pair<uint32_t, bool>> result;
    for (uint32_t block = 0; block < pool.capacity; ++block) {
      if (!pool.references[block]) {
        result.emplace_back(block,
                            loom_runtime_block_pool_is_preferred(&pool, block));
      }
    }
    return result;
  };
  const auto recurrent = free_ids(state.recurrent.pool);
  const auto cache = free_ids(state.cache.pool);
  const uint64_t committed = state.memory.statistics.committed_bytes;
  for (int iteration = 0; iteration < 3; ++iteration) {
    IREE_ASSERT_OK(loom_serve_text_state_row_submit_reserve(
        row, LOOM_SERVE_TEXT_RESERVE_CONTINUE, nullptr, 1, nullptr, nullptr,
        &admission));
    ASSERT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
    IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
    loom_serve_text_state_row_complete_reserve(row);
    loom_serve_text_state_row_release_reservation(row);
    const auto frontier = loom_runtime_execution_frontier(execution);
    const auto backing_value = state.memory.backing.value;
    ASSERT_NO_FATAL_FAILURE(Trim());
    const auto after = loom_runtime_execution_frontier(execution);
    EXPECT_EQ(after.values[0], frontier.values[0]);
    EXPECT_EQ(after.values[1], frontier.values[1]);
    EXPECT_EQ(state.memory.backing.value, backing_value);
    EXPECT_EQ(free_ids(state.recurrent.pool), recurrent);
    EXPECT_EQ(free_ids(state.cache.pool), cache);
    EXPECT_EQ(state.memory.statistics.committed_bytes, committed);
  }
}

TEST_P(TextStateTest, RepeatedReleasesReuseTrimScratch) {
  if (!loom_runtime_pool_memory(storage_owner)) {
    GTEST_SKIP() << "Fixed backing has no native range reclamation";
  }
  IREE_ASSERT_OK(Allocate());
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  auto* row = state.rows[0];
  size_t warmed_calls = 0;
  uint64_t warmed_commitment = 0;
  for (int iteration = 0; iteration < 8; ++iteration) {
    loom_runtime_memory_admission_t admission;
    IREE_ASSERT_OK(loom_serve_text_state_row_submit_reserve(
        row, LOOM_SERVE_TEXT_RESERVE_FRESH, nullptr, 9, nullptr, nullptr,
        &admission));
    ASSERT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
    IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
    loom_serve_text_state_row_complete_reserve(row);
    row->position = 9;
    loom_serve_text_state_row_release_reservation(row);
    ASSERT_NO_FATAL_FAILURE(CheckMaps());
    loom_serve_text_state_row_reset(row);
    observe_allocations = true;
    ASSERT_NO_FATAL_FAILURE(Trim());
    observe_allocations = false;
    EXPECT_EQ(state.cache.pool.available, state.cache.pool.capacity);
    if (iteration == 0) {
      warmed_calls = allocation_calls;
      warmed_commitment = state.memory.statistics.committed_bytes;
      EXPECT_GT(warmed_calls, 0u);
    } else {
      // Repeatedly releasing the same geometry reuses its high-water scratch.
      EXPECT_EQ(allocation_calls, warmed_calls);
      EXPECT_EQ(state.memory.statistics.committed_bytes, warmed_commitment);
    }
  }
}

TEST_P(TextStateTest, CarryFollowsSourceStride) {
  const auto offset = 6 * 24;
  iree_unaligned_store_le_u64(bytes[0].data + offset,
                              (GetParam() & 4) ? 0 : 64);
  iree_unaligned_store_le_u64(bytes[0].data + offset + 16, 0);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Allocate());
}

TEST_P(TextStateTest, PermanentRootsConsumeTheSharedPhysicalBudget) {
  auto* memory = loom_runtime_pool_memory(storage_owner);
  if (!memory) {
    GTEST_SKIP() << "Fixed backing has no shared physical admission ledger";
  }
  IREE_ASSERT_OK(loom_runtime_test_pool_trim_and_drain(storage_owner, 0));
  const uint64_t before = loom_runtime_memory_pool_live_bytes(memory);
  ASSERT_EQ(before, 0u);
  uint64_t permanent_bytes = 0;
  for (size_t i = 0; i < LOOM_SERVE_TEXT_STORAGE_ALLOCATION_COUNT; ++i) {
    // The target and optional draft cache contain demand-backed page planes.
    // All other source roots are allocated in full before first execution.
    if (i != 1 && i != 9) {
      permanent_bytes += iree_unaligned_load_le_u64(bytes[0].data + i * 24);
    }
  }
  IREE_ASSERT_OK(Allocate());
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  EXPECT_GE(loom_runtime_memory_pool_live_bytes(memory),
            before + permanent_bytes);
}

TEST_P(TextStateTest, CarryRequiresPackedEpochs) {
  if (!(GetParam() & 4)) {
    return;
  }
  state.flags &= ~LOOM_SERVE_TEXT_STATE_FLAG_PACKED;
  const iree::Status status = Allocate();
  EXPECT_EQ(status.code(), iree::StatusCode::kInvalidArgument);
  EXPECT_NE(status.ToString().find("source carry requires packed epochs"),
            std::string::npos);
}

TEST_P(TextStateTest, CommittedSpansFollowDraftScheduling) {
  iree_unaligned_store_le_u64(bytes[0].data + 7 * 24,
                              (GetParam() & 8) ? 64 : 0);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Allocate());
}

TEST_P(TextStateTest, FeedbackFollowsDraftScheduling) {
  iree_unaligned_store_le_u64(bytes[0].data + 8 * 24,
                              (GetParam() & 8) ? 64 : 0);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Allocate());
}

INSTANTIATE_TEST_SUITE_P(DraftStorage, TextStateTest, ::testing::Range(0u, 8u));
INSTANTIATE_TEST_SUITE_P(SequenceStorage, TextStateTest,
                         ::testing::Values(8u, 12u));

}  // namespace
