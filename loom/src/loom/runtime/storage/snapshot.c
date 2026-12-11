// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/snapshot.h"

#include <string.h>

#include "iree/base/internal/atomics.h"
#include "iree/base/threading/mutex.h"
#include "loom/runtime/storage/spill_file.h"
#include "loom/runtime/storage/spill_policy.h"

struct loom_runtime_snapshot_t {
  // Caller ownership and queue-captured views independently retain the payload.
  iree_atomic_ref_count_t ref_count;
  // Allocator owning the header and packed payload.
  iree_allocator_t host_allocator;
  // Number of logical bytes in data.
  iree_host_size_t length;
  // Concatenated retained ranges, independent of physical placement. NULL while
  // spilled.
  uint8_t* data;
  // Owning store and its park-ordered list links while tracked.
  loom_runtime_snapshot_store_t* store;
  loom_runtime_snapshot_t* previous;
  loom_runtime_snapshot_t* next;
  // Store counter value at the latest park or load from disk.
  uint64_t park_seq;
  // Names the spill file; assigned at each spill.
  uint64_t generation;
};

struct loom_runtime_snapshot_store_t {
  iree_allocator_t host_allocator;
  // Guards the list, the counters and every tracked snapshot's payload
  // pointer. Ring peers verify a resume from another shard's thread.
  iree_slim_mutex_t mutex;
  iree_string_view_t directory;
  iree_string_view_t name;
  uint32_t shard;
  // Oldest and newest tracked snapshots by park_seq.
  loom_runtime_snapshot_t* oldest;
  loom_runtime_snapshot_t* newest;
  uint64_t next_park_seq;
  uint64_t next_generation;
  loom_runtime_snapshot_store_stats_t stats;
};

static void loom_runtime_snapshot_unref(loom_runtime_snapshot_t* snapshot) {
  if (iree_atomic_ref_count_dec(&snapshot->ref_count) == 1) {
    iree_allocator_free(snapshot->host_allocator, snapshot->data);
    iree_allocator_free(snapshot->host_allocator, snapshot);
  }
}

static void loom_runtime_snapshot_release_view(void* user_data,
                                               iree_hal_buffer_t* buffer) {
  loom_runtime_snapshot_unref(user_data);
}

static iree_status_t loom_runtime_snapshot_transfer(
    loom_runtime_snapshot_t* snapshot, loom_runtime_execution_t* execution,
    iree_host_size_t buffer_count, iree_hal_buffer_t* const* buffers,
    iree_host_size_t range_count, const loom_runtime_snapshot_range_t* ranges,
    iree_hal_transfer_operation_type_t type) {
  iree_hal_buffer_t** views = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      snapshot->host_allocator, buffer_count, sizeof(*views), (void**)&views));
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < buffer_count && iree_status_is_ok(status);
       ++i) {
    if (buffers[i]) {
      status = iree_hal_subspan_buffer_create_with_callback(
          buffers[i], iree_hal_buffer_byte_offset(buffers[i]),
          iree_hal_buffer_byte_length(buffers[i]),
          (iree_hal_buffer_release_callback_t){
              loom_runtime_snapshot_release_view, snapshot},
          snapshot->host_allocator, &views[i]);
      if (iree_status_is_ok(status)) {
        iree_atomic_ref_count_inc(&snapshot->ref_count);
      }
    }
  }
  uint8_t* data = snapshot->data;
  iree_hal_transfer_operation_t operations[64];
  iree_hal_transfer_region_t operations_regions[IREE_ARRAYSIZE(operations)];
  iree_host_size_t operation_count = 0;
  uint64_t completion = 0;
  for (iree_host_size_t i = 0; i < range_count && iree_status_is_ok(status);
       ++i) {
    const loom_runtime_snapshot_range_t* range = &ranges[i];
    if (type == IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD) {
      operations_regions[operation_count] = (iree_hal_transfer_region_t){
          .row_length = range->length, .row_count = 1, .slice_count = 1};
      operations[operation_count] = (iree_hal_transfer_operation_t){
          .type = type,
          .upload = {.source = data,
                     .target_buffer = views[range->buffer_index],
                     .target_offset = range->offset,
                     .region = &operations_regions[operation_count]}};
      ++operation_count;
    } else {
      operations_regions[operation_count] = (iree_hal_transfer_region_t){
          .row_length = range->length, .row_count = 1, .slice_count = 1};
      operations[operation_count] = (iree_hal_transfer_operation_t){
          .type = type,
          .download = {.source_buffer = views[range->buffer_index],
                       .source_offset = range->offset,
                       .target = data,
                       .region = &operations_regions[operation_count]}};
      ++operation_count;
    }
    data += range->length;
    if (operation_count == IREE_ARRAYSIZE(operations)) {
      status = loom_runtime_execution_transfer(execution, operation_count,
                                               operations, &completion);
      operation_count = 0;
    }
  }
  if (iree_status_is_ok(status) && operation_count) {
    status = loom_runtime_execution_transfer(execution, operation_count,
                                             operations, &completion);
  }
  for (iree_host_size_t i = 0; i < buffer_count; ++i) {
    iree_hal_buffer_release(views[i]);
  }
  iree_allocator_free(snapshot->host_allocator, views);
  return status;
}

static iree_status_t loom_runtime_snapshot_allocate(
    iree_host_size_t length, iree_allocator_t host_allocator,
    loom_runtime_snapshot_t** out_snapshot) {
  loom_runtime_snapshot_t* snapshot = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, sizeof(*snapshot),
                                             (void**)&snapshot));
  iree_status_t status = iree_allocator_malloc_uninitialized(
      host_allocator, length ? length : 1, (void**)&snapshot->data);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(host_allocator, snapshot);
    return status;
  }
  iree_atomic_ref_count_init(&snapshot->ref_count);
  snapshot->host_allocator = host_allocator;
  snapshot->length = length;
  *out_snapshot = snapshot;
  return iree_ok_status();
}

iree_status_t loom_runtime_snapshot_capture(
    loom_runtime_execution_t* execution, iree_host_size_t buffer_count,
    iree_hal_buffer_t* const* buffers, iree_host_size_t range_count,
    const loom_runtime_snapshot_range_t* ranges,
    iree_allocator_t host_allocator, loom_runtime_snapshot_t** out_snapshot) {
  *out_snapshot = NULL;
  iree_host_size_t length = 0;
  for (iree_host_size_t i = 0; i < range_count; ++i) {
    if (ranges[i].length > IREE_HOST_SIZE_MAX - length) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "snapshot exceeds host address space");
    }
    length += ranges[i].length;
  }
  loom_runtime_snapshot_t* snapshot = NULL;
  IREE_RETURN_IF_ERROR(
      loom_runtime_snapshot_allocate(length, host_allocator, &snapshot));
  iree_status_t status = loom_runtime_snapshot_transfer(
      snapshot, execution, buffer_count, buffers, range_count, ranges,
      IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD);
  if (iree_status_is_ok(status)) {
    *out_snapshot = snapshot;
  } else {
    loom_runtime_snapshot_release(snapshot);
  }
  return status;
}

iree_status_t loom_runtime_snapshot_restore(
    loom_runtime_snapshot_t* snapshot, loom_runtime_execution_t* execution,
    iree_host_size_t buffer_count, iree_hal_buffer_t* const* buffers,
    iree_host_size_t range_count, const loom_runtime_snapshot_range_t* ranges) {
  // The extra reference keeps the payload resident from load until the
  // transfer's views hold their own: a spill selects only unshared snapshots.
  iree_atomic_ref_count_inc(&snapshot->ref_count);
  iree_status_t status = loom_runtime_snapshot_load(snapshot);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_snapshot_transfer(
        snapshot, execution, buffer_count, buffers, range_count, ranges,
        IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD);
  }
  loom_runtime_snapshot_unref(snapshot);
  return status;
}

iree_status_t loom_runtime_snapshot_create_from_bytes(
    const uint8_t* data, iree_host_size_t length,
    iree_allocator_t host_allocator, loom_runtime_snapshot_t** out_snapshot) {
  *out_snapshot = NULL;
  loom_runtime_snapshot_t* snapshot = NULL;
  IREE_RETURN_IF_ERROR(
      loom_runtime_snapshot_allocate(length, host_allocator, &snapshot));
  if (length) {
    memcpy(snapshot->data, data, length);
  }
  *out_snapshot = snapshot;
  return iree_ok_status();
}

iree_host_size_t loom_runtime_snapshot_size(
    const loom_runtime_snapshot_t* snapshot) {
  return snapshot ? snapshot->length : 0;
}

bool loom_runtime_snapshot_is_resident(
    const loom_runtime_snapshot_t* snapshot) {
  return snapshot->data != NULL;
}

const uint8_t* loom_runtime_snapshot_data(
    const loom_runtime_snapshot_t* snapshot) {
  return snapshot->data;
}

static void loom_runtime_snapshot_store_link_newest(
    loom_runtime_snapshot_store_t* store, loom_runtime_snapshot_t* snapshot) {
  snapshot->store = store;
  snapshot->park_seq = ++store->next_park_seq;
  snapshot->previous = store->newest;
  snapshot->next = NULL;
  if (store->newest) {
    store->newest->next = snapshot;
  } else {
    store->oldest = snapshot;
  }
  store->newest = snapshot;
}

static void loom_runtime_snapshot_store_unlink(
    loom_runtime_snapshot_store_t* store, loom_runtime_snapshot_t* snapshot) {
  if (snapshot->previous) {
    snapshot->previous->next = snapshot->next;
  } else {
    store->oldest = snapshot->next;
  }
  if (snapshot->next) {
    snapshot->next->previous = snapshot->previous;
  } else {
    store->newest = snapshot->previous;
  }
  snapshot->previous = NULL;
  snapshot->next = NULL;
}

static iree_status_t loom_runtime_snapshot_format_path(
    const loom_runtime_snapshot_store_t* store,
    const loom_runtime_snapshot_t* snapshot, iree_string_builder_t* builder) {
  return loom_runtime_spill_file_format_path(
      store->directory, store->name, store->shard,
      loom_runtime_spill_process_id(), snapshot->generation, builder);
}

static void loom_runtime_snapshot_remove_file(
    const loom_runtime_snapshot_store_t* store,
    const loom_runtime_snapshot_t* snapshot) {
  iree_string_builder_t path;
  iree_string_builder_initialize(iree_allocator_system(), &path);
  iree_status_t status =
      loom_runtime_snapshot_format_path(store, snapshot, &path);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_spill_file_remove(iree_string_builder_buffer(&path));
  }
  iree_status_ignore(status);
  iree_string_builder_deinitialize(&path);
}

static iree_status_t loom_runtime_snapshot_spill(
    loom_runtime_snapshot_store_t* store, loom_runtime_snapshot_t* snapshot) {
  snapshot->generation = ++store->next_generation;
  iree_string_builder_t path;
  iree_string_builder_initialize(iree_allocator_system(), &path);
  iree_status_t status =
      loom_runtime_snapshot_format_path(store, snapshot, &path);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_spill_file_write(iree_string_builder_buffer(&path),
                                           snapshot->generation, snapshot->data,
                                           snapshot->length);
  }
  iree_string_builder_deinitialize(&path);
  if (iree_status_is_ok(status)) {
    iree_allocator_free(snapshot->host_allocator, snapshot->data);
    snapshot->data = NULL;
    store->stats.ram_bytes -= snapshot->length;
    --store->stats.ram_count;
    store->stats.disk_bytes += snapshot->length;
    ++store->stats.disk_count;
    ++store->stats.spills;
  }
  return status;
}

// Snapshots still referenced by queued transfers are pinned because those
// transfers read the resident payload.
static void loom_runtime_snapshot_store_enforce(
    loom_runtime_snapshot_store_t* store, const loom_runtime_snapshot_t* held,
    const loom_runtime_snapshot_t* incoming) {
  const iree_host_size_t count =
      (iree_host_size_t)(store->stats.ram_count + store->stats.disk_count);
  if (store->stats.ram_bytes <= store->stats.ram_budget_bytes || !count) {
    return;
  }
  loom_runtime_spill_entry_t* entries = NULL;
  loom_runtime_snapshot_t** snapshots = NULL;
  size_t* victims = NULL;
  iree_status_t status = iree_allocator_malloc_array(
      store->host_allocator, count, sizeof(*entries), (void**)&entries);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(
        store->host_allocator, count, sizeof(*snapshots), (void**)&snapshots);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(store->host_allocator, count,
                                         sizeof(*victims), (void**)&victims);
  }
  if (iree_status_is_ok(status)) {
    size_t incoming_index = count;
    size_t index = 0;
    for (loom_runtime_snapshot_t* snapshot = store->oldest; snapshot;
         snapshot = snapshot->next, ++index) {
      snapshots[index] = snapshot;
      entries[index] = (loom_runtime_spill_entry_t){
          .id = snapshot->park_seq,
          .bytes = snapshot->length,
          .tier = snapshot->data ? LOOM_RUNTIME_SPILL_TIER_RAM
                                 : LOOM_RUNTIME_SPILL_TIER_DISK,
          .park_seq = snapshot->park_seq,
          .pinned = snapshot == held ||
                    iree_atomic_load(&snapshot->ref_count,
                                     iree_memory_order_acquire) != 1,
      };
      if (snapshot == incoming) {
        incoming_index = index;
      }
    }
    const size_t victim_count = loom_runtime_spill_select_ram_evictions(
        entries, count, store->stats.ram_budget_bytes, incoming_index, victims);
    for (size_t i = 0; i < victim_count && iree_status_is_ok(status); ++i) {
      status = loom_runtime_snapshot_spill(store, snapshots[victims[i]]);
    }
  }
  if (!iree_status_is_ok(status)) {
    ++store->stats.spill_failures;
    iree_status_ignore(status);
  }
  iree_allocator_free(store->host_allocator, victims);
  iree_allocator_free(store->host_allocator, snapshots);
  iree_allocator_free(store->host_allocator, entries);
}

void loom_runtime_snapshot_park(loom_runtime_snapshot_store_t* store,
                                loom_runtime_snapshot_t* snapshot) {
  iree_slim_mutex_lock(&store->mutex);
  loom_runtime_snapshot_store_link_newest(store, snapshot);
  store->stats.ram_bytes += snapshot->length;
  ++store->stats.ram_count;
  loom_runtime_snapshot_store_enforce(store, NULL, snapshot);
  iree_slim_mutex_unlock(&store->mutex);
}

static iree_status_t loom_runtime_snapshot_load_locked(
    loom_runtime_snapshot_store_t* store, loom_runtime_snapshot_t* snapshot) {
  if (snapshot->data) {
    return iree_ok_status();
  }
  uint8_t* data = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      snapshot->host_allocator, snapshot->length ? snapshot->length : 1,
      (void**)&data));
  iree_string_builder_t path;
  iree_string_builder_initialize(iree_allocator_system(), &path);
  iree_status_t status =
      loom_runtime_snapshot_format_path(store, snapshot, &path);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_spill_file_read(iree_string_builder_buffer(&path),
                                          snapshot->generation,
                                          snapshot->length, data);
  }
  iree_string_builder_deinitialize(&path);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(snapshot->host_allocator, data);
    return status;
  }
  loom_runtime_snapshot_remove_file(store, snapshot);
  snapshot->data = data;
  store->stats.disk_bytes -= snapshot->length;
  --store->stats.disk_count;
  store->stats.ram_bytes += snapshot->length;
  ++store->stats.ram_count;
  ++store->stats.restores;
  loom_runtime_snapshot_store_unlink(store, snapshot);
  loom_runtime_snapshot_store_link_newest(store, snapshot);
  loom_runtime_snapshot_store_enforce(store, snapshot, NULL);
  return iree_ok_status();
}

iree_status_t loom_runtime_snapshot_load(loom_runtime_snapshot_t* snapshot) {
  loom_runtime_snapshot_store_t* store = snapshot->store;
  if (!store) {
    return snapshot->data
               ? iree_ok_status()
               : iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                  "spilled snapshot outlived its spill store");
  }
  iree_slim_mutex_lock(&store->mutex);
  iree_status_t status = loom_runtime_snapshot_load_locked(store, snapshot);
  iree_slim_mutex_unlock(&store->mutex);
  return status;
}

static void loom_runtime_snapshot_untrack(loom_runtime_snapshot_t* snapshot) {
  loom_runtime_snapshot_store_t* store = snapshot->store;
  if (!store) {
    return;
  }
  iree_slim_mutex_lock(&store->mutex);
  loom_runtime_snapshot_store_unlink(store, snapshot);
  if (snapshot->data) {
    store->stats.ram_bytes -= snapshot->length;
    --store->stats.ram_count;
  } else {
    store->stats.disk_bytes -= snapshot->length;
    --store->stats.disk_count;
    loom_runtime_snapshot_remove_file(store, snapshot);
  }
  snapshot->store = NULL;
  iree_slim_mutex_unlock(&store->mutex);
}

void loom_runtime_snapshot_release(loom_runtime_snapshot_t* snapshot) {
  if (snapshot) {
    loom_runtime_snapshot_untrack(snapshot);
    loom_runtime_snapshot_unref(snapshot);
  }
}

iree_status_t loom_runtime_snapshot_store_create(
    const loom_runtime_snapshot_store_options_t* options,
    iree_allocator_t host_allocator,
    loom_runtime_snapshot_store_t** out_store) {
  *out_store = NULL;
  IREE_RETURN_IF_ERROR(
      loom_runtime_spill_directory_validate(options->directory));
  IREE_RETURN_IF_ERROR(loom_runtime_spill_directory_clean(
      options->directory, options->name, options->shard,
      loom_runtime_spill_process_id()));
  loom_runtime_snapshot_store_t* store = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator,
      sizeof(*store) + options->directory.size + options->name.size,
      (void**)&store));
  store->host_allocator = host_allocator;
  iree_slim_mutex_initialize(&store->mutex);
  char* strings = (char*)(store + 1);
  memcpy(strings, options->directory.data, options->directory.size);
  store->directory = iree_make_string_view(strings, options->directory.size);
  strings += options->directory.size;
  memcpy(strings, options->name.data, options->name.size);
  store->name = iree_make_string_view(strings, options->name.size);
  store->shard = options->shard;
  store->stats.ram_budget_bytes = options->ram_budget_bytes;
  store->stats.host_memory_bytes = options->host_memory_bytes;
  *out_store = store;
  return iree_ok_status();
}

void loom_runtime_snapshot_store_destroy(loom_runtime_snapshot_store_t* store) {
  if (!store) {
    return;
  }
  while (store->oldest) {
    loom_runtime_snapshot_t* snapshot = store->oldest;
    if (!snapshot->data) {
      loom_runtime_snapshot_remove_file(store, snapshot);
    }
    loom_runtime_snapshot_store_unlink(store, snapshot);
    snapshot->store = NULL;
  }
  iree_slim_mutex_deinitialize(&store->mutex);
  iree_allocator_free(store->host_allocator, store);
}

loom_runtime_snapshot_store_stats_t loom_runtime_snapshot_store_stats(
    loom_runtime_snapshot_store_t* store) {
  iree_slim_mutex_lock(&store->mutex);
  const loom_runtime_snapshot_store_stats_t stats = store->stats;
  iree_slim_mutex_unlock(&store->mutex);
  return stats;
}
