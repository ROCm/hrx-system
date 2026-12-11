// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/snapshot.h"

#include <stdlib.h>
#include <string.h>

#include "iree/base/internal/atomics.h"
#include "iree/base/threading/mutex.h"
#include "iree/base/threading/notification.h"
#include "iree/base/threading/thread.h"
#include "loom/runtime/storage/spill_file.h"
#include "loom/runtime/storage/spill_policy.h"

typedef enum loom_runtime_snapshot_job_e {
  LOOM_RUNTIME_SNAPSHOT_JOB_NONE = 0,
  LOOM_RUNTIME_SNAPSHOT_JOB_WRITE,
  LOOM_RUNTIME_SNAPSHOT_JOB_READ,
} loom_runtime_snapshot_job_t;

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
  // File work queued or running on the store's thread, which holds a reference.
  loom_runtime_snapshot_job_t job;
  loom_runtime_snapshot_t* job_next;
  // A queued or running write will drop the payload once its file is complete.
  bool spilling;
  // Prefetched for a wake, so never spilled again.
  bool wanted;
  // The file outlives the release of the last owner.
  bool persistent;
  // The file was removed to fit the disk; the payload is gone.
  bool lost;
  // Holds a running request's state, so its file is never removed for room.
  bool live;
  // Failure of the last prefetch read, owned until reported.
  iree_status_t failure;
  // Owner description written ahead of the payload.
  uint8_t* tag;
  iree_host_size_t tag_length;
  // Next snapshot indexed at creation and not yet recovered.
  loom_runtime_snapshot_t* recovered_next;
  // Store whose RAM budget holds the payload's bytes, or NULL.
  loom_runtime_snapshot_store_t* charged;
};

struct loom_runtime_snapshot_store_t {
  iree_allocator_t host_allocator;
  // Guards the list, the counters, the job queue and every tracked snapshot's
  // payload pointer and job state.
  iree_slim_mutex_t mutex;
  iree_string_view_t directory;
  iree_string_view_t prefix;
  uint32_t shard;
  uint64_t identity;
  // Exclusive ownership of the prefix and shard in the directory.
  int lock;
  // Indexed at creation and not yet recovered, oldest first.
  loom_runtime_snapshot_t* recovered;
  // Oldest and newest tracked snapshots by park_seq.
  loom_runtime_snapshot_t* oldest;
  loom_runtime_snapshot_t* newest;
  uint64_t next_park_seq;
  uint64_t next_generation;
  loom_runtime_snapshot_store_stats_t stats;
  iree_thread_t* thread;
  // Posted when a job is queued or finishes and when the store stops.
  iree_notification_t notification;
  loom_runtime_snapshot_t* jobs_head;
  loom_runtime_snapshot_t* jobs_tail;
  bool job_running;
  // Every queued job is a read waiting for budget.
  bool jobs_blocked;
  bool stopping;
  // Bytes of tracked snapshots whose disk writes are queued or running.
  uint64_t writing_bytes;
  uint64_t largest_capture;
  // Released snapshots whose payloads are still charged, linked through
  // previous and next until their last reference frees them.
  loom_runtime_snapshot_t* released;
  loom_runtime_wake_callback_t observer;
};

static void loom_runtime_snapshot_return_charge(
    loom_runtime_snapshot_t* snapshot);

static void loom_runtime_snapshot_free(loom_runtime_snapshot_t* snapshot) {
  iree_status_free(snapshot->failure);
  iree_allocator_free(snapshot->host_allocator, snapshot->data);
  iree_allocator_free(snapshot->host_allocator, snapshot->tag);
  loom_runtime_snapshot_return_charge(snapshot);
  iree_allocator_free(snapshot->host_allocator, snapshot);
}

static void loom_runtime_snapshot_unref(loom_runtime_snapshot_t* snapshot) {
  if (iree_atomic_ref_count_dec(&snapshot->ref_count) == 1) {
    loom_runtime_snapshot_free(snapshot);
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

static iree_status_t loom_runtime_snapshot_ranges_length(
    iree_host_size_t range_count, const loom_runtime_snapshot_range_t* ranges,
    iree_host_size_t* out_length) {
  iree_host_size_t length = 0;
  for (iree_host_size_t i = 0; i < range_count; ++i) {
    if (ranges[i].length > IREE_HOST_SIZE_MAX - length) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "snapshot exceeds host address space");
    }
    length += ranges[i].length;
  }
  *out_length = length;
  return iree_ok_status();
}

static iree_status_t loom_runtime_snapshot_download(
    loom_runtime_snapshot_t* snapshot, loom_runtime_execution_t* execution,
    iree_host_size_t buffer_count, iree_hal_buffer_t* const* buffers,
    iree_host_size_t range_count, const loom_runtime_snapshot_range_t* ranges,
    loom_runtime_snapshot_t** out_snapshot) {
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

iree_status_t loom_runtime_snapshot_capture(
    loom_runtime_execution_t* execution, iree_host_size_t buffer_count,
    iree_hal_buffer_t* const* buffers, iree_host_size_t range_count,
    const loom_runtime_snapshot_range_t* ranges,
    iree_allocator_t host_allocator, loom_runtime_snapshot_t** out_snapshot) {
  *out_snapshot = NULL;
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(
      loom_runtime_snapshot_ranges_length(range_count, ranges, &length));
  loom_runtime_snapshot_t* snapshot = NULL;
  IREE_RETURN_IF_ERROR(
      loom_runtime_snapshot_allocate(length, host_allocator, &snapshot));
  return loom_runtime_snapshot_download(snapshot, execution, buffer_count,
                                        buffers, range_count, ranges,
                                        out_snapshot);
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
  loom_runtime_snapshot_store_t* store = snapshot->store;
  if (!store) {
    return snapshot->data != NULL;
  }
  iree_slim_mutex_lock(&store->mutex);
  const bool resident = snapshot->data != NULL;
  iree_slim_mutex_unlock(&store->mutex);
  return resident;
}

const uint8_t* loom_runtime_snapshot_data(
    const loom_runtime_snapshot_t* snapshot) {
  return snapshot->data;
}

static void loom_runtime_snapshot_store_link_newest(
    loom_runtime_snapshot_store_t* store, loom_runtime_snapshot_t* snapshot) {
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
  return loom_runtime_spill_file_format_path(store->directory, store->prefix,
                                            store->shard, snapshot->generation,
                                            builder);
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

static iree_status_t loom_runtime_snapshot_write_file(
    const loom_runtime_snapshot_store_t* store,
    const loom_runtime_snapshot_t* snapshot) {
  iree_string_builder_t path;
  iree_string_builder_initialize(iree_allocator_system(), &path);
  iree_status_t status =
      loom_runtime_snapshot_format_path(store, snapshot, &path);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_spill_file_write(
        iree_string_builder_buffer(&path), snapshot->generation,
        store->identity,
        iree_make_const_byte_span(snapshot->tag, snapshot->tag_length),
        snapshot->data, snapshot->length);
  }
  iree_string_builder_deinitialize(&path);
  return status;
}

static iree_status_t loom_runtime_snapshot_read_file(
    const loom_runtime_snapshot_store_t* store,
    const loom_runtime_snapshot_t* snapshot, uint8_t** out_data) {
  *out_data = NULL;
  uint8_t* data = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      snapshot->host_allocator, snapshot->length ? snapshot->length : 1,
      (void**)&data));
  iree_string_builder_t path;
  iree_string_builder_initialize(iree_allocator_system(), &path);
  iree_status_t status =
      loom_runtime_snapshot_format_path(store, snapshot, &path);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_spill_file_read(
        iree_string_builder_buffer(&path), snapshot->generation,
        store->identity, snapshot->tag_length, snapshot->length, data);
  }
  iree_string_builder_deinitialize(&path);
  if (iree_status_is_ok(status)) {
    *out_data = data;
  } else {
    iree_allocator_free(snapshot->host_allocator, data);
  }
  return status;
}

static bool loom_runtime_snapshot_in_ram(
    const loom_runtime_snapshot_t* snapshot) {
  return snapshot->data && !snapshot->spilling;
}

static void loom_runtime_snapshot_store_charge(
    loom_runtime_snapshot_store_t* store, uint64_t bytes) {
  loom_runtime_snapshot_store_stats_t* stats = &store->stats;
  stats->host_bytes += bytes;
  stats->host_peak_bytes = iree_max(stats->host_peak_bytes, stats->host_bytes);
}

static void loom_runtime_snapshot_store_discharge(
    loom_runtime_snapshot_store_t* store, uint64_t bytes) {
  store->stats.host_bytes -= bytes;
  store->jobs_blocked = false;
  iree_notification_post(&store->notification, IREE_ALL_WAITERS);
}

// Frees a snapshot's payload, then returns its charge.
static void loom_runtime_snapshot_free_payload(
    loom_runtime_snapshot_t* snapshot) {
  iree_allocator_free(snapshot->host_allocator, snapshot->data);
  snapshot->data = NULL;
  if (snapshot->charged) {
    loom_runtime_snapshot_store_discharge(snapshot->charged, snapshot->length);
    snapshot->charged = NULL;
  }
}

static void loom_runtime_snapshot_return_charge(
    loom_runtime_snapshot_t* snapshot) {
  loom_runtime_snapshot_store_t* store = snapshot->charged;
  if (!store) {
    return;
  }
  iree_slim_mutex_lock(&store->mutex);
  if (snapshot->previous) {
    snapshot->previous->next = snapshot->next;
  } else if (store->released == snapshot) {
    store->released = snapshot->next;
  }
  if (snapshot->next) {
    snapshot->next->previous = snapshot->previous;
  }
  loom_runtime_snapshot_store_discharge(store, snapshot->length);
  iree_slim_mutex_unlock(&store->mutex);
}

// A snapshot larger than the whole budget is admitted only alone, so the
// store can still move it through host memory to disk.
static bool loom_runtime_snapshot_store_fits(
    const loom_runtime_snapshot_store_t* store, uint64_t bytes) {
  const uint64_t held = store->stats.host_bytes;
  const uint64_t budget = store->stats.ram_budget_bytes;
  return !held || (held <= budget && bytes <= budget - held);
}

static uint64_t loom_runtime_snapshot_store_reserve(
    const loom_runtime_snapshot_store_t* store) {
  const uint64_t largest = store->largest_capture;
  const uint64_t half = store->stats.ram_budget_bytes / 2;
  return largest > half / 2 ? half : 2 * largest;
}

static void loom_runtime_snapshot_set_spilling(
    loom_runtime_snapshot_store_t* store, loom_runtime_snapshot_t* snapshot,
    bool spilling) {
  if (snapshot->spilling != spilling) {
    snapshot->spilling = spilling;
    if (spilling) {
      store->writing_bytes += snapshot->length;
    } else {
      store->writing_bytes -= snapshot->length;
    }
  }
}

static void loom_runtime_snapshot_store_move(
    loom_runtime_snapshot_store_t* store,
    const loom_runtime_snapshot_t* snapshot, bool to_disk) {
  loom_runtime_snapshot_store_stats_t* stats = &store->stats;
  if (to_disk) {
    stats->ram_bytes -= snapshot->length;
    --stats->ram_count;
    stats->disk_bytes += snapshot->length;
    ++stats->disk_count;
  } else {
    stats->disk_bytes -= snapshot->length;
    --stats->disk_count;
    stats->ram_bytes += snapshot->length;
    ++stats->ram_count;
  }
}

static void loom_runtime_snapshot_store_enqueue(
    loom_runtime_snapshot_store_t* store, loom_runtime_snapshot_t* snapshot,
    loom_runtime_snapshot_job_t job) {
  iree_atomic_ref_count_inc(&snapshot->ref_count);
  snapshot->job = job;
  loom_runtime_snapshot_t** link =
      store->jobs_tail ? &store->jobs_tail->job_next : &store->jobs_head;
  if (job == LOOM_RUNTIME_SNAPSHOT_JOB_READ) {
    link = &store->jobs_head;
    while (*link && (*link)->job == LOOM_RUNTIME_SNAPSHOT_JOB_READ) {
      link = &(*link)->job_next;
    }
  }
  snapshot->job_next = *link;
  *link = snapshot;
  if (!snapshot->job_next) {
    store->jobs_tail = snapshot;
  }
  store->jobs_blocked = false;
  iree_notification_post(&store->notification, IREE_ALL_WAITERS);
}

static void loom_runtime_snapshot_lose(loom_runtime_snapshot_store_t* store,
                                       loom_runtime_snapshot_t* snapshot) {
  loom_runtime_snapshot_remove_file(store, snapshot);
  snapshot->lost = true;
  store->stats.disk_bytes -= snapshot->length;
  --store->stats.disk_count;
  ++store->stats.discards;
}

// Loses the oldest parked snapshot whose file is complete, other than keep.
static bool loom_runtime_snapshot_store_lose_oldest(
    loom_runtime_snapshot_store_t* store, const loom_runtime_snapshot_t* keep) {
  for (loom_runtime_snapshot_t* snapshot = store->oldest; snapshot;
       snapshot = snapshot->next) {
    if (snapshot != keep && !snapshot->data && !snapshot->lost &&
        !snapshot->live && snapshot->job == LOOM_RUNTIME_SNAPSHOT_JOB_NONE) {
      loom_runtime_snapshot_lose(store, snapshot);
      return true;
    }
  }
  return false;
}

static bool loom_runtime_snapshot_store_make_disk_room(
    loom_runtime_snapshot_store_t* store, uint64_t bytes,
    const loom_runtime_snapshot_t* keep) {
  const uint64_t budget = store->stats.disk_budget_bytes;
  if (!budget) {
    return true;
  }
  if (bytes > budget) {
    return false;
  }
  while (store->stats.disk_bytes + bytes > budget &&
         loom_runtime_snapshot_store_lose_oldest(store, keep)) {
  }
  return store->stats.disk_bytes + bytes <= budget;
}

static void loom_runtime_snapshot_spill(loom_runtime_snapshot_store_t* store,
                                        loom_runtime_snapshot_t* snapshot) {
  if (!loom_runtime_snapshot_store_make_disk_room(store, snapshot->length,
                                                  snapshot)) {
    ++store->stats.spill_failures;
    return;
  }
  snapshot->generation = ++store->next_generation;
  loom_runtime_snapshot_set_spilling(store, snapshot, true);
  loom_runtime_snapshot_store_move(store, snapshot, true);
  loom_runtime_snapshot_store_enqueue(store, snapshot,
                                      LOOM_RUNTIME_SNAPSHOT_JOB_WRITE);
}

static void loom_runtime_snapshot_keep(loom_runtime_snapshot_store_t* store,
                                       loom_runtime_snapshot_t* snapshot) {
  if (snapshot->spilling) {
    loom_runtime_snapshot_set_spilling(store, snapshot, false);
    loom_runtime_snapshot_store_move(store, snapshot, false);
  }
}

// Queues the oldest unpinned parks in host memory to be written until the
// bytes held once queued writes finish leave |room| free under the budget.
// Snapshots still referenced by queued transfers are pinned because those
// transfers read the resident payload.
static void loom_runtime_snapshot_store_enforce(
    loom_runtime_snapshot_store_t* store, const loom_runtime_snapshot_t* held,
    const loom_runtime_snapshot_t* incoming, uint64_t room) {
  const iree_host_size_t count =
      (iree_host_size_t)(store->stats.ram_count + store->stats.disk_count);
  const uint64_t ram_bytes = store->stats.ram_bytes;
  const uint64_t budget = store->stats.ram_budget_bytes;
  const uint64_t unparked =
      store->stats.host_bytes - store->writing_bytes - ram_bytes;
  const uint64_t kept =
      room > UINT64_MAX - unparked ? UINT64_MAX : room + unparked;
  const uint64_t limit = budget > kept ? budget - kept : 0;
  if (ram_bytes <= limit || !count) {
    return;
  }
  if (incoming && incoming->length <= budget) {
    incoming = NULL;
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
         snapshot = snapshot->next) {
      if (snapshot->lost) {
        continue;
      }
      snapshots[index] = snapshot;
      entries[index] = (loom_runtime_spill_entry_t){
          .id = snapshot->park_seq,
          .bytes = snapshot->length,
          .tier = loom_runtime_snapshot_in_ram(snapshot)
                      ? LOOM_RUNTIME_SPILL_TIER_RAM
                      : LOOM_RUNTIME_SPILL_TIER_DISK,
          .park_seq = snapshot->park_seq,
          .pinned = snapshot == held || snapshot->wanted ||
                    snapshot->job != LOOM_RUNTIME_SNAPSHOT_JOB_NONE ||
                    iree_atomic_load(&snapshot->ref_count,
                                     iree_memory_order_acquire) != 1,
      };
      if (snapshot == incoming) {
        incoming_index = index;
      }
      ++index;
    }
    const size_t victim_count = loom_runtime_spill_select_ram_evictions(
        entries, count, limit, incoming_index, victims);
    for (size_t i = 0; i < victim_count; ++i) {
      loom_runtime_snapshot_spill(store, snapshots[victims[i]]);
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
  if (!snapshot->charged) {
    loom_runtime_snapshot_store_charge(store, snapshot->length);
    snapshot->charged = store;
  }
  snapshot->store = store;
  loom_runtime_snapshot_store_link_newest(store, snapshot);
  store->stats.ram_bytes += snapshot->length;
  ++store->stats.ram_count;
  loom_runtime_snapshot_store_enforce(
      store, NULL, snapshot, loom_runtime_snapshot_store_reserve(store));
  iree_slim_mutex_unlock(&store->mutex);
}

static iree_status_t loom_runtime_snapshot_store_admit(
    loom_runtime_snapshot_store_t* store, bool required, uint64_t length) {
  iree_status_t status = iree_ok_status();
  iree_slim_mutex_lock(&store->mutex);
  store->largest_capture = iree_max(store->largest_capture, length);
  const uint64_t reserve = loom_runtime_snapshot_store_reserve(store);
  if (loom_runtime_snapshot_store_fits(store, length) || required) {
    store->stats.overruns += !loom_runtime_snapshot_store_fits(store, length);
    loom_runtime_snapshot_store_charge(store, length);
    loom_runtime_snapshot_store_enforce(store, NULL, NULL, reserve);
  } else {
    ++store->stats.deferrals;
    loom_runtime_snapshot_store_enforce(store, NULL, NULL,
                                        iree_max(reserve, length));
    status = iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "%" PRIu64
        " bytes of K/V do not fit the spill RAM budget yet; the "
        "oldest parks are moving to disk",
        length);
  }
  iree_slim_mutex_unlock(&store->mutex);
  return status;
}

static iree_status_t loom_runtime_snapshot_store_allocate(
    loom_runtime_snapshot_store_t* store, bool required,
    iree_host_size_t length, iree_allocator_t host_allocator,
    loom_runtime_snapshot_t** out_snapshot) {
  *out_snapshot = NULL;
  IREE_RETURN_IF_ERROR(
      loom_runtime_snapshot_store_admit(store, required, length));
  iree_status_t status =
      loom_runtime_snapshot_allocate(length, host_allocator, out_snapshot);
  iree_slim_mutex_lock(&store->mutex);
  if (iree_status_is_ok(status)) {
    (*out_snapshot)->charged = store;
  } else {
    loom_runtime_snapshot_store_discharge(store, length);
  }
  iree_slim_mutex_unlock(&store->mutex);
  return status;
}

iree_status_t loom_runtime_snapshot_store_capture(
    loom_runtime_snapshot_store_t* store, bool required,
    loom_runtime_execution_t* execution, iree_host_size_t buffer_count,
    iree_hal_buffer_t* const* buffers, iree_host_size_t range_count,
    const loom_runtime_snapshot_range_t* ranges,
    iree_allocator_t host_allocator, loom_runtime_snapshot_t** out_snapshot) {
  *out_snapshot = NULL;
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(
      loom_runtime_snapshot_ranges_length(range_count, ranges, &length));
  loom_runtime_snapshot_t* snapshot = NULL;
  IREE_RETURN_IF_ERROR(loom_runtime_snapshot_store_allocate(
      store, required, length, host_allocator, &snapshot));
  return loom_runtime_snapshot_download(snapshot, execution, buffer_count,
                                        buffers, range_count, ranges,
                                        out_snapshot);
}

iree_status_t loom_runtime_snapshot_store_create_from_bytes(
    loom_runtime_snapshot_store_t* store, bool required, const uint8_t* data,
    iree_host_size_t length, iree_allocator_t host_allocator,
    loom_runtime_snapshot_t** out_snapshot) {
  IREE_RETURN_IF_ERROR(loom_runtime_snapshot_store_allocate(
      store, required, length, host_allocator, out_snapshot));
  if (length) {
    memcpy((*out_snapshot)->data, data, length);
  }
  return iree_ok_status();
}

bool loom_runtime_snapshot_store_admits(loom_runtime_snapshot_store_t* store,
                                        uint64_t bytes) {
  iree_slim_mutex_lock(&store->mutex);
  const bool fits = loom_runtime_snapshot_store_fits(store, bytes);
  if (!fits) {
    ++store->stats.deferrals;
    loom_runtime_snapshot_store_enforce(
        store, NULL, NULL,
        iree_max(loom_runtime_snapshot_store_reserve(store), bytes));
  }
  iree_slim_mutex_unlock(&store->mutex);
  return fits;
}

static void loom_runtime_snapshot_install(loom_runtime_snapshot_store_t* store,
                                          loom_runtime_snapshot_t* snapshot,
                                          uint8_t* data) {
  loom_runtime_snapshot_remove_file(store, snapshot);
  snapshot->data = data;
  snapshot->charged = store;
  iree_status_free(snapshot->failure);
  snapshot->failure = iree_ok_status();
  loom_runtime_snapshot_store_move(store, snapshot, false);
  ++store->stats.restores;
  loom_runtime_snapshot_store_unlink(store, snapshot);
  loom_runtime_snapshot_store_link_newest(store, snapshot);
  loom_runtime_snapshot_store_enforce(
      store, snapshot, NULL, loom_runtime_snapshot_store_reserve(store));
}

static void loom_runtime_snapshot_store_wait(
    loom_runtime_snapshot_store_t* store) {
  iree_wait_token_t token =
      iree_notification_prepare_wait(&store->notification);
  iree_slim_mutex_unlock(&store->mutex);
  iree_notification_commit_wait(&store->notification, token, IREE_DURATION_ZERO,
                                IREE_TIME_INFINITE_FUTURE);
  iree_slim_mutex_lock(&store->mutex);
}

static iree_status_t loom_runtime_snapshot_lost_status(void) {
  return iree_make_status(IREE_STATUS_NOT_FOUND,
                          "parked K/V was removed to keep the spill directory "
                          "within its disk budget");
}

static iree_status_t loom_runtime_snapshot_load_locked(
    loom_runtime_snapshot_store_t* store, loom_runtime_snapshot_t* snapshot) {
  for (;;) {
    if (snapshot->lost) {
      return loom_runtime_snapshot_lost_status();
    }
    if (snapshot->data) {
      loom_runtime_snapshot_keep(store, snapshot);
      return iree_ok_status();
    }
    if (loom_runtime_snapshot_store_fits(store, snapshot->length)) {
      break;
    }
    loom_runtime_snapshot_store_enforce(store, snapshot, NULL,
                                        snapshot->length);
    if (!store->writing_bytes && !store->job_running &&
        (!store->jobs_head || store->jobs_blocked)) {
      return iree_make_status(
          IREE_STATUS_RESOURCE_EXHAUSTED,
          "parked K/V of %" PRIhsz
          " bytes cannot be read back: the spill RAM "
          "budget is held by snapshots that cannot move to disk",
          snapshot->length);
    }
    loom_runtime_snapshot_store_wait(store);
  }
  loom_runtime_snapshot_store_charge(store, snapshot->length);
  uint8_t* data = NULL;
  iree_status_t status =
      loom_runtime_snapshot_read_file(store, snapshot, &data);
  if (!iree_status_is_ok(status)) {
    loom_runtime_snapshot_store_discharge(store, snapshot->length);
    return status;
  }
  loom_runtime_snapshot_install(store, snapshot, data);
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

iree_status_t loom_runtime_snapshot_prefetch(loom_runtime_snapshot_t* snapshot,
                                             bool* out_resident) {
  *out_resident = false;
  loom_runtime_snapshot_store_t* store = snapshot->store;
  if (!store) {
    IREE_RETURN_IF_ERROR(loom_runtime_snapshot_load(snapshot));
    *out_resident = true;
    return iree_ok_status();
  }
  iree_status_t status = iree_ok_status();
  iree_slim_mutex_lock(&store->mutex);
  snapshot->wanted = true;
  if (snapshot->lost) {
    status = loom_runtime_snapshot_lost_status();
  } else if (snapshot->data) {
    loom_runtime_snapshot_keep(store, snapshot);
    *out_resident = true;
  } else if (!iree_status_is_ok(snapshot->failure)) {
    status = snapshot->failure;
    snapshot->failure = iree_ok_status();
  } else if (snapshot->job == LOOM_RUNTIME_SNAPSHOT_JOB_NONE) {
    loom_runtime_snapshot_store_enqueue(store, snapshot,
                                        LOOM_RUNTIME_SNAPSHOT_JOB_READ);
  }
  iree_slim_mutex_unlock(&store->mutex);
  return status;
}

// A write drops the payload only if nothing took the snapshot back meanwhile:
// a load, a prefetch, a release or a transfer reference.
static void loom_runtime_snapshot_finish_write(
    loom_runtime_snapshot_store_t* store, loom_runtime_snapshot_t* snapshot,
    iree_status_t status) {
  const bool tracked = snapshot->store == store;
  if (iree_status_is_ok(status) && tracked && snapshot->spilling &&
      iree_atomic_load(&snapshot->ref_count, iree_memory_order_acquire) == 2) {
    loom_runtime_snapshot_set_spilling(store, snapshot, false);
    loom_runtime_snapshot_free_payload(snapshot);
    ++store->stats.spills;
    return;
  }
  if (iree_status_is_ok(status)) {
    loom_runtime_snapshot_remove_file(store, snapshot);
  } else {
    store->stats.spill_failures += tracked && snapshot->spilling;
    iree_status_ignore(status);
  }
  if (tracked) {
    loom_runtime_snapshot_keep(store, snapshot);
  }
}

static void loom_runtime_snapshot_finish_read(
    loom_runtime_snapshot_store_t* store, loom_runtime_snapshot_t* snapshot,
    iree_status_t status, uint8_t* data) {
  if (snapshot->store != store || snapshot->data) {
    iree_status_ignore(status);
    iree_allocator_free(snapshot->host_allocator, data);
    loom_runtime_snapshot_store_discharge(store, snapshot->length);
  } else if (iree_status_is_ok(status)) {
    loom_runtime_snapshot_install(store, snapshot, data);
  } else {
    loom_runtime_snapshot_store_discharge(store, snapshot->length);
    iree_status_free(snapshot->failure);
    snapshot->failure = status;
  }
}

// Takes the first queued job that can run: a write, a read with nothing left
// to do, or a read the budget can hold, which is charged here. A read that
// does not fit queues writes to make its room and waits behind them.
static loom_runtime_snapshot_t* loom_runtime_snapshot_store_take_job(
    loom_runtime_snapshot_store_t* store, bool* out_run) {
  loom_runtime_snapshot_t* previous = NULL;
  for (loom_runtime_snapshot_t** link = &store->jobs_head; *link;
       previous = *link, link = &(*link)->job_next) {
    loom_runtime_snapshot_t* snapshot = *link;
    const bool tracked = snapshot->store == store && !store->stopping;
    const bool run = snapshot->job == LOOM_RUNTIME_SNAPSHOT_JOB_WRITE
                         ? tracked && snapshot->spilling
                         : tracked && !snapshot->data;
    if (run && snapshot->job == LOOM_RUNTIME_SNAPSHOT_JOB_READ) {
      if (!loom_runtime_snapshot_store_fits(store, snapshot->length)) {
        loom_runtime_snapshot_store_enforce(store, snapshot, NULL,
                                            snapshot->length);
        continue;
      }
      loom_runtime_snapshot_store_charge(store, snapshot->length);
    }
    *link = snapshot->job_next;
    if (store->jobs_tail == snapshot) {
      store->jobs_tail = previous;
    }
    snapshot->job_next = NULL;
    *out_run = run;
    return snapshot;
  }
  return NULL;
}

static int loom_runtime_snapshot_store_main(void* arg) {
  loom_runtime_snapshot_store_t* store = arg;
  iree_slim_mutex_lock(&store->mutex);
  for (;;) {
    bool run = false;
    loom_runtime_snapshot_t* snapshot =
        loom_runtime_snapshot_store_take_job(store, &run);
    if (!snapshot) {
      if (store->stopping && !store->jobs_head) {
        break;
      }
      store->jobs_blocked = store->jobs_head != NULL;
      iree_notification_post(&store->notification, IREE_ALL_WAITERS);
      loom_runtime_snapshot_store_wait(store);
      store->jobs_blocked = false;
      continue;
    }
    const loom_runtime_snapshot_job_t job = snapshot->job;
    store->job_running = true;
    iree_slim_mutex_unlock(&store->mutex);
    iree_status_t status = iree_ok_status();
    uint8_t* data = NULL;
    if (run && job == LOOM_RUNTIME_SNAPSHOT_JOB_WRITE) {
      status = loom_runtime_snapshot_write_file(store, snapshot);
      while (iree_status_code(status) == IREE_STATUS_RESOURCE_EXHAUSTED) {
        iree_slim_mutex_lock(&store->mutex);
        const bool freed =
            loom_runtime_snapshot_store_lose_oldest(store, snapshot);
        iree_slim_mutex_unlock(&store->mutex);
        if (!freed) {
          break;
        }
        iree_status_free(status);
        status = loom_runtime_snapshot_write_file(store, snapshot);
      }
    } else if (run) {
      status = loom_runtime_snapshot_read_file(store, snapshot, &data);
    }
    iree_slim_mutex_lock(&store->mutex);
    if (job == LOOM_RUNTIME_SNAPSHOT_JOB_WRITE) {
      if (run) {
        loom_runtime_snapshot_finish_write(store, snapshot, status);
      } else if (snapshot->store == store) {
        loom_runtime_snapshot_keep(store, snapshot);
      }
    } else if (run) {
      loom_runtime_snapshot_finish_read(store, snapshot, status, data);
    }
    snapshot->job = LOOM_RUNTIME_SNAPSHOT_JOB_NONE;
    const uint64_t held = store->stats.host_bytes;
    iree_slim_mutex_unlock(&store->mutex);
    loom_runtime_snapshot_unref(snapshot);
    iree_slim_mutex_lock(&store->mutex);
    if ((run || store->stats.host_bytes < held) && store->observer.wake) {
      store->observer.wake(store->observer.user_data);
    }
    store->job_running = false;
    iree_notification_post(&store->notification, IREE_ALL_WAITERS);
  }
  iree_slim_mutex_unlock(&store->mutex);
  return 0;
}

// The caller's reference is dropped under the lock of the store charged for
// the payload, so a load never sees a charge whose payload nothing holds, and
// a charge never returns while queued jobs or transfers still hold the bytes.
void loom_runtime_snapshot_release(loom_runtime_snapshot_t* snapshot) {
  if (!snapshot) {
    return;
  }
  loom_runtime_snapshot_store_t* store = snapshot->store;
  loom_runtime_snapshot_store_t* charged = snapshot->charged;
  if (store) {
    iree_slim_mutex_lock(&store->mutex);
    loom_runtime_snapshot_store_unlink(store, snapshot);
    if (loom_runtime_snapshot_in_ram(snapshot)) {
      store->stats.ram_bytes -= snapshot->length;
      --store->stats.ram_count;
    } else if (!snapshot->lost) {
      store->stats.disk_bytes -= snapshot->length;
      --store->stats.disk_count;
      if (!snapshot->data && !snapshot->persistent) {
        loom_runtime_snapshot_remove_file(store, snapshot);
      }
    }
    loom_runtime_snapshot_set_spilling(store, snapshot, false);
    snapshot->store = NULL;
    charged = snapshot->charged;
    if (charged != store) {
      iree_slim_mutex_unlock(&store->mutex);
    }
  }
  if (!charged) {
    loom_runtime_snapshot_unref(snapshot);
    return;
  }
  if (charged != store) {
    iree_slim_mutex_lock(&charged->mutex);
  }
  const bool last = iree_atomic_ref_count_dec(&snapshot->ref_count) == 1;
  if (last) {
    loom_runtime_snapshot_free_payload(snapshot);
  } else {
    snapshot->previous = NULL;
    snapshot->next = charged->released;
    if (charged->released) {
      charged->released->previous = snapshot;
    }
    charged->released = snapshot;
  }
  iree_slim_mutex_unlock(&charged->mutex);
  if (last) {
    loom_runtime_snapshot_free(snapshot);
  }
}

void loom_runtime_snapshot_set_live(loom_runtime_snapshot_t* snapshot,
                                    bool live) {
  loom_runtime_snapshot_store_t* store = snapshot->store;
  if (store) {
    iree_slim_mutex_lock(&store->mutex);
  }
  snapshot->live = live;
  if (store) {
    iree_slim_mutex_unlock(&store->mutex);
  }
}

iree_status_t loom_runtime_snapshot_set_tag(loom_runtime_snapshot_t* snapshot,
                                            iree_const_byte_span_t tag) {
  if (snapshot->store) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "a parked snapshot's tag cannot change");
  }
  uint8_t* copy = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      snapshot->host_allocator, tag.data_length ? tag.data_length : 1,
      (void**)&copy));
  memcpy(copy, tag.data, tag.data_length);
  iree_allocator_free(snapshot->host_allocator, snapshot->tag);
  snapshot->tag = copy;
  snapshot->tag_length = tag.data_length;
  return iree_ok_status();
}

iree_const_byte_span_t loom_runtime_snapshot_tag(
    const loom_runtime_snapshot_t* snapshot) {
  return iree_make_const_byte_span(snapshot->tag, snapshot->tag_length);
}

iree_status_t loom_runtime_snapshot_persist(loom_runtime_snapshot_t* snapshot) {
  loom_runtime_snapshot_store_t* store = snapshot->store;
  if (!store || !snapshot->tag_length) {
    return iree_ok_status();
  }
  loom_runtime_snapshot_store_flush(store);
  iree_slim_mutex_lock(&store->mutex);
  iree_status_t status = iree_ok_status();
  if (snapshot->lost) {
    status = loom_runtime_snapshot_lost_status();
  } else if (snapshot->data) {
    const bool in_ram = loom_runtime_snapshot_in_ram(snapshot);
    if (!loom_runtime_snapshot_store_make_disk_room(
            store, in_ram ? snapshot->length : 0, snapshot)) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "parked K/V of %" PRIhsz
                                " bytes exceeds the disk budget",
                                snapshot->length);
    } else {
      snapshot->generation = ++store->next_generation;
      status = loom_runtime_snapshot_write_file(store, snapshot);
      while (iree_status_code(status) == IREE_STATUS_RESOURCE_EXHAUSTED &&
             loom_runtime_snapshot_store_lose_oldest(store, snapshot)) {
        iree_status_free(status);
        status = loom_runtime_snapshot_write_file(store, snapshot);
      }
    }
    if (iree_status_is_ok(status)) {
      if (in_ram) {
        loom_runtime_snapshot_store_move(store, snapshot, true);
      }
      loom_runtime_snapshot_set_spilling(store, snapshot, false);
      loom_runtime_snapshot_free_payload(snapshot);
    }
  }
  snapshot->persistent = iree_status_is_ok(status);
  iree_slim_mutex_unlock(&store->mutex);
  return status;
}

typedef struct loom_runtime_snapshot_index_t {
  loom_runtime_snapshot_store_t* store;
  loom_runtime_snapshot_t** values;
  iree_host_size_t count;
  iree_host_size_t capacity;
} loom_runtime_snapshot_index_t;

static iree_status_t loom_runtime_snapshot_index_file(void* user_data,
                                                      const char* path,
                                                      uint64_t generation) {
  loom_runtime_snapshot_index_t* index = user_data;
  loom_runtime_snapshot_store_t* store = index->store;
  loom_runtime_spill_file_info_t info;
  iree_status_t status =
      loom_runtime_spill_file_read_info(path, store->host_allocator, &info);
  if (!iree_status_is_ok(status) || info.identity != store->identity ||
      info.generation != generation || !info.tag_length) {
    iree_status_ignore(status);
    iree_allocator_free(store->host_allocator, info.tag);
    return loom_runtime_spill_file_remove(path);
  }
  loom_runtime_snapshot_t* snapshot = NULL;
  status = iree_allocator_malloc(store->host_allocator, sizeof(*snapshot),
                                 (void**)&snapshot);
  if (iree_status_is_ok(status) && index->count == index->capacity) {
    index->capacity = iree_max(16, 2 * index->capacity);
    status = iree_allocator_realloc_array(store->host_allocator,
                                          index->capacity,
                                          sizeof(*index->values),
                                          (void**)&index->values);
  }
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(store->host_allocator, snapshot);
    iree_allocator_free(store->host_allocator, info.tag);
    return status;
  }
  iree_atomic_ref_count_init(&snapshot->ref_count);
  snapshot->host_allocator = store->host_allocator;
  snapshot->length = (iree_host_size_t)info.length;
  snapshot->generation = generation;
  snapshot->tag = info.tag;
  snapshot->tag_length = info.tag_length;
  snapshot->persistent = true;
  index->values[index->count++] = snapshot;
  return iree_ok_status();
}

static int loom_runtime_snapshot_compare_generation(const void* lhs,
                                                    const void* rhs) {
  const uint64_t a = (*(const loom_runtime_snapshot_t* const*)lhs)->generation;
  const uint64_t b = (*(const loom_runtime_snapshot_t* const*)rhs)->generation;
  return a < b ? -1 : a > b;
}

static iree_status_t loom_runtime_snapshot_store_index(
    loom_runtime_snapshot_store_t* store) {
  loom_runtime_snapshot_index_t index = {.store = store};
  iree_status_t status = loom_runtime_spill_directory_index(
      store->directory, store->prefix, store->shard,
      loom_runtime_snapshot_index_file, &index);
  if (index.count) {
    qsort(index.values, index.count, sizeof(*index.values),
          loom_runtime_snapshot_compare_generation);
  }
  loom_runtime_snapshot_t** tail = &store->recovered;
  for (iree_host_size_t i = 0; i < index.count; ++i) {
    loom_runtime_snapshot_t* snapshot = index.values[i];
    snapshot->store = store;
    loom_runtime_snapshot_store_link_newest(store, snapshot);
    store->stats.disk_bytes += snapshot->length;
    ++store->stats.disk_count;
    store->next_generation =
        iree_max(store->next_generation, snapshot->generation);
    *tail = snapshot;
    tail = &snapshot->recovered_next;
  }
  iree_allocator_free(store->host_allocator, index.values);
  return status;
}

loom_runtime_snapshot_t* loom_runtime_snapshot_store_recover(
    loom_runtime_snapshot_store_t* store) {
  iree_slim_mutex_lock(&store->mutex);
  loom_runtime_snapshot_t* snapshot = store->recovered;
  if (snapshot) {
    store->recovered = snapshot->recovered_next;
    snapshot->recovered_next = NULL;
    snapshot->persistent = false;
  }
  iree_slim_mutex_unlock(&store->mutex);
  return snapshot;
}

iree_status_t loom_runtime_snapshot_store_create(
    const loom_runtime_snapshot_store_options_t* options,
    iree_allocator_t host_allocator,
    loom_runtime_snapshot_store_t** out_store) {
  *out_store = NULL;
  IREE_RETURN_IF_ERROR(
      loom_runtime_spill_directory_validate(options->directory));
  IREE_RETURN_IF_ERROR(loom_runtime_spill_prefix_validate(options->prefix));
  int lock = -1;
  IREE_RETURN_IF_ERROR(loom_runtime_spill_directory_lock(
      options->directory, options->prefix, options->shard, &lock));
  loom_runtime_snapshot_store_t* store = NULL;
  iree_status_t status = iree_allocator_malloc(
      host_allocator,
      sizeof(*store) + options->directory.size + options->prefix.size,
      (void**)&store);
  if (!iree_status_is_ok(status)) {
    loom_runtime_spill_directory_unlock(lock);
    return status;
  }
  store->host_allocator = host_allocator;
  store->lock = lock;
  iree_slim_mutex_initialize(&store->mutex);
  iree_notification_initialize(&store->notification);
  char* strings = (char*)(store + 1);
  memcpy(strings, options->directory.data, options->directory.size);
  store->directory = iree_make_string_view(strings, options->directory.size);
  strings += options->directory.size;
  memcpy(strings, options->prefix.data, options->prefix.size);
  store->prefix = iree_make_string_view(strings, options->prefix.size);
  store->shard = options->shard;
  store->identity = options->identity;
  store->stats.ram_budget_bytes = options->ram_budget_bytes;
  store->stats.disk_budget_bytes = options->disk_budget_bytes;
  store->stats.host_memory_bytes = options->host_memory_bytes;
  status = loom_runtime_snapshot_store_index(store);
  if (iree_status_is_ok(status)) {
    iree_slim_mutex_lock(&store->mutex);
    loom_runtime_snapshot_store_make_disk_room(store, 0, NULL);
    iree_slim_mutex_unlock(&store->mutex);
    iree_thread_create_params_t params;
    memset(&params, 0, sizeof(params));
    params.name = IREE_SV("loom-spill");
    status = iree_thread_create(loom_runtime_snapshot_store_main, store, params,
                                host_allocator, &store->thread);
  }
  if (!iree_status_is_ok(status)) {
    store->thread = NULL;
    loom_runtime_snapshot_store_destroy(store);
    return status;
  }
  *out_store = store;
  return iree_ok_status();
}

void loom_runtime_snapshot_store_destroy(loom_runtime_snapshot_store_t* store) {
  if (!store) {
    return;
  }
  iree_slim_mutex_lock(&store->mutex);
  store->stopping = true;
  store->observer = (loom_runtime_wake_callback_t){0};
  iree_notification_post(&store->notification, IREE_ALL_WAITERS);
  iree_slim_mutex_unlock(&store->mutex);
  iree_thread_release(store->thread);
  while (store->oldest) {
    loom_runtime_snapshot_t* snapshot = store->oldest;
    if (!snapshot->data && !snapshot->persistent && !snapshot->lost) {
      loom_runtime_snapshot_remove_file(store, snapshot);
    }
    loom_runtime_snapshot_store_unlink(store, snapshot);
    snapshot->store = NULL;
    snapshot->charged = NULL;
  }
  iree_slim_mutex_lock(&store->mutex);
  while (store->released) {
    loom_runtime_snapshot_t* snapshot = store->released;
    store->released = snapshot->next;
    snapshot->previous = NULL;
    snapshot->next = NULL;
    snapshot->charged = NULL;
  }
  iree_slim_mutex_unlock(&store->mutex);
  while (store->recovered) {
    loom_runtime_snapshot_t* snapshot = store->recovered;
    store->recovered = snapshot->recovered_next;
    loom_runtime_snapshot_unref(snapshot);
  }
  loom_runtime_spill_directory_unlock(store->lock);
  iree_notification_deinitialize(&store->notification);
  iree_slim_mutex_deinitialize(&store->mutex);
  iree_allocator_free(store->host_allocator, store);
}

loom_runtime_snapshot_store_stats_t loom_runtime_snapshot_store_stats(
    loom_runtime_snapshot_store_t* store) {
  iree_slim_mutex_lock(&store->mutex);
  loom_runtime_snapshot_store_stats_t stats = store->stats;
  stats.write_bytes = store->writing_bytes;
  iree_slim_mutex_unlock(&store->mutex);
  return stats;
}

void loom_runtime_snapshot_store_set_observer(
    loom_runtime_snapshot_store_t* store,
    loom_runtime_wake_callback_t observer) {
  iree_slim_mutex_lock(&store->mutex);
  store->observer = observer;
  iree_slim_mutex_unlock(&store->mutex);
}

void loom_runtime_snapshot_store_flush(loom_runtime_snapshot_store_t* store) {
  iree_slim_mutex_lock(&store->mutex);
  while ((store->jobs_head && !store->jobs_blocked) || store->job_running) {
    loom_runtime_snapshot_store_wait(store);
  }
  iree_slim_mutex_unlock(&store->mutex);
}
