// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/checkpoint.h"

struct loom_serve_speech_checkpoint_t {
  // Older range in the service's LRU, including pinned ranges.
  loom_serve_speech_checkpoint_t* previous;
  // More recently borrowed range.
  loom_serve_speech_checkpoint_t* next;
  // Next detached range awaiting native trim.
  loom_serve_speech_checkpoint_t* next_retired;
  // Weak registration pointer cleared before either owner can be destroyed.
  loom_serve_speech_checkpoint_t** registration;
  // Exclusive address lease, independent of other voice mappings.
  loom_runtime_virtual_buffer_t* buffer;
  // This entry's share of the common pool ledger.
  loom_runtime_storage_statistics_t statistics;
  // Borrowers protecting the mapping through device retirement.
  iree_host_size_t pins;
  // Contents became reusable at a writer's successful completion.
  bool ready;
};

static void loom_serve_speech_checkpoint_unlink(
    loom_serve_speech_checkpoint_cache_t* cache,
    loom_serve_speech_checkpoint_t* entry) {
  if (entry->previous) {
    entry->previous->next = entry->next;
  } else {
    cache->oldest = entry->next;
  }
  if (entry->next) {
    entry->next->previous = entry->previous;
  } else {
    cache->newest = entry->previous;
  }
}

static void loom_serve_speech_checkpoint_append(
    loom_serve_speech_checkpoint_cache_t* cache,
    loom_serve_speech_checkpoint_t* entry) {
  entry->previous = cache->newest;
  entry->next = NULL;
  if (cache->newest) {
    cache->newest->next = entry;
  } else {
    cache->oldest = entry;
  }
  cache->newest = entry;
}

static void loom_serve_speech_checkpoint_queue(
    loom_serve_speech_checkpoint_cache_t* cache,
    loom_serve_speech_checkpoint_t* entry) {
  entry->next_retired = cache->retired;
  cache->retired = entry;
  if (cache->observer.wake) {
    cache->observer.wake(cache->observer.user_data);
  }
}

void loom_serve_speech_checkpoint_forget(
    loom_serve_speech_checkpoint_cache_t* cache,
    loom_serve_speech_checkpoint_t* entry) {
  if (entry && entry->registration) {
    *entry->registration = NULL;
    entry->registration = NULL;
    if (!entry->pins) {
      loom_serve_speech_checkpoint_queue(cache, entry);
    }
  }
}

static bool loom_serve_speech_checkpoint_evict(void* self) {
  loom_serve_speech_checkpoint_cache_t* cache = self;
  for (loom_serve_speech_checkpoint_t* entry = cache->oldest; entry;
       entry = entry->next) {
    if (!entry->pins && entry->registration) {
      loom_serve_speech_checkpoint_forget(cache, entry);
      return true;
    }
  }
  return false;
}

iree_status_t loom_serve_speech_checkpoint_acquire(
    loom_serve_speech_checkpoint_cache_t* cache, iree_device_size_t bytes,
    loom_serve_speech_checkpoint_t** registration,
    loom_serve_speech_checkpoint_t** out_lease,
    loom_serve_speech_checkpoint_access_t* out_access) {
  *out_lease = NULL;
  *out_access = LOOM_SERVE_SPEECH_CHECKPOINT_UNCACHED;
  if (!bytes || !cache->arena) {
    return iree_ok_status();
  }
  loom_serve_speech_checkpoint_t* entry = *registration;
  if (entry) {
    // Another request can reconstruct from the canonical speaker while the
    // first writer is in flight.
    if (entry->ready) {
      ++entry->pins;
      if (entry != cache->newest) {
        loom_serve_speech_checkpoint_unlink(cache, entry);
        loom_serve_speech_checkpoint_append(cache, entry);
      }
      *out_lease = entry;
      *out_access = LOOM_SERVE_SPEECH_CHECKPOINT_RESTORE;
    }
    return iree_ok_status();
  }
  if (bytes > loom_runtime_memory_pool_limit(cache->pool)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(cache->host_allocator,
                                             sizeof(*entry), (void**)&entry));
  iree_status_t status = loom_runtime_virtual_buffer_try_allocate_in_arena(
      cache->arena, bytes, 1, &entry->statistics, &entry->buffer);
  if (!iree_status_is_ok(status) || !entry->buffer) {
    // Several admissions can miss the same full address interval while the
    // first trim is still in flight. Retire one idle entry at a time.
    if (iree_status_is_ok(status) &&
        !loom_serve_speech_checkpoint_is_pending(cache)) {
      loom_serve_speech_checkpoint_evict(cache);
    }
    iree_allocator_free(cache->host_allocator, entry);
    return status;
  }
  entry->registration = registration;
  entry->pins = 1;
  loom_serve_speech_checkpoint_append(cache, entry);
  *registration = *out_lease = entry;
  *out_access = LOOM_SERVE_SPEECH_CHECKPOINT_SAVE;
  return iree_ok_status();
}

loom_runtime_virtual_buffer_t* loom_serve_speech_checkpoint_buffer(
    loom_serve_speech_checkpoint_t* entry) {
  return entry ? entry->buffer : NULL;
}

uint64_t loom_serve_speech_checkpoint_offset(
    loom_serve_speech_checkpoint_t* entry) {
  return entry ? iree_hal_buffer_virtual_view(
                     loom_runtime_virtual_buffer_handle(entry->buffer))
                     .byte_offset
               : 0;
}

void loom_serve_speech_checkpoint_release(
    loom_serve_speech_checkpoint_cache_t* cache,
    loom_serve_speech_checkpoint_t* entry, bool published) {
  if (!entry) {
    return;
  }
  if (!entry->ready) {
    if (published) {
      entry->ready = true;
    } else {
      loom_serve_speech_checkpoint_forget(cache, entry);
    }
  }
  --entry->pins;
  if (!entry->pins && !entry->registration) {
    loom_serve_speech_checkpoint_queue(cache, entry);
  }
}

bool loom_serve_speech_checkpoint_is_pending(
    loom_serve_speech_checkpoint_cache_t* cache) {
  return cache->retired || cache->trimming;
}

static bool loom_serve_speech_checkpoint_reclaim_pending(void* self) {
  return loom_serve_speech_checkpoint_is_pending(self);
}

static iree_status_t loom_serve_speech_checkpoint_forecast(
    void* self, const loom_runtime_residency_forecast_t* request,
    loom_runtime_residency_projection_t* out_projection) {
  loom_serve_speech_checkpoint_cache_t* cache = self;
  *out_projection = (loom_runtime_residency_projection_t){0};
  if (request) {
    IREE_RETURN_IF_ERROR(request->query(request->self, out_projection));
  }
  for (loom_serve_speech_checkpoint_t* entry = cache->oldest; entry;
       entry = entry->next) {
    if (!entry->pins) {
      out_projection->resident_bytes +=
          entry->statistics.committed_bytes + entry->statistics.pending_bytes;
    }
  }
  return iree_ok_status();
}

loom_runtime_residency_reclaimer_t loom_serve_speech_checkpoint_reclaimer(
    loom_serve_speech_checkpoint_cache_t* cache) {
  return (loom_runtime_residency_reclaimer_t){
      .self = cache,
      .request = loom_serve_speech_checkpoint_evict,
      .is_pending = loom_serve_speech_checkpoint_reclaim_pending,
      .forecast = loom_serve_speech_checkpoint_forecast};
}

void loom_serve_speech_checkpoint_set_observer(
    loom_serve_speech_checkpoint_cache_t* cache,
    loom_runtime_wake_callback_t observer) {
  cache->observer = observer;
  if (cache->residency) {
    loom_runtime_residency_set_reclaimer(
        cache->residency, observer.wake
                              ? loom_serve_speech_checkpoint_reclaimer(cache)
                              : (loom_runtime_residency_reclaimer_t){0});
  }
  loom_runtime_memory_operation_set_observer(cache->operation, observer.wake,
                                             observer.user_data);
}

static iree_status_t loom_serve_speech_checkpoint_free(
    loom_serve_speech_checkpoint_cache_t* cache,
    loom_serve_speech_checkpoint_t* entry) {
  IREE_RETURN_IF_ERROR(loom_runtime_virtual_buffer_free(entry->buffer));
  if (entry->registration) {
    *entry->registration = NULL;
  }
  loom_serve_speech_checkpoint_unlink(cache, entry);
  iree_allocator_free(cache->host_allocator, entry);
  return iree_ok_status();
}

iree_status_t loom_serve_speech_checkpoint_advance(
    loom_serve_speech_checkpoint_cache_t* cache, bool* progress) {
  if (!cache->trimming && cache->retired) {
    loom_serve_speech_checkpoint_t* entry = cache->retired;
    const loom_runtime_memory_range_t range = {
        .buffer = entry->buffer,
        .length = iree_hal_buffer_byte_length(
            loom_runtime_virtual_buffer_handle(entry->buffer))};
    IREE_RETURN_IF_ERROR(loom_runtime_memory_pool_trim_async(
        cache->pool, 1, &range, NULL, 0, &cache->operation));
    cache->retired = entry->next_retired;
    cache->trimming = entry;
    loom_runtime_memory_operation_set_observer(
        cache->operation, cache->observer.wake, cache->observer.user_data);
    *progress = true;
  }
  if (cache->trimming &&
      loom_runtime_memory_operation_is_complete(cache->operation)) {
    IREE_RETURN_IF_ERROR(
        loom_runtime_memory_operation_query_status(cache->operation));
    loom_runtime_memory_operation_free(cache->operation);
    cache->operation = NULL;
    IREE_RETURN_IF_ERROR(
        loom_serve_speech_checkpoint_free(cache, cache->trimming));
    cache->trimming = NULL;
    *progress = true;
  }
  return iree_ok_status();
}

iree_status_t loom_serve_speech_checkpoint_clear(
    loom_serve_speech_checkpoint_cache_t* cache) {
  loom_runtime_memory_operation_free(cache->operation);
  cache->operation = NULL;
  cache->retired = cache->trimming = NULL;
  iree_status_t status = iree_ok_status();
  while (cache->oldest && iree_status_is_ok(status)) {
    status = loom_serve_speech_checkpoint_free(cache, cache->oldest);
  }
  return status;
}
