// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/parameter/residency.h"

#include "iree/base/threading/mutex.h"
#include "loom/runtime/storage/virtual_pool.h"

typedef struct loom_runtime_residency_entry_t loom_runtime_residency_entry_t;

struct loom_runtime_residency_cache_t {
  // Allocation policy for the cache metadata.
  iree_allocator_t host_allocator;
  // Borrowed physical budget; NULL for explicitly fixed allocations.
  loom_runtime_memory_pool_t* pool;
  // Borrowed logical workspace sharing pool, or NULL without shared backing.
  loom_runtime_workspace_t* workspace;
  // Borrowed permanent virtual source, distinct from reclaimable model history.
  // NULL when permanent allocations do not share this physical budget.
  iree_hal_pool_t* permanent_source;
  // Serializes credit returns and activation wakes with observer detachment.
  iree_slim_mutex_t observer_mutex;
  // Accepted output bounds, including independent downstream queue captures.
  uint64_t output_bytes;
  // Subset retained by unadmitted work. Only the serialized owner changes
  // holds, and every hold borrows a live view.
  uint64_t held_output_bytes;
  // Nonblocking capacity-progress wake, protected by observer_mutex.
  loom_runtime_wake_callback_t observer;
  // Least recently used model history owner, independent of shared weights.
  loom_runtime_residency_t* oldest;
  // Most recently used model history owner.
  loom_runtime_residency_t* newest;
  // Physical groups, each counted once regardless of borrowing residencies.
  struct {
    // Least recently used group, including inactive and pinned entries.
    loom_runtime_residency_group_t* oldest;
    // Most recently used group.
    loom_runtime_residency_group_t* newest;
  } groups;
  // Physical groups with release interest awaiting owner collection.
  iree_host_size_t releasing_count;
  // Accepted staging deallocations whose credit still awaits completion.
  loom_runtime_residency_group_t* activating;
  // Explicit new-work interests after a physical weight-capacity denial.
  struct {
    // Oldest waiting service, retried by the shared host owner.
    loom_runtime_residency_t* first;
    // Newest waiting service.
    loom_runtime_residency_t* last;
    // One-shot request for the next consumer release during cold placement.
    bool wake_storage;
  } admission;
};

struct loom_runtime_residency_output_t {
  // One producer obligation plus one published output-view obligation.
  iree_atomic_ref_count_t ref_count;
  // Borrowed device admission owner, outliving every external consumer.
  loom_runtime_residency_cache_t* cache;
  // Accepted source output bound, not allocator-reported availability.
  uint64_t bytes;
  // Pending consumers sharing this one physical output.
  iree_host_size_t hold_count;
};

struct loom_runtime_residency_group_t {
  // Allocator owning this registration and its copied plan pointers.
  iree_allocator_t host_allocator;
  // Borrowed physical policy owner, outliving this group.
  loom_runtime_residency_cache_t* cache;
  // Previous physical group in least-to-most-recent order.
  loom_runtime_residency_group_t* previous;
  // Next physical group in least-to-most-recent order.
  loom_runtime_residency_group_t* next;
  // Residencies with accepted consumers, counted once per nested pin chain.
  iree_host_size_t pin_count;
  // Residencies requesting persistent retention, independent of consumers.
  iree_host_size_t retention_count;
  // Readiness identity, advanced on eviction before subsequent reactivation.
  uint64_t generation;
  // Every plan has submitted its immutable loading/preparation work.
  bool active;
  // Logical release interest retained until owner collection.
  bool releasing;
  // Bank owner's persistent retention, independent of borrowing residencies.
  bool pinned;
  // Last final consumer release or explicit unpin, not observation time.
  iree_time_t idle_since;
  // Number of exclusive borrowed plans in the trailing array.
  iree_host_size_t weight_count;
  // Staging reservations still charged after the most recent collection.
  iree_host_size_t staging_count;
  // Total fixed host root bytes shared across the group's borrowers.
  uint64_t host_bytes;
  // Working-set memberships whose aggregate staging bound includes this group.
  loom_runtime_residency_entry_t* borrowers;
  // Previous pending-list link, or NULL without accepted staging work.
  loom_runtime_residency_group_t** activation_previous;
  // Next group with accepted staging awaiting owner collection.
  loom_runtime_residency_group_t* activation_next;
  // Plans whose backing is activated and evicted together.
  loom_runtime_weights_t* weights[];
};

struct loom_runtime_residency_entry_t {
  // Borrowed immutable resource group, outliving this working set.
  loom_runtime_residency_group_t* group;
  // Group generation whose readiness was imported into this execution.
  uint64_t generation;
  // Borrowing invocation whose aggregate changes with group activation.
  loom_runtime_residency_t* residency;
  // Previous borrower-list link, including the group's head.
  loom_runtime_residency_entry_t** previous;
  // Next working set borrowing the same immutable group.
  loom_runtime_residency_entry_t* next;
};

struct loom_runtime_residency_t {
  // Allocation policy for the registration and copied working-set entries.
  iree_allocator_t host_allocator;
  // Borrowed cache outliving this registration.
  loom_runtime_residency_cache_t* cache;
  // Borrowed model frontiers for cold error retirement, never other models.
  loom_runtime_execution_t* execution;
  // Previous registration in least-to-most-recent order.
  loom_runtime_residency_t* previous;
  // Next registration in least-to-most-recent order.
  loom_runtime_residency_t* next;
  // Accepted invocation pins, independent of persistent weight retention.
  iree_host_size_t pin_count;
  // Persistent weight-only retention, independent of accepted operation pins.
  bool pinned;
  // Prepared peak for commands and their simultaneously live buffers.
  uint64_t invocation_bytes;
  // Reservation for the shared packet gathered before the commands run.
  uint64_t input_bytes;
  // Immutable parameters and cold staging pages for source forecasts.
  uint64_t cold_footprint;
  // Overlapping cold/in-flight staging reservations across borrowed groups.
  uint64_t activation_bytes;
  // Prepared escaping output bound for the next invocation.
  uint64_t output_bytes;
  // Producer obligation for the accepted output, independent after publication.
  loom_runtime_residency_output_t* output;
  // Last acquisition submitted all imports; groups may since be evicted.
  bool active;
  // Borrowed model idle-cache owner, independent of parameter pins.
  loom_runtime_residency_reclaimer_t reclaimer;
  // Independent of LRU membership and all already-accepted execution pins.
  struct {
    // Older interest, or NULL at the head/not queued.
    loom_runtime_residency_t* previous;
    // Newer interest, or NULL at the tail/not queued.
    loom_runtime_residency_t* next;
    // Number of distinct wait episodes, independent of repeated admission
    // polls.
    uint64_t count;
    // Accumulated completed waits, including withdrawals, in nanoseconds.
    uint64_t duration_ns;
    // Monotonic start of the current wait; meaningful only while queued.
    iree_time_t start_time;
  } admission;
  // Number of distinct physical groups in the trailing working set.
  iree_host_size_t group_count;
  // Shared immutable groups acquired together by each invocation/cohort.
  loom_runtime_residency_entry_t entries[];
};

void loom_runtime_residency_cache_set_observer(
    loom_runtime_residency_cache_t* cache,
    loom_runtime_wake_callback_t observer) {
  iree_slim_mutex_lock(&cache->observer_mutex);
  cache->observer = observer;
  iree_slim_mutex_unlock(&cache->observer_mutex);
}

static void loom_runtime_residency_cache_wake(void* user_data) {
  loom_runtime_residency_cache_t* cache = user_data;
  iree_slim_mutex_lock(&cache->observer_mutex);
  if (cache->observer.wake) {
    cache->observer.wake(cache->observer.user_data);
  }
  iree_slim_mutex_unlock(&cache->observer_mutex);
}

static uint64_t loom_runtime_residency_live_output_bytes(
    loom_runtime_residency_cache_t* cache) {
  iree_slim_mutex_lock(&cache->observer_mutex);
  const uint64_t bytes = cache->output_bytes;
  iree_slim_mutex_unlock(&cache->observer_mutex);
  return bytes;
}

bool loom_runtime_residency_cache_is_pending(
    loom_runtime_residency_cache_t* cache) {
  return loom_runtime_residency_live_output_bytes(cache) != 0;
}

static void loom_runtime_residency_output_release(
    loom_runtime_residency_output_t* output) {
  if (output && iree_atomic_ref_count_dec(&output->ref_count) == 1) {
    loom_runtime_residency_cache_t* cache = output->cache;
    const uint64_t bytes = output->bytes;
    iree_allocator_free(cache->host_allocator, output);
    iree_slim_mutex_lock(&cache->observer_mutex);
    cache->output_bytes -= bytes;
    if (cache->observer.wake) {
      cache->observer.wake(cache->observer.user_data);
    }
    iree_slim_mutex_unlock(&cache->observer_mutex);
  }
}

static void loom_runtime_residency_output_retired(void* user_data,
                                                  iree_hal_buffer_t* buffer) {
  loom_runtime_residency_output_release(user_data);
}

iree_status_t loom_runtime_residency_track_output(
    loom_runtime_residency_t* residency, iree_hal_buffer_t* buffer,
    iree_hal_buffer_t** out_view,
    loom_runtime_residency_output_t** out_credit) {
  *out_credit = NULL;
  if (!residency || !residency->output) {
    iree_hal_buffer_retain(buffer);
    *out_view = buffer;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_hal_subspan_buffer_create_with_callback(
      buffer, iree_hal_buffer_byte_offset(buffer),
      iree_hal_buffer_byte_length(buffer),
      (iree_hal_buffer_release_callback_t){
          loom_runtime_residency_output_retired, residency->output},
      residency->host_allocator, out_view));
  iree_atomic_ref_count_inc(&residency->output->ref_count);
  *out_credit = residency->output;
  return iree_ok_status();
}

void loom_runtime_residency_output_hold(
    loom_runtime_residency_output_t* output) {
  if (output && output->hold_count++ == 0) {
    output->cache->held_output_bytes += output->bytes;
  }
}

void loom_runtime_residency_output_unhold(
    loom_runtime_residency_output_t* output) {
  if (!output) {
    return;
  }
  IREE_ASSERT(output->hold_count > 0);
  if (--output->hold_count == 0) {
    output->cache->held_output_bytes -= output->bytes;
  }
}

static bool loom_runtime_residency_is_waiting(
    const loom_runtime_residency_t* residency) {
  return residency->admission.previous ||
         residency->cache->admission.first == residency;
}

loom_runtime_residency_cache_t* loom_runtime_residency_cache(
    const loom_runtime_residency_t* residency) {
  return residency->cache;
}

void loom_runtime_residency_set_pinned(loom_runtime_residency_t* residency,
                                       bool pinned) {
  if (residency->pinned == pinned) {
    return;
  }
  const iree_time_t now = pinned ? 0 : iree_time_now();
  for (iree_host_size_t i = 0; i < residency->group_count; ++i) {
    loom_runtime_residency_group_t* group = residency->entries[i].group;
    if (pinned) {
      ++group->retention_count;
    } else if (!--group->retention_count) {
      group->idle_since = now;
    }
  }
  residency->pinned = pinned;
}

bool loom_runtime_residency_is_pinned(
    const loom_runtime_residency_t* residency) {
  return residency->pin_count || residency->pinned;
}

bool loom_runtime_residency_release_blocked(
    const loom_runtime_residency_t* residency) {
  if (loom_runtime_residency_is_pinned(residency)) {
    return true;
  }
  for (iree_host_size_t i = 0; i < residency->group_count; ++i) {
    const loom_runtime_residency_group_t* group = residency->entries[i].group;
    if (!group->releasing && loom_runtime_residency_group_is_pinned(group)) {
      return true;
    }
  }
  return false;
}

void loom_runtime_residency_group_set_pinned(
    loom_runtime_residency_group_t* group, bool pinned) {
  if (group->pinned != pinned) {
    group->pinned = pinned;
    if (!pinned) {
      group->idle_since = iree_time_now();
    }
  }
}

bool loom_runtime_residency_group_is_pinned(
    const loom_runtime_residency_group_t* group) {
  return group->pinned || group->pin_count || group->retention_count;
}

void loom_runtime_residency_set_reclaimer(
    loom_runtime_residency_t* residency,
    loom_runtime_residency_reclaimer_t reclaimer) {
  residency->reclaimer = reclaimer;
}

bool loom_runtime_residency_cache_is_reclaiming(
    const loom_runtime_residency_cache_t* cache) {
  if (cache->activating || cache->releasing_count ||
      (cache->workspace &&
       loom_runtime_workspace_is_reclaiming(cache->workspace)) ||
      (cache->pool && loom_runtime_memory_pool_is_pending(cache->pool))) {
    return true;
  }
  for (const loom_runtime_residency_t* entry = cache->oldest; entry;
       entry = entry->next) {
    if (entry->reclaimer.is_pending &&
        entry->reclaimer.is_pending(entry->reclaimer.self)) {
      return true;
    }
  }
  return false;
}

loom_runtime_storage_usage_t loom_runtime_residency_group_statistics(
    const loom_runtime_residency_group_t* group) {
  loom_runtime_storage_usage_t total = {0};
  if (!group) {
    return total;
  }
  for (iree_host_size_t i = 0; i < group->weight_count; ++i) {
    const loom_runtime_storage_statistics_t domain =
        loom_runtime_weights_statistics(group->weights[i]);
    total.reserved_bytes += domain.reserved_bytes;
    total.committed_bytes += domain.committed_bytes;
    total.pending_bytes += domain.pending_bytes;
    total.releasing_bytes += domain.releasing_bytes;
    total.released_bytes += domain.released_bytes;
  }
  return total;
}

loom_runtime_parameter_activity_t loom_runtime_residency_group_activity(
    const loom_runtime_residency_group_t* group) {
  loom_runtime_parameter_activity_t total = {0};
  if (!group) {
    return total;
  }
  for (iree_host_size_t i = 0; i < group->weight_count; ++i) {
    const loom_runtime_parameter_activity_t domain =
        loom_runtime_weights_activity(group->weights[i]);
    total.activations += domain.activations;
    total.deactivations += domain.deactivations;
    total.read_bytes += domain.read_bytes;
    total.prepared_bytes += domain.prepared_bytes;
    total.groups += domain.groups;
  }
  return total;
}

loom_runtime_storage_usage_t loom_runtime_residency_statistics(
    const loom_runtime_residency_t* residency) {
  loom_runtime_storage_usage_t total = {0};
  for (iree_host_size_t i = 0; i < residency->group_count; ++i) {
    const loom_runtime_storage_usage_t group =
        loom_runtime_residency_group_statistics(residency->entries[i].group);
    total.reserved_bytes += group.reserved_bytes;
    total.committed_bytes += group.committed_bytes;
    total.pending_bytes += group.pending_bytes;
    total.releasing_bytes += group.releasing_bytes;
    total.released_bytes += group.released_bytes;
  }
  return total;
}

loom_runtime_parameter_activity_t loom_runtime_residency_activity(
    const loom_runtime_residency_t* residency) {
  loom_runtime_parameter_activity_t total = {0};
  for (iree_host_size_t i = 0; i < residency->group_count; ++i) {
    const loom_runtime_parameter_activity_t group =
        loom_runtime_residency_group_activity(residency->entries[i].group);
    total.activations += group.activations;
    total.deactivations += group.deactivations;
    total.read_bytes += group.read_bytes;
    total.prepared_bytes += group.prepared_bytes;
    total.groups += group.groups;
  }
  return total;
}

iree_status_t loom_runtime_residency_query_activation_status(
    const loom_runtime_residency_t* residency) {
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < residency->group_count && iree_status_is_ok(status); ++i) {
    const loom_runtime_residency_group_t* group = residency->entries[i].group;
    for (iree_host_size_t j = 0;
         j < group->weight_count && iree_status_is_ok(status); ++j) {
      status = loom_runtime_weights_query_activation_status(group->weights[j]);
    }
  }
  return status;
}

loom_runtime_residency_snapshot_t loom_runtime_residency_snapshot(
    const loom_runtime_residency_t* residency) {
  const bool waiting = loom_runtime_residency_is_waiting(residency);
  const uint64_t age_ns =
      waiting ? iree_time_now() - residency->admission.start_time : 0;
  bool active = residency->active;
  uint64_t host_bytes = 0;
  for (iree_host_size_t i = 0; i < residency->group_count; ++i) {
    const loom_runtime_residency_entry_t* entry = &residency->entries[i];
    host_bytes += entry->group->host_bytes;
    active &=
        entry->group->active && entry->generation == entry->group->generation;
  }
  return (loom_runtime_residency_snapshot_t){
      .active = active,
      .host_bytes = host_bytes,
      .elastic = residency->cache->pool != NULL,
      .release_blocked = loom_runtime_residency_release_blocked(residency),
      .pin_count = residency->pin_count,
      .admission = {.waiting = waiting,
                    .count = residency->admission.count,
                    .duration_ns = residency->admission.duration_ns + age_ns,
                    .age_ns = age_ns},
      .memory = loom_runtime_residency_statistics(residency),
      .activity = loom_runtime_residency_activity(residency)};
}

static void loom_runtime_residency_unlink(loom_runtime_residency_t* residency) {
  loom_runtime_residency_cache_t* cache = residency->cache;
  if (residency->previous) {
    residency->previous->next = residency->next;
  } else {
    cache->oldest = residency->next;
  }
  if (residency->next) {
    residency->next->previous = residency->previous;
  } else {
    cache->newest = residency->previous;
  }
}

static void loom_runtime_residency_append(loom_runtime_residency_t* residency) {
  loom_runtime_residency_cache_t* cache = residency->cache;
  residency->previous = cache->newest;
  residency->next = NULL;
  if (cache->newest) {
    cache->newest->next = residency;
  } else {
    cache->oldest = residency;
  }
  cache->newest = residency;
}

static void loom_runtime_residency_group_unlink(
    loom_runtime_residency_group_t* group) {
  loom_runtime_residency_cache_t* cache = group->cache;
  if (group->previous) {
    group->previous->next = group->next;
  } else {
    cache->groups.oldest = group->next;
  }
  if (group->next) {
    group->next->previous = group->previous;
  } else {
    cache->groups.newest = group->previous;
  }
}

static void loom_runtime_residency_group_append(
    loom_runtime_residency_group_t* group) {
  loom_runtime_residency_cache_t* cache = group->cache;
  group->previous = cache->groups.newest;
  group->next = NULL;
  if (cache->groups.newest) {
    cache->groups.newest->next = group;
  } else {
    cache->groups.oldest = group;
  }
  cache->groups.newest = group;
}

// Independent loaders stage concurrently. Pack their immutable reservations
// in the same group and plan order as activation. A warm group contributes
// only staging whose deallocation has not completed.
static uint64_t loom_runtime_residency_prepend_staging(
    const loom_runtime_residency_group_t* group, bool cold, uint64_t suffix) {
  cold |= !group->active;
  if (cold || group->staging_count) {
    for (iree_host_size_t i = group->weight_count; i; --i) {
      const uint64_t bytes =
          loom_runtime_weights_staging_bytes(group->weights[i - 1], cold);
      suffix = loom_runtime_workspace_prepend(group->cache->workspace, bytes,
                                              suffix);
    }
  }
  return suffix;
}

static void loom_runtime_residency_refresh_staging(
    loom_runtime_residency_t* residency) {
  uint64_t bytes = 0;
  for (iree_host_size_t i = residency->group_count; i; --i) {
    bytes = loom_runtime_residency_prepend_staging(
        residency->entries[i - 1].group, /*cold=*/false, bytes);
  }
  residency->activation_bytes = bytes;
}

static void loom_runtime_residency_group_refresh_staging(
    loom_runtime_residency_group_t* group) {
  for (loom_runtime_residency_entry_t* entry = group->borrowers; entry;
       entry = entry->next) {
    loom_runtime_residency_refresh_staging(entry->residency);
  }
}

static void loom_runtime_residency_group_unlink_activation(
    loom_runtime_residency_group_t* group) {
  if (group->activation_previous) {
    *group->activation_previous = group->activation_next;
    if (group->activation_next) {
      group->activation_next->activation_previous = group->activation_previous;
    }
    group->activation_previous = NULL;
    group->activation_next = NULL;
  }
}

iree_status_t loom_runtime_residency_group_deactivate(
    loom_runtime_residency_group_t* group, bool* out_complete) {
  *out_complete = false;
  if (group->active) {
    loom_runtime_residency_group_unlink_activation(group);
    group->active = false;
    group->staging_count = 0;
    loom_runtime_residency_group_refresh_staging(group);
    ++group->generation;
  }
  if (!group->releasing) {
    ++group->cache->releasing_count;
    group->releasing = true;
  }
  iree_status_t status = iree_ok_status();
  bool complete = true;
  for (iree_host_size_t i = 0;
       i < group->weight_count && iree_status_is_ok(status); ++i) {
    bool weight_complete = false;
    status =
        loom_runtime_weights_deactivate(group->weights[i], &weight_complete);
    complete &= weight_complete;
  }
  if (iree_status_is_ok(status)) {
    if (complete) {
      // A retained host plan may have retired its one-time staging while
      // device releases were pending. It needs no new staging on reload.
      if (group->host_bytes) {
        loom_runtime_residency_group_refresh_staging(group);
      }
      --group->cache->releasing_count;
      group->releasing = false;
    }
    *out_complete = complete;
  }
  return status;
}

iree_status_t loom_runtime_residency_deactivate(
    loom_runtime_residency_t* residency, bool* out_complete) {
  *out_complete = false;
  if (loom_runtime_residency_release_blocked(residency) ||
      !residency->cache->pool) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "deactivation requires unpinned elastic residency");
  }
  iree_status_t status = iree_ok_status();
  bool complete = true;
  for (iree_host_size_t i = 0;
       i < residency->group_count && iree_status_is_ok(status); ++i) {
    bool group_complete = false;
    status = loom_runtime_residency_group_deactivate(
        residency->entries[i].group, &group_complete);
    complete &= group_complete;
  }
  residency->active = false;
  *out_complete = iree_status_is_ok(status) && complete;
  return status;
}

iree_status_t loom_runtime_residency_cache_query_status(
    loom_runtime_residency_cache_t* cache) {
  for (loom_runtime_residency_group_t* group = cache->activating; group;) {
    loom_runtime_residency_group_t* next = group->activation_next;
    iree_host_size_t count = 0;
    bool pending = false;
    for (iree_host_size_t i = 0; i < group->weight_count; ++i) {
      uint64_t weight_bytes = 0;
      pending |= loom_runtime_weights_query_activation_workspace(
          group->weights[i], &weight_bytes);
      count += weight_bytes != 0;
    }
    if (count != group->staging_count) {
      group->staging_count = count;
      loom_runtime_residency_group_refresh_staging(group);
    }
    if (!pending) {
      loom_runtime_residency_group_unlink_activation(group);
    }
    group = next;
  }
  if (!cache->releasing_count) {
    return iree_ok_status();
  }
  iree_status_t status = iree_ok_status();
  for (loom_runtime_residency_group_t* entry = cache->groups.oldest; entry;
       entry = entry->next) {
    if (entry->releasing) {
      bool complete = false;
      status = iree_status_join(
          status, loom_runtime_residency_group_deactivate(entry, &complete));
    }
  }
  return status;
}

static uint64_t loom_runtime_residency_group_live_bytes(
    const loom_runtime_residency_group_t* group) {
  uint64_t bytes = 0;
  for (iree_host_size_t i = 0; i < group->weight_count; ++i) {
    const loom_runtime_storage_usage_t memory =
        loom_runtime_weights_memory_usage(group->weights[i]);
    bytes +=
        memory.committed_bytes + memory.pending_bytes - memory.releasing_bytes;
  }
  return bytes;
}

iree_status_t loom_runtime_residency_cache_trim_idle(
    loom_runtime_residency_cache_t* cache, iree_time_t now,
    iree_duration_t timeout, bool* out_pending) {
  *out_pending = false;
  if (!cache->pool) {
    return iree_ok_status();
  }
  iree_status_t status = iree_ok_status();
  for (loom_runtime_residency_group_t* entry = cache->groups.oldest;
       entry && iree_status_is_ok(status); entry = entry->next) {
    if (!entry->active || !entry->weight_count ||
        loom_runtime_residency_group_is_pinned(entry)) {
      continue;
    }
    if (now - entry->idle_since < timeout) {
      *out_pending = true;
    } else {
      bool complete = false;
      status = loom_runtime_residency_group_deactivate(entry, &complete);
    }
  }
  return status;
}

iree_status_t loom_runtime_residency_cache_trim(
    loom_runtime_residency_cache_t* cache, uint64_t target_bytes) {
  if (!cache->pool) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_runtime_memory_pool_query_status(cache->pool));
  // Release decisions consume the logical owner ledger. A native allocation
  // and its pending mapping are the same bytes; physical statistics cannot be
  // added to pending logical demand without counting that allocation twice.
  const loom_runtime_storage_statistics_t memory =
      loom_runtime_memory_pool_snapshot(cache->pool);
  uint64_t remaining = memory.committed_bytes + memory.pending_bytes -
                       memory.releasing_bytes + memory.abandoned_bytes;
  if (cache->releasing_count) {
    for (loom_runtime_residency_group_t* entry = cache->groups.oldest; entry;
         entry = entry->next) {
      if (entry->releasing) {
        // Release interest also covers activation captures that have not yet
        // allowed native unmapping. This is victim selection, not free credit.
        remaining -= loom_runtime_residency_group_live_bytes(entry);
      }
    }
  }
  // Select before submitting: an inline completion can publish backing changes
  // across several groups, invalidating the accounting epoch being inspected.
  loom_runtime_residency_group_t* last = NULL;
  for (loom_runtime_residency_group_t* entry = cache->groups.oldest;
       entry && remaining > target_bytes; entry = entry->next) {
    if (entry->active && !loom_runtime_residency_group_is_pinned(entry) &&
        !entry->releasing) {
      const uint64_t live_bytes =
          loom_runtime_residency_group_live_bytes(entry);
      if (live_bytes) {
        remaining -= live_bytes;
        last = entry;
      }
    }
  }
  iree_status_t status = iree_ok_status();
  for (loom_runtime_residency_group_t* entry = last ? cache->groups.oldest
                                                    : NULL;
       entry && iree_status_is_ok(status); entry = entry->next) {
    if (entry->active && !loom_runtime_residency_group_is_pinned(entry) &&
        !entry->releasing && loom_runtime_residency_group_live_bytes(entry)) {
      bool complete = false;
      status = loom_runtime_residency_group_deactivate(entry, &complete);
    }
    if (entry == last) {
      break;
    }
  }
  return status;
}

static uint64_t loom_runtime_residency_mutable_bytes(
    const loom_runtime_residency_cache_t* cache, uint64_t parameter_bytes) {
  const loom_runtime_storage_usage_t workspace =
      cache->workspace ? loom_runtime_workspace_memory_usage(cache->workspace)
                       : (loom_runtime_storage_usage_t){0};
  const loom_runtime_storage_usage_t permanent =
      cache->permanent_source ? loom_runtime_virtual_pool_source_memory_usage(
                                    cache->permanent_source)
                              : (loom_runtime_storage_usage_t){0};
  return loom_runtime_memory_pool_live_bytes(cache->pool) - parameter_bytes -
         workspace.committed_bytes - workspace.pending_bytes -
         permanent.committed_bytes - permanent.pending_bytes;
}

// Replace each known owner's actual charge with its necessary state bound.
// Unknown owners remain fully protected; no completion collection may split
// this ledger snapshot. Request demand is included by its producer query.
static iree_status_t loom_runtime_residency_project_state(
    const loom_runtime_residency_cache_t* cache,
    const loom_runtime_residency_t* requester,
    const loom_runtime_residency_forecast_t* request, uint64_t resident_bytes,
    uint64_t* out_minimum_bytes) {
  uint64_t minimum_bytes = 0;
  iree_status_t status = iree_ok_status();
  for (loom_runtime_residency_t* entry = cache->oldest;
       entry && iree_status_is_ok(status); entry = entry->next) {
    const loom_runtime_residency_forecast_t* incoming =
        entry == requester ? request : NULL;
    loom_runtime_residency_projection_t projection = {0};
    if (entry->reclaimer.forecast) {
      status = entry->reclaimer.forecast(entry->reclaimer.self, incoming,
                                         &projection);
    } else if (incoming) {
      status = incoming->query(incoming->self, &projection);
    }
    if (iree_status_is_ok(status)) {
      resident_bytes -= projection.resident_bytes;
      minimum_bytes +=
          iree_min(projection.minimum_bytes, UINT64_MAX - minimum_bytes);
    }
  }
  *out_minimum_bytes =
      minimum_bytes + iree_min(resident_bytes, UINT64_MAX - minimum_bytes);
  return status;
}

static iree_status_t loom_runtime_residency_reclaim(void* user_data,
                                                    uint64_t target_bytes) {
  loom_runtime_residency_cache_t* cache = user_data;
  if (cache->workspace) {
    iree_device_size_t retained = 0;
    IREE_RETURN_IF_ERROR(
        loom_runtime_workspace_trim(cache->workspace, &retained));
    if (loom_runtime_workspace_is_reclaiming(cache->workspace)) {
      // Keep model data while idle workspace is returning. Cold acquisitions
      // progress outside this reclaimer, avoiding recursive physical admission.
      return iree_ok_status();
    }
  }
  // Readiness may collect completions. Classify the resulting owner ledger
  // without further collection: a failed acquisition can lower both aggregate
  // and group charges, and mixing those epochs invents reclaimable history.
  const bool reclaiming = loom_runtime_residency_cache_is_reclaiming(cache);
  const loom_runtime_storage_statistics_t memory =
      loom_runtime_memory_pool_snapshot(cache->pool);
  uint64_t remaining = memory.committed_bytes + memory.pending_bytes -
                       memory.releasing_bytes + memory.abandoned_bytes;
  uint64_t pinned_bytes = memory.abandoned_bytes;
  if (cache->permanent_source) {
    pinned_bytes += loom_runtime_virtual_pool_source_protected_bytes(
        cache->permanent_source);
  }
  if (cache->workspace) {
    pinned_bytes += loom_runtime_workspace_protected_bytes(cache->workspace);
  }
  for (loom_runtime_residency_group_t* entry = cache->groups.oldest;
       entry && remaining > target_bytes; entry = entry->next) {
    const uint64_t live_bytes = loom_runtime_residency_group_live_bytes(entry);
    if (!entry->releasing &&
        (loom_runtime_residency_group_is_pinned(entry) || !entry->active)) {
      pinned_bytes += live_bytes;
    } else {
      remaining -= live_bytes;
    }
  }
  if (remaining <= target_bytes) {
    return loom_runtime_residency_cache_trim(cache, target_bytes);
  }
  // Live scratch, permanent roots, pinned parameters, partial loads, and lost
  // native backing cannot be evicted. No idle history can help while that
  // backing exceeds the target.
  if (pinned_bytes > target_bytes) {
    return iree_ok_status();
  }
  // Keep useful weights when their release alone cannot admit the request.
  // Release at most one idle logical owner, then let its normal asynchronous
  // maintenance retire before asking for more. A physical trim here could
  // recurse into admission for compaction destinations.
  if (!reclaiming) {
    uint64_t parameter_bytes = 0;
    for (loom_runtime_residency_group_t* entry = cache->groups.oldest; entry;
         entry = entry->next) {
      const loom_runtime_storage_usage_t usage =
          loom_runtime_residency_group_statistics(entry);
      parameter_bytes += usage.committed_bytes + usage.pending_bytes;
    }
    uint64_t state_bytes = 0;
    IREE_RETURN_IF_ERROR(loom_runtime_residency_project_state(
        cache, NULL, NULL,
        loom_runtime_residency_mutable_bytes(cache, parameter_bytes),
        &state_bytes));
    if (state_bytes > target_bytes - pinned_bytes) {
      return iree_ok_status();
    }
    for (loom_runtime_residency_t* entry = cache->oldest; entry;
         entry = entry->next) {
      if (entry->reclaimer.request &&
          entry->reclaimer.request(entry->reclaimer.self)) {
        break;
      }
    }
  }
  return iree_ok_status();
}

static loom_runtime_memory_headroom_t loom_runtime_residency_workspace_headroom(
    const loom_runtime_residency_cache_t* cache, uint64_t byte_length) {
  return cache->workspace
             ? loom_runtime_workspace_headroom(cache->workspace, byte_length)
             : (loom_runtime_memory_headroom_t){.minimum_bytes = byte_length};
}

iree_status_t loom_runtime_residency_cache_allocate(
    loom_runtime_memory_pool_t* pool, loom_runtime_workspace_t* workspace,
    iree_hal_pool_t* permanent_source, iree_allocator_t host_allocator,
    loom_runtime_residency_cache_t** out_cache) {
  *out_cache = NULL;
  loom_runtime_residency_cache_t* cache = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*cache), (void**)&cache));
  cache->host_allocator = host_allocator;
  cache->pool = pool;
  cache->workspace = workspace;
  cache->permanent_source = permanent_source;
  iree_slim_mutex_initialize(&cache->observer_mutex);
  if (pool) {
    loom_runtime_memory_pool_set_reclaimer(
        pool, (loom_runtime_memory_reclaimer_t){
                  cache, loom_runtime_residency_reclaim});
  }
  *out_cache = cache;
  return iree_ok_status();
}

bool loom_runtime_residency_cache_is_empty(
    loom_runtime_residency_cache_t* cache) {
  return !cache || (!cache->oldest && !cache->groups.oldest &&
                    !loom_runtime_residency_cache_is_pending(cache));
}

void loom_runtime_residency_cache_free(loom_runtime_residency_cache_t* cache) {
  if (!cache) {
    return;
  }
  IREE_ASSERT(loom_runtime_residency_cache_is_empty(cache));
  iree_slim_mutex_deinitialize(&cache->observer_mutex);
  if (cache->pool) {
    loom_runtime_memory_pool_set_reclaimer(
        cache->pool, (loom_runtime_memory_reclaimer_t){0});
  }
  iree_allocator_free(cache->host_allocator, cache);
}

iree_status_t loom_runtime_residency_group_allocate(
    loom_runtime_residency_cache_t* cache, iree_host_size_t weight_count,
    loom_runtime_weights_t* const* weights, iree_allocator_t host_allocator,
    loom_runtime_residency_group_t** out_group) {
  *out_group = NULL;
  loom_runtime_residency_group_t* group = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*group) + weight_count * sizeof(*weights),
      (void**)&group));
  group->host_allocator = host_allocator;
  group->cache = cache;
  group->generation = 1;
  group->weight_count = weight_count;
  for (iree_host_size_t i = 0; i < weight_count; ++i) {
    group->weights[i] = weights[i];
    group->host_bytes += loom_runtime_weights_host_bytes(weights[i]);
    if (cache->pool) {
      loom_runtime_weights_set_activation_observer(
          weights[i], (loom_runtime_wake_callback_t){
                          loom_runtime_residency_cache_wake, cache});
    }
  }
  loom_runtime_residency_group_append(group);
  *out_group = group;
  return iree_ok_status();
}

void loom_runtime_residency_group_free(loom_runtime_residency_group_t* group) {
  if (!group) {
    return;
  }
  loom_runtime_residency_group_unlink(group);
  loom_runtime_residency_group_unlink_activation(group);
  if (group->releasing) {
    --group->cache->releasing_count;
  }
  if (group->cache->pool) {
    for (iree_host_size_t i = 0; i < group->weight_count; ++i) {
      loom_runtime_weights_set_activation_observer(
          group->weights[i], (loom_runtime_wake_callback_t){0});
    }
  }
  iree_allocator_free(group->host_allocator, group);
}

iree_status_t loom_runtime_residency_allocate(
    loom_runtime_residency_cache_t* cache, loom_runtime_execution_t* execution,
    iree_host_size_t group_count, loom_runtime_residency_group_t* const* groups,
    iree_allocator_t host_allocator, loom_runtime_residency_t** out_residency) {
  *out_residency = NULL;
  // Banks may register before source preparation. Binding an invocation
  // establishes the immutable parameter and cold staging requirements.
  const uint64_t limit =
      cache->pool ? loom_runtime_memory_pool_limit(cache->pool) : UINT64_MAX;
  uint64_t parameters = 0, staging = 0;
  for (iree_host_size_t i = group_count; i; --i) {
    const loom_runtime_residency_group_t* group = groups[i - 1];
    parameters +=
        iree_min(loom_runtime_residency_group_statistics(group).reserved_bytes,
                 UINT64_MAX - parameters);
    staging =
        loom_runtime_residency_prepend_staging(group, /*cold=*/true, staging);
  }
  if (parameters > limit) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "model parameters exceed the physical pool budget of %" PRIu64 " bytes",
        limit);
  }
  const uint64_t pages =
      loom_runtime_residency_workspace_headroom(cache, staging).minimum_bytes;
  if (pages > limit - parameters) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "model parameters and activation staging exceed the serving memory "
        "limit of %" PRIu64 " bytes (%" PRIu64 " parameter bytes, %" PRIu64
        " workspace bytes)",
        limit, parameters, pages);
  }
  loom_runtime_residency_t* residency = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator,
      sizeof(*residency) + group_count * sizeof(*residency->entries),
      (void**)&residency));
  residency->host_allocator = host_allocator;
  residency->cache = cache;
  residency->execution = execution;
  residency->group_count = group_count;
  residency->cold_footprint = parameters + pages;
  for (iree_host_size_t i = 0; i < group_count; ++i) {
    loom_runtime_residency_entry_t* entry = &residency->entries[i];
    loom_runtime_residency_group_t* group = groups[i];
    entry->group = group;
    entry->residency = residency;
    entry->previous = &group->borrowers;
    entry->next = group->borrowers;
    if (entry->next) {
      entry->next->previous = &entry->next;
    }
    group->borrowers = entry;
  }
  loom_runtime_residency_refresh_staging(residency);
  loom_runtime_residency_append(residency);
  *out_residency = residency;
  return iree_ok_status();
}

void loom_runtime_residency_cancel_admission(
    loom_runtime_residency_t* residency) {
  loom_runtime_residency_cache_t* cache = residency->cache;
  if (!loom_runtime_residency_is_waiting(residency)) {
    return;
  }
  residency->admission.duration_ns +=
      iree_time_now() - residency->admission.start_time;
  const bool was_first = cache->admission.first == residency;
  if (residency->admission.previous) {
    residency->admission.previous->admission.next = residency->admission.next;
  } else {
    cache->admission.first = residency->admission.next;
  }
  if (residency->admission.next) {
    residency->admission.next->admission.previous =
        residency->admission.previous;
  } else {
    cache->admission.last = residency->admission.previous;
  }
  residency->admission.previous = NULL;
  residency->admission.next = NULL;
  if (was_first && cache->admission.first) {
    loom_runtime_residency_cache_wake(cache);
  }
}

static void loom_runtime_residency_queue_admission(
    loom_runtime_residency_t* residency) {
  loom_runtime_residency_cache_t* cache = residency->cache;
  if (loom_runtime_residency_is_waiting(residency)) {
    return;
  }
  ++residency->admission.count;
  residency->admission.start_time = iree_time_now();
  residency->admission.previous = cache->admission.last;
  if (cache->admission.last) {
    cache->admission.last->admission.next = residency;
  } else {
    cache->admission.first = residency;
  }
  cache->admission.last = residency;
}

void loom_runtime_residency_free(loom_runtime_residency_t* residency) {
  if (!residency) {
    return;
  }
  loom_runtime_residency_cancel_admission(residency);
  loom_runtime_residency_set_pinned(residency, false);
  if (residency->pin_count) {
    residency->pin_count = 1;
    loom_runtime_residency_release(residency);
  }
  for (iree_host_size_t i = 0; i < residency->group_count; ++i) {
    loom_runtime_residency_entry_t* entry = &residency->entries[i];
    *entry->previous = entry->next;
    if (entry->next) {
      entry->next->previous = entry->previous;
    }
  }
  loom_runtime_residency_unlink(residency);
  iree_allocator_free(residency->host_allocator, residency);
}

uint64_t loom_runtime_residency_activation_footprint(
    const loom_runtime_residency_t* residency) {
  return residency->cold_footprint;
}

// Activation, invocation, and a subsequent capture run in timeline order.
// A simultaneous output is already included in the invocation. Either kind
// of output keeps its own share of the peak until its final view retires.
static uint64_t loom_runtime_residency_peak(
    const loom_runtime_residency_t* residency, uint64_t invocation_bytes) {
  if (residency->input_bytes) {
    invocation_bytes = loom_runtime_workspace_prepend(
        residency->cache->workspace, residency->input_bytes, invocation_bytes);
  }
  return iree_max(iree_max(invocation_bytes, residency->activation_bytes),
                  residency->output_bytes);
}

static bool loom_runtime_residency_contains_group(
    const loom_runtime_residency_t* residency,
    const loom_runtime_residency_group_t* group) {
  for (iree_host_size_t i = 0; i < residency->group_count; ++i) {
    if (residency->entries[i].group == group) {
      return true;
    }
  }
  return false;
}

// Computes parameter protection once per physical group. A release projection
// drops only accepted invocation pins; explicit retention remains protected.
static bool loom_runtime_residency_parameter_budget(
    loom_runtime_residency_cache_t* cache,
    const loom_runtime_residency_t* residency, bool include_consumers,
    uint64_t* out_parameter_bytes, uint64_t* out_capacity) {
  *out_parameter_bytes = 0;
  *out_capacity = UINT64_MAX;
  if (!cache->pool) {
    return true;
  }
  uint64_t remaining = loom_runtime_memory_pool_limit(cache->pool);
  if (cache->permanent_source) {
    const uint64_t protected_bytes =
        loom_runtime_virtual_pool_source_protected_bytes(
            cache->permanent_source);
    if (protected_bytes > remaining) {
      return false;
    }
    remaining -= protected_bytes;
  }
  uint64_t parameter_bytes = 0;
  for (const loom_runtime_residency_group_t* group = cache->groups.oldest;
       group; group = group->next) {
    const bool needed =
        group->pinned || group->retention_count ||
        (include_consumers && group->pin_count) ||
        (residency && loom_runtime_residency_contains_group(residency, group));
    for (iree_host_size_t i = 0; i < group->weight_count; ++i) {
      const loom_runtime_storage_usage_t memory =
          loom_runtime_weights_memory_usage(group->weights[i]);
      parameter_bytes += memory.committed_bytes + memory.pending_bytes;
      if (needed) {
        if (memory.reserved_bytes > remaining) {
          return false;
        }
        remaining -= memory.reserved_bytes;
      }
    }
  }
  *out_parameter_bytes = parameter_bytes;
  *out_capacity = remaining;
  return true;
}

typedef struct loom_runtime_residency_budget_t {
  // Mutable ownership retained across this request and its peers.
  uint64_t resident_bytes;
  // Capacity left for mutable state after protecting parameters and workspace.
  uint64_t state_capacity;
  // Aggregate command peak, including workspace already backed by the pool.
  loom_runtime_memory_headroom_t workspace;
} loom_runtime_residency_budget_t;

// The incoming producer protects its own output in its peak. Neither a
// consumer's release nor a pending hold can change that obligation. Earlier
// views from the same producer are independent unless explicitly held.
static uint64_t loom_runtime_residency_other_output_bytes(
    const loom_runtime_residency_t* residency, bool include_consumers) {
  const loom_runtime_residency_output_t* own = residency->output;
  const uint64_t bytes =
      include_consumers
          ? loom_runtime_residency_live_output_bytes(residency->cache)
          : residency->cache->held_output_bytes;
  return own && (include_consumers || own->hold_count) ? bytes - own->bytes
                                                       : bytes;
}

// A producer's peak includes its output. Pack each peak intact in the same
// order for every acquisition. Only detached views remain in the output
// ledger after removing these producer obligations. Permanent storage has
// no incoming producer and protects all of the existing consumers.
static uint64_t loom_runtime_residency_producer_bytes(
    const loom_runtime_residency_cache_t* cache,
    const loom_runtime_residency_t* residency, uint64_t incoming,
    uint64_t* outputs) {
  uint64_t producers = 0;
  for (const loom_runtime_residency_t* entry = cache->newest; entry;
       entry = entry->previous) {
    uint64_t peak = incoming;
    if (entry != residency) {
      if (!entry->pin_count) {
        continue;
      }
      peak = loom_runtime_residency_peak(entry, entry->invocation_bytes);
      if (entry->output) {
        *outputs -= entry->output->bytes;
      }
    }
    producers =
        loom_runtime_workspace_prepend(cache->workspace, peak, producers);
  }
  return producers;
}

// Protect pinned working sets even before their queues allocate. When other
// consumers have live ranges, check placement before relying on slab reuse.
static bool loom_runtime_residency_state_budget(
    const loom_runtime_residency_t* residency, uint64_t invocation_bytes,
    bool include_consumers, loom_runtime_residency_budget_t* out_budget) {
  loom_runtime_residency_cache_t* cache = residency->cache;
  *out_budget = (loom_runtime_residency_budget_t){.state_capacity = UINT64_MAX};
  if (!cache->pool) {
    return true;
  }
  uint64_t parameter_bytes = 0, capacity = 0;
  if (!loom_runtime_residency_parameter_budget(
          cache, residency, include_consumers, &parameter_bytes, &capacity)) {
    return false;
  }
  // The projection releases peers and retains every prerequisite view.
  const uint64_t incoming =
      loom_runtime_residency_peak(residency, invocation_bytes);
  uint64_t outputs =
      loom_runtime_residency_other_output_bytes(residency, include_consumers);
  const uint64_t producers = include_consumers
                                 ? loom_runtime_residency_producer_bytes(
                                       cache, residency, incoming, &outputs)
                                 : incoming;
  if (outputs > capacity || producers > capacity - outputs) {
    return false;
  }
  out_budget->workspace =
      loom_runtime_residency_workspace_headroom(cache, producers + outputs);
  if (include_consumers && cache->workspace &&
      (outputs || producers > incoming)) {
    const bool new_reservations =
        !residency->pin_count || residency->input_bytes ||
        invocation_bytes > residency->invocation_bytes ||
        (residency->output_bytes && !residency->output);
    loom_runtime_workspace_account_live_ranges(cache->workspace,
                                               new_reservations ? incoming : 0,
                                               &out_budget->workspace);
  }
  if (out_budget->workspace.minimum_bytes > capacity) {
    return false;
  }
  out_budget->state_capacity = capacity - out_budget->workspace.minimum_bytes;
  // No observation above collects native operations. Every counter belongs
  // to one serialized ledger snapshot, including pending commitments.
  out_budget->resident_bytes =
      loom_runtime_residency_mutable_bytes(cache, parameter_bytes);
  return true;
}

static bool loom_runtime_residency_has_peer(
    const loom_runtime_residency_cache_t* cache,
    const loom_runtime_residency_t* residency) {
  for (const loom_runtime_residency_t* entry = cache->oldest; entry;
       entry = entry->next) {
    if (entry != residency && entry->pin_count) {
      return true;
    }
  }
  return false;
}

// Capture release authority before attempting pressure admission. Output
// release can race the attempt; its already-posted wake still requires another
// owner turn. Other invocation pins release through the serialized owner.
// Persistent protection must still leave room for the incoming working set.
// This residency's own nested consumers remain its caller's responsibility.
static bool loom_runtime_residency_can_wait_for_consumers(
    loom_runtime_residency_t* residency) {
  loom_runtime_residency_cache_t* cache = residency->cache;
  loom_runtime_residency_budget_t budget;
  if (!loom_runtime_residency_state_budget(
          residency, residency->invocation_bytes,
          /*include_consumers=*/false, &budget)) {
    return false;
  }
  return loom_runtime_residency_other_output_bytes(residency, true) >
             loom_runtime_residency_other_output_bytes(residency, false) ||
         loom_runtime_residency_has_peer(cache, residency);
}

// Permanent storage has no parameter or command obligations of its own.
// Price the missing pages against the same workspace as an invocation,
// preserving credit for producers whose queues have yet to allocate.
static iree_status_t loom_runtime_residency_commit_storage(
    void* user_data, loom_runtime_memory_commit_t* prepared, bool* out_deferred,
    loom_runtime_memory_operation_t** out_operation) {
  loom_runtime_residency_cache_t* cache = user_data;
  cache->admission.wake_storage = false;
  const uint64_t required = loom_runtime_memory_demand_total(prepared->demand);
  const uint64_t live_outputs = loom_runtime_residency_live_output_bytes(cache);
  uint64_t outputs = live_outputs;
  const uint64_t producers =
      loom_runtime_residency_producer_bytes(cache, NULL, 0, &outputs);
  const loom_runtime_memory_headroom_t headroom =
      loom_runtime_residency_workspace_headroom(cache, producers + outputs);
  loom_runtime_memory_admission_t admission;
  IREE_RETURN_IF_ERROR(loom_runtime_memory_pool_commit_prepared_async(
      cache->pool, prepared, (loom_runtime_memory_demand_t){0}, headroom, NULL,
      0, &admission, out_operation));
  if (admission != LOOM_RUNTIME_MEMORY_ADMISSION_CAPACITY) {
    *out_deferred = admission == LOOM_RUNTIME_MEMORY_ADMISSION_DEFERRED;
    return iree_ok_status();
  }

  // Only independent releases can justify waiting. In particular, neither
  // an explicitly pinned parameter nor a held input can fund this placement.
  // Output retirement can race admission, so use the pre-admission snapshot.
  const uint64_t held =
      loom_runtime_residency_workspace_headroom(cache, cache->held_output_bytes)
          .minimum_bytes;
  uint64_t parameter_bytes = 0, capacity = 0;
  if (loom_runtime_residency_parameter_budget(cache, NULL, false,
                                              &parameter_bytes, &capacity) &&
      held <= capacity && required <= capacity - held) {
    cache->admission.wake_storage =
        loom_runtime_residency_has_peer(cache, NULL);
    if (cache->admission.wake_storage ||
        live_outputs > cache->held_output_bytes ||
        loom_runtime_residency_cache_is_reclaiming(cache)) {
      *out_deferred = true;
      return iree_ok_status();
    }
  }
  return iree_make_status(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      "permanent model storage needs %" PRIu64
      " additional mapped bytes in a pool limited to %" PRIu64 " bytes",
      required, loom_runtime_memory_pool_limit(cache->pool));
}

iree_status_t loom_runtime_residency_acquire_storage(
    loom_runtime_residency_cache_t* cache,
    loom_runtime_retirement_t* retirement, loom_runtime_storage_batch_t batch,
    loom_runtime_storage_acquisition_t** out_acquisition) {
  return loom_runtime_virtual_pool_acquire_storage(
      cache->permanent_source, retirement, batch,
      loom_runtime_residency_commit_storage, cache, NULL, out_acquisition);
}

static bool loom_runtime_residency_fits(
    const loom_runtime_residency_t* residency, uint64_t additional_state,
    uint64_t invocation_bytes, loom_runtime_residency_budget_t* out_budget) {
  return loom_runtime_residency_state_budget(residency, invocation_bytes,
                                             /*include_consumers=*/true,
                                             out_budget) &&
         additional_state <= out_budget->state_capacity &&
         out_budget->resident_bytes <=
             out_budget->state_capacity - additional_state;
}

static bool loom_runtime_residency_invocation_fits(
    const loom_runtime_residency_t* residency, uint64_t invocation_bytes) {
  loom_runtime_residency_budget_t budget;
  return loom_runtime_residency_fits(residency, 0, invocation_bytes, &budget) &&
         loom_runtime_memory_pool_has_headroom(residency->cache->pool,
                                               budget.workspace);
}

static loom_runtime_memory_demand_t loom_runtime_residency_missing_demand(
    const loom_runtime_residency_t* residency, iree_host_size_t group_count) {
  loom_runtime_memory_demand_t demand = {0};
  for (iree_host_size_t i = 0; i < group_count; ++i) {
    const loom_runtime_residency_group_t* group = residency->entries[i].group;
    if (!group->active) {
      for (iree_host_size_t j = 0; j < group->weight_count; ++j) {
        loom_runtime_memory_demand_add(
            &demand, loom_runtime_weights_missing_demand(group->weights[j]));
      }
    }
  }
  return demand;
}

// Growth competes with the old roots needed for migration and the existing
// model's next invocation. Do not evict history to increase parallelism.
static iree_status_t loom_runtime_residency_commit_growth(
    void* user_data, loom_runtime_memory_commit_t* prepared, bool* out_deferred,
    loom_runtime_memory_operation_t** out_operation) {
  loom_runtime_residency_t* residency = user_data;
  loom_runtime_memory_pool_t* pool = residency->cache->pool;
  *out_deferred = true;
  loom_runtime_residency_budget_t budget;
  if (!loom_runtime_residency_fits(
          residency, loom_runtime_memory_demand_total(prepared->demand),
          residency->invocation_bytes, &budget)) {
    return loom_runtime_memory_pool_cancel_commit(prepared);
  }
  const loom_runtime_memory_demand_t parameters =
      loom_runtime_residency_missing_demand(residency, residency->group_count);
  loom_runtime_memory_demand_t demand = prepared->demand;
  loom_runtime_memory_demand_add(&demand, parameters);
  if (!loom_runtime_memory_pool_can_grow(pool, demand, budget.workspace)) {
    return loom_runtime_memory_pool_cancel_commit(prepared);
  }
  loom_runtime_memory_admission_t admission;
  IREE_RETURN_IF_ERROR(loom_runtime_memory_pool_commit_prepared_async(
      pool, prepared, parameters, budget.workspace, NULL, 0, &admission,
      out_operation));
  *out_deferred = admission != LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE;
  return iree_ok_status();
}

iree_status_t loom_runtime_residency_try_grow_storage(
    loom_runtime_residency_t* residency, loom_runtime_retirement_t* retirement,
    loom_runtime_storage_batch_t batch, bool* out_admitted,
    loom_runtime_storage_acquisition_t** out_acquisition) {
  return loom_runtime_virtual_pool_acquire_storage(
      residency->cache->permanent_source, retirement, batch,
      loom_runtime_residency_commit_growth, residency, out_admitted,
      out_acquisition);
}

iree_status_t loom_runtime_residency_prepare_invocation(
    loom_runtime_residency_t* residency, loom_runtime_workspace_plan_t plan) {
  IREE_ASSERT(!residency->pin_count ||
              (!plan.output && !residency->output_bytes));
  loom_runtime_residency_cache_t* cache = residency->cache;
  uint64_t invocation_bytes = 0, output_bytes = 0;
  IREE_RETURN_IF_ERROR(loom_runtime_workspace_prepare(
      cache->workspace, plan, &invocation_bytes, &output_bytes));
  // Registration established that the groups and cold activation fit.
  // Activation completes before any of these buffers are allocated.
  const uint64_t limit =
      cache->pool ? loom_runtime_memory_pool_limit(cache->pool) : UINT64_MAX;
  const uint64_t required =
      loom_runtime_residency_workspace_headroom(cache, invocation_bytes)
          .minimum_bytes;
  const uint64_t parameters =
      loom_runtime_residency_statistics(residency).reserved_bytes;
  if (required > limit - parameters) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "model parameters and invocation working set exceed the serving "
        "memory limit of %" PRIu64 " bytes (%" PRIu64
        " parameter bytes, %" PRIu64 " workspace bytes)",
        limit, parameters, required);
  }
  if (residency->pin_count) {
    IREE_RETURN_IF_ERROR(loom_runtime_residency_cache_query_status(cache));
  }
  if (residency->pin_count && invocation_bytes > residency->invocation_bytes &&
      !loom_runtime_residency_invocation_fits(residency, invocation_bytes)) {
    // Completed failures may still be charged. Refresh only under pressure;
    // replacing workspace never requests logical history eviction.
    IREE_RETURN_IF_ERROR(
        loom_runtime_memory_pool_query_status(residency->cache->pool));
    if (!loom_runtime_residency_invocation_fits(residency, invocation_bytes)) {
      return iree_make_status(
          IREE_STATUS_RESOURCE_EXHAUSTED,
          "replacement command workspace exceeds available serving capacity");
    }
  }
  residency->invocation_bytes = invocation_bytes;
  residency->output_bytes = output_bytes;
  return iree_ok_status();
}

// Borrowed for one serialized admission, before either state or parameters
// submit work. The state owner retains the resulting native operation.
typedef struct loom_runtime_residency_state_t {
  // Uncertain mutable-state ranges borrowed from the logical planner.
  const loom_runtime_memory_range_t* ranges;
  // Number of ranges, including zero for fixed backing.
  iree_host_size_t range_count;
  // Indexed native selection made after fairness checks and consumed once.
  loom_runtime_memory_commit_t prepared;
  // Optional producer projection including legal re-placement after denial.
  const loom_runtime_residency_forecast_t* forecast;
  // State-owned mapping timeline, or NULL for fixed backing.
  iree_hal_semaphore_t* readiness;
  // State readiness value to publish after successful backing.
  uint64_t value;
  // Caller-owned operation slot, preserved on terminal activation failure.
  loom_runtime_memory_operation_t** operation;
} loom_runtime_residency_state_t;

static iree_status_t loom_runtime_residency_prepare_backing(
    loom_runtime_residency_t* residency, loom_runtime_residency_state_t* state,
    loom_runtime_memory_demand_t immediate,
    loom_runtime_memory_headroom_t headroom,
    loom_runtime_memory_admission_t* out_admission) {
  *out_admission = LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE;
  if (!residency->cache->pool) {
    return iree_ok_status();
  }
  if (!state) {
    return loom_runtime_memory_pool_prepare_working_set(
        residency->cache->pool, immediate, headroom, out_admission);
  }
  return loom_runtime_memory_pool_commit_prepared_async(
      residency->cache->pool, &state->prepared, immediate, headroom,
      state->readiness, state->value, out_admission, state->operation);
}

// A cold necessary bound, not a reservation or a claim that compaction will
// succeed. Unknown mutable owners stay protected. Known owners replace only
// their own actual charge with source-derived retained/incoming requirements.
static iree_status_t loom_runtime_residency_request_history(
    loom_runtime_residency_t* residency,
    const loom_runtime_residency_state_t* state, uint64_t additional_state,
    loom_runtime_residency_admission_t* out_admission) {
  loom_runtime_residency_budget_t budget;
  if (!loom_runtime_residency_state_budget(
          residency, residency->invocation_bytes,
          /*include_consumers=*/true, &budget)) {
    return iree_ok_status();
  }
  const loom_runtime_residency_forecast_t* request =
      state ? state->forecast : NULL;
  uint64_t minimum_bytes = 0;
  IREE_RETURN_IF_ERROR(loom_runtime_residency_project_state(
      residency->cache, residency, request, budget.resident_bytes,
      &minimum_bytes));
  if (minimum_bytes > budget.state_capacity ||
      (!request && additional_state > budget.state_capacity - minimum_bytes)) {
    return iree_ok_status();
  }
  // Parameter pins protect weights, not every history of that model. Each
  // history owner excludes accepted consumers and borrowed source state.
  for (loom_runtime_residency_t* entry = residency->cache->oldest; entry;
       entry = entry->next) {
    if (entry->reclaimer.request &&
        entry->reclaimer.request(entry->reclaimer.self)) {
      *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_DEFERRED;
      break;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_runtime_residency_acquire_parameters(
    loom_runtime_residency_t* residency, loom_runtime_residency_state_t* state,
    loom_runtime_residency_admission_t* out_admission,
    loom_runtime_memory_headroom_t* out_workspace) {
  *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY;
  if (state && residency->cache->pool) {
    loom_runtime_memory_admission_t admission;
    IREE_RETURN_IF_ERROR(loom_runtime_memory_pool_prepare_commit(
        residency->cache->pool, state->range_count, state->ranges, &admission,
        &state->prepared));
    if (admission == LOOM_RUNTIME_MEMORY_ADMISSION_DEFERRED) {
      *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_DEFERRED;
      return iree_ok_status();
    }
  }
  const uint64_t additional_state =
      state ? loom_runtime_memory_demand_total(state->prepared.demand) : 0;
  loom_runtime_residency_budget_t budget;
  if (!loom_runtime_residency_fits(residency, additional_state,
                                   residency->invocation_bytes, &budget)) {
    // A readiness query can publish failed or retired backing. Recalculate
    // before discarding history, keeping successful admission query-free.
    loom_runtime_residency_cache_t* cache = residency->cache;
    const bool reclaiming = loom_runtime_residency_cache_is_reclaiming(cache);
    const bool consumers =
        loom_runtime_residency_can_wait_for_consumers(residency);
    IREE_RETURN_IF_ERROR(loom_runtime_memory_pool_query_status(cache->pool));
    if (!loom_runtime_residency_fits(residency, additional_state,
                                     residency->invocation_bytes, &budget)) {
      if (reclaiming) {
        // Keep this pending observation even if its wake has already arrived.
        *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_DEFERRED;
      } else {
        IREE_RETURN_IF_ERROR(loom_runtime_residency_request_history(
            residency, state, additional_state, out_admission));
      }
      if (*out_admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY &&
          consumers) {
        *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_DEFERRED;
      }
      return iree_ok_status();
    }
  }
  // Nested pins share parameter protection and readiness. New state or
  // a realized capture still uses the same backing and rollback path.
  const bool nested = residency->pin_count && residency->active;
  const iree_host_size_t group_count = nested ? 0 : residency->group_count;
  const bool check_backing =
      state || !loom_runtime_memory_pool_has_headroom(residency->cache->pool,
                                                      budget.workspace);
  bool active = true;
  for (iree_host_size_t i = 0; i < group_count; ++i) {
    if (residency->entries[i].group->releasing) {
      *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_DEFERRED;
      return iree_ok_status();
    }
    active &= residency->entries[i].group->active;
  }
  residency->active = nested;
  const bool consumers =
      (!active || check_backing) && residency->cache->pool &&
      loom_runtime_residency_can_wait_for_consumers(residency);
  const bool issue_output =
      residency->output_bytes && !residency->output && residency->cache->pool;
  if (issue_output) {
    loom_runtime_residency_output_t* output = NULL;
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(
        residency->cache->host_allocator, sizeof(*output), (void**)&output));
    iree_atomic_ref_count_init(&output->ref_count);
    output->cache = residency->cache;
    output->bytes = residency->output_bytes;
    iree_slim_mutex_lock(&output->cache->observer_mutex);
    output->cache->output_bytes += output->bytes;
    iree_slim_mutex_unlock(&output->cache->observer_mutex);
    residency->output = output;
  }
  ++residency->pin_count;
  for (iree_host_size_t i = 0; i < group_count; ++i) {
    ++residency->entries[i].group->pin_count;
  }
  if ((!active || check_backing) && residency->cache->pool) {
    const loom_runtime_memory_demand_t demand =
        loom_runtime_residency_missing_demand(residency, group_count);
    loom_runtime_memory_admission_t admission;
    iree_status_t status = loom_runtime_residency_prepare_backing(
        residency, state, demand, budget.workspace, &admission);
    if (!iree_status_is_ok(status) ||
        admission != LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE) {
      // No parameter activation was accepted. Undo this attempt's pin even
      // when a native state failure leaves its caller-owned operation to join.
      --residency->pin_count;
      if (issue_output) {
        loom_runtime_residency_output_release(residency->output);
        residency->output = NULL;
      }
      for (iree_host_size_t i = 0; i < group_count; ++i) {
        --residency->entries[i].group->pin_count;
      }
      if (admission == LOOM_RUNTIME_MEMORY_ADMISSION_DEFERRED) {
        *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_DEFERRED;
      } else if (iree_status_is_ok(status) && state && state->forecast) {
        status = loom_runtime_residency_request_history(
            residency, state, additional_state, out_admission);
      }
      if (iree_status_is_ok(status) &&
          *out_admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY &&
          consumers) {
        *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_DEFERRED;
      }
      return status;
    }
  }
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < group_count && iree_status_is_ok(status);
       ++i) {
    loom_runtime_residency_entry_t* entry = &residency->entries[i];
    loom_runtime_residency_group_t* group = entry->group;
    if (group->active && entry->generation == group->generation) {
      continue;
    }
    if (!group->active) {
      group->staging_count = 0;
      for (iree_host_size_t j = 0;
           j < group->weight_count && iree_status_is_ok(status); ++j) {
        status = loom_runtime_weights_activate(group->weights[j]);
        group->staging_count += loom_runtime_weights_staging_bytes(
                                    group->weights[j], /*cold=*/true) != 0;
      }
      group->active = iree_status_is_ok(status);
      if (group->active && group->staging_count) {
        group->activation_previous = &group->cache->activating;
        group->activation_next = group->cache->activating;
        if (group->activation_next) {
          group->activation_next->activation_previous = &group->activation_next;
        }
        group->cache->activating = group;
      }
    }
    for (iree_host_size_t j = 0;
         j < group->weight_count && iree_status_is_ok(status); ++j) {
      status = loom_runtime_weights_import_readiness(group->weights[j],
                                                     residency->execution);
    }
    if (iree_status_is_ok(status)) {
      entry->generation = group->generation;
    }
  }
  IREE_RETURN_IF_ERROR(status);
  residency->active = true;
  *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED;
  if (out_workspace) {
    *out_workspace = budget.workspace;
  }
  return iree_ok_status();
}

iree_status_t loom_runtime_residency_try_acquire(
    loom_runtime_residency_t* residency,
    loom_runtime_residency_admission_t* out_admission) {
  *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY;
  IREE_RETURN_IF_ERROR(
      loom_runtime_residency_cache_query_status(residency->cache));
  return loom_runtime_residency_acquire_parameters(residency, NULL,
                                                   out_admission, NULL);
}

// A new cohort replaces the previous bound. Nested execution can enlarge
// it for a direct caller, but cannot spend a later publication's allowance.
static iree_status_t loom_runtime_residency_acquire_input(
    loom_runtime_residency_t* residency, loom_runtime_residency_state_t* state,
    const iree_hal_pool_reservation_request_t* input,
    loom_runtime_residency_admission_t* out_admission,
    loom_runtime_memory_headroom_t* out_workspace) {
  const uint64_t previous = residency->input_bytes;
  uint64_t bytes = 0;
  IREE_RETURN_IF_ERROR(loom_runtime_workspace_prepare_buffer(
      residency->cache->workspace, input, &bytes));
  residency->input_bytes = state ? bytes : iree_max(previous, bytes);
  iree_status_t status = loom_runtime_residency_acquire_parameters(
      residency, state, out_admission, out_workspace);
  if (*out_admission != LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
    residency->input_bytes = previous;
  }
  return status;
}

iree_status_t loom_runtime_residency_try_acquire_epoch(
    loom_runtime_residency_t* residency,
    const iree_hal_pool_reservation_request_t* input,
    const iree_hal_pool_reservation_request_t* capture,
    loom_runtime_residency_admission_t* out_admission,
    loom_runtime_memory_headroom_t* out_workspace) {
  *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY;
  *out_workspace = (loom_runtime_memory_headroom_t){0};
  IREE_RETURN_IF_ERROR(
      loom_runtime_residency_cache_query_status(residency->cache));
  if (capture) {
    IREE_ASSERT(!residency->output_bytes);
    IREE_RETURN_IF_ERROR(loom_runtime_workspace_prepare_buffer(
        residency->cache->workspace, capture, &residency->output_bytes));
  }
  iree_status_t status =
      input ? loom_runtime_residency_acquire_input(residency, NULL, input,
                                                   out_admission, out_workspace)
            : loom_runtime_residency_acquire_parameters(
                  residency, NULL, out_admission, out_workspace);
  if (capture && *out_admission != LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED &&
      !residency->output) {
    residency->output_bytes = 0;
  }
  return status;
}

void loom_runtime_residency_release_capture(
    loom_runtime_residency_t* residency) {
  loom_runtime_residency_output_release(residency->output);
  residency->output = NULL;
  residency->output_bytes = 0;
}

static iree_status_t loom_runtime_residency_admit(
    loom_runtime_residency_t* residency, loom_runtime_residency_state_t* state,
    loom_runtime_residency_admission_t* out_admission) {
  *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY;
  loom_runtime_residency_cache_t* cache = residency->cache;
  // Mutable-state growth may need capacity even with warm parameters. Collect
  // completed peer releases before admission so backpressure cannot wait on
  // logical interest whose native completion wake already happened.
  IREE_RETURN_IF_ERROR(loom_runtime_residency_cache_query_status(cache));
  if (cache->admission.first && cache->admission.first != residency &&
      loom_runtime_residency_statistics(residency).reserved_bytes) {
    loom_runtime_residency_queue_admission(residency);
    *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_DEFERRED;
    return iree_ok_status();
  }
  if (state && state->forecast && state->forecast->input.allocation_size) {
    IREE_RETURN_IF_ERROR(loom_runtime_residency_acquire_input(
        residency, state, &state->forecast->input, out_admission, NULL));
  } else {
    IREE_RETURN_IF_ERROR(loom_runtime_residency_acquire_parameters(
        residency, state, out_admission, NULL));
  }
  if (*out_admission != LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
    loom_runtime_residency_queue_admission(residency);
    if (*out_admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY &&
        loom_runtime_residency_cache_is_reclaiming(cache)) {
      *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_DEFERRED;
    }
  }
  return iree_ok_status();
}

iree_status_t loom_runtime_residency_try_admit(
    loom_runtime_residency_t* residency,
    loom_runtime_residency_admission_t* out_admission) {
  return loom_runtime_residency_admit(residency, NULL, out_admission);
}

iree_status_t loom_runtime_residency_try_admit_state(
    loom_runtime_residency_t* residency, iree_host_size_t range_count,
    const loom_runtime_memory_range_t* ranges,
    const loom_runtime_residency_forecast_t* forecast,
    iree_hal_semaphore_t* readiness, uint64_t value,
    loom_runtime_residency_admission_t* out_admission,
    loom_runtime_memory_operation_t** out_operation) {
  *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY;
  *out_operation = NULL;
  loom_runtime_residency_state_t state = {
      .ranges = ranges,
      .range_count = range_count,
      .forecast = forecast,
      .readiness = readiness,
      .value = value,
      .operation = out_operation,
  };
  iree_status_t status =
      loom_runtime_residency_admit(residency, &state, out_admission);
  return iree_status_join(
      status, loom_runtime_memory_pool_cancel_commit(&state.prepared));
}

void loom_runtime_residency_release_input(loom_runtime_residency_t* residency) {
  residency->input_bytes = 0;
  if (residency->cache->admission.first) {
    loom_runtime_residency_cache_wake(residency->cache);
  }
}

iree_status_t loom_runtime_residency_acquire(
    loom_runtime_residency_t* residency) {
  loom_runtime_residency_admission_t admission;
  IREE_RETURN_IF_ERROR(
      loom_runtime_residency_try_acquire(residency, &admission));
  if (admission != LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "model residency is waiting for capacity");
  }
  return iree_ok_status();
}

iree_status_t loom_runtime_residency_acquire_wait(
    loom_runtime_residency_t* residency) {
  loom_runtime_residency_admission_t admission;
  loom_runtime_memory_pool_t* pool = residency->cache->pool;
  iree_status_t status =
      loom_runtime_residency_try_acquire(residency, &admission);
  while (iree_status_is_ok(status) &&
         admission != LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED && pool) {
    if (!loom_runtime_memory_pool_is_pending(pool) &&
        !residency->cache->releasing_count) {
      break;
    }
    // Eviction can still be joining loader captures before it submits native
    // unmapping. A physical-pool wait alone would return immediately then.
    for (loom_runtime_residency_group_t* group =
             residency->cache->groups.oldest;
         group && iree_status_is_ok(status); group = group->next) {
      if (!group->releasing) {
        continue;
      }
      for (iree_host_size_t i = 0;
           i < group->weight_count && iree_status_is_ok(status); ++i) {
        status = loom_runtime_weights_deactivate_wait(group->weights[i]);
      }
    }
    if (iree_status_is_ok(status)) {
      status = loom_runtime_memory_pool_await(pool);
    }
    if (iree_status_is_ok(status)) {
      status = loom_runtime_residency_try_acquire(residency, &admission);
    }
  }
  IREE_RETURN_IF_ERROR(status);
  if (admission != LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "model residency is waiting for capacity");
  }
  return loom_runtime_residency_await(residency);
}

iree_status_t loom_runtime_residency_await(
    loom_runtime_residency_t* residency) {
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < residency->group_count; ++i) {
    const loom_runtime_residency_group_t* group = residency->entries[i].group;
    for (iree_host_size_t j = 0; j < group->weight_count; ++j) {
      status = iree_status_join(status,
                                loom_runtime_weights_await(group->weights[j]));
    }
  }
  return status;
}

loom_runtime_execution_frontier_t loom_runtime_residency_frontier(
    const loom_runtime_residency_t* residency) {
  return loom_runtime_execution_frontier(residency->execution);
}

void loom_runtime_residency_release(loom_runtime_residency_t* residency) {
  IREE_ASSERT(residency->pin_count);
  if (!--residency->pin_count) {
    loom_runtime_residency_output_release(residency->output);
    residency->output = NULL;
    const iree_time_t now = iree_time_now();
    for (iree_host_size_t i = 0; i < residency->group_count; ++i) {
      loom_runtime_residency_group_t* group = residency->entries[i].group;
      if (!--group->pin_count) {
        group->idle_since = now;
        loom_runtime_residency_group_unlink(group);
        loom_runtime_residency_group_append(group);
      }
    }
    loom_runtime_residency_unlink(residency);
    loom_runtime_residency_append(residency);
  }
  if (residency->cache->admission.first ||
      residency->cache->admission.wake_storage) {
    residency->cache->admission.wake_storage = false;
    loom_runtime_residency_cache_wake(residency->cache);
  }
}

iree_status_t loom_runtime_residency_finish(loom_runtime_residency_t* residency,
                                            iree_status_t status) {
  iree_status_t retirement = iree_ok_status();
  if (!iree_status_is_ok(status)) {
    retirement = loom_runtime_execution_drain(residency->execution);
  }
  if (iree_status_is_ok(retirement)) {
    loom_runtime_residency_release(residency);
  }
  return iree_status_join(status, retirement);
}

iree_status_t loom_runtime_residency_activate(
    loom_runtime_residency_t* residency) {
  IREE_RETURN_IF_ERROR(loom_runtime_residency_acquire_wait(residency));
  loom_runtime_residency_release(residency);
  return iree_ok_status();
}
