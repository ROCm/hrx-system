// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/session_cache.h"

#include <string.h>

#include "loom/serve/service/text/retention.h"

bool loom_serve_text_session_cache_inspect(
    const loom_serve_text_session_cache_t* cache, iree_host_size_t row_count,
    loom_serve_text_session_t* const* rows, iree_host_size_t index,
    loom_service_session_snapshot_t* out_snapshot) {
  const loom_serve_text_session_lifetime_t* lifetime = NULL;
  *out_snapshot = (loom_service_session_snapshot_t){0};
  if (index < row_count) {
    const loom_serve_text_session_t* row = rows[index];
    lifetime = &row->lifetime;
    out_snapshot->storage = "row";
    if (row->request.consumer.self) {
      out_snapshot->request = lifetime->serial;
      out_snapshot->reserved_tokens = row->request.reserved_tokens;
    }
  } else if (cache->entries && index - row_count < cache->entry_extent) {
    lifetime = &cache->entries[index - row_count].lifetime;
    out_snapshot->storage = "cache";
  } else {
    return false;
  }
  out_snapshot->id = lifetime->id;
  out_snapshot->name = iree_make_cstring_view(lifetime->name);
  out_snapshot->position = lifetime->position;
  out_snapshot->resident_tokens = lifetime->resident_tokens;
  out_snapshot->counters = lifetime->counters;
  return true;
}

iree_status_t loom_serve_text_session_cache_initialize(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_serve_text_session_cache_t* out_cache) {
  *out_cache = (loom_serve_text_session_cache_t){
      .host_allocator = host_allocator, .capacity = capacity};
  if (!capacity) {
    return iree_ok_status();
  }
  return iree_allocator_malloc_array(host_allocator, capacity + 1,
                                     sizeof(*out_cache->entries),
                                     (void**)&out_cache->entries);
}

void loom_serve_text_session_cache_reset(loom_serve_text_session_cache_t* cache,
                                         loom_serve_text_telemetry_t* telemetry,
                                         iree_status_code_t terminal_code) {
  for (iree_host_size_t i = 0; i < cache->entry_extent; ++i) {
    loom_serve_text_session_cache_entry_t* entry = &cache->entries[i];
    loom_serve_text_telemetry_session_end(telemetry, &entry->lifetime);
    if (terminal_code == IREE_STATUS_OK) {
      loom_serve_text_checkpoint_entry_release(&entry->endpoint);
    } else {
      loom_serve_text_chat_completion_deinitialize(&entry->endpoint.completion);
      memset(&entry->endpoint, 0, sizeof(entry->endpoint));
    }
  }
  cache->count = 0;
  cache->entry_extent = 0;
}

void loom_serve_text_session_cache_deinitialize(
    loom_serve_text_session_cache_t* cache) {
  iree_allocator_free(cache->host_allocator, cache->entries);
  memset(cache, 0, sizeof(*cache));
}

loom_serve_text_session_cache_entry_t* loom_serve_text_session_cache_find(
    loom_serve_text_session_cache_t* cache, iree_string_view_t name) {
  for (iree_host_size_t i = 0; name.size && i < cache->entry_extent; ++i) {
    if (iree_string_view_equal(
            name, iree_make_cstring_view(cache->entries[i].lifetime.name))) {
      return &cache->entries[i];
    }
  }
  return NULL;
}

static bool loom_serve_text_session_cache_entry_eligible(
    const loom_serve_text_session_cache_entry_t* entry,
    const loom_serve_text_session_cache_entry_t* protected_entry) {
  return entry != protected_entry && !entry->endpoint.pending &&
         entry->lifetime.id;
}

static bool loom_serve_text_session_lifetime_older(
    const loom_serve_text_session_lifetime_t* a,
    const loom_serve_text_session_lifetime_t* b) {
  return a->last_active_time != b->last_active_time
             ? a->last_active_time < b->last_active_time
             : a->serial < b->serial;
}

static bool loom_serve_text_session_cache_row_eligible(
    const loom_serve_text_session_t* row,
    const loom_serve_text_session_t* protected_row) {
  return row != protected_row && !row->request.consumer.self &&
         !row->preparing && loom_serve_text_row_position(row->row);
}

void loom_serve_text_session_cache_select_reclaimable(
    const loom_serve_text_session_cache_t* cache, iree_host_size_t row_count,
    loom_serve_text_session_t* const* rows,
    const loom_serve_text_session_t* protected_row,
    const loom_serve_text_session_cache_entry_t* protected_entry) {
  for (iree_host_size_t i = 0; i < row_count; ++i) {
    if (loom_serve_text_session_cache_row_eligible(rows[i], protected_row)) {
      loom_serve_text_retention_add_row(rows[i]->row);
    }
  }
  for (iree_host_size_t i = 0; i < cache->entry_extent; ++i) {
    const loom_serve_text_session_cache_entry_t* entry = &cache->entries[i];
    if (loom_serve_text_session_cache_entry_eligible(entry, protected_entry)) {
      loom_serve_text_retention_add_checkpoint(entry->endpoint.state);
    }
  }
}

static loom_serve_text_session_cache_entry_t*
loom_serve_text_session_cache_select_oldest(
    loom_serve_text_session_cache_t* cache,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    bool resident_only) {
  loom_serve_text_session_cache_entry_t* oldest = NULL;
  for (iree_host_size_t i = 0; i < cache->entry_extent; ++i) {
    loom_serve_text_session_cache_entry_t* entry = &cache->entries[i];
    if (loom_serve_text_session_cache_entry_eligible(entry, protected_entry) &&
        (!resident_only ||
         !loom_serve_text_checkpoint_suspended_bytes(entry->endpoint.state)) &&
        (!oldest || entry->lifetime.serial < oldest->lifetime.serial)) {
      oldest = entry;
    }
  }
  return oldest;
}

loom_serve_text_session_cache_entry_t* loom_serve_text_session_cache_oldest(
    loom_serve_text_session_cache_t* cache,
    const loom_serve_text_session_cache_entry_t* protected_entry) {
  return loom_serve_text_session_cache_select_oldest(cache, protected_entry,
                                                     false);
}

iree_status_t loom_serve_text_session_cache_submit(
    loom_serve_text_session_cache_t* cache, loom_serve_text_session_t* session,
    loom_serve_text_session_cache_entry_t** out_entry,
    loom_runtime_execution_frontier_t* out_frontier) {
  *out_entry = NULL;
  // A single admission owns the exchange slot; another capture cannot begin
  // until its incoming owner is consumed or the excess endpoint is evicted.
  IREE_ASSERT(cache->count <= cache->capacity);
  iree_host_size_t index = 0;
  while (index < cache->entry_extent && cache->entries[index].endpoint.state) {
    ++index;
  }
  loom_serve_text_session_cache_entry_t* entry = &cache->entries[index];
  IREE_RETURN_IF_ERROR(loom_serve_text_checkpoint_entry_submit_pin(
      &entry->endpoint, session->row, &session->completion, out_frontier));
  // Service construction reserves disjoint cache/pin quotas. One exchange
  // record permits a full-cache handoff without stealing the incoming endpoint.
  IREE_ASSERT(entry->endpoint.state);
  ++cache->count;
  cache->entry_extent = iree_max(cache->entry_extent, index + 1);
  *out_entry = entry;
  return iree_ok_status();
}

void loom_serve_text_session_cache_publish(
    loom_serve_text_session_cache_entry_t* entry,
    loom_serve_text_session_t* session) {
  entry->lifetime = session->lifetime;
  memset(&session->lifetime, 0, sizeof(session->lifetime));
  loom_serve_text_chat_completion_deinitialize(&session->completion);
}

static void loom_serve_text_session_cache_vacate(
    loom_serve_text_session_cache_t* cache,
    loom_serve_text_session_cache_entry_t* entry) {
  const iree_host_size_t index = (iree_host_size_t)(entry - cache->entries);
  --cache->count;
  if (index + 1 == cache->entry_extent) {
    while (cache->entry_extent &&
           !cache->entries[cache->entry_extent - 1].endpoint.state) {
      --cache->entry_extent;
    }
  }
}

void loom_serve_text_session_cache_release(
    loom_serve_text_session_cache_t* cache,
    loom_serve_text_session_cache_entry_t* entry,
    loom_serve_text_telemetry_t* telemetry) {
  loom_serve_text_telemetry_session_end(telemetry, &entry->lifetime);
  loom_serve_text_checkpoint_entry_release(&entry->endpoint);
  loom_serve_text_session_cache_vacate(cache, entry);
}

void loom_serve_text_session_cache_take(
    loom_serve_text_session_cache_t* cache,
    loom_serve_text_session_cache_entry_t* entry,
    loom_serve_text_checkpoint_entry_t* out_endpoint,
    loom_serve_text_session_lifetime_t* out_lifetime) {
  *out_endpoint = entry->endpoint;
  *out_lifetime = entry->lifetime;
  memset(entry, 0, sizeof(*entry));
  loom_serve_text_session_cache_vacate(cache, entry);
}

loom_serve_text_session_cache_entry_t* loom_serve_text_session_cache_insert(
    loom_serve_text_session_cache_t* cache,
    loom_serve_text_checkpoint_entry_t* endpoint,
    loom_serve_text_session_lifetime_t* lifetime) {
  if (cache->count >= cache->capacity) {
    return NULL;
  }
  iree_host_size_t index = 0;
  while (cache->entries[index].endpoint.state) {
    ++index;
  }
  loom_serve_text_session_cache_entry_t* entry = &cache->entries[index];
  entry->endpoint = *endpoint;
  entry->lifetime = *lifetime;
  memset(endpoint, 0, sizeof(*endpoint));
  memset(lifetime, 0, sizeof(*lifetime));
  ++cache->count;
  cache->entry_extent = iree_max(cache->entry_extent, index + 1);
  return entry;
}

loom_serve_text_session_cache_entry_t* loom_serve_text_session_cache_oldest_idle(
    loom_serve_text_session_cache_t* cache,
    const loom_serve_text_session_cache_entry_t* protected_entry) {
  loom_serve_text_session_cache_entry_t* oldest = NULL;
  for (iree_host_size_t i = 0; i < cache->entry_extent; ++i) {
    loom_serve_text_session_cache_entry_t* entry = &cache->entries[i];
    if (loom_serve_text_session_cache_entry_eligible(entry, protected_entry) &&
        !loom_serve_text_checkpoint_suspended_bytes(entry->endpoint.state) &&
        loom_serve_text_checkpoint_references(entry->endpoint.state) == 1 &&
        (!oldest ||
         loom_serve_text_session_lifetime_older(&entry->lifetime,
                                                &oldest->lifetime))) {
      oldest = entry;
    }
  }
  return oldest;
}

loom_serve_text_session_t* loom_serve_text_session_cache_oldest_row(
    loom_serve_text_session_cache_t* cache, iree_host_size_t row_count,
    loom_serve_text_session_t* const* rows,
    const loom_serve_text_session_t* protected_row) {
  loom_serve_text_session_t* oldest = NULL;
  for (iree_host_size_t i = 0; cache->capacity && i < row_count; ++i) {
    loom_serve_text_session_t* row = rows[i];
    if (loom_serve_text_session_cache_row_eligible(row, protected_row) &&
        row->lifetime.name[0] &&
        (!oldest || loom_serve_text_session_lifetime_older(&row->lifetime,
                                                           &oldest->lifetime))) {
      oldest = row;
    }
  }
  return oldest;
}

loom_serve_text_session_t* loom_serve_text_session_cache_named_row(
    loom_serve_text_session_cache_t* cache, iree_host_size_t row_count,
    loom_serve_text_session_t* const* rows, const char* name,
    const loom_serve_text_session_t* protected_row) {
  for (iree_host_size_t i = 0; cache->capacity && i < row_count; ++i) {
    if (loom_serve_text_session_cache_row_eligible(rows[i], protected_row) &&
        name[0] && !strcmp(rows[i]->lifetime.name, name)) {
      return rows[i];
    }
  }
  return NULL;
}

bool loom_serve_text_session_cache_evict(
    loom_serve_text_session_cache_t* cache, iree_host_size_t row_count,
    loom_serve_text_session_t* const* rows,
    const loom_serve_text_session_t* protected_row,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    loom_serve_text_telemetry_t* telemetry) {
  loom_serve_text_session_t* oldest = NULL;
  for (iree_host_size_t i = 0; i < row_count; ++i) {
    loom_serve_text_session_t* row = rows[i];
    if (loom_serve_text_session_cache_row_eligible(row, protected_row) &&
        (!oldest || row->lifetime.serial < oldest->lifetime.serial)) {
      oldest = row;
    }
  }
  loom_serve_text_session_cache_entry_t* cached =
      loom_serve_text_session_cache_select_oldest(cache, protected_entry, true);
  if (cached &&
      (!oldest || cached->lifetime.serial < oldest->lifetime.serial)) {
    loom_serve_text_session_cache_release(cache, cached, telemetry);
  } else if (oldest) {
    loom_serve_text_telemetry_session_end(telemetry, &oldest->lifetime);
    loom_serve_text_row_reset_retired(oldest->row);
    loom_serve_text_chat_completion_deinitialize(&oldest->completion);
  } else {
    return false;
  }
  return true;
}
