// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/prefix_cache.h"

#include <string.h>

#include "loom/serve/service/text/retention.h"

iree_status_t loom_serve_text_prefix_cache_initialize(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_serve_text_prefix_cache_t* out_cache) {
  *out_cache = (loom_serve_text_prefix_cache_t){
      .host_allocator = host_allocator, .capacity = capacity};
  if (!capacity) {
    return iree_ok_status();
  }
  return iree_allocator_malloc_array(host_allocator, capacity,
                                     sizeof(*out_cache->entries),
                                     (void**)&out_cache->entries);
}

void loom_serve_text_prefix_cache_enable_parking(
    loom_serve_text_prefix_cache_t* cache, loom_serve_text_model_t* model) {
  cache->model = model;
}

static void loom_serve_text_prefix_parked_free(
    loom_serve_text_prefix_cache_t* cache,
    loom_serve_text_prefix_parked_t* parked) {
  loom_runtime_snapshot_release(parked->state.snapshot);
  iree_allocator_free(cache->host_allocator, parked->tokens);
  iree_allocator_free(cache->host_allocator, parked);
}

void loom_serve_text_prefix_cache_reset(loom_serve_text_prefix_cache_t* cache,
                                        iree_status_code_t terminal_code) {
  while (cache->parked) {
    loom_serve_text_prefix_parked_t* parked = cache->parked;
    cache->parked = parked->next;
    loom_serve_text_prefix_parked_free(cache, parked);
  }
  for (iree_host_size_t i = 0; cache->entries && i < cache->capacity; ++i) {
    loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (terminal_code == IREE_STATUS_OK) {
      loom_serve_text_checkpoint_release(entry->state);
    }
    iree_allocator_free(cache->host_allocator, entry->tokens);
    loom_serve_text_chat_media_identity_deinitialize(&entry->media);
    memset(entry, 0, sizeof(*entry));
  }
  cache->count = 0;
}

void loom_serve_text_prefix_cache_deinitialize(
    loom_serve_text_prefix_cache_t* cache) {
  iree_allocator_free(cache->host_allocator, cache->entries);
  memset(cache, 0, sizeof(*cache));
}

loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_find(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    iree_host_size_t count, const int32_t* tokens) {
  loom_serve_text_prefix_entry_t* selected = NULL;
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (entry->state && entry->count < count &&
        (!selected || entry->count > selected->count) &&
        loom_serve_text_chat_media_identity_equal_chat(&entry->media, chat) &&
        !memcmp(entry->tokens, tokens, entry->count * sizeof(*tokens))) {
      selected = entry;
    }
  }
  return selected;
}

static uint64_t loom_serve_text_prefix_cache_next_serial(
    loom_serve_text_prefix_cache_t* cache) {
  ++cache->serial;
  if (!cache->serial) {
    ++cache->serial;
  }
  return cache->serial;
}

void loom_serve_text_prefix_cache_touch(loom_serve_text_prefix_cache_t* cache,
                                        loom_serve_text_prefix_entry_t* entry) {
  entry->serial = loom_serve_text_prefix_cache_next_serial(cache);
  entry->last_active_time = iree_time_now();
}

uint64_t loom_serve_text_prefix_cache_identity(const int32_t* tokens,
                                               iree_host_size_t count) {
  uint64_t identity = UINT64_C(14695981039346656037);
  for (iree_host_size_t i = 0; i < count; ++i) {
    identity = (identity ^ (uint32_t)tokens[i]) * UINT64_C(1099511628211);
  }
  return identity;
}

loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_find_identity(
    loom_serve_text_prefix_cache_t* cache, iree_host_size_t count,
    uint64_t identity) {
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (entry->state && entry->count == count &&
        loom_serve_text_prefix_cache_identity(entry->tokens, entry->count) ==
            identity) {
      return entry;
    }
  }
  return NULL;
}

bool loom_serve_text_prefix_cache_holds_parked(
    const loom_serve_text_prefix_cache_t* cache, iree_host_size_t count,
    uint64_t identity) {
  for (const loom_serve_text_prefix_parked_t* parked = cache->parked; parked;
       parked = parked->next) {
    if (parked->count == count &&
        loom_serve_text_prefix_cache_identity(parked->tokens, parked->count) ==
            identity) {
      return true;
    }
  }
  return false;
}

static loom_serve_text_prefix_reference_t loom_serve_text_prefix_reference(
    const loom_serve_text_prefix_entry_t* entry) {
  return entry ? (loom_serve_text_prefix_reference_t){
                     .entry = entry,
                     .incarnation = entry->incarnation,
                     .serial = entry->serial,
                 }
               : (loom_serve_text_prefix_reference_t){0};
}

void loom_serve_text_prefix_request_initialize(
    const loom_serve_text_prefix_entry_t* restored_entry,
    loom_serve_text_prefix_request_t* out_request) {
  *out_request = (loom_serve_text_prefix_request_t){
      .restored = loom_serve_text_prefix_reference(restored_entry)};
}

static bool loom_serve_text_prefix_reference_matches(
    const loom_serve_text_prefix_reference_t* reference,
    const loom_serve_text_prefix_entry_t* entry) {
  return reference->entry == entry && entry && entry->state &&
         reference->incarnation == entry->incarnation;
}

bool loom_serve_text_prefix_reference_unchanged(
    const loom_serve_text_prefix_reference_t* reference) {
  const loom_serve_text_prefix_entry_t* entry = reference->entry;
  return loom_serve_text_prefix_reference_matches(reference, entry) &&
         reference->serial == entry->serial;
}

void loom_serve_text_prefix_cache_release(
    loom_serve_text_prefix_cache_t* cache,
    loom_serve_text_prefix_entry_t* entry) {
  loom_serve_text_checkpoint_release(entry->state);
  iree_allocator_free(cache->host_allocator, entry->tokens);
  loom_serve_text_chat_media_identity_deinitialize(&entry->media);
  memset(entry, 0, sizeof(*entry));
  --cache->count;
}

void loom_serve_text_prefix_cache_trim_parked(
    loom_serve_text_prefix_cache_t* cache) {
  loom_serve_text_prefix_parked_t** link = &cache->parked;
  for (iree_host_size_t kept = 0; *link && kept < cache->capacity; ++kept) {
    link = &(*link)->next;
  }
  while (*link) {
    loom_serve_text_prefix_parked_t* oldest = *link;
    *link = oldest->next;
    loom_serve_text_prefix_parked_free(cache, oldest);
  }
}

bool loom_serve_text_prefix_cache_is_parkable(
    const loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* entry,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  return cache->model && entry->state && !entry->pending &&
         entry != protected_entry && !entry->media.count &&
         loom_serve_text_checkpoint_references(entry->state) == 1 &&
         !loom_serve_text_checkpoint_suspended_bytes(entry->state);
}

bool loom_serve_text_prefix_cache_park(loom_serve_text_prefix_cache_t* cache,
                                       loom_serve_text_prefix_entry_t* entry) {
  loom_serve_text_prefix_parked_t* parked = NULL;
  if (!cache->model || !entry->state || entry->pending || entry->media.count ||
      loom_serve_text_checkpoint_references(entry->state) != 1 ||
      !loom_serve_text_checkpoint_suspended_bytes(entry->state) ||
      !iree_status_is_ok(iree_allocator_malloc(
          cache->host_allocator, sizeof(*parked), (void**)&parked))) {
    return false;
  }
  loom_serve_text_checkpoint_detach(entry->state, &parked->state);
  parked->tokens = entry->tokens;
  parked->count = entry->count;
  parked->next = cache->parked;
  cache->parked = parked;
  memset(entry, 0, sizeof(*entry));
  --cache->count;
  loom_serve_text_prefix_cache_trim_parked(cache);
  return true;
}

// Empties a record for pressure or a wake: its frontier is parked when nothing
// else holds it, and released otherwise. The suspension waits for the model's
// own queue, which is idle between epochs.
static void loom_serve_text_prefix_cache_retire(
    loom_serve_text_prefix_cache_t* cache,
    loom_serve_text_prefix_entry_t* entry) {
  if (loom_serve_text_prefix_cache_is_parkable(cache, entry, NULL)) {
    iree_status_t status = loom_serve_text_checkpoint_suspend(entry->state);
    if (iree_status_is_ok(status) &&
        loom_serve_text_prefix_cache_park(cache, entry)) {
      return;
    }
    iree_status_ignore(status);
  }
  loom_serve_text_prefix_cache_release(cache, entry);
}

loom_serve_text_prefix_parked_t* loom_serve_text_prefix_cache_find_parked(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    iree_host_size_t count, const int32_t* tokens,
    iree_host_size_t minimum_count) {
  const loom_serve_text_chat_media_identity_t none = {0};
  if (!loom_serve_text_chat_media_identity_equal_chat(&none, chat)) {
    return NULL;
  }
  loom_serve_text_prefix_parked_t* selected = NULL;
  for (loom_serve_text_prefix_parked_t* parked = cache->parked; parked;
       parked = parked->next) {
    if (parked->count > minimum_count && parked->count < count &&
        (!selected || parked->count > selected->count) &&
        !memcmp(parked->tokens, tokens, parked->count * sizeof(*tokens))) {
      selected = parked;
    }
  }
  return selected;
}

static bool loom_serve_text_prefix_cache_eligible(
    const loom_serve_text_prefix_entry_t* entry,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  return entry->state && !entry->pending && entry != protected_entry;
}

void loom_serve_text_prefix_cache_select_reclaimable(
    const loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    const loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (loom_serve_text_prefix_cache_eligible(entry, protected_entry)) {
      loom_serve_text_retention_add_checkpoint(entry->state);
    }
  }
}

static loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_oldest(
    loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry,
    const loom_serve_text_prefix_entry_t* preserved_entry) {
  loom_serve_text_prefix_entry_t* oldest = NULL;
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (entry != preserved_entry &&
        loom_serve_text_prefix_cache_eligible(entry, protected_entry) &&
        (!oldest || entry->serial < oldest->serial)) {
      oldest = entry;
    }
  }
  return oldest;
}

bool loom_serve_text_prefix_cache_evict(
    loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  loom_serve_text_prefix_entry_t* entry =
      loom_serve_text_prefix_cache_oldest(cache, protected_entry, NULL);
  if (!entry) {
    return false;
  }
  loom_serve_text_prefix_cache_retire(cache, entry);
  return true;
}

iree_status_t loom_serve_text_prefix_cache_wake(
    loom_serve_text_prefix_cache_t* cache,
    loom_serve_text_prefix_parked_t* parked,
    const loom_serve_text_prefix_entry_t* protected_entry,
    loom_serve_text_prefix_entry_t** out_entry) {
  *out_entry = NULL;
  bool resident = false;
  iree_status_t status =
      loom_runtime_snapshot_prefetch(parked->state.snapshot, &resident);
  if (!iree_status_is_ok(status)) {
    // A frontier the disk budget removed, or one that cannot be read back, is
    // forgotten; the request prefills it again.
    iree_status_ignore(status);
    loom_serve_text_prefix_parked_t** link = &cache->parked;
    while (*link != parked) {
      link = &(*link)->next;
    }
    *link = parked->next;
    loom_serve_text_prefix_parked_free(cache, parked);
    return iree_ok_status();
  }
  if (!resident) {
    return iree_ok_status();
  }
  loom_serve_text_prefix_entry_t* entry = NULL;
  for (iree_host_size_t i = 0; i < cache->capacity && !entry; ++i) {
    if (!cache->entries[i].state) {
      entry = &cache->entries[i];
    }
  }
  if (!entry) {
    entry = loom_serve_text_prefix_cache_oldest(cache, protected_entry, NULL);
    if (!entry) {
      return iree_ok_status();
    }
    loom_serve_text_prefix_cache_retire(cache, entry);
  }
  loom_serve_text_checkpoint_t* checkpoint = NULL;
  IREE_RETURN_IF_ERROR(loom_serve_text_checkpoint_adopt(
      cache->model, &parked->state, &checkpoint));
  if (!checkpoint) {
    return iree_ok_status();
  }
  loom_serve_text_prefix_parked_t** link = &cache->parked;
  while (*link != parked) {
    link = &(*link)->next;
  }
  *link = parked->next;
  *entry = (loom_serve_text_prefix_entry_t){
      .state = checkpoint,
      .incarnation = loom_serve_text_prefix_cache_next_serial(cache),
      .tokens = parked->tokens,
      .count = parked->count};
  iree_allocator_free(cache->host_allocator, parked);
  loom_serve_text_prefix_cache_touch(cache, entry);
  ++cache->count;
  *out_entry = entry;
  return iree_ok_status();
}

iree_status_t loom_serve_text_prefix_cache_submit(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    loom_serve_text_row_t* row, iree_host_size_t count, const int32_t* tokens,
    iree_host_size_t capture_start, iree_host_size_t extension_start,
    loom_serve_text_prefix_request_t* request,
    const loom_serve_text_prefix_entry_t* protected_entry, bool* out_evicted,
    loom_runtime_execution_frontier_t* out_frontier) {
  *out_evicted = false;
  *out_frontier = (loom_runtime_execution_frontier_t){0};
  if (count < capture_start) {
    return iree_ok_status();
  }
  // A successfully captured frontier keeps the request on the semantic late
  // threshold even if ordinary cache pressure evicts that endpoint meanwhile.
  // This avoids turning every smaller physical cut into a new LRU capture.
  if (request->created.entry && count < extension_start) {
    return iree_ok_status();
  }
  // Include equality when checking ancestors; admission itself is strict.
  loom_serve_text_prefix_entry_t* ancestor =
      loom_serve_text_prefix_cache_find(cache, chat, count + 1, tokens);
  const loom_serve_text_prefix_parked_t* parked =
      loom_serve_text_prefix_cache_find_parked(cache, chat, count + 1, tokens,
                                               ancestor ? ancestor->count : 0);
  if (parked && (cache->count == cache->capacity || count < extension_start ||
                 parked->count >= extension_start)) {
    return iree_ok_status();
  }
  // A restored descendant advances only while a shallower checkpoint remains.
  const loom_serve_text_prefix_entry_t* predecessor = NULL;
  if (ancestor && cache->count == cache->capacity) {
    predecessor =
        loom_serve_text_prefix_cache_find(cache, chat, ancestor->count, tokens);
  }
  if (ancestor &&
      (count < extension_start || ancestor->count >= extension_start)) {
    return iree_ok_status();
  }
  loom_serve_text_prefix_entry_t* entry = NULL;
  for (iree_host_size_t i = 0; i < cache->capacity && !entry; ++i) {
    if (!cache->entries[i].state) {
      entry = &cache->entries[i];
    }
  }
  if (!entry) {
    const bool created =
        request->created.entry == ancestor &&
        loom_serve_text_prefix_reference_unchanged(&request->created);
    const bool restored = ancestor && loom_serve_text_prefix_reference_matches(
                                          &request->restored, ancestor);
    const bool unchanged_restored =
        restored &&
        loom_serve_text_prefix_reference_unchanged(&request->restored);
    if (created || (predecessor && unchanged_restored)) {
      // Advance only the exact unchanged request-associated frontier. A
      // restored descendant additionally leaves its predecessor in place.
      if (!loom_serve_text_prefix_cache_eligible(ancestor, protected_entry)) {
        return iree_ok_status();
      }
      entry = ancestor;
    } else if (restored && !predecessor) {
      // Preserve the shared root this request restored and let its late
      // frontier replace the least recently used independent branch.
      entry =
          loom_serve_text_prefix_cache_oldest(cache, protected_entry, ancestor);
    } else if (!ancestor) {
      entry = loom_serve_text_prefix_cache_oldest(cache, protected_entry, NULL);
    } else {
      // Matching tokens do not establish cache-entry ownership. The ancestor
      // was shared, replaced, or appeared after this request was admitted.
      return iree_ok_status();
    }
  }
  if (!entry) {
    return iree_ok_status();
  }
  int32_t* copy = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_clone(
      cache->host_allocator,
      iree_make_const_byte_span(tokens, count * sizeof(*tokens)),
      (void**)&copy));
  loom_serve_text_chat_media_identity_t media = {0};
  iree_status_t status = loom_serve_text_chat_media_identity_initialize(
      chat, cache->host_allocator, &media);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(cache->host_allocator, copy);
    return status;
  }
  if (entry->state) {
    loom_serve_text_prefix_cache_release(cache, entry);
    *out_evicted = true;
  }
  status = loom_serve_text_row_submit_pin(row, &entry->state, out_frontier);
  if (iree_status_is_ok(status) && entry->state) {
    entry->incarnation = loom_serve_text_prefix_cache_next_serial(cache);
    entry->tokens = copy;
    entry->count = count;
    entry->media = media;
    entry->serial = entry->incarnation;
    ++cache->count;
    request->created = loom_serve_text_prefix_reference(entry);
  } else {
    iree_allocator_free(cache->host_allocator, copy);
    loom_serve_text_chat_media_identity_deinitialize(&media);
  }
  return status;
}
