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

void loom_serve_text_prefix_cache_reset(loom_serve_text_prefix_cache_t* cache,
                                        iree_status_code_t terminal_code) {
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

static iree_host_size_t loom_serve_text_prefix_cache_find_index(
    const loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_chat_t* chat, iree_host_size_t count,
    const int32_t* tokens) {
  iree_host_size_t selected = cache->capacity;
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    const loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (entry->state && entry->count < count &&
        (selected == cache->capacity ||
         entry->count > cache->entries[selected].count) &&
        loom_serve_text_chat_media_identity_equal_chat(&entry->media, chat) &&
        !memcmp(entry->tokens, tokens, entry->count * sizeof(*tokens))) {
      selected = i;
    }
  }
  return selected;
}

loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_find(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    iree_host_size_t count, const int32_t* tokens) {
  const iree_host_size_t index =
      loom_serve_text_prefix_cache_find_index(cache, chat, count, tokens);
  return index < cache->capacity ? &cache->entries[index] : NULL;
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

static bool loom_serve_text_prefix_reference_unchanged(
    const loom_serve_text_prefix_reference_t* reference,
    const loom_serve_text_prefix_entry_t* entry) {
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

static iree_host_size_t loom_serve_text_prefix_cache_oldest_index(
    const loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry,
    const loom_serve_text_prefix_entry_t* preserved_entry) {
  iree_host_size_t oldest = cache->capacity;
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    const loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (entry != preserved_entry &&
        loom_serve_text_prefix_cache_eligible(entry, protected_entry) &&
        (oldest == cache->capacity ||
         entry->serial < cache->entries[oldest].serial)) {
      oldest = i;
    }
  }
  return oldest;
}

bool loom_serve_text_prefix_cache_evict(
    loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  const iree_host_size_t index =
      loom_serve_text_prefix_cache_oldest_index(cache, protected_entry, NULL);
  if (index == cache->capacity) {
    return false;
  }
  loom_serve_text_prefix_cache_release(cache, &cache->entries[index]);
  return true;
}

static iree_host_size_t loom_serve_text_prefix_cache_select_slot(
    const loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_chat_t* chat, iree_host_size_t count,
    const int32_t* tokens, iree_host_size_t capture_start,
    iree_host_size_t extension_start, iree_host_size_t minimum_gain,
    const loom_serve_text_prefix_request_t* request,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  if (!cache->capacity || count < capture_start) {
    return cache->capacity;
  }
  // A successfully captured frontier keeps the request on the semantic late
  // threshold even if ordinary cache pressure evicts that endpoint meanwhile.
  // This avoids turning every smaller physical cut into a new LRU capture.
  if (request->created.entry && count < extension_start) {
    return cache->capacity;
  }
  // Include equality when checking ancestors; admission itself is strict.
  const iree_host_size_t ancestor_index =
      loom_serve_text_prefix_cache_find_index(cache, chat, count + 1, tokens);
  const loom_serve_text_prefix_entry_t* ancestor =
      ancestor_index < cache->capacity ? &cache->entries[ancestor_index] : NULL;
  // A restored descendant advances only while a shallower checkpoint remains.
  bool has_predecessor = false;
  if (ancestor && cache->count == cache->capacity) {
    has_predecessor =
        loom_serve_text_prefix_cache_find_index(cache, chat, ancestor->count,
                                                tokens) < cache->capacity;
  }
  if (ancestor &&
      (count < extension_start || ancestor->count >= extension_start ||
       count - ancestor->count < minimum_gain)) {
    return cache->capacity;
  }
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    if (!cache->entries[i].state) {
      return i;
    }
  }
  const bool created = ancestor && loom_serve_text_prefix_reference_unchanged(
                                       &request->created, ancestor);
  const bool restored = ancestor && loom_serve_text_prefix_reference_matches(
                                        &request->restored, ancestor);
  const bool unchanged_restored =
      restored &&
      loom_serve_text_prefix_reference_unchanged(&request->restored, ancestor);
  if (created || (has_predecessor && unchanged_restored)) {
    // Advance only the exact unchanged request-associated frontier. A
    // restored descendant additionally leaves its predecessor in place.
    return loom_serve_text_prefix_cache_eligible(ancestor, protected_entry)
               ? ancestor_index
               : cache->capacity;
  }
  if (restored && !has_predecessor) {
    // Preserve the shared root this request restored and let its late
    // frontier replace the least recently used independent branch.
    return loom_serve_text_prefix_cache_oldest_index(cache, protected_entry,
                                                     ancestor);
  }
  if (!ancestor) {
    return loom_serve_text_prefix_cache_oldest_index(cache, protected_entry,
                                                     NULL);
  }
  // Matching tokens do not establish cache-entry ownership. The ancestor
  // was shared, replaced, or appeared after this request was admitted.
  return cache->capacity;
}

bool loom_serve_text_prefix_cache_can_capture(
    const loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_chat_t* chat, iree_host_size_t count,
    const int32_t* tokens, iree_host_size_t minimum_gain,
    const loom_serve_text_prefix_request_t* request,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  return loom_serve_text_prefix_cache_select_slot(
             cache, chat, count, tokens, count, count, minimum_gain, request,
             protected_entry) < cache->capacity;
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
  const iree_host_size_t slot = loom_serve_text_prefix_cache_select_slot(
      cache, chat, count, tokens, capture_start, extension_start,
      /*minimum_gain=*/0, request, protected_entry);
  if (slot == cache->capacity) {
    return iree_ok_status();
  }
  loom_serve_text_prefix_entry_t* entry = &cache->entries[slot];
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
