// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tools/loom-router/affinity.h"

#include <string.h>

#define LOOM_ROUTER_AFFINITY_NONE UINT32_MAX

typedef struct loom_router_affinity_entry_t {
  // Owned key bytes, or NULL for a free entry.
  char* key;
  iree_host_size_t key_length;
  uint64_t hash;
  iree_host_size_t value;
  // Next entry in the same bucket, or in the free list.
  uint32_t chain;
  // Recency neighbours; |older| of the oldest entry is NONE.
  uint32_t older;
  uint32_t newer;
} loom_router_affinity_entry_t;

struct loom_router_affinity_t {
  iree_allocator_t host_allocator;
  iree_host_size_t capacity;
  iree_host_size_t size;
  // Power-of-two bucket count minus one.
  uint64_t bucket_mask;
  uint32_t* buckets;
  uint32_t free_list;
  uint32_t oldest;
  uint32_t newest;
  loom_router_affinity_entry_t entries[];
};

static uint64_t loom_router_affinity_hash(iree_string_view_t key) {
  uint64_t hash = 14695981039346656037ull;
  for (iree_host_size_t i = 0; i < key.size; ++i) {
    hash = (hash ^ (uint8_t)key.data[i]) * 1099511628211ull;
  }
  return hash;
}

iree_status_t loom_router_affinity_allocate(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_router_affinity_t** out_affinity) {
  *out_affinity = NULL;
  if (!capacity || capacity >= LOOM_ROUTER_AFFINITY_NONE / 4) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "affinity capacity must be in [1, %u)",
                            LOOM_ROUTER_AFFINITY_NONE / 4);
  }
  iree_host_size_t bucket_count = 1;
  while (bucket_count < capacity * 2) {
    bucket_count <<= 1;
  }
  loom_router_affinity_t* affinity = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator,
      sizeof(*affinity) + capacity * sizeof(loom_router_affinity_entry_t),
      (void**)&affinity));
  affinity->host_allocator = host_allocator;
  affinity->capacity = capacity;
  affinity->bucket_mask = bucket_count - 1;
  iree_status_t status = iree_allocator_malloc_array(
      host_allocator, bucket_count, sizeof(*affinity->buckets),
      (void**)&affinity->buckets);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(host_allocator, affinity);
    return status;
  }
  memset(affinity->buckets, 0xFF, bucket_count * sizeof(*affinity->buckets));
  for (iree_host_size_t i = 0; i < capacity; ++i) {
    affinity->entries[i].chain =
        i + 1 < capacity ? (uint32_t)(i + 1) : LOOM_ROUTER_AFFINITY_NONE;
  }
  affinity->free_list = 0;
  affinity->oldest = LOOM_ROUTER_AFFINITY_NONE;
  affinity->newest = LOOM_ROUTER_AFFINITY_NONE;
  *out_affinity = affinity;
  return iree_ok_status();
}

void loom_router_affinity_free(loom_router_affinity_t* affinity) {
  if (!affinity) {
    return;
  }
  for (iree_host_size_t i = 0; i < affinity->capacity; ++i) {
    iree_allocator_free(affinity->host_allocator, affinity->entries[i].key);
  }
  iree_allocator_free(affinity->host_allocator, affinity->buckets);
  iree_allocator_free(affinity->host_allocator, affinity);
}

static uint32_t* loom_router_affinity_find(
    const loom_router_affinity_t* affinity, iree_string_view_t key,
    uint64_t hash) {
  uint32_t* link = &affinity->buckets[hash & affinity->bucket_mask];
  while (*link != LOOM_ROUTER_AFFINITY_NONE) {
    const loom_router_affinity_entry_t* entry = &affinity->entries[*link];
    if (entry->hash == hash && entry->key_length == key.size &&
        memcmp(entry->key, key.data, key.size) == 0) {
      break;
    }
    link = (uint32_t*)&entry->chain;
  }
  return link;
}

static void loom_router_affinity_unlink(loom_router_affinity_t* affinity,
                                        uint32_t index) {
  loom_router_affinity_entry_t* entry = &affinity->entries[index];
  if (entry->older != LOOM_ROUTER_AFFINITY_NONE) {
    affinity->entries[entry->older].newer = entry->newer;
  } else {
    affinity->oldest = entry->newer;
  }
  if (entry->newer != LOOM_ROUTER_AFFINITY_NONE) {
    affinity->entries[entry->newer].older = entry->older;
  } else {
    affinity->newest = entry->older;
  }
}

static void loom_router_affinity_link_newest(loom_router_affinity_t* affinity,
                                             uint32_t index) {
  loom_router_affinity_entry_t* entry = &affinity->entries[index];
  entry->older = affinity->newest;
  entry->newer = LOOM_ROUTER_AFFINITY_NONE;
  if (affinity->newest != LOOM_ROUTER_AFFINITY_NONE) {
    affinity->entries[affinity->newest].newer = index;
  } else {
    affinity->oldest = index;
  }
  affinity->newest = index;
}

static void loom_router_affinity_erase(loom_router_affinity_t* affinity,
                                       uint32_t* link) {
  const uint32_t index = *link;
  loom_router_affinity_entry_t* entry = &affinity->entries[index];
  *link = entry->chain;
  loom_router_affinity_unlink(affinity, index);
  iree_allocator_free(affinity->host_allocator, entry->key);
  entry->key = NULL;
  entry->chain = affinity->free_list;
  affinity->free_list = index;
  --affinity->size;
}

bool loom_router_affinity_lookup(const loom_router_affinity_t* affinity,
                                 iree_string_view_t key,
                                 iree_host_size_t* out_index) {
  const uint32_t* link =
      loom_router_affinity_find(affinity, key, loom_router_affinity_hash(key));
  if (*link == LOOM_ROUTER_AFFINITY_NONE) {
    return false;
  }
  *out_index = affinity->entries[*link].value;
  return true;
}

iree_status_t loom_router_affinity_insert(loom_router_affinity_t* affinity,
                                          iree_string_view_t key,
                                          iree_host_size_t index) {
  const uint64_t hash = loom_router_affinity_hash(key);
  uint32_t* link = loom_router_affinity_find(affinity, key, hash);
  if (*link != LOOM_ROUTER_AFFINITY_NONE) {
    affinity->entries[*link].value = index;
    loom_router_affinity_unlink(affinity, *link);
    loom_router_affinity_link_newest(affinity, *link);
    return iree_ok_status();
  }
  char* copy = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_clone(
      affinity->host_allocator, iree_make_const_byte_span(key.data, key.size),
      (void**)&copy));
  if (affinity->size == affinity->capacity) {
    const loom_router_affinity_entry_t* oldest =
        &affinity->entries[affinity->oldest];
    loom_router_affinity_erase(
        affinity,
        loom_router_affinity_find(
            affinity, iree_make_string_view(oldest->key, oldest->key_length),
            oldest->hash));
    link = loom_router_affinity_find(affinity, key, hash);
  }
  const uint32_t slot = affinity->free_list;
  loom_router_affinity_entry_t* entry = &affinity->entries[slot];
  affinity->free_list = entry->chain;
  *entry = (loom_router_affinity_entry_t){
      .key = copy,
      .key_length = key.size,
      .hash = hash,
      .value = index,
      .chain = LOOM_ROUTER_AFFINITY_NONE,
  };
  *link = slot;
  loom_router_affinity_link_newest(affinity, slot);
  ++affinity->size;
  return iree_ok_status();
}

void loom_router_affinity_remove(loom_router_affinity_t* affinity,
                                 iree_string_view_t key) {
  uint32_t* link =
      loom_router_affinity_find(affinity, key, loom_router_affinity_hash(key));
  if (*link != LOOM_ROUTER_AFFINITY_NONE) {
    loom_router_affinity_erase(affinity, link);
  }
}

iree_host_size_t loom_router_affinity_size(
    const loom_router_affinity_t* affinity) {
  return affinity->size;
}

iree_host_size_t loom_router_affinity_capacity(
    const loom_router_affinity_t* affinity) {
  return affinity->capacity;
}
