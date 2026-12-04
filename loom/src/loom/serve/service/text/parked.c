// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/parked.h"

#include <string.h>

void loom_serve_text_parked_list_initialize(
    iree_allocator_t host_allocator, loom_serve_text_parked_list_t* out_list) {
  *out_list = (loom_serve_text_parked_list_t){.host_allocator = host_allocator};
}

static void loom_serve_text_parked_unlink(loom_serve_text_parked_list_t* list,
                                          loom_serve_text_parked_t* parked) {
  if (parked->previous) {
    parked->previous->next = parked->next;
  } else {
    list->first = parked->next;
  }
  if (parked->next) {
    parked->next->previous = parked->previous;
  } else {
    list->last = parked->previous;
  }
  --list->count;
}

void loom_serve_text_parked_list_deinitialize(
    loom_serve_text_parked_list_t* list,
    loom_serve_text_telemetry_t* telemetry) {
  while (list->first) {
    loom_serve_text_parked_t* parked = list->first;
    loom_serve_text_parked_unlink(list, parked);
    loom_serve_text_telemetry_session_end(telemetry, &parked->lifetime);
    loom_serve_text_chat_completion_deinitialize(&parked->endpoint.completion);
    loom_runtime_snapshot_release(parked->state.snapshot);
    iree_allocator_free(list->host_allocator, parked);
  }
}

loom_serve_text_parked_t* loom_serve_text_parked_find(
    loom_serve_text_parked_list_t* list, iree_string_view_t name) {
  for (loom_serve_text_parked_t* parked = list->first; name.size && parked;
       parked = parked->next) {
    if (iree_string_view_equal(name,
                               iree_make_cstring_view(parked->lifetime.name))) {
      return parked;
    }
  }
  return NULL;
}

iree_status_t loom_serve_text_parked_take(
    loom_serve_text_parked_list_t* list, loom_serve_text_session_cache_t* cache,
    loom_serve_text_session_cache_entry_t* entry, bool* out_taken) {
  *out_taken = false;
  loom_serve_text_checkpoint_t* checkpoint = entry->endpoint.state;
  if (entry->endpoint.pending ||
      loom_serve_text_checkpoint_references(checkpoint) != 1 ||
      !loom_serve_text_checkpoint_suspended_bytes(checkpoint)) {
    return iree_ok_status();
  }
  loom_serve_text_parked_t* parked = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      list->host_allocator, sizeof(*parked), (void**)&parked));
  loom_serve_text_session_cache_take(cache, entry, &parked->endpoint,
                                     &parked->lifetime);
  loom_serve_text_checkpoint_detach(parked->endpoint.state, &parked->state);
  parked->endpoint.state = NULL;
  parked->previous = list->last;
  if (list->last) {
    list->last->next = parked;
  } else {
    list->first = parked;
  }
  list->last = parked;
  ++list->count;
  *out_taken = true;
  return iree_ok_status();
}

iree_status_t loom_serve_text_parked_restore(
    loom_serve_text_parked_list_t* list, loom_serve_text_parked_t* parked,
    loom_serve_text_session_cache_t* cache, loom_serve_text_model_t* model,
    loom_serve_text_session_cache_entry_t** out_entry) {
  *out_entry = NULL;
  if (cache->count >= cache->capacity) {
    return iree_ok_status();
  }
  loom_serve_text_checkpoint_t* checkpoint = NULL;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_checkpoint_adopt(model, &parked->state, &checkpoint));
  if (!checkpoint) {
    return iree_ok_status();
  }
  parked->endpoint.state = checkpoint;
  *out_entry = loom_serve_text_session_cache_insert(cache, &parked->endpoint,
                                                    &parked->lifetime);
  loom_serve_text_parked_unlink(list, parked);
  iree_allocator_free(list->host_allocator, parked);
  return iree_ok_status();
}
