// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/checkpoint_registry.h"

#include <string.h>

iree_status_t loom_serve_text_checkpoint_registry_initialize(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_serve_text_checkpoint_registry_t* out_registry) {
  *out_registry = (loom_serve_text_checkpoint_registry_t){
      .host_allocator = host_allocator, .capacity = capacity};
  if (!capacity) {
    return iree_ok_status();
  }
  iree_host_size_t storage_length = 0, names_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      0, &storage_length,
      IREE_STRUCT_FIELD(capacity, loom_serve_text_checkpoint_entry_t, NULL),
      IREE_STRUCT_ARRAY_FIELD(capacity, sizeof(*out_registry->names), char,
                              &names_offset)));
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, storage_length,
                                             (void**)&out_registry->entries));
  out_registry->names =
      (char (*)[65])((uint8_t*)out_registry->entries + names_offset);
  return iree_ok_status();
}

void loom_serve_text_checkpoint_registry_reset(
    loom_serve_text_checkpoint_registry_t* registry,
    iree_status_code_t terminal_code) {
  for (iree_host_size_t i = 0; registry->entries && i < registry->capacity;
       ++i) {
    loom_serve_text_checkpoint_entry_t* entry = &registry->entries[i];
    if (terminal_code == IREE_STATUS_OK) {
      loom_serve_text_checkpoint_release(entry->state);
    }
    loom_serve_text_chat_completion_deinitialize(&entry->completion);
    memset(entry, 0, sizeof(*entry));
    registry->names[i][0] = 0;
  }
}

void loom_serve_text_checkpoint_registry_deinitialize(
    loom_serve_text_checkpoint_registry_t* registry) {
  iree_allocator_free(registry->host_allocator, registry->entries);
  memset(registry, 0, sizeof(*registry));
}

loom_serve_text_checkpoint_entry_t* loom_serve_text_checkpoint_registry_find(
    loom_serve_text_checkpoint_registry_t* registry, iree_string_view_t name) {
  for (iree_host_size_t i = 0; name.size && i < registry->capacity; ++i) {
    if (iree_string_view_equal(name,
                               iree_make_cstring_view(registry->names[i]))) {
      return &registry->entries[i];
    }
  }
  return NULL;
}

void loom_serve_text_checkpoint_registry_publish(
    loom_serve_text_checkpoint_registry_t* registry,
    loom_serve_text_checkpoint_entry_t* entry, iree_string_view_t name) {
  char* target = registry->names[entry - registry->entries];
  memcpy(target, name.data, name.size);
  target[name.size] = 0;
}

void loom_serve_text_checkpoint_registry_release(
    loom_serve_text_checkpoint_registry_t* registry,
    loom_serve_text_checkpoint_entry_t* entry) {
  loom_serve_text_checkpoint_entry_release(entry);
  registry->names[entry - registry->entries][0] = 0;
}

loom_serve_text_checkpoint_entry_t*
loom_serve_text_checkpoint_registry_available(
    loom_serve_text_checkpoint_registry_t* registry) {
  for (iree_host_size_t i = 0; i < registry->capacity; ++i) {
    if (!registry->entries[i].state) {
      return &registry->entries[i];
    }
  }
  return NULL;
}

iree_status_t loom_serve_text_checkpoint_entry_submit_pin(
    loom_serve_text_checkpoint_entry_t* entry, loom_serve_text_row_t* row,
    const loom_serve_text_chat_completion_t* completion,
    loom_runtime_execution_frontier_t* out_frontier) {
  IREE_RETURN_IF_ERROR(
      loom_serve_text_row_submit_pin(row, &entry->state, out_frontier));
  if (entry->state) {
    loom_serve_text_chat_completion_retain(completion, &entry->completion);
    entry->position = loom_serve_text_row_position(row);
    entry->token = loom_serve_text_row_token(row);
    entry->boundary = loom_serve_text_row_is_eos(row)
                          ? LOOM_SERVE_TEXT_CHAT_BOUNDARY_TERMINATED
                          : LOOM_SERVE_TEXT_CHAT_BOUNDARY_OPEN;
  }
  return iree_ok_status();
}

void loom_serve_text_checkpoint_entry_retain(
    const loom_serve_text_checkpoint_entry_t* source,
    loom_serve_text_checkpoint_entry_t* target) {
  *target = (loom_serve_text_checkpoint_entry_t){.state = source->state,
                                                 .position = source->position,
                                                 .token = source->token,
                                                 .boundary = source->boundary};
  loom_serve_text_checkpoint_retain(target->state);
  loom_serve_text_chat_completion_retain(&source->completion,
                                         &target->completion);
}

void loom_serve_text_checkpoint_entry_release(
    loom_serve_text_checkpoint_entry_t* entry) {
  loom_serve_text_checkpoint_release(entry->state);
  loom_serve_text_chat_completion_deinitialize(&entry->completion);
  memset(entry, 0, sizeof(*entry));
}

iree_status_t loom_serve_text_checkpoint_entry_verify(
    const loom_serve_text_checkpoint_entry_t* entry) {
  if (!entry) {
    return iree_ok_status();
  }
  bool resident = false;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_checkpoint_prefetch(entry->state, &resident));
  return resident ? iree_ok_status()
                  : iree_status_from_code(IREE_STATUS_DEFERRED);
}
