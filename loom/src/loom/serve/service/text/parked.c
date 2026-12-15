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
    loom_serve_text_parked_list_t* list, loom_serve_text_telemetry_t* telemetry,
    bool persist) {
  while (list->first) {
    loom_serve_text_parked_t* parked = list->first;
    loom_serve_text_parked_unlink(list, parked);
    loom_serve_text_telemetry_session_end(telemetry, &parked->lifetime);
    loom_serve_text_chat_completion_deinitialize(&parked->endpoint.completion);
    if (persist) {
      iree_status_ignore(loom_runtime_snapshot_persist(parked->state.snapshot));
    }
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

// Fixed fields of a parked conversation's snapshot tag, followed by its name,
// its transcript and its consumed IDs. Host-endian, like the file around it.
typedef struct loom_serve_text_parked_tag_t {
  char magic[4];
  uint32_t version;
  uint32_t name_length;
  uint32_t reusable;
  uint64_t transcript_length;
  uint64_t endpoint_position;
  int32_t endpoint_token;
  uint32_t boundary;
  uint32_t position;
  uint32_t source_position;
  uint32_t has_prediction;
  int32_t token;
  uint32_t lifetime_position;
  uint32_t reserved;
  uint64_t resident_tokens;
  uint64_t consumed_length;
} loom_serve_text_parked_tag_t;

static const char loom_serve_text_parked_magic[4] = {'L', 'K', 'V', 'P'};

iree_status_t loom_serve_text_parked_describe(
    const loom_serve_text_session_lifetime_t* lifetime,
    const loom_serve_text_checkpoint_entry_t* endpoint,
    iree_allocator_t host_allocator) {
  loom_serve_text_parked_state_t state;
  loom_serve_text_checkpoint_describe(endpoint->state, &state);
  const iree_string_view_t name = iree_make_cstring_view(lifetime->name);
  const iree_string_view_t transcript = endpoint->completion.transcript;
  if (!state.snapshot || !name.size || !endpoint->completion.storage ||
      endpoint->completion.media.count) {
    return iree_ok_status();
  }
  iree_const_byte_span_t consumed = iree_const_byte_span_empty();
  if (endpoint->completion.consumed_tokens) {
    consumed = iree_make_const_byte_span(
        iree_vm_buffer_const_data(endpoint->completion.consumed_tokens),
        iree_vm_buffer_length(endpoint->completion.consumed_tokens));
  }
  loom_serve_text_parked_tag_t header = {
      .version = 2,
      .name_length = (uint32_t)name.size,
      .reusable = endpoint->completion.reusable,
      .transcript_length = transcript.size,
      .endpoint_position = endpoint->position,
      .endpoint_token = endpoint->token,
      .boundary = (uint32_t)endpoint->boundary,
      .position = state.position,
      .source_position = state.source_position,
      .has_prediction = state.has_prediction,
      .token = state.token,
      .lifetime_position = lifetime->position,
      .resident_tokens = lifetime->resident_tokens,
      .consumed_length = consumed.data_length,
  };
  memcpy(header.magic, loom_serve_text_parked_magic, sizeof(header.magic));
  const iree_host_size_t length =
      sizeof(header) + name.size + transcript.size + consumed.data_length;
  uint8_t* tag = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, length, (void**)&tag));
  memcpy(tag, &header, sizeof(header));
  memcpy(tag + sizeof(header), name.data, name.size);
  memcpy(tag + sizeof(header) + name.size, transcript.data, transcript.size);
  if (consumed.data_length) {
    memcpy(tag + sizeof(header) + name.size + transcript.size, consumed.data,
           consumed.data_length);
  }
  iree_status_t status = loom_runtime_snapshot_set_tag(
      state.snapshot, iree_make_const_byte_span(tag, length));
  iree_allocator_free(host_allocator, tag);
  return status;
}

static void loom_serve_text_parked_append(loom_serve_text_parked_list_t* list,
                                          loom_serve_text_parked_t* parked) {
  parked->next = NULL;
  parked->previous = list->last;
  if (list->last) {
    list->last->next = parked;
  } else {
    list->first = parked;
  }
  list->last = parked;
  ++list->count;
}

// Rebuilds one parked conversation from its snapshot's tag. A tag that does
// not describe one leaves *out_parked NULL.
static iree_status_t loom_serve_text_parked_decode(
    loom_serve_text_parked_list_t* list, loom_runtime_snapshot_t* snapshot,
    uint64_t id, loom_serve_text_parked_t** out_parked) {
  *out_parked = NULL;
  const iree_const_byte_span_t tag = loom_runtime_snapshot_tag(snapshot);
  loom_serve_text_parked_tag_t header;
  if (tag.data_length < sizeof(header)) {
    return iree_ok_status();
  }
  memcpy(&header, tag.data, sizeof(header));
  if (memcmp(header.magic, loom_serve_text_parked_magic,
             sizeof(header.magic)) != 0 ||
      header.version != 2 || !header.name_length ||
      header.name_length >=
          sizeof(((loom_serve_text_session_lifetime_t*)0)->name) ||
      header.transcript_length >
          tag.data_length - sizeof(header) - header.name_length ||
      header.consumed_length > tag.data_length - sizeof(header) -
                                   header.name_length -
                                   header.transcript_length ||
      header.consumed_length % sizeof(int32_t) ||
      sizeof(header) + header.name_length + header.transcript_length +
              header.consumed_length !=
          tag.data_length) {
    return iree_ok_status();
  }
  const uint8_t* name = tag.data + sizeof(header);
  const uint8_t* transcript = name + header.name_length;
  const uint8_t* consumed = transcript + header.transcript_length;
  loom_serve_text_parked_t* parked = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(list->host_allocator,
                                             sizeof(*parked), (void**)&parked));
  iree_status_t status = iree_vm_buffer_clone(
      IREE_VM_BUFFER_ACCESS_FLAG_READ,
      iree_make_const_byte_span(transcript, header.transcript_length), 1,
      list->host_allocator, &parked->endpoint.completion.storage);
  if (iree_status_is_ok(status) && header.consumed_length) {
    status = iree_vm_buffer_clone(
        IREE_VM_BUFFER_ACCESS_FLAG_READ,
        iree_make_const_byte_span(consumed, header.consumed_length),
        sizeof(int32_t), list->host_allocator,
        &parked->endpoint.completion.consumed_tokens);
  }
  iree_const_byte_span_t bytes = iree_const_byte_span_empty();
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_map_read(
        parked->endpoint.completion.storage, 0,
        iree_vm_buffer_length(parked->endpoint.completion.storage), &bytes);
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_text_chat_completion_deinitialize(&parked->endpoint.completion);
    iree_allocator_free(list->host_allocator, parked);
    return status;
  }
  parked->endpoint.completion.transcript =
      iree_make_string_view((const char*)bytes.data, bytes.data_length);
  parked->endpoint.completion.reusable = header.reusable != 0;
  parked->endpoint.position = (iree_host_size_t)header.endpoint_position;
  parked->endpoint.token = header.endpoint_token;
  parked->endpoint.boundary = (loom_serve_text_chat_boundary_t)header.boundary;
  memcpy(parked->lifetime.name, name, header.name_length);
  parked->lifetime.name[header.name_length] = 0;
  parked->lifetime.position = header.lifetime_position;
  parked->lifetime.resident_tokens = (iree_host_size_t)header.resident_tokens;
  parked->lifetime.serial = id;
  parked->lifetime.id = id;
  parked->state = (loom_serve_text_parked_state_t){
      .snapshot = snapshot,
      .position = header.position,
      .source_position = header.source_position,
      .has_prediction = header.has_prediction != 0,
      .token = header.token,
  };
  *out_parked = parked;
  return iree_ok_status();
}

iree_status_t loom_serve_text_parked_recover(
    loom_serve_text_parked_list_t* list, loom_serve_text_model_t* model,
    bool adopt) {
  iree_status_t status = iree_ok_status();
  uint64_t id = UINT64_C(1) << 62;
  for (loom_runtime_snapshot_t* snapshot =
           loom_serve_text_model_recover_snapshot(model);
       snapshot; snapshot = loom_serve_text_model_recover_snapshot(model)) {
    loom_serve_text_parked_t* parked = NULL;
    if (adopt && iree_status_is_ok(status)) {
      status = loom_serve_text_parked_decode(list, snapshot, ++id, &parked);
    }
    if (!parked) {
      loom_runtime_snapshot_release(snapshot);
      continue;
    }
    loom_serve_text_parked_t* older = loom_serve_text_parked_find(
        list, iree_make_cstring_view(parked->lifetime.name));
    if (older) {
      loom_serve_text_parked_unlink(list, older);
      loom_serve_text_chat_completion_deinitialize(&older->endpoint.completion);
      loom_runtime_snapshot_release(older->state.snapshot);
      iree_allocator_free(list->host_allocator, older);
    }
    loom_serve_text_parked_append(list, parked);
  }
  return status;
}

void loom_serve_text_parked_discard(loom_serve_text_parked_list_t* list,
                                    loom_serve_text_parked_t* parked,
                                    loom_serve_text_telemetry_t* telemetry) {
  loom_serve_text_parked_unlink(list, parked);
  loom_serve_text_telemetry_session_end(telemetry, &parked->lifetime);
  loom_serve_text_chat_completion_deinitialize(&parked->endpoint.completion);
  loom_runtime_snapshot_release(parked->state.snapshot);
  iree_allocator_free(list->host_allocator, parked);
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
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(list->host_allocator,
                                             sizeof(*parked), (void**)&parked));
  loom_serve_text_session_cache_take(cache, entry, &parked->endpoint,
                                     &parked->lifetime);
  loom_serve_text_checkpoint_detach(parked->endpoint.state, &parked->state);
  parked->endpoint.state = NULL;
  loom_serve_text_parked_append(list, parked);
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
