// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/mirror.h"

#include <string.h>

struct loom_serve_text_mirror_t {
  // Allocator owning this record and the three copied views below it.
  iree_allocator_t host_allocator;
  // Borrowed ring and this request's identity in it.
  const loom_serve_text_shard_t* shard;
  loom_serve_text_shard_sequence_t sequence;
  // Copied request bytes the peer's pending entry borrows.
  iree_string_view_t body;
  // Copied session selector, empty for an untagged request.
  iree_string_view_t name;
  // Copied checkpoint selector, empty when none was given.
  iree_string_view_t checkpoint;
};

static bool loom_serve_text_ring_cancelled(
    const loom_serve_text_shard_t* shard,
    loom_serve_text_shard_sequence_t sequence) {
  uint64_t submission = 0;
  return shard && shard->vtable && sequence &&
         shard->vtable->cancelled(shard->self, sequence, &submission);
}

static bool loom_serve_text_mirror_is_open(void* self) {
  const loom_serve_text_mirror_t* mirror = self;
  return !loom_serve_text_ring_cancelled(mirror->shard, mirror->sequence);
}

static bool loom_serve_text_mirror_is_blocked(void* self) { return false; }

static iree_status_t loom_serve_text_mirror_begin(
    void* self, const loom_serve_text_chat_response_t* response) {
  return iree_ok_status();
}

static iree_status_t loom_serve_text_mirror_append(
    void* self, const loom_serve_text_chat_response_t* response,
    const loom_serve_text_chat_output_t* output,
    iree_string_builder_t* scratch) {
  return iree_ok_status();
}

static iree_status_t loom_serve_text_mirror_complete(
    void* self, const loom_serve_text_chat_response_t* response,
    iree_string_builder_t* content, iree_string_builder_t* reasoning,
    loom_serve_text_tool_calls_t* calls, iree_string_view_t finish_reason,
    iree_string_builder_t* scratch) {
  return iree_ok_status();
}

// The peer's translation failed. Nothing is delivered either way, so the
// status is consumed here and the request completes as far as this shard's
// bookkeeping is concerned. The originating shard reports its own outcome.
static iree_status_t loom_serve_text_mirror_fail(
    void* self, loom_serve_text_chat_flags_t flags, iree_status_t failure) {
  iree_status_ignore(failure);
  return iree_ok_status();
}

// Ready, never blocked, never any progress: a mirror must never be the reason
// a peer's epoch waits.
static iree_status_t loom_serve_text_mirror_publish(void* self,
                                                    bool* out_ready,
                                                    bool* out_progress) {
  *out_ready = true;
  *out_progress = false;
  return iree_ok_status();
}

static void loom_serve_text_mirror_free(loom_serve_text_mirror_t* mirror) {
  iree_allocator_free(mirror->host_allocator, mirror);
}

static void loom_serve_text_mirror_reject(void* self, iree_status_t failure) {
  iree_status_ignore(failure);
  loom_serve_text_mirror_free(self);
}

static void loom_serve_text_mirror_end(void* self, bool complete,
                                       iree_status_code_t code) {
  loom_serve_text_mirror_free(self);
}


// The vtable a mirror installs. Defined at file scope so a caller can ask
// whether a consumer is a mirror by identity rather than by behaviour.
static const loom_serve_text_consumer_vtable_t
    loom_serve_text_mirror_consumer_vtable = {
        .is_open = loom_serve_text_mirror_is_open,
        .is_blocked = loom_serve_text_mirror_is_blocked,
        .begin = loom_serve_text_mirror_begin,
        .append = loom_serve_text_mirror_append,
        .complete = loom_serve_text_mirror_complete,
        .fail = loom_serve_text_mirror_fail,
        .publish = loom_serve_text_mirror_publish,
        .reject = loom_serve_text_mirror_reject,
        .end = loom_serve_text_mirror_end};

bool loom_serve_text_mirror_owns(loom_serve_text_consumer_t consumer) {
  return consumer.vtable == &loom_serve_text_mirror_consumer_vtable;
}

struct loom_serve_text_ring_origin_t {
  iree_allocator_t host_allocator;
  loom_serve_text_consumer_t client;
  const loom_serve_text_shard_t* shard;
  loom_serve_text_shard_sequence_t sequence;
  bool gone;
  // Whether any output reached the client's stage.
  bool begun;
  // Why a peer refused the request, read when the ring first reports it
  // cancelled: the ring forgets it once every shard releases the request.
  iree_status_code_t refused;
  char reason[LOOM_SERVE_TEXT_SHARD_REASON_CAPACITY];
  iree_status_code_t code;
};

static bool loom_serve_text_ring_origin_gone(
    loom_serve_text_ring_origin_t* origin) {
  if (!origin->gone &&
      !origin->client.vtable->is_open(origin->client.self)) {
    origin->gone = true;
  }
  return origin->gone;
}

// A client this shard can no longer deliver to is gone for the whole ring:
// cancelling through it keeps every shard's row decisions identical, where a
// request-local abort here would retire the row on this shard alone.
static iree_status_t loom_serve_text_ring_origin_deliver(
    loom_serve_text_ring_origin_t* origin, iree_status_t status) {
  if (!iree_status_is_ok(status)) {
    origin->code = iree_status_code(status);
    iree_status_ignore(status);
    origin->gone = true;
  }
  return iree_ok_status();
}

static bool loom_serve_text_ring_origin_is_open(void* self) {
  loom_serve_text_ring_origin_t* origin = self;
  if (loom_serve_text_ring_origin_gone(origin)) {
    origin->shard->vtable->cancel(origin->shard->self, origin->sequence);
  }
  if (!loom_serve_text_ring_cancelled(origin->shard, origin->sequence)) {
    return true;
  }
  if (!origin->refused && origin->shard->vtable->rejection) {
    origin->shard->vtable->rejection(origin->shard->self, origin->sequence,
                                     &origin->refused, origin->reason);
  }
  return false;
}

static bool loom_serve_text_ring_origin_is_blocked(void* self) {
  loom_serve_text_ring_origin_t* origin = self;
  return !loom_serve_text_ring_origin_gone(origin) &&
         origin->client.vtable->is_blocked(origin->client.self);
}

static iree_status_t loom_serve_text_ring_origin_begin(
    void* self, const loom_serve_text_chat_response_t* response) {
  loom_serve_text_ring_origin_t* origin = self;
  origin->begun = true;
  if (loom_serve_text_ring_origin_gone(origin)) {
    return iree_ok_status();
  }
  return loom_serve_text_ring_origin_deliver(
      origin, origin->client.vtable->begin(origin->client.self, response));
}

static iree_status_t loom_serve_text_ring_origin_append(
    void* self, const loom_serve_text_chat_response_t* response,
    const loom_serve_text_chat_output_t* output,
    iree_string_builder_t* scratch) {
  loom_serve_text_ring_origin_t* origin = self;
  if (loom_serve_text_ring_origin_gone(origin)) {
    return iree_ok_status();
  }
  return loom_serve_text_ring_origin_deliver(
      origin, origin->client.vtable->append(origin->client.self, response,
                                            output, scratch));
}

static iree_status_t loom_serve_text_ring_origin_complete(
    void* self, const loom_serve_text_chat_response_t* response,
    iree_string_builder_t* content, iree_string_builder_t* reasoning,
    loom_serve_text_tool_calls_t* calls, iree_string_view_t finish_reason,
    iree_string_builder_t* scratch) {
  loom_serve_text_ring_origin_t* origin = self;
  if (loom_serve_text_ring_origin_gone(origin)) {
    return iree_ok_status();
  }
  return loom_serve_text_ring_origin_deliver(
      origin, origin->client.vtable->complete(origin->client.self, response,
                                              content, reasoning, calls,
                                              finish_reason, scratch));
}

static iree_status_t loom_serve_text_ring_origin_begin_sequence(
    void* self, iree_string_view_t handle, iree_host_size_t position) {
  loom_serve_text_ring_origin_t* origin = self;
  origin->begun = true;
  if (loom_serve_text_ring_origin_gone(origin)) {
    return iree_ok_status();
  }
  return loom_serve_text_ring_origin_deliver(
      origin, origin->client.vtable->begin_sequence(origin->client.self, handle,
                                                    position));
}

static iree_status_t loom_serve_text_ring_origin_append_sequence(
    void* self, iree_string_view_t handle, iree_host_size_t position,
    iree_host_size_t count, const int32_t* tokens,
    iree_const_byte_span_t bytes, bool final) {
  loom_serve_text_ring_origin_t* origin = self;
  if (loom_serve_text_ring_origin_gone(origin)) {
    return iree_ok_status();
  }
  return loom_serve_text_ring_origin_deliver(
      origin,
      origin->client.vtable->append_sequence(origin->client.self, handle,
                                             position, count, tokens, bytes,
                                             final));
}

static iree_status_t loom_serve_text_ring_origin_fail(
    void* self, loom_serve_text_chat_flags_t flags, iree_status_t failure) {
  loom_serve_text_ring_origin_t* origin = self;
  origin->begun = true;
  if (loom_serve_text_ring_origin_gone(origin)) {
    iree_status_ignore(failure);
    return iree_ok_status();
  }
  return loom_serve_text_ring_origin_deliver(
      origin, origin->client.vtable->fail(origin->client.self, flags, failure));
}

static iree_status_t loom_serve_text_ring_origin_publish(void* self,
                                                         bool* out_ready,
                                                         bool* out_progress) {
  loom_serve_text_ring_origin_t* origin = self;
  *out_ready = true;
  *out_progress = false;
  if (loom_serve_text_ring_origin_gone(origin)) {
    return iree_ok_status();
  }
  iree_status_t status = origin->client.vtable->publish(
      origin->client.self, out_ready, out_progress);
  if (!iree_status_is_ok(status)) {
    // A send the transport refused means the client is gone even before the
    // connection records its failure; is_open then cancels through the ring.
    loom_serve_text_ring_origin_deliver(origin, status);
    *out_ready = true;
    *out_progress = false;
  }
  return iree_ok_status();
}

static void loom_serve_text_ring_origin_reject(void* self,
                                               iree_status_t failure) {
  loom_serve_text_ring_origin_t* origin = self;
  const loom_serve_text_consumer_t client = origin->client;
  iree_allocator_free(origin->host_allocator, origin);
  client.vtable->reject(client.self, failure);
}

// A peer that refused the request before any shard placed it gave the ring
// its reason, which this client is still owed as an error response.
static void loom_serve_text_ring_origin_end(void* self, bool complete,
                                            iree_status_code_t code) {
  loom_serve_text_ring_origin_t* origin = self;
  const loom_serve_text_consumer_t client = origin->client;
  const bool gone = loom_serve_text_ring_origin_gone(origin);
  iree_status_t refusal = iree_ok_status();
  if (!complete && !gone && !origin->begun && origin->refused) {
    refusal = iree_make_status(origin->refused, "%s", origin->reason);
  }
  const iree_status_code_t failure = origin->code;
  iree_allocator_free(origin->host_allocator, origin);
  if (!iree_status_is_ok(refusal)) {
    client.vtable->reject(client.self, refusal);
    return;
  }
  client.vtable->end(client.self, complete && !gone,
                     code      ? code
                     : failure ? failure
                     : gone    ? IREE_STATUS_CANCELLED
                               : IREE_STATUS_OK);
}

static const loom_serve_text_consumer_vtable_t
    loom_serve_text_ring_origin_chat_vtable = {
        .is_open = loom_serve_text_ring_origin_is_open,
        .is_blocked = loom_serve_text_ring_origin_is_blocked,
        .begin = loom_serve_text_ring_origin_begin,
        .append = loom_serve_text_ring_origin_append,
        .complete = loom_serve_text_ring_origin_complete,
        .fail = loom_serve_text_ring_origin_fail,
        .publish = loom_serve_text_ring_origin_publish,
        .reject = loom_serve_text_ring_origin_reject,
        .end = loom_serve_text_ring_origin_end};

static const loom_serve_text_consumer_vtable_t
    loom_serve_text_ring_origin_sequence_vtable = {
        .is_open = loom_serve_text_ring_origin_is_open,
        .is_blocked = loom_serve_text_ring_origin_is_blocked,
        .begin = loom_serve_text_ring_origin_begin,
        .append = loom_serve_text_ring_origin_append,
        .complete = loom_serve_text_ring_origin_complete,
        .begin_sequence = loom_serve_text_ring_origin_begin_sequence,
        .append_sequence = loom_serve_text_ring_origin_append_sequence,
        .fail = loom_serve_text_ring_origin_fail,
        .publish = loom_serve_text_ring_origin_publish,
        .reject = loom_serve_text_ring_origin_reject,
        .end = loom_serve_text_ring_origin_end};

iree_status_t loom_serve_text_ring_origin_allocate(
    iree_allocator_t host_allocator,
    loom_serve_text_ring_origin_t** out_origin) {
  *out_origin = NULL;
  loom_serve_text_ring_origin_t* origin = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, sizeof(*origin),
                                             (void**)&origin));
  memset(origin, 0, sizeof(*origin));
  origin->host_allocator = host_allocator;
  *out_origin = origin;
  return iree_ok_status();
}

void loom_serve_text_ring_origin_free(loom_serve_text_ring_origin_t* origin) {
  if (origin) {
    iree_allocator_free(origin->host_allocator, origin);
  }
}

loom_serve_text_consumer_t loom_serve_text_ring_origin_attach(
    loom_serve_text_ring_origin_t* origin, loom_serve_text_consumer_t client,
    const loom_serve_text_shard_t* shard,
    loom_serve_text_shard_sequence_t sequence) {
  if (!origin) {
    return client;
  }
  origin->client = client;
  origin->shard = shard;
  origin->sequence = sequence;
  return (loom_serve_text_consumer_t){
      .self = origin,
      .vtable = client.vtable->begin_sequence
                    ? &loom_serve_text_ring_origin_sequence_vtable
                    : &loom_serve_text_ring_origin_chat_vtable};
}

iree_status_t loom_serve_text_mirror_allocate(
    const loom_serve_text_shard_t* shard,
    loom_serve_text_shard_sequence_t sequence, iree_string_view_t body,
    iree_string_view_t name, iree_string_view_t checkpoint,
    iree_allocator_t host_allocator,
    loom_serve_text_mirror_t** out_mirror,
    loom_serve_text_consumer_t* out_consumer) {
  *out_mirror = NULL;
  *out_consumer = (loom_serve_text_consumer_t){0};
  iree_host_size_t allocation_size = 0;
  iree_host_size_t body_offset = 0, name_offset = 0, checkpoint_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(loom_serve_text_mirror_t), &allocation_size,
      IREE_STRUCT_FIELD(body.size, char, &body_offset),
      IREE_STRUCT_FIELD(name.size, char, &name_offset),
      IREE_STRUCT_FIELD(checkpoint.size, char, &checkpoint_offset)));
  loom_serve_text_mirror_t* mirror = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, allocation_size, (void**)&mirror));
  mirror->host_allocator = host_allocator;
  mirror->shard = shard;
  mirror->sequence = sequence;
  char* storage = (char*)mirror;
  if (body.size) {
    memcpy(storage + body_offset, body.data, body.size);
  }
  if (name.size) {
    memcpy(storage + name_offset, name.data, name.size);
  }
  if (checkpoint.size) {
    memcpy(storage + checkpoint_offset, checkpoint.data, checkpoint.size);
  }
  mirror->body = iree_make_string_view(storage + body_offset, body.size);
  mirror->name = iree_make_string_view(storage + name_offset, name.size);
  mirror->checkpoint =
      iree_make_string_view(storage + checkpoint_offset, checkpoint.size);
  *out_mirror = mirror;
  *out_consumer =
      (loom_serve_text_consumer_t){
          .self = mirror,
          .vtable = &loom_serve_text_mirror_consumer_vtable};
  return iree_ok_status();
}

iree_string_view_t loom_serve_text_mirror_body(
    const loom_serve_text_mirror_t* mirror) {
  return mirror->body;
}

iree_string_view_t loom_serve_text_mirror_name(
    const loom_serve_text_mirror_t* mirror) {
  return mirror->name;
}

iree_string_view_t loom_serve_text_mirror_checkpoint(
    const loom_serve_text_mirror_t* mirror) {
  return mirror->checkpoint;
}
