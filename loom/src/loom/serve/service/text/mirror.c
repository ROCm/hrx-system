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
  // Copied request bytes the peer's pending entry borrows.
  iree_string_view_t body;
  // Copied session selector, empty for an untagged request.
  iree_string_view_t name;
  // Copied checkpoint selector, empty when none was given.
  iree_string_view_t checkpoint;
};

static bool loom_serve_text_mirror_is_open(void* self) { return true; }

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

static iree_status_t loom_serve_text_mirror_reject(void* self,
                                                   iree_status_t failure) {
  iree_status_ignore(failure);
  loom_serve_text_mirror_free(self);
  return iree_ok_status();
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

iree_status_t loom_serve_text_mirror_allocate(
    iree_string_view_t body, iree_string_view_t name,
    iree_string_view_t checkpoint, iree_allocator_t host_allocator,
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
