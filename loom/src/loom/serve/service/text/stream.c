// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/stream.h"

#include <string.h>

#include "loom/service/outcome.h"

typedef struct loom_serve_text_stream_span_range_t {
  // Source-assigned visible output channel.
  loom_serve_text_chat_output_kind_t kind;
  // First byte in the block's owned storage.
  iree_host_size_t offset;
  // Number of bytes in this span.
  iree_host_size_t length;
} loom_serve_text_stream_span_range_t;

struct loom_serve_text_stream_block_t {
  // Owned bytes, addressed by offsets while the builder grows.
  iree_string_builder_t storage;
  // Ordered source spans; allocation remains reusable across publications.
  loom_serve_text_stream_span_range_t* ranges;
  // Number of complete spans in this block.
  iree_host_size_t count;
  // Allocated span capacity, reused across publications.
  iree_host_size_t capacity;
  // Final output, including an empty successful or failed completion.
  bool complete;
};

struct loom_serve_text_stream_t {
  // Typed output dispatch for the service's ownership of this receipt.
  loom_serve_text_sink_t base;
  // Allocator owning this receipt, its name tail, and output blocks.
  iree_allocator_t host_allocator;
  // Caller ownership, consumed only by close on the serialized owner.
  bool caller_open;
  // Execution ownership, consumed after every source/CPU borrower retires.
  bool service_open;
  // Owner-visible delivery credit; workers never access this field.
  bool published;
  // Terminal status visible to the caller, written only on the owner.
  iree_status_t status;
  // CPU-written output, exchanged with delivery only after its loan retires.
  loom_serve_text_stream_block_t staging;
  // Caller-visible block, independently consumable during CPU collection.
  loom_serve_text_stream_block_t delivery;
  // Moved final answer storage, independent of retained canonical history.
  iree_string_builder_t content;
  // Moved final reasoning storage, independent of the model's source VM.
  iree_string_builder_t reasoning;
  // Moved complete tool transaction; no partial calls are observable.
  loom_serve_text_tool_calls_t calls;
  // CPU-written final view, exposed only after successful owner retirement.
  loom_serve_text_stream_result_t result;
};

static void loom_serve_text_stream_block_reset(
    loom_serve_text_stream_block_t* block) {
  iree_string_builder_reset(&block->storage);
  block->count = 0;
  block->complete = false;
}

static void loom_serve_text_stream_block_deinitialize(
    loom_serve_text_stream_block_t* block) {
  iree_allocator_free(block->storage.allocator, block->ranges);
  iree_string_builder_deinitialize(&block->storage);
}

static void loom_serve_text_stream_release(loom_serve_text_stream_t* stream) {
  if (!stream->caller_open && !stream->service_open) {
    iree_status_free(stream->status);
    loom_serve_text_stream_block_deinitialize(&stream->staging);
    loom_serve_text_stream_block_deinitialize(&stream->delivery);
    iree_string_builder_deinitialize(&stream->content);
    iree_string_builder_deinitialize(&stream->reasoning);
    loom_serve_text_tool_calls_deinitialize(&stream->calls);
    iree_allocator_free(stream->host_allocator, stream);
  }
}

static bool loom_serve_text_stream_open(const loom_serve_text_sink_t* base) {
  const loom_serve_text_stream_t* stream =
      (const loom_serve_text_stream_t*)base;
  return stream->caller_open;
}

static bool loom_serve_text_stream_blocked(const loom_serve_text_sink_t* base) {
  const loom_serve_text_stream_t* stream =
      (const loom_serve_text_stream_t*)base;
  return stream->published &&
         (stream->staging.count || stream->staging.complete);
}

static iree_status_t loom_serve_text_stream_begin(
    loom_serve_text_sink_t* base, const loom_serve_text_response_t* response) {
  return iree_ok_status();
}

static iree_status_t loom_serve_text_stream_append(
    loom_serve_text_sink_t* base, const loom_serve_text_response_t* response,
    const loom_serve_text_chat_output_t* output,
    iree_string_builder_t* scratch) {
  loom_serve_text_stream_t* stream = (loom_serve_text_stream_t*)base;
  loom_serve_text_stream_block_t* block = &stream->staging;
  if (block->count == block->capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        stream->host_allocator, 4, sizeof(*block->ranges), &block->capacity,
        (void**)&block->ranges));
  }
  const loom_serve_text_stream_span_range_t range = {
      .kind = output->kind,
      .offset = iree_string_builder_size(&block->storage),
      .length = output->text.size};
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_string(&block->storage, output->text));
  block->ranges[block->count++] = range;
  return iree_ok_status();
}

static iree_status_t loom_serve_text_stream_complete(
    loom_serve_text_sink_t* base, const loom_serve_text_response_t* response,
    iree_string_builder_t* content, iree_string_builder_t* reasoning,
    loom_serve_text_tool_calls_t* calls, iree_string_view_t finish_reason,
    iree_string_builder_t* scratch) {
  loom_serve_text_stream_t* stream = (loom_serve_text_stream_t*)base;
  const iree_string_view_t model_name = stream->result.response.model_name;
  stream->content = *content;
  iree_string_builder_initialize(content->allocator, content);
  stream->reasoning = *reasoning;
  iree_string_builder_initialize(reasoning->allocator, reasoning);
  stream->calls = *calls;
  loom_serve_text_tool_calls_initialize(calls->storage.allocator, calls);
  stream->result = (loom_serve_text_stream_result_t){
      .response = *response,
      .content = iree_string_builder_view(&stream->content),
      .reasoning = iree_string_builder_view(&stream->reasoning),
      .calls = &stream->calls,
      .finish_reason = finish_reason};
  stream->result.response.model_name = model_name;
  stream->staging.complete = true;
  return iree_ok_status();
}

static iree_status_t loom_serve_text_stream_stage_error(
    loom_serve_text_sink_t* base, iree_status_code_t code,
    iree_string_view_t explanation) {
  loom_serve_text_stream_t* stream = (loom_serve_text_stream_t*)base;
  loom_serve_text_stream_block_reset(&stream->staging);
  stream->staging.complete = true;
  return iree_ok_status();
}

static iree_status_t loom_serve_text_stream_publish(
    loom_serve_text_sink_t* base, loom_service_publication_t* out_result) {
  loom_serve_text_stream_t* stream = (loom_serve_text_stream_t*)base;
  if (!stream->staging.count && !stream->staging.complete) {
    *out_result = LOOM_SERVICE_PUBLICATION_EMPTY;
  } else if (stream->published) {
    *out_result = LOOM_SERVICE_PUBLICATION_BLOCKED;
  } else {
    const loom_serve_text_stream_block_t reusable = stream->delivery;
    stream->delivery = stream->staging;
    stream->staging = reusable;
    stream->published = true;
    *out_result = LOOM_SERVICE_PUBLICATION_MOVED;
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_text_stream_reply_error(
    loom_serve_text_sink_t* base, iree_status_code_t code,
    iree_string_view_t explanation, bool* out_delivered) {
  *out_delivered = loom_serve_text_stream_open(base);
  return iree_ok_status();
}

static iree_status_t loom_serve_text_stream_unavailable(
    loom_serve_text_sink_t* base, iree_status_code_t code,
    bool* out_delivered) {
  *out_delivered = loom_serve_text_stream_open(base);
  return iree_ok_status();
}

static void loom_serve_text_stream_end(loom_serve_text_sink_t* base,
                                       bool published,
                                       iree_status_t work_status,
                                       iree_status_t delivery_status,
                                       const iree_status_t model_failure) {
  loom_serve_text_stream_t* stream = (loom_serve_text_stream_t*)base;
  if (!published) {
    stream->published = false;
    if (stream->caller_open && iree_status_is_ok(work_status) &&
        !iree_status_is_ok(model_failure)) {
      work_status = iree_status_clone(model_failure);
    }
  }
  stream->status = iree_status_join(work_status, delivery_status);
  if (!published && iree_status_is_ok(stream->status)) {
    stream->status = iree_status_from_code(IREE_STATUS_CANCELLED);
  }
  stream->service_open = false;
  loom_serve_text_stream_release(stream);
}

iree_status_t loom_serve_text_stream_allocate(
    iree_string_view_t model_name, loom_serve_text_request_t* request,
    iree_allocator_t host_allocator, loom_serve_text_stream_t** out_stream,
    loom_serve_text_submission_t* out_submission) {
  *out_stream = NULL;
  *out_submission = (loom_serve_text_submission_t){0};
  if (iree_allocator_is_null(request->body.allocator)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "native text input requires an owning builder");
  }
  iree_host_size_t allocation_size = 0;
  iree_host_size_t model_offset = 0, session_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(loom_serve_text_stream_t), &allocation_size,
      IREE_STRUCT_FIELD(model_name.size, char, &model_offset),
      IREE_STRUCT_FIELD(request->session.size, char, &session_offset)));
  loom_serve_text_stream_t* stream = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, allocation_size, (void**)&stream));
  iree_byte_span_t body =
      iree_make_byte_span(request->body.buffer, request->body.size);
  iree_status_t status = iree_byte_sequence_create_from_span_move(
      &body, request->body.allocator, &out_submission->body);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(host_allocator, stream);
    return status;
  }
  stream->host_allocator = host_allocator;
  stream->caller_open = true;
  stream->service_open = true;
  char* storage = (char*)stream;
  memcpy(storage + model_offset, model_name.data, model_name.size);
  if (request->session.size) {
    memcpy(storage + session_offset, request->session.data,
           request->session.size);
  }
  stream->result.response.model_name =
      iree_make_string_view(storage + model_offset, model_name.size);
  out_submission->name =
      iree_make_string_view(storage + session_offset, request->session.size);
  iree_string_builder_initialize(host_allocator, &stream->staging.storage);
  iree_string_builder_initialize(host_allocator, &stream->delivery.storage);
  iree_string_builder_initialize(host_allocator, &stream->content);
  iree_string_builder_initialize(host_allocator, &stream->reasoning);
  loom_serve_text_tool_calls_initialize(host_allocator, &stream->calls);
  *request = (loom_serve_text_request_t){0};
  *out_stream = stream;
  static const loom_serve_text_sink_vtable_t vtable = {
      .is_open = loom_serve_text_stream_open,
      .is_blocked = loom_serve_text_stream_blocked,
      .begin = loom_serve_text_stream_begin,
      .append = loom_serve_text_stream_append,
      .complete = loom_serve_text_stream_complete,
      .stage_error = loom_serve_text_stream_stage_error,
      .publish = loom_serve_text_stream_publish,
      .reply_error = loom_serve_text_stream_reply_error,
      .end = loom_serve_text_stream_end,
      .unavailable = loom_serve_text_stream_unavailable};
  stream->base.vtable = &vtable;
  out_submission->sink = &stream->base;
  return iree_ok_status();
}

const loom_serve_text_stream_block_t* loom_serve_text_stream_peek(
    const loom_serve_text_stream_t* stream) {
  return stream->published ? &stream->delivery : NULL;
}

iree_host_size_t loom_serve_text_stream_block_count(
    const loom_serve_text_stream_block_t* block) {
  return block->count;
}

loom_serve_text_stream_span_t loom_serve_text_stream_block_at(
    const loom_serve_text_stream_block_t* block, iree_host_size_t index) {
  const loom_serve_text_stream_span_range_t range = block->ranges[index];
  return (loom_serve_text_stream_span_t){
      .kind = range.kind,
      .text = iree_make_string_view(
          iree_string_builder_buffer(&block->storage) + range.offset,
          range.length)};
}

void loom_serve_text_stream_consume(loom_serve_text_stream_t* stream) {
  loom_serve_text_stream_block_reset(&stream->delivery);
  stream->published = false;
}

bool loom_serve_text_stream_is_complete(
    const loom_serve_text_stream_t* stream) {
  return !stream->service_open && !stream->published;
}

iree_status_t loom_serve_text_stream_status(
    const loom_serve_text_stream_t* stream) {
  return iree_status_clone(stream->status);
}

const loom_serve_text_stream_result_t* loom_serve_text_stream_result(
    const loom_serve_text_stream_t* stream) {
  return !stream->service_open && iree_status_is_ok(stream->status)
             ? &stream->result
             : NULL;
}

void loom_serve_text_stream_close(loom_serve_text_stream_t* stream) {
  stream->caller_open = false;
  stream->published = false;
  loom_serve_text_stream_release(stream);
}
