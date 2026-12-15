// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/input_count.h"

#include <string.h>

#include "loom/serve/service/text/http.h"
#include "loom/service/telemetry/record.h"

iree_status_t loom_serve_text_input_count_initialize(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_serve_text_input_count_t* out_queue) {
  *out_queue = (loom_serve_text_input_count_t){.host_allocator = host_allocator,
                                               .capacity = capacity};
  return iree_allocator_malloc_array(host_allocator, capacity,
                                     sizeof(*out_queue->requests),
                                     (void**)&out_queue->requests);
}

void loom_serve_text_input_count_deinitialize(
    loom_serve_text_input_count_t* queue) {
  iree_allocator_free(queue->host_allocator, queue->requests);
  memset(queue, 0, sizeof(*queue));
}

static void loom_serve_text_input_count_remove(
    loom_serve_text_input_count_t* queue, iree_host_size_t index) {
  iree_byte_sequence_release(queue->requests[index].body);
  --queue->count;
  memmove(queue->requests + index, queue->requests + index + 1,
          (queue->count - index) * sizeof(*queue->requests));
}

void loom_serve_text_input_count_enqueue(
    loom_serve_text_input_count_t* queue, loom_serve_http_claim_t* claim,
    loom_serve_text_receipt_t receipt, loom_serve_text_telemetry_t* telemetry) {
  const loom_serve_http_request_t* request =
      loom_serve_http_claim_request(claim);
  iree_string_view_t header;
  if (loom_serve_http_request_lookup_header(request, IREE_SV("X-Loom-Session"),
                                            &header) ||
      loom_serve_http_request_lookup_header(
          request, IREE_SV("X-Loom-Checkpoint"), &header)) {
    loom_serve_text_http_reject(
        telemetry, claim, receipt, LOOM_SERVE_HTTP_STATUS_BAD_REQUEST,
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "input counting is stateless; omit X-Loom-Session "
                         "and X-Loom-Checkpoint"),
        queue->host_allocator);
    return;
  }
  if (queue->count == queue->capacity) {
    loom_serve_text_http_reject(
        telemetry, claim, receipt, LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
        iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                         "input counting queue is full"),
        queue->host_allocator);
    return;
  }
  queue->requests[queue->count++] = (loom_serve_text_input_count_request_t){
      .claim = claim,
      .body = loom_serve_http_claim_take_body(claim),
      .receipt = receipt};
}

iree_status_t loom_serve_text_input_count_run(
    loom_serve_text_input_count_t* queue,
    const loom_serve_text_chat_policy_t* policy, iree_string_view_t name,
    iree_host_size_t default_max_tokens, iree_host_size_t context_capacity,
    iree_status_t* out_rejection) {
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_rejection = iree_ok_status();
  IREE_TRACE_ZONE_APPEND_TEXT(z0, name.data, name.size);
  loom_serve_text_input_count_request_t* request = &queue->requests[0];
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, request->receipt.serial);
  queue->input_tokens = 0;
  loom_serve_text_chat_t chat = {0};
  iree_vm_buffer_t* body = NULL;
  iree_status_t status = loom_serve_text_request_take_body(
      &request->body, queue->host_allocator, &body);
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_chat_initialize(
        policy, name, body, request->receipt.serial,
        LOOM_SERVE_TEXT_REQUEST_FLAG_COUNT_INPUT, default_max_tokens,
        queue->host_allocator, &chat);
    // Counting validates options but never binds them to a row.
    iree_vm_buffer_release(chat.options);
    chat.options = NULL;
    iree_vm_buffer_release(body);
  }
  loom_serve_text_media_span_t* media_spans = NULL;
  iree_host_size_t media_span_count = 0;
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_chat_prepare_input(
        &chat, 0, LOOM_SERVE_TEXT_CHAT_INPUT_RENDERED,
        LOOM_SERVE_TEXT_CHAT_BOUNDARY_FRESH, context_capacity, 0,
        queue->host_allocator, NULL, &queue->input_tokens, &media_spans,
        &media_span_count);
  }
  iree_allocator_free(queue->host_allocator, media_spans);
  loom_serve_text_chat_deinitialize(&chat);
  if (iree_status_is_invalid_argument(status) ||
      iree_status_is_out_of_range(status) ||
      iree_status_is_unimplemented(status) ||
      iree_status_is_resource_exhausted(status)) {
    *out_rejection = status;
    status = iree_ok_status();
  }
  IREE_RETURN_AND_END_ZONE(z0, status);
}

static void loom_serve_text_input_count_abort(
    const loom_serve_text_input_count_request_t* request,
    loom_serve_text_telemetry_t* telemetry, const iree_status_t failure,
    const iree_status_t rejection) {
  const bool failed = !iree_status_is_ok(failure);
  loom_serve_text_telemetry_end(
      telemetry, request->receipt,
      failed ? LOOM_SERVICE_TELEMETRY_FAILED : LOOM_SERVICE_TELEMETRY_CANCELLED,
      0, failed ? failure : rejection);
  if (failed) {
    iree_status_t notice = loom_serve_text_http_unavailable(
        request->claim, iree_status_code(failure));
    if (!iree_status_is_ok(notice)) {
      loom_serve_text_telemetry_diagnose(telemetry, request->receipt.serial,
                                         notice);
    }
  } else {
    loom_serve_http_claim_abort(request->claim);
  }
}

iree_status_t loom_serve_text_input_count_complete(
    loom_serve_text_input_count_t* queue, bool stopping,
    iree_status_t task_status, iree_status_t rejection,
    loom_serve_text_telemetry_t* telemetry, iree_string_builder_t* scratch) {
  const loom_serve_text_input_count_request_t request = queue->requests[0];
  loom_serve_text_input_count_remove(queue, 0);
  if (!iree_status_is_ok(task_status) || stopping ||
      !loom_serve_http_claim_is_open(request.claim)) {
    // A disconnected client cannot hide a source failure from the model owner.
    loom_serve_text_input_count_abort(&request, telemetry,
                                      iree_status_is_ok(telemetry->failure)
                                          ? task_status
                                          : telemetry->failure,
                                      rejection);
    iree_status_free(rejection);
    return task_status;
  }
  if (!iree_status_is_ok(rejection)) {
    const bool unsupported = iree_status_is_unimplemented(rejection);
    const bool exhausted = iree_status_is_resource_exhausted(rejection);
    loom_serve_text_http_reject(
        telemetry, request.claim, request.receipt,
        unsupported ? LOOM_SERVE_HTTP_STATUS_NOT_IMPLEMENTED
        : exhausted ? LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE
                    : LOOM_SERVE_HTTP_STATUS_BAD_REQUEST,
        rejection, queue->host_allocator);
    return iree_ok_status();
  }
  iree_string_builder_reset(scratch);
  iree_status_t status = iree_string_builder_append_format(
      scratch, "{\"object\":\"response.input_tokens\",\"input_tokens\":%zu}",
      queue->input_tokens);
  if (iree_status_is_ok(status)) {
    const loom_serve_http_response_head_t head = {
        .status = LOOM_SERVE_HTTP_STATUS_OK,
        .content_type = IREE_SV("application/json"),
    };
    const loom_serve_http_packet_t body =
        loom_serve_http_packet_from_bytes(iree_string_builder_view(scratch));
    bool delivered = false;
    iree_status_t sent =
        loom_serve_http_claim_reply(request.claim, &head, &body, &delivered);
    loom_serve_text_telemetry_end(telemetry, request.receipt,
                                  iree_status_is_ok(sent) && delivered
                                      ? LOOM_SERVICE_TELEMETRY_COMPLETED
                                      : LOOM_SERVICE_TELEMETRY_CANCELLED,
                                  0, sent);
    iree_status_free(sent);
  } else {
    loom_serve_text_telemetry_end(telemetry, request.receipt,
                                  LOOM_SERVICE_TELEMETRY_FAILED, 0, status);
    loom_serve_http_claim_abort(request.claim);
    iree_status_free(status);
  }
  return iree_ok_status();
}

bool loom_serve_text_input_count_cancel(
    loom_serve_text_input_count_t* queue, bool borrowed, bool stopping,
    loom_serve_text_telemetry_t* telemetry) {
  bool progress = false;
  for (iree_host_size_t i = borrowed ? 1 : 0; i < queue->count;) {
    const loom_serve_text_input_count_request_t request = queue->requests[i];
    if (stopping || !loom_serve_http_claim_is_open(request.claim)) {
      loom_serve_text_input_count_abort(&request, telemetry, telemetry->failure,
                                        iree_ok_status());
      loom_serve_text_input_count_remove(queue, i);
      progress = true;
    } else {
      ++i;
    }
  }
  return progress;
}
