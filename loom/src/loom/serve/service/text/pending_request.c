// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/pending_request.h"

#include "loom/serve/service/text/schedule.h"
#include "loom/service/outcome.h"
#include "loom/service/telemetry/record.h"

iree_status_t loom_serve_text_pending_request_prepare(
    loom_serve_text_pending_request_t* request, loom_serve_text_model_t* model,
    iree_vm_buffer_t* body, loom_serve_text_input_prefix_t prefix,
    const loom_serve_text_pool_usage_t* geometry,
    iree_allocator_t host_allocator, bool* out_explained) {
  const iree_host_size_t capacity =
      loom_serve_text_model_context_capacity(model);
  if (loom_serve_text_model_mode(model) == LOOM_SERVE_TEXT_MODE_ENCODE) {
    iree_status_t status = loom_serve_text_sequence_prepare(
        &request->sequence, model, body, request->receipt.serial, prefix,
        request->checkpoint != NULL, host_allocator, &request->input,
        out_explained);
    IREE_RETURN_IF_ERROR(status);
    const iree_host_size_t extent =
        request->input.retained_count + request->input.count;
    const iree_host_size_t reservation =
        iree_host_size_ceil_div(extent, geometry->block_size) *
        geometry->block_size;
    if (geometry->capacity && reservation > geometry->capacity) {
      *out_explained = true;
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "known sequence exceeds shared KV capacity");
    }
    request->reservation = reservation;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_input_prepare(
      &request->chat, request->checkpoint ? &prefix : NULL, capacity,
      &request->input, host_allocator, out_explained));
  const iree_host_size_t reservation = loom_serve_text_request_reservation(
      capacity, request->input.retained_count + request->input.count,
      request->input.max_tokens, loom_serve_text_model_draft_depth(model),
      geometry->block_size);
  if (geometry->capacity && reservation > geometry->capacity) {
    *out_explained = true;
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "request needs %zu page-rounded KV positions including completion "
        "and speculative credit, but the shared pool holds %zu; compact "
        "history, lower max_tokens, or use elastic backing",
        reservation, geometry->capacity);
  }
  request->reservation = reservation;
  return iree_ok_status();
}

// Preserves queue identity and checkpoint accounting through removal. Status
// already produced by optional image work transfers to the response owner.
static loom_serve_text_preparation_t loom_serve_text_pending_request_release(
    loom_serve_text_pending_request_t* request,
    iree_allocator_t host_allocator) {
  loom_serve_text_preparation_t result =
      loom_serve_text_media_request_take_preparation(request->media);
  loom_serve_text_media_request_free(request->media);
  request->media = NULL;
  loom_serve_text_chat_deinitialize(&request->chat);
  loom_serve_text_sequence_deinitialize(&request->sequence);
  iree_byte_sequence_release(request->body);
  request->body = NULL;
  loom_serve_text_input_deinitialize(&request->input, host_allocator);
  return result;
}

void loom_serve_text_pending_request_end(
    loom_serve_text_pending_request_t* request,
    loom_serve_text_lifecycle_t* lifecycle,
    loom_serve_text_preparation_t preparation, bool withdrawn,
    iree_allocator_t host_allocator) {
  const loom_serve_text_receipt_t receipt = request->receipt;
  loom_serve_text_preparation_t media =
      loom_serve_text_pending_request_release(request, host_allocator);
  if (loom_serve_text_preparation_join(&preparation, media.result.work,
                                       media.explanation,
                                       media.result.status)) {
    preparation.location = media.location;
  }
  loom_service_preparation_result_t result = preparation.result;
  loom_service_telemetry_diagnostic_t storage;
  const loom_service_telemetry_diagnostic_t* reason =
      loom_serve_text_lifecycle_preparation_reason(
          lifecycle, preparation.location, iree_status_code(result.status),
          &storage);
  bool delivered = false;
  iree_status_t delivery_status = iree_ok_status();
  if (withdrawn) {
    if (!iree_status_is_ok(lifecycle->failure)) {
      delivery_status = loom_serve_text_sink_unavailable(
          request->sink, iree_status_code(lifecycle->failure), &delivered);
    }
    loom_serve_text_lifecycle_abort(lifecycle, receipt, &result, reason,
                                    lifecycle->failure, delivered,
                                    delivery_status);
    if (result.work == LOOM_SERVICE_WORK_DECLINED) {
      iree_status_free(result.status);
      result.status = iree_ok_status();
    }
  } else {
    delivery_status = loom_serve_text_sink_reply_error(
        request->sink, iree_status_code(result.status), preparation.explanation,
        &delivered);
    loom_serve_text_lifecycle_reply(lifecycle, receipt, result.work,
                                    result.status, reason, delivered,
                                    delivery_status);
  }
  loom_serve_text_sink_end(request->sink, false, result.status, delivery_status,
                           lifecycle->failure);
}
