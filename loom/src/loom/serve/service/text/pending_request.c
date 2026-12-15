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
    iree_allocator_t host_allocator) {
  const iree_host_size_t capacity =
      loom_serve_text_model_context_capacity(model);
  if (loom_serve_text_model_mode(model) == LOOM_SERVE_TEXT_MODE_ENCODE) {
    iree_status_t status = loom_serve_text_sequence_prepare(
        &request->sequence, model, body, request->receipt.serial, prefix,
        request->checkpoint != NULL, host_allocator, &request->input);
    IREE_RETURN_IF_ERROR(status);
    const iree_host_size_t extent =
        request->input.retained_count + request->input.count;
    const iree_host_size_t reservation =
        iree_host_size_ceil_div(extent, geometry->block_size) *
        geometry->block_size;
    if (geometry->capacity && reservation > geometry->capacity) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "known sequence exceeds shared KV capacity");
    }
    request->reservation = reservation;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_input_prepare(
      &request->chat, request->checkpoint ? &prefix : NULL, capacity,
      &request->input, host_allocator));
  const iree_host_size_t reservation = loom_serve_text_request_reservation(
      capacity, request->input.retained_count + request->input.count,
      request->input.max_tokens, loom_serve_text_model_draft_depth(model),
      geometry->block_size);
  if (geometry->capacity && reservation > geometry->capacity) {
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
static loom_serve_text_preparation_result_t
loom_serve_text_pending_request_release(
    loom_serve_text_pending_request_t* request,
    iree_allocator_t host_allocator) {
  loom_serve_text_preparation_result_t result =
      loom_serve_text_media_request_take_result(request->media);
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
    loom_serve_text_preparation_result_t result, bool withdrawn,
    iree_allocator_t host_allocator) {
  const loom_serve_text_receipt_t receipt = request->receipt;
  loom_serve_text_preparation_result_t media =
      loom_serve_text_pending_request_release(request, host_allocator);
  loom_serve_text_preparation_join(&result, media.work, media.status);
  if (withdrawn) {
    const bool unavailable = !iree_status_is_ok(lifecycle->failure);
    if (result.work == LOOM_SERVICE_WORK_DECLINED) {
      loom_serve_text_lifecycle_diagnose(lifecycle, receipt.serial,
                                         result.status);
      result.status = iree_ok_status();
    }
    loom_serve_text_lifecycle_end(
        lifecycle, receipt,
        loom_service_request_outcome(
            unavailable ? LOOM_SERVICE_WORK_FAILED : result.work,
            LOOM_SERVICE_DELIVERY_WITHDRAWN),
        0,
        result.work == LOOM_SERVICE_WORK_FAILED ? result.status
                                                : lifecycle->failure);
    if (unavailable) {
      iree_status_t status = loom_serve_text_sink_unavailable(
          request->sink, result.status, lifecycle->failure);
      if (!iree_status_is_ok(status)) {
        loom_serve_text_lifecycle_diagnose(lifecycle, receipt.serial, status);
      }
    } else {
      loom_serve_text_sink_end(request->sink, false, result.status);
    }
    return;
  }
  loom_service_telemetry_diagnostic_t reason;
  loom_serve_text_lifecycle_capture_reason(lifecycle, result.status, &reason);
  bool delivered = false;
  iree_status_t status = loom_serve_text_sink_reply_error(
      request->sink, result.status, &delivered);
  loom_serve_text_lifecycle_reply(lifecycle, receipt, result.work, &reason,
                                  status, delivered);
}
