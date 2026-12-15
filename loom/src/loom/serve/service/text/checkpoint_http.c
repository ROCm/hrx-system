// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/checkpoint_http.h"

#include "loom/serve/service/text/http.h"
#include "loom/service/telemetry/record.h"

iree_status_t loom_serve_text_checkpoint_http_parse(
    const loom_serve_http_request_t* request,
    loom_serve_text_checkpoint_request_t* out_request) {
  *out_request = (loom_serve_text_checkpoint_request_t){0};
  // Pinning and suspension select different operations by path. Validate the
  // complete target so a misspelled suspension such as "?suspend" fails.
  iree_string_view_t name = request->target;
  const bool checkpoint =
      iree_string_view_consume_prefix(&name, IREE_SV("/v1/checkpoints/"));
  const bool suspend =
      iree_string_view_consume_suffix(&name, IREE_SV("/suspend"));
  const bool post = iree_string_view_equal(request->method, IREE_SV("POST"));
  const bool create = post && !suspend;
  const bool release =
      !suspend && iree_string_view_equal(request->method, IREE_SV("DELETE"));
  if (!checkpoint || (!create && !release && !(suspend && post)) ||
      loom_serve_http_request_body_length(request)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "use POST/DELETE /v1/checkpoints/NAME or POST "
                            "/v1/checkpoints/NAME/suspend with an empty body");
  }
  *out_request = (loom_serve_text_checkpoint_request_t){
      .action = create    ? LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN
                : suspend ? LOOM_SERVE_TEXT_CHECKPOINT_ACTION_SUSPEND
                          : LOOM_SERVE_TEXT_CHECKPOINT_ACTION_RELEASE,
      .name = name};
  if (create) {
    loom_serve_http_request_lookup_header(request, IREE_SV("X-Loom-Session"),
                                          &out_request->session);
  }
  return loom_serve_text_checkpoint_request_validate(out_request);
}

static bool loom_serve_text_checkpoint_http_open(void* self) {
  return loom_serve_http_claim_is_open(self);
}

static void loom_serve_text_checkpoint_http_abort(
    void* self, loom_service_telemetry_outcome_t outcome,
    const iree_status_t status, loom_serve_text_telemetry_t* telemetry,
    const loom_serve_text_receipt_t* receipt) {
  loom_serve_text_telemetry_end(telemetry, *receipt, outcome, 0, status);
  if (outcome == LOOM_SERVICE_TELEMETRY_FAILED) {
    iree_status_t notice =
        loom_serve_text_http_unavailable(self, iree_status_code(status));
    if (!iree_status_is_ok(notice)) {
      loom_serve_text_telemetry_diagnose(telemetry, receipt->serial, notice);
    }
  } else {
    loom_serve_http_claim_abort(self);
  }
}

static void loom_serve_text_checkpoint_http_end(
    void* self, const loom_serve_text_checkpoint_request_t* request,
    const loom_serve_text_checkpoint_result_t* result,
    const iree_status_t failure, loom_serve_text_telemetry_t* telemetry,
    const loom_serve_text_receipt_t* receipt, iree_string_builder_t* scratch) {
  const bool create = request->action == LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN;
  const bool release =
      request->action == LOOM_SERVE_TEXT_CHECKPOINT_ACTION_RELEASE;
  if (!result) {
    loom_serve_http_status_t response_status =
        LOOM_SERVE_HTTP_STATUS_INTERNAL_SERVER_ERROR;
    if (iree_status_is_not_found(failure)) {
      response_status = LOOM_SERVE_HTTP_STATUS_NOT_FOUND;
    } else if (iree_status_is_already_exists(failure) ||
               (iree_status_is_failed_precondition(failure) &&
                request->action != LOOM_SERVE_TEXT_CHECKPOINT_ACTION_SUSPEND)) {
      response_status = LOOM_SERVE_HTTP_STATUS_CONFLICT;
    } else if (iree_status_is_failed_precondition(failure)) {
      response_status = LOOM_SERVE_HTTP_STATUS_BAD_REQUEST;
    } else if (iree_status_is_resource_exhausted(failure) ||
               iree_status_is_unavailable(failure) ||
               iree_status_is_cancelled(failure)) {
      response_status = LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE;
    }
    loom_serve_text_http_reject(telemetry, self, *receipt, response_status,
                                iree_status_clone(failure), scratch->allocator);
    return;
  }
  iree_string_builder_reset(scratch);
  iree_status_t status = iree_string_builder_append_format(
      scratch,
      "{\"checkpoint\":\"%.*s\",\"position\":%zu,\"pinned\":%s,"
      "\"host_snapshot_bytes\":%zu}",
      (int)request->name.size, request->name.data, result->position,
      release ? "false" : "true", result->host_bytes);
  if (!iree_status_is_ok(status)) {
    // Failure to encode this reply leaves the model available.
    loom_serve_text_telemetry_end(telemetry, *receipt,
                                  LOOM_SERVICE_TELEMETRY_FAILED, 0, status);
    loom_serve_http_claim_abort(self);
    iree_status_free(status);
    return;
  }
  const loom_serve_http_response_head_t head = {
      .status =
          create ? LOOM_SERVE_HTTP_STATUS_CREATED : LOOM_SERVE_HTTP_STATUS_OK,
      .content_type = IREE_SV("application/json"),
  };
  const loom_serve_http_packet_t body =
      loom_serve_http_packet_from_bytes(iree_string_builder_view(scratch));
  bool delivered = false;
  iree_status_t sent =
      loom_serve_http_claim_reply(self, &head, &body, &delivered);
  loom_serve_text_telemetry_end(telemetry, *receipt,
                                iree_status_is_ok(sent) && delivered
                                    ? LOOM_SERVICE_TELEMETRY_COMPLETED
                                    : LOOM_SERVICE_TELEMETRY_CANCELLED,
                                0, sent);
  iree_status_free(sent);
}

loom_serve_text_checkpoint_consumer_t loom_serve_text_checkpoint_http_consumer(
    loom_serve_http_claim_t* claim) {
  return (loom_serve_text_checkpoint_consumer_t){
      .self = claim,
      .is_open = loom_serve_text_checkpoint_http_open,
      .end = loom_serve_text_checkpoint_http_end,
      .abort = loom_serve_text_checkpoint_http_abort};
}
