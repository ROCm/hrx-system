// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/finite/http.h"

#include "loom/serve/http/json_error.h"
#include "loom/serve/service/endpoint.h"
#include "loom/serve/transport/http/request.h"
#include "loom/serve/transport/http/server.h"
#include "loom/service/kind.h"
#include "loom/service/outcome.h"

static bool loom_serve_finite_http_open(void* self) {
  return loom_serve_http_claim_is_open(self);
}

static void loom_serve_finite_http_cancel(void* self) {
  loom_serve_http_claim_cancel(self);
}

static iree_status_t loom_serve_finite_http_send(loom_serve_http_claim_t* claim,
                                                 iree_string_view_t response,
                                                 bool* out_delivered) {
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
      .content_type = IREE_SV("application/json"),
  };
  const loom_serve_http_packet_t body =
      loom_serve_http_packet_from_bytes(response);
  return loom_serve_http_claim_reply(claim, &head, &body, out_delivered);
}

static iree_status_t loom_serve_finite_http_reject(
    loom_serve_http_claim_t* claim, loom_serve_http_status_t response_status,
    iree_string_view_t type, iree_string_view_t message,
    iree_string_builder_t* scratch, bool* out_delivered) {
  *out_delivered = false;
  iree_status_t status = loom_serve_http_json_error_format(
      type, iree_string_view_empty(), message, scratch);
  if (iree_status_is_ok(status)) {
    const loom_serve_http_response_head_t head = {
        .status = response_status,
        .content_type = IREE_SV("application/json"),
    };
    const loom_serve_http_packet_t body =
        loom_serve_http_packet_from_bytes(iree_string_builder_view(scratch));
    status = loom_serve_http_claim_reply(claim, &head, &body, out_delivered);
  } else {
    loom_serve_http_claim_abort(claim);
  }
  return status;
}

static iree_status_t loom_serve_finite_http_prepare_output(
    void* self, iree_string_builder_t* output) {
  iree_string_builder_reset(output);
  return iree_ok_status();
}

static iree_status_t loom_serve_finite_http_end(
    void* self, const loom_service_finite_protocol_t* protocol,
    const iree_status_t status, loom_service_work_result_t work,
    const loom_service_finite_request_statistics_t* statistics,
    iree_string_builder_t* output, bool* out_delivered) {
  *out_delivered = false;
  if (work == LOOM_SERVICE_WORK_CANCELLED ||
      !loom_serve_http_claim_is_open(self)) {
    loom_serve_http_claim_abort(self);
    return iree_ok_status();
  }
  if (work == LOOM_SERVICE_WORK_COMPLETED) {
    return loom_serve_finite_http_send(self, iree_string_builder_view(output),
                                       out_delivered);
  }
  const bool rejected = work == LOOM_SERVICE_WORK_DECLINED;
  // System One uses 422 for invalid decision inputs; embeddings uses 400.
  const loom_serve_http_status_t invalid_status =
      protocol->kind == LOOM_SERVICE_KIND_DECISION
          ? LOOM_SERVE_HTTP_STATUS_UNPROCESSABLE_ENTITY
          : LOOM_SERVE_HTTP_STATUS_BAD_REQUEST;
  const loom_serve_http_status_t response_status =
      iree_status_is_resource_exhausted(status)
          ? LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE
      : rejected ? invalid_status
                 : LOOM_SERVE_HTTP_STATUS_INTERNAL_SERVER_ERROR;
  iree_string_view_t message = iree_status_message(status);
  if (!message.size) {
    message = iree_make_cstring_view(
        iree_status_code_string(iree_status_code(status)));
  }
  return loom_serve_finite_http_reject(self, response_status,
                                       rejected
                                           ? IREE_SV("finite_request_error")
                                           : IREE_SV("loom_execution_error"),
                                       message, output, out_delivered);
}

static loom_service_finite_consumer_t loom_serve_finite_http_consumer(
    loom_serve_http_claim_t* claim) {
  static const loom_service_finite_consumer_vtable_t vtable = {
      .is_open = loom_serve_finite_http_open,
      .cancel = loom_serve_finite_http_cancel,
      .prepare_output = loom_serve_finite_http_prepare_output,
      .end = loom_serve_finite_http_end,
  };
  return (loom_service_finite_consumer_t){.self = claim, .vtable = &vtable};
}

static void loom_serve_finite_http_decline(
    loom_service_finite_service_t* service, iree_time_t arrival_time,
    loom_serve_http_claim_t* claim, loom_serve_http_status_t response_status,
    iree_string_view_t message) {
  char storage[512];
  iree_string_builder_t scratch;
  iree_string_builder_initialize_with_storage(storage, sizeof(storage),
                                              &scratch);
  bool delivered = false;
  iree_status_t status = loom_serve_finite_http_reject(
      claim, response_status, IREE_SV("finite_request_error"), message,
      &scratch, &delivered);
  loom_service_finite_service_record_admission(service, arrival_time,
                                               LOOM_SERVICE_WORK_DECLINED,
                                               message, delivered, status);
  iree_status_free(status);
  iree_string_builder_deinitialize(&scratch);
}

static void loom_serve_finite_http_accept(void* self,
                                          loom_serve_http_claim_t* claim,
                                          loom_runtime_service_flags_t flags) {
  loom_service_finite_service_t* service = self;
  const loom_serve_http_request_t* request =
      loom_serve_http_claim_request(claim);
  const iree_time_t arrival_time = iree_time_now();
  if (iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
    loom_serve_finite_http_decline(service, arrival_time, claim,
                                   LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
                                   IREE_SV("finite service is stopping"));
    return;
  }
  if (!iree_string_view_equal(request->method, IREE_SV("POST")) ||
      !iree_string_view_equal(
          request->path, iree_make_cstring_view(loom_serve_service_endpoint(
                             loom_service_finite_service_kind(service))))) {
    loom_serve_finite_http_decline(service, arrival_time, claim,
                                   LOOM_SERVE_HTTP_STATUS_NOT_FOUND,
                                   IREE_SV("unknown finite-result endpoint"));
    return;
  }
  if (!iree_string_view_equal_case(loom_serve_http_request_media_type(request),
                                   IREE_SV("application/json"))) {
    loom_serve_finite_http_decline(
        service, arrival_time, claim,
        LOOM_SERVE_HTTP_STATUS_UNSUPPORTED_MEDIA_TYPE,
        IREE_SV("Content-Type must be application/json"));
    return;
  }
  bool accepted = false;
  iree_status_t status = loom_service_finite_service_try_accept(
      service, loom_serve_http_request_body_text(request), arrival_time,
      loom_serve_finite_http_consumer(claim), &accepted);
  if (!iree_status_is_ok(status)) {
    loom_serve_http_claim_abort(claim);
    loom_service_finite_service_record_admission(
        service, arrival_time, LOOM_SERVICE_WORK_FAILED,
        iree_string_view_empty(), false, status);
    iree_status_free(status);
    return;
  }
  if (!accepted) {
    loom_serve_finite_http_decline(service, arrival_time, claim,
                                   LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
                                   IREE_SV("finite admission queue is full"));
  }
  iree_status_free(status);
}

loom_serve_service_t loom_serve_finite_http_interface(
    loom_service_finite_service_t* service) {
  const loom_service_finite_service_interface_t finite =
      loom_service_finite_service_interface(service);
  static const iree_string_view_t input_modalities[] = {IREE_SVL("text")};
  return (loom_serve_service_t){
      .name = finite.name,
      .runtime = finite.runtime,
      .http = {.self = service,
               .endpoint = loom_serve_service_endpoint(finite.kind),
               .accept = loom_serve_finite_http_accept},
      .tokenizer = finite.tokenizer,
      .kind = finite.kind,
      .capabilities = {.input_modalities = {IREE_ARRAYSIZE(input_modalities),
                                            input_modalities},
                       .output_modalities = {1, finite.output_modality}},
      .snapshot = finite.snapshot,
      .inspection = finite.inspection,
      .reconfiguration = finite.reconfiguration,
      .telemetry = {.stream = finite.telemetry.stream,
                    .counters = finite.telemetry.counters,
                    .latency = finite.telemetry.latency}};
}
