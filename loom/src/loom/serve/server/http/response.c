// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/server/http/response.h"

#include <string.h>

#include "loom/serve/http/json_error.h"

iree_status_t loom_serve_http_response_send(
    loom_serve_http_claim_t* claim, const loom_serve_http_response_head_t* head,
    iree_string_view_t body, bool* out_delivered) {
  const loom_serve_http_packet_t packet =
      loom_serve_http_packet_from_bytes(body);
  return loom_serve_http_claim_reply(claim, head, &packet, out_delivered);
}

static iree_status_t loom_serve_http_write_rejection(
    loom_serve_http_claim_t* claim, loom_serve_http_status_t status,
    iree_string_view_t message, const char* error_code,
    iree_string_builder_t* scratch) {
  iree_status_t format_status = loom_serve_http_json_error_format(
      IREE_SV("loom_route_error"),
      error_code ? iree_make_cstring_view(error_code)
                 : iree_string_view_empty(),
      message, scratch);
  if (!iree_status_is_ok(format_status)) {
    loom_serve_http_claim_abort(claim);
    return format_status;
  }
  const iree_string_pair_t cache_control = {.key = IREE_SV("Cache-Control"),
                                            .value = IREE_SV("no-store")};
  const loom_serve_http_response_head_t head = {
      .status = status,
      .content_type = IREE_SV("application/json"),
      .fields = {1, &cache_control},
  };
  bool delivered = false;
  return loom_serve_http_response_send(
      claim, &head, iree_string_builder_view(scratch), &delivered);
}

iree_status_t loom_serve_http_response_reject(loom_serve_http_claim_t* claim,
                                              loom_serve_http_status_t status,
                                              iree_string_view_t explanation,
                                              iree_string_builder_t* scratch) {
  const iree_string_view_t message = iree_string_view_is_empty(explanation)
                                         ? loom_serve_http_status_line(status)
                                         : explanation;
  return loom_serve_http_write_rejection(claim, status, message, NULL, scratch);
}

static iree_status_t loom_serve_http_send_status(
    loom_serve_http_server_t* server, loom_serve_http_claim_t* claim,
    iree_status_code_t code, iree_string_view_t explanation,
    const char* error_code, iree_string_builder_t* scratch) {
  loom_serve_http_status_t response_status =
      LOOM_SERVE_HTTP_STATUS_INTERNAL_SERVER_ERROR;
  switch (code) {
    case IREE_STATUS_INVALID_ARGUMENT:
    case IREE_STATUS_OUT_OF_RANGE:
      response_status = LOOM_SERVE_HTTP_STATUS_BAD_REQUEST;
      break;
    case IREE_STATUS_NOT_FOUND:
      response_status = LOOM_SERVE_HTTP_STATUS_NOT_FOUND;
      break;
    case IREE_STATUS_CANCELLED:
    case IREE_STATUS_ALREADY_EXISTS:
    case IREE_STATUS_FAILED_PRECONDITION:
      response_status = LOOM_SERVE_HTTP_STATUS_CONFLICT;
      break;
    case IREE_STATUS_RESOURCE_EXHAUSTED:
      response_status = LOOM_SERVE_HTTP_STATUS_TOO_MANY_REQUESTS;
      break;
    case IREE_STATUS_UNIMPLEMENTED:
      response_status = LOOM_SERVE_HTTP_STATUS_NOT_IMPLEMENTED;
      break;
    default:
      break;
  }
  loom_serve_http_server_record_error(server, IREE_SV("routing failed"), code);
  const iree_string_view_t message =
      loom_serve_http_error_message(code, explanation);
  return loom_serve_http_write_rejection(claim, response_status, message,
                                         error_code, scratch);
}

iree_status_t loom_serve_http_response_error(loom_serve_http_server_t* server,
                                             loom_serve_http_claim_t* claim,
                                             iree_status_t status,
                                             iree_string_view_t explanation,
                                             iree_string_builder_t* scratch) {
  iree_status_t response = loom_serve_http_send_status(
      server, claim, iree_status_code(status), explanation, NULL, scratch);
  iree_status_free(status);
  return response;
}

iree_status_t loom_serve_http_response_management_error(
    loom_serve_http_server_t* server, loom_serve_http_claim_t* claim,
    iree_status_t status, iree_string_builder_t* scratch) {
  const iree_string_view_t explanation = iree_status_message(status);
  return loom_serve_http_response_error(server, claim, status, explanation,
                                        scratch);
}

iree_status_t loom_serve_http_response_model_not_found(
    loom_serve_http_server_t* server, loom_serve_http_claim_t* claim,
    iree_string_view_t name, iree_string_builder_t* scratch) {
  // JSON rendering resets scratch, which may contain the decoded selector.
  // Capture the public explanation by length, including any embedded NULs.
  const iree_string_view_t prefix = IREE_SV("model '");
  const iree_string_view_t suffix =
      IREE_SV("' was not found. List available model IDs with GET /v1/models");
  char storage[256];
  char* allocation = NULL;
  iree_host_size_t length = 0;
  iree_status_t status = iree_ok_status();
  if (!iree_host_size_checked_add(name.size, prefix.size + suffix.size,
                                  &length)) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "model selector explanation is too large");
  } else if (length > sizeof(storage)) {
    status = iree_allocator_malloc_uninitialized(scratch->allocator, length,
                                                 (void**)&allocation);
  }
  iree_string_view_t explanation = iree_string_view_empty();
  if (iree_status_is_ok(status)) {
    char* message = allocation ? allocation : storage;
    memcpy(message, prefix.data, prefix.size);
    if (name.size) {
      memcpy(message + prefix.size, name.data, name.size);
    }
    memcpy(message + prefix.size + name.size, suffix.data, suffix.size);
    explanation = iree_make_string_view(message, length);
  }
  // A failure to capture detail still leaves a complete code-only refusal.
  // Return that failure to the router without disclosing it to the client.
  iree_status_t response =
      loom_serve_http_send_status(server, claim, IREE_STATUS_NOT_FOUND,
                                  explanation, "model_not_found", scratch);
  iree_allocator_free(scratch->allocator, allocation);
  return iree_status_join(status, response);
}
