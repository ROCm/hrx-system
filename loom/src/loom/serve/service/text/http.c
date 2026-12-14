// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/http.h"

#include "loom/serve/http/json_error.h"
#include "loom/serve/service/text/completion.h"
#include "loom/serve/service/text/sequence.h"
#include "loom/service/telemetry/record.h"
#include "loom/util/json.h"

static iree_status_t loom_serve_text_http_quote(iree_string_builder_t* output,
                                                iree_string_view_t value) {
  loom_output_stream_t stream;
  loom_output_stream_for_builder(output, &stream);
  return loom_json_write_escaped_string(&stream, value);
}

static const iree_string_pair_t loom_serve_text_http_no_cache[] = {
    {.key = IREE_SVL("Cache-Control"), .value = IREE_SVL("no-cache")},
};

static loom_serve_http_response_head_t loom_serve_text_http_event_head(void) {
  return (loom_serve_http_response_head_t){
      .status = LOOM_SERVE_HTTP_STATUS_OK,
      .content_type = IREE_SV("text/event-stream"),
      .fields = {IREE_ARRAYSIZE(loom_serve_text_http_no_cache),
                 loom_serve_text_http_no_cache},
  };
}

static loom_serve_http_response_head_t loom_serve_text_http_json_head(
    loom_serve_http_status_t status) {
  return (loom_serve_http_response_head_t){
      .status = status,
      .content_type = IREE_SV("application/json"),
  };
}

// Error translation is an intentional status ownership boundary. Original
// failures have already been copied for owner publication; response
// construction failures remain owned by the protocol receipt.
static iree_status_t loom_serve_text_http_error(iree_status_t failure,
                                                iree_string_view_t type,
                                                iree_string_builder_t* output) {
  iree_string_view_t message = iree_status_message(failure);
  if (!message.size) {
    message = iree_make_cstring_view(
        iree_status_code_string(iree_status_code(failure)));
  }
  iree_status_t status = loom_serve_http_json_error_format(
      type,
      iree_make_cstring_view(
          iree_status_code_string(iree_status_code(failure))),
      message, output);
  iree_status_free(failure);
  return status;
}

// Consumes the claim and the formatting outcome. A delivery failure belongs
// to the receipt and cannot replace the original error.
static void loom_serve_text_http_send_error(
    loom_serve_text_telemetry_t* telemetry, loom_serve_http_claim_t* claim,
    loom_serve_text_receipt_t receipt, loom_serve_http_status_t response_status,
    iree_status_t status, iree_string_view_t response) {
  if (iree_status_is_ok(status)) {
    const loom_serve_http_response_head_t head =
        loom_serve_text_http_json_head(response_status);
    const loom_serve_http_packet_t body =
        loom_serve_http_packet_from_bytes(response);
    bool delivered = false;
    status = loom_serve_http_claim_reply(claim, &head, &body, &delivered);
  } else {
    loom_serve_http_claim_abort(claim);
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_text_telemetry_diagnose(telemetry, receipt.serial, status);
  }
}

static void loom_serve_text_http_reply_failure(
    loom_serve_text_telemetry_t* telemetry, loom_serve_http_claim_t* claim,
    loom_serve_text_receipt_t receipt, loom_serve_http_status_t response_status,
    iree_status_t failure, iree_allocator_t host_allocator) {
  // Input rejection may overlap a CPU output job using model scratch.
  iree_string_builder_t response;
  iree_string_builder_initialize(host_allocator, &response);
  iree_status_t status = loom_serve_text_http_error(
      failure, IREE_SV("loom_request_error"), &response);
  loom_serve_text_http_send_error(telemetry, claim, receipt, response_status,
                                  status, iree_string_builder_view(&response));
  iree_string_builder_deinitialize(&response);
}

void loom_serve_text_http_reject(loom_serve_text_telemetry_t* telemetry,
                                 loom_serve_http_claim_t* claim,
                                 loom_serve_text_receipt_t receipt,
                                 loom_serve_http_status_t response_status,
                                 iree_status_t failure,
                                 iree_allocator_t host_allocator) {
  loom_serve_text_telemetry_end(telemetry, receipt,
                                LOOM_SERVICE_TELEMETRY_REJECTED, 0, failure);
  loom_serve_text_http_reply_failure(telemetry, claim, receipt, response_status,
                                     failure, host_allocator);
}

// A shared failure can originate in a different request. Leave its details on
// the observation endpoint. Formatting this bounded envelope needs no heap
// storage, even when the original failure was an allocation.
static iree_status_t loom_serve_text_http_model_error(
    iree_status_code_t code, iree_string_builder_t* output) {
  return loom_serve_http_json_error_format(
      IREE_SV("loom_model_error"),
      iree_make_cstring_view(iree_status_code_string(code)),
      IREE_SV("Model became unavailable. Inspect /v1/status for details."),
      output);
}

void loom_serve_text_http_unavailable(loom_serve_text_telemetry_t* telemetry,
                                      loom_serve_text_receipt_t receipt,
                                      loom_serve_http_claim_t* claim,
                                      iree_status_code_t code) {
  char storage[256];
  iree_string_builder_t error;
  iree_string_builder_initialize_with_storage(storage, sizeof(storage), &error);
  iree_status_t status = loom_serve_text_http_model_error(code, &error);
  loom_serve_text_http_send_error(telemetry, claim, receipt,
                                  LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
                                  status, iree_string_builder_view(&error));
}

typedef struct loom_serve_text_http_consumer_t {
  // Allocator owning this receipt and its staged encoded packet.
  iree_allocator_t host_allocator;
  // Claimed immutable input and owner-only delivery state.
  loom_serve_http_claim_t* claim;
  // Sole stream owner after the first SSE packet is accepted.
  loom_serve_http_stream_t* stream;
  // Borrowed model failure and receipt-local diagnostic sink.
  loom_serve_text_telemetry_t* telemetry;
  // Stable protocol identity for delivery diagnostics.
  loom_serve_text_receipt_t receipt;
  // Immutable output protocol selected from the accepted request route.
  loom_serve_text_protocol_t protocol;
  // True when published packets end on SSE event boundaries.
  bool event_stream;
  // Number of tool-call ordinals already opened through append_tool_delta.
  iree_host_size_t streamed_tool_calls;
  // Finite response status selected before its one consuming publication.
  loom_serve_http_status_t response_status;
  // CPU-written stage, published only after its finite borrower retires.
  iree_string_builder_t packet;
} loom_serve_text_http_consumer_t;

static bool loom_serve_text_http_open(void* self) {
  const loom_serve_text_http_consumer_t* consumer = self;
  return consumer->stream ? loom_serve_http_stream_is_open(consumer->stream)
                          : consumer->claim &&
                                loom_serve_http_claim_is_open(consumer->claim);
}

static bool loom_serve_text_http_blocked(void* self) {
  const loom_serve_text_http_consumer_t* consumer = self;
  const iree_host_size_t packet_length =
      iree_string_builder_size(&consumer->packet);
  if (!packet_length) {
    return false;
  }
  if (consumer->stream) {
    return !loom_serve_http_stream_can_send(consumer->stream, packet_length);
  }
  if (!consumer->claim) {
    return true;
  }
  const loom_serve_http_response_head_t head =
      consumer->event_stream
          ? loom_serve_text_http_event_head()
          : loom_serve_text_http_json_head(consumer->response_status);
  return consumer->event_stream ? !loom_serve_http_claim_can_start_stream(
                                      consumer->claim, &head, packet_length)
                                : !loom_serve_http_claim_can_reply(
                                      consumer->claim, &head, packet_length);
}

static iree_status_t loom_serve_text_http_begin(
    void* self, const loom_serve_text_response_t* response) {
  loom_serve_text_http_consumer_t* consumer = self;
  IREE_RETURN_IF_ERROR(iree_string_builder_reserve(&consumer->packet, 16384));
  if (iree_any_bit_set(response->flags, LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM)) {
    consumer->event_stream = true;
    if (consumer->protocol == LOOM_SERVE_TEXT_PROTOCOL_COMPLETION) {
      return iree_ok_status();
    }
    return loom_serve_text_chat_event(
        response, IREE_SV("{\"role\":\"assistant\"}"), iree_string_view_empty(),
        &consumer->packet);
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_text_http_append(
    void* self, const loom_serve_text_response_t* response,
    const loom_serve_text_chat_output_t* output,
    iree_string_builder_t* scratch) {
  loom_serve_text_http_consumer_t* consumer = self;
  if (consumer->protocol == LOOM_SERVE_TEXT_PROTOCOL_COMPLETION) {
    return loom_serve_text_completion_event(
        response, output->text, iree_string_view_empty(), &consumer->packet);
  }
  iree_string_builder_reset(scratch);
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      scratch, output->kind == LOOM_SERVE_TEXT_CHAT_OUTPUT_REASONING
                   ? "{\"reasoning_content\":"
                   : "{\"content\":"));
  IREE_RETURN_IF_ERROR(loom_serve_text_http_quote(scratch, output->text));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(scratch, "}"));
  return loom_serve_text_chat_event(response, iree_string_builder_view(scratch),
                                    iree_string_view_empty(),
                                    &consumer->packet);
}

static iree_status_t loom_serve_text_http_append_tool_delta(
    void* self, const loom_serve_text_response_t* response,
    const loom_serve_text_tool_delta_t* delta, iree_string_builder_t* scratch) {
  loom_serve_text_http_consumer_t* consumer = self;
  if (!consumer->event_stream ||
      consumer->protocol != LOOM_SERVE_TEXT_PROTOCOL_CHAT ||
      (!delta->id.size && !delta->arguments.size)) {
    return iree_ok_status();
  }
  iree_string_builder_reset(scratch);
  if (delta->id.size) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        scratch,
        "{\"tool_calls\":[{\"index\":%" PRIhsz
        ",\"id\":\"%.*s\","
        "\"type\":\"function\",\"function\":{\"name\":",
        delta->index, (int)delta->id.size, delta->id.data));
    IREE_RETURN_IF_ERROR(loom_serve_text_http_quote(scratch, delta->name));
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(scratch, ",\"arguments\":"));
    IREE_RETURN_IF_ERROR(loom_serve_text_http_quote(scratch, delta->arguments));
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(scratch, "}}]}"));
  } else {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        scratch,
        "{\"tool_calls\":[{\"index\":%" PRIhsz ",\"function\":{\"arguments\":",
        delta->index));
    IREE_RETURN_IF_ERROR(loom_serve_text_http_quote(scratch, delta->arguments));
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(scratch, "}}]}"));
  }
  if (delta->index + 1 > consumer->streamed_tool_calls) {
    consumer->streamed_tool_calls = delta->index + 1;
  }
  return loom_serve_text_chat_event(response, iree_string_builder_view(scratch),
                                    iree_string_view_empty(),
                                    &consumer->packet);
}

// Writes complete streaming tool-call entries starting at |first_index| so
// calls already streamed through append_tool_delta are not duplicated.
static iree_status_t loom_serve_text_http_write_unstreamed_tool_calls(
    const loom_serve_text_tool_calls_t* calls, iree_host_size_t first_index,
    iree_string_builder_t* scratch) {
  iree_string_builder_reset(scratch);
  if (!first_index) {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(scratch, "{\"tool_calls\":"));
    IREE_RETURN_IF_ERROR(
        loom_serve_text_tool_calls_write_json(calls, true, scratch));
    return iree_string_builder_append_cstring(scratch, "}");
  }
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(scratch, "{\"tool_calls\":["));
  for (iree_host_size_t i = first_index; i < calls->count; ++i) {
    const loom_serve_text_tool_call_t call =
        loom_serve_text_tool_calls_at(calls, i);
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        scratch,
        "%s{\"index\":%" PRIhsz
        ",\"id\":\"%.*s\",\"type\":\"function\","
        "\"function\":{\"name\":",
        i > first_index ? "," : "", i, (int)call.id.size, call.id.data));
    IREE_RETURN_IF_ERROR(loom_serve_text_http_quote(scratch, call.name));
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(scratch, ",\"arguments\":"));
    IREE_RETURN_IF_ERROR(loom_serve_text_http_quote(scratch, call.arguments));
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(scratch, "}}"));
  }
  return iree_string_builder_append_cstring(scratch, "]}");
}

static iree_status_t loom_serve_text_http_complete(
    void* self, const loom_serve_text_response_t* response,
    iree_string_builder_t* content, iree_string_builder_t* reasoning,
    loom_serve_text_tool_calls_t* calls, iree_string_view_t finish_reason,
    iree_string_builder_t* scratch) {
  loom_serve_text_http_consumer_t* consumer = self;
  if (iree_any_bit_set(response->flags, LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM)) {
    if (consumer->protocol == LOOM_SERVE_TEXT_PROTOCOL_COMPLETION) {
      IREE_RETURN_IF_ERROR(
          loom_serve_text_completion_event(response, iree_string_view_empty(),
                                           finish_reason, &consumer->packet));
      if (iree_any_bit_set(response->flags,
                           LOOM_SERVE_TEXT_REQUEST_FLAG_INCLUDE_USAGE)) {
        IREE_RETURN_IF_ERROR(
            loom_serve_text_completion_usage(response, &consumer->packet));
      }
      return iree_string_builder_append_cstring(&consumer->packet,
                                                "data: [DONE]\n\n");
    }
    if (calls->count > consumer->streamed_tool_calls) {
      IREE_RETURN_IF_ERROR(loom_serve_text_http_write_unstreamed_tool_calls(
          calls, consumer->streamed_tool_calls, scratch));
      IREE_RETURN_IF_ERROR(loom_serve_text_chat_event(
          response, iree_string_builder_view(scratch), iree_string_view_empty(),
          &consumer->packet));
    }
    IREE_RETURN_IF_ERROR(loom_serve_text_chat_event(
        response, IREE_SV("{}"), finish_reason, &consumer->packet));
    if (iree_any_bit_set(response->flags,
                         LOOM_SERVE_TEXT_REQUEST_FLAG_INCLUDE_USAGE)) {
      IREE_RETURN_IF_ERROR(
          loom_serve_text_chat_usage(response, &consumer->packet));
    }
    return iree_string_builder_append_cstring(&consumer->packet,
                                              "data: [DONE]\n\n");
  }
  if (consumer->protocol == LOOM_SERVE_TEXT_PROTOCOL_COMPLETION) {
    return loom_serve_text_completion_response(
        response, iree_string_builder_view(content), finish_reason,
        &consumer->packet);
  }
  return loom_serve_text_chat_response(response,
                                       iree_string_builder_view(content),
                                       iree_string_builder_view(reasoning),
                                       calls, finish_reason, &consumer->packet);
}

static iree_status_t loom_serve_text_http_fail(
    void* self, loom_serve_text_request_flags_t flags, iree_status_t failure) {
  loom_serve_text_http_consumer_t* consumer = self;
  iree_string_builder_reset(&consumer->packet);
  const bool streaming =
      iree_any_bit_set(flags, LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM);
  consumer->response_status = LOOM_SERVE_HTTP_STATUS_INTERNAL_SERVER_ERROR;
  if (!streaming) {
    return loom_serve_text_http_error(failure, IREE_SV("loom_output_error"),
                                      &consumer->packet);
  }
  iree_string_builder_t error;
  iree_string_builder_initialize(consumer->host_allocator, &error);
  iree_status_t status =
      loom_serve_text_http_error(failure, IREE_SV("loom_output_error"), &error);
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(&consumer->packet, "data: ");
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(
        &consumer->packet, iree_string_builder_view(&error));
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(&consumer->packet,
                                                "\n\ndata: [DONE]\n\n");
  }
  iree_string_builder_deinitialize(&error);
  return status;
}

static iree_status_t loom_serve_text_http_begin_sequence(
    void* self, iree_string_view_t handle, iree_host_size_t position) {
  loom_serve_text_http_consumer_t* consumer = self;
  IREE_RETURN_IF_ERROR(iree_string_builder_reserve(&consumer->packet, 16384));
  consumer->event_stream = true;
  return iree_string_builder_append_format(
      &consumer->packet,
      "event: attached\ndata: {\"session\":\"%.*s\",\"position\":%zu}\n\n",
      (int)handle.size, handle.data, position);
}

static iree_status_t loom_serve_text_http_append_sequence(
    void* self, iree_string_view_t handle, iree_host_size_t position,
    iree_host_size_t count, const int32_t* tokens, iree_const_byte_span_t bytes,
    bool final) {
  loom_serve_text_http_consumer_t* consumer = self;
  return loom_serve_text_sequence_chunk(handle, position, count, tokens, bytes,
                                        final, &consumer->packet);
}

static iree_status_t loom_serve_text_http_publish(void* self, bool* out_ready,
                                                  bool* out_progress) {
  loom_serve_text_http_consumer_t* consumer = self;
  *out_ready = false;
  *out_progress = false;
  const iree_string_view_t packet = iree_string_builder_view(&consumer->packet);
  if (packet.size) {
    const loom_serve_http_packet_t body =
        loom_serve_http_packet_from_bytes(packet);
    loom_serve_transport_delivery_t delivery =
        LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
    iree_status_t status = iree_ok_status();
    if (consumer->stream) {
      status = loom_serve_http_stream_send(consumer->stream, &body, &delivery);
    } else if (consumer->event_stream) {
      const loom_serve_http_response_head_t head =
          loom_serve_text_http_event_head();
      loom_serve_http_stream_t* stream = NULL;
      status = loom_serve_http_claim_start_event_stream(
          consumer->claim, &head, &body, &stream, &delivery);
      if (iree_status_is_ok(status) &&
          delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED) {
        consumer->claim = NULL;
        consumer->stream = stream;
      }
    } else {
      const loom_serve_http_response_head_t head =
          loom_serve_text_http_json_head(consumer->response_status);
      bool delivered = false;
      loom_serve_http_claim_t* claim = consumer->claim;
      consumer->claim = NULL;
      status = loom_serve_http_claim_reply(claim, &head, &body, &delivered);
      if (iree_status_is_ok(status)) {
        delivery = delivered ? LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED
                             : LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
      }
    }
    if (!iree_status_is_ok(status)) {
      return status;
    }
    if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_BACKPRESSURED) {
      return iree_ok_status();
    }
    if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED) {
      if (consumer->stream) {
        loom_serve_http_stream_abort(consumer->stream);
        consumer->stream = NULL;
      } else if (consumer->claim) {
        loom_serve_http_claim_abort(consumer->claim);
        consumer->claim = NULL;
      }
      iree_string_builder_reset(&consumer->packet);
      *out_progress = true;
      return iree_ok_status();
    }
    iree_string_builder_reset(&consumer->packet);
    *out_progress = true;
  }
  *out_ready = true;
  return iree_ok_status();
}

static void loom_serve_text_http_release(
    loom_serve_text_http_consumer_t* consumer) {
  iree_string_builder_deinitialize(&consumer->packet);
  iree_allocator_free(consumer->host_allocator, consumer);
}

static void loom_serve_text_http_reject_consumer(void* self,
                                                 iree_status_t failure) {
  loom_serve_text_http_consumer_t* consumer = self;
  loom_serve_http_status_t response_status =
      LOOM_SERVE_HTTP_STATUS_INTERNAL_SERVER_ERROR;
  if (iree_status_is_invalid_argument(failure) ||
      iree_status_is_out_of_range(failure)) {
    response_status = LOOM_SERVE_HTTP_STATUS_BAD_REQUEST;
  } else if (iree_status_is_unimplemented(failure)) {
    response_status = LOOM_SERVE_HTTP_STATUS_NOT_IMPLEMENTED;
  } else if (iree_status_is_not_found(failure)) {
    response_status = LOOM_SERVE_HTTP_STATUS_NOT_FOUND;
  } else if (iree_status_is_failed_precondition(failure)) {
    response_status = LOOM_SERVE_HTTP_STATUS_CONFLICT;
  } else if (iree_status_is_resource_exhausted(failure) ||
             iree_status_is_unavailable(failure) ||
             iree_status_is_cancelled(failure)) {
    // Queued work rejected during overload or service shutdown can be retried
    // against an available deployment. Other failures are not availability.
    response_status = LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE;
  }
  if (consumer->claim) {
    loom_serve_http_claim_t* claim = consumer->claim;
    consumer->claim = NULL;
    loom_serve_text_http_reply_failure(consumer->telemetry, claim,
                                       consumer->receipt, response_status,
                                       failure, consumer->host_allocator);
  } else {
    iree_status_free(failure);
    if (consumer->stream) {
      loom_serve_http_stream_abort(consumer->stream);
      consumer->stream = NULL;
    }
  }
  loom_serve_text_http_release(consumer);
}

// A started event stream cannot change its HTTP status. Submit one terminal
// error if the carrier still has credit. A stalled peer cannot hold up model
// retirement and must never receive a success terminator for partial output.
static void loom_serve_text_http_fail_stream(
    loom_serve_text_http_consumer_t* consumer, iree_status_code_t code) {
  char storage[256] = "data: ";
  const iree_host_size_t prefix_length = sizeof("data: ") - 1;
  iree_string_builder_t error;
  iree_string_builder_initialize_with_storage(
      storage + prefix_length, sizeof(storage) - prefix_length, &error);
  iree_status_t status = loom_serve_text_http_model_error(code, &error);
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(&error, "\n\n");
  }
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  if (iree_status_is_ok(status)) {
    const loom_serve_http_packet_t packet =
        loom_serve_http_packet_from_bytes(iree_make_string_view(
            storage, prefix_length + iree_string_builder_size(&error)));
    status = loom_serve_http_stream_send(consumer->stream, &packet, &delivery);
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_text_telemetry_diagnose(consumer->telemetry,
                                       consumer->receipt.serial, status);
  }
  if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED) {
    loom_serve_http_stream_finish(consumer->stream);
  } else {
    loom_serve_http_stream_abort(consumer->stream);
  }
}

static void loom_serve_text_http_end(void* self, bool complete,
                                     const iree_status_t status) {
  loom_serve_text_http_consumer_t* consumer = self;
  const bool failed =
      !complete && !iree_status_is_ok(consumer->telemetry->failure);
  if (consumer->stream) {
    if (complete) {
      loom_serve_http_stream_finish(consumer->stream);
    } else if (failed) {
      loom_serve_text_http_fail_stream(consumer, iree_status_code(status));
    } else {
      loom_serve_http_stream_abort(consumer->stream);
    }
    consumer->stream = NULL;
  } else if (consumer->claim) {
    if (failed) {
      loom_serve_text_http_unavailable(consumer->telemetry, consumer->receipt,
                                       consumer->claim,
                                       iree_status_code(status));
    } else {
      loom_serve_http_claim_abort(consumer->claim);
    }
    consumer->claim = NULL;
  }
  loom_serve_text_http_release(consumer);
}

static const loom_serve_text_consumer_vtable_t loom_serve_text_http_vtable = {
    .is_open = loom_serve_text_http_open,
    .is_blocked = loom_serve_text_http_blocked,
    .begin = loom_serve_text_http_begin,
    .append = loom_serve_text_http_append,
    .append_tool_delta = loom_serve_text_http_append_tool_delta,
    .complete = loom_serve_text_http_complete,
    .fail = loom_serve_text_http_fail,
    .publish = loom_serve_text_http_publish,
    .reject = loom_serve_text_http_reject_consumer,
    .end = loom_serve_text_http_end,
};

static const loom_serve_text_consumer_vtable_t
    loom_serve_text_http_sequence_vtable = {
        .is_open = loom_serve_text_http_open,
        .is_blocked = loom_serve_text_http_blocked,
        .begin_sequence = loom_serve_text_http_begin_sequence,
        .append_sequence = loom_serve_text_http_append_sequence,
        .publish = loom_serve_text_http_publish,
        .reject = loom_serve_text_http_reject_consumer,
        .end = loom_serve_text_http_end,
};

iree_status_t loom_serve_text_http_consumer_allocate(
    loom_serve_http_claim_t* claim, loom_serve_text_telemetry_t* telemetry,
    loom_serve_text_receipt_t receipt, loom_serve_text_protocol_t protocol,
    iree_allocator_t host_allocator, loom_serve_text_consumer_t* out_consumer) {
  *out_consumer = (loom_serve_text_consumer_t){0};
  loom_serve_text_http_consumer_t* consumer = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, sizeof(*consumer),
                                             (void**)&consumer));
  *consumer = (loom_serve_text_http_consumer_t){
      .host_allocator = host_allocator,
      .claim = claim,
      .telemetry = telemetry,
      .receipt = receipt,
      .protocol = protocol,
      .event_stream = protocol == LOOM_SERVE_TEXT_PROTOCOL_SEQUENCE,
      .response_status = LOOM_SERVE_HTTP_STATUS_OK,
  };
  iree_string_builder_initialize(host_allocator, &consumer->packet);
  *out_consumer = (loom_serve_text_consumer_t){
      .self = consumer,
      .vtable = protocol == LOOM_SERVE_TEXT_PROTOCOL_SEQUENCE
                    ? &loom_serve_text_http_sequence_vtable
                    : &loom_serve_text_http_vtable,
  };
  return iree_ok_status();
}
