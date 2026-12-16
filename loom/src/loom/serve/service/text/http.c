// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/http.h"

#include <string.h>

#include "loom/serve/http/json_error.h"
#include "loom/serve/service/text/completion.h"
#include "loom/serve/service/text/sequence.h"
#include "loom/service/outcome.h"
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

static loom_serve_http_response_head_t loom_serve_text_http_json_head(
    loom_serve_http_status_t status) {
  return (loom_serve_http_response_head_t){
      .status = status,
      .content_type = IREE_SV("application/json"),
  };
}

static iree_status_t loom_serve_text_http_error(iree_string_view_t type,
                                                iree_status_code_t code,
                                                iree_string_view_t explanation,
                                                iree_string_builder_t* output) {
  return loom_serve_http_json_error_format(
      type, iree_make_cstring_view(iree_status_code_string(code)),
      loom_serve_http_error_message(code, explanation), output);
}

iree_status_t loom_serve_text_http_reply_json(
    loom_serve_http_claim_t* claim, loom_serve_http_status_t response_status,
    iree_status_t status, iree_string_view_t response, bool* out_delivered) {
  *out_delivered = false;
  // An admission rejection may still own the input when delivery starts.
  iree_byte_sequence_release(loom_serve_http_claim_take_body(claim));
  if (iree_status_is_ok(status)) {
    const loom_serve_http_response_head_t head =
        loom_serve_text_http_json_head(response_status);
    const loom_serve_http_packet_t body =
        loom_serve_http_packet_from_bytes(response);
    status = loom_serve_http_claim_reply(claim, &head, &body, out_delivered);
  } else {
    loom_serve_http_claim_abort(claim);
  }
  return status;
}

iree_status_t loom_serve_text_http_reply_error(
    loom_serve_http_claim_t* claim, loom_serve_http_status_t response_status,
    iree_status_code_t code, iree_string_view_t explanation,
    iree_allocator_t host_allocator, bool* out_delivered) {
  // An admission error can overlap a CPU output job using model scratch.
  iree_string_builder_t response;
  iree_string_builder_initialize(host_allocator, &response);
  iree_status_t status = loom_serve_text_http_error(
      IREE_SV("loom_request_error"), code, explanation, &response);
  status = loom_serve_text_http_reply_json(claim, response_status, status,
                                           iree_string_builder_view(&response),
                                           out_delivered);
  iree_string_builder_deinitialize(&response);
  return status;
}

void loom_serve_text_http_decline(loom_serve_text_lifecycle_t* lifecycle,
                                  loom_serve_http_claim_t* claim,
                                  loom_serve_text_receipt_t receipt,
                                  loom_serve_http_status_t response_status,
                                  iree_status_code_t code,
                                  iree_string_view_t reason,
                                  iree_allocator_t host_allocator) {
  bool delivered = false;
  iree_status_t status = loom_serve_text_http_reply_error(
      claim, response_status, code, reason, host_allocator, &delivered);
  loom_service_telemetry_diagnostic_t diagnostic;
  loom_service_telemetry_diagnostic_capture(reason, code, &diagnostic);
  loom_serve_text_lifecycle_reply(lifecycle, receipt,
                                  LOOM_SERVICE_WORK_DECLINED, iree_ok_status(),
                                  &diagnostic, delivered, status);
  iree_status_free(status);
}

void loom_serve_text_http_answer_error(loom_serve_text_lifecycle_t* lifecycle,
                                       loom_serve_http_claim_t* claim,
                                       loom_serve_text_receipt_t receipt,
                                       loom_service_work_result_t work,
                                       loom_serve_http_status_t response_status,
                                       iree_status_t failure,
                                       iree_allocator_t host_allocator) {
  // Preflight refusals are produced before the request joins shared work.
  const iree_string_view_t explanation = work == LOOM_SERVICE_WORK_DECLINED
                                             ? iree_status_message(failure)
                                             : iree_string_view_empty();
  bool delivered = false;
  iree_status_t status = loom_serve_text_http_reply_error(
      claim, response_status, iree_status_code(failure), explanation,
      host_allocator, &delivered);
  loom_serve_text_lifecycle_reply(lifecycle, receipt, work, failure, NULL,
                                  delivered, status);
  iree_status_free(status);
  iree_status_free(failure);
}

// A shared failure can originate in a different request. This bounded
// envelope needs no heap storage even when the failure was an allocation.
static iree_status_t loom_serve_text_http_model_error(
    iree_status_code_t code, iree_string_builder_t* output) {
  return loom_serve_http_json_error_format(
      IREE_SV("loom_model_error"),
      iree_make_cstring_view(iree_status_code_string(code)),
      IREE_SV("Model became unavailable."), output);
}

iree_status_t loom_serve_text_http_unavailable(loom_serve_http_claim_t* claim,
                                               iree_status_code_t code,
                                               bool* out_delivered) {
  char storage[256];
  iree_string_builder_t error;
  iree_string_builder_initialize_with_storage(storage, sizeof(storage), &error);
  iree_status_t status = loom_serve_text_http_model_error(code, &error);
  return loom_serve_text_http_reply_json(
      claim, LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE, status,
      iree_string_builder_view(&error), out_delivered);
}

// A stage describes its contents. Only the owner knows whether a previous
// publication committed the response to an event stream.
typedef enum loom_serve_text_http_stage_e {
  LOOM_SERVE_TEXT_HTTP_STAGE_JSON = 0,
  LOOM_SERVE_TEXT_HTTP_STAGE_EVENTS,
  LOOM_SERVE_TEXT_HTTP_STAGE_ERROR,
} loom_serve_text_http_stage_t;

typedef struct loom_serve_text_http_consumer_t {
  // Typed output dispatch for the service's ownership of this receipt.
  loom_serve_text_sink_t base;
  // Allocator owning this receipt and its staged encoded packet.
  iree_allocator_t host_allocator;
  // Claimed headers and owner-only delivery state.
  loom_serve_http_claim_t* claim;
  // Sole stream owner after the first SSE packet is accepted.
  loom_serve_http_stream_t* stream;
  // Immutable output protocol selected from the accepted request route.
  loom_serve_text_protocol_t protocol;
  // Encoding of the staged packet, replaced with JSON on translation failure.
  loom_serve_text_http_stage_t stage;
  // CPU-written stage, published only after its finite borrower retires.
  iree_string_builder_t packet;
} loom_serve_text_http_consumer_t;

static loom_serve_http_response_head_t loom_serve_text_http_initial_head(
    loom_serve_text_http_stage_t stage) {
  if (stage == LOOM_SERVE_TEXT_HTTP_STAGE_EVENTS) {
    return (loom_serve_http_response_head_t){
        .status = LOOM_SERVE_HTTP_STATUS_OK,
        .content_type = IREE_SV("text/event-stream"),
        .fields = {IREE_ARRAYSIZE(loom_serve_text_http_no_cache),
                   loom_serve_text_http_no_cache},
    };
  }
  return loom_serve_text_http_json_head(
      stage == LOOM_SERVE_TEXT_HTTP_STAGE_ERROR
          ? LOOM_SERVE_HTTP_STATUS_INTERNAL_SERVER_ERROR
          : LOOM_SERVE_HTTP_STATUS_OK);
}

static const iree_string_view_t loom_serve_text_http_error_prefix =
    IREE_SVL("data: ");
static const iree_string_view_t loom_serve_text_http_error_suffix =
    IREE_SVL("\n\ndata: [DONE]\n\n");

static iree_host_size_t loom_serve_text_http_error_event_size(
    iree_host_size_t json_size) {
  return loom_serve_text_http_error_prefix.size + json_size +
         loom_serve_text_http_error_suffix.size;
}

// Frame directly in transport storage. A blocked submission leaves the JSON
// intact for the next credit check and publication.
static void loom_serve_text_http_write_error_event(void* self,
                                                   iree_byte_span_t target) {
  const iree_string_view_t json = iree_string_builder_view(self);
  const iree_string_view_t prefix = loom_serve_text_http_error_prefix;
  const iree_string_view_t suffix = loom_serve_text_http_error_suffix;
  memcpy(target.data, prefix.data, prefix.size);
  memcpy(target.data + prefix.size, json.data, json.size);
  memcpy(target.data + prefix.size + json.size, suffix.data, suffix.size);
}

static bool loom_serve_text_http_open(const loom_serve_text_sink_t* base) {
  const loom_serve_text_http_consumer_t* consumer =
      (const loom_serve_text_http_consumer_t*)base;
  return consumer->stream ? loom_serve_http_stream_is_open(consumer->stream)
                          : consumer->claim &&
                                loom_serve_http_claim_is_open(consumer->claim);
}

static bool loom_serve_text_http_blocked(const loom_serve_text_sink_t* base) {
  const loom_serve_text_http_consumer_t* consumer =
      (const loom_serve_text_http_consumer_t*)base;
  const iree_host_size_t packet_length =
      iree_string_builder_size(&consumer->packet);
  if (!packet_length) {
    return false;
  }
  if (consumer->stream) {
    const iree_host_size_t length =
        consumer->stage == LOOM_SERVE_TEXT_HTTP_STAGE_ERROR
            ? loom_serve_text_http_error_event_size(packet_length)
            : packet_length;
    return !loom_serve_http_stream_can_send(consumer->stream, length);
  }
  if (!consumer->claim) {
    return true;
  }
  const loom_serve_http_response_head_t head =
      loom_serve_text_http_initial_head(consumer->stage);
  return consumer->stage == LOOM_SERVE_TEXT_HTTP_STAGE_EVENTS
             ? !loom_serve_http_claim_can_start_stream(consumer->claim, &head,
                                                       packet_length)
             : !loom_serve_http_claim_can_reply(consumer->claim, &head,
                                                packet_length);
}

static iree_status_t loom_serve_text_http_begin(
    loom_serve_text_sink_t* base, const loom_serve_text_response_t* response) {
  loom_serve_text_http_consumer_t* consumer =
      (loom_serve_text_http_consumer_t*)base;
  IREE_RETURN_IF_ERROR(iree_string_builder_reserve(&consumer->packet, 16384));
  if (iree_any_bit_set(response->flags, LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM)) {
    consumer->stage = LOOM_SERVE_TEXT_HTTP_STAGE_EVENTS;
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
    loom_serve_text_sink_t* base, const loom_serve_text_response_t* response,
    const loom_serve_text_chat_output_t* output,
    iree_string_builder_t* scratch) {
  loom_serve_text_http_consumer_t* consumer =
      (loom_serve_text_http_consumer_t*)base;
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

static iree_status_t loom_serve_text_http_complete(
    loom_serve_text_sink_t* base, const loom_serve_text_response_t* response,
    iree_string_builder_t* content, iree_string_builder_t* reasoning,
    loom_serve_text_tool_calls_t* calls, iree_string_view_t finish_reason,
    iree_string_builder_t* scratch) {
  loom_serve_text_http_consumer_t* consumer =
      (loom_serve_text_http_consumer_t*)base;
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
    if (calls->count) {
      iree_string_builder_reset(scratch);
      IREE_RETURN_IF_ERROR(
          iree_string_builder_append_cstring(scratch, "{\"tool_calls\":"));
      IREE_RETURN_IF_ERROR(
          loom_serve_text_tool_calls_write_json(calls, true, scratch));
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(scratch, "}"));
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

static iree_status_t loom_serve_text_http_stage_error(
    loom_serve_text_sink_t* base, iree_status_code_t code,
    iree_string_view_t explanation) {
  loom_serve_text_http_consumer_t* consumer =
      (loom_serve_text_http_consumer_t*)base;
  consumer->stage = LOOM_SERVE_TEXT_HTTP_STAGE_ERROR;
  return loom_serve_text_http_error(IREE_SV("loom_output_error"), code,
                                    explanation, &consumer->packet);
}

static iree_status_t loom_serve_text_http_begin_sequence(
    loom_serve_text_sink_t* base, iree_string_view_t handle,
    iree_host_size_t position) {
  loom_serve_text_http_consumer_t* consumer =
      (loom_serve_text_http_consumer_t*)base;
  IREE_RETURN_IF_ERROR(iree_string_builder_reserve(&consumer->packet, 16384));
  consumer->stage = LOOM_SERVE_TEXT_HTTP_STAGE_EVENTS;
  return iree_string_builder_append_format(
      &consumer->packet,
      "event: attached\ndata: {\"session\":\"%.*s\",\"position\":%zu}\n\n",
      (int)handle.size, handle.data, position);
}

static iree_status_t loom_serve_text_http_append_sequence(
    loom_serve_text_sink_t* base, iree_string_view_t handle,
    iree_host_size_t position, iree_host_size_t count, const int32_t* tokens,
    iree_const_byte_span_t bytes, bool final) {
  loom_serve_text_http_consumer_t* consumer =
      (loom_serve_text_http_consumer_t*)base;
  return loom_serve_text_sequence_chunk(handle, position, count, tokens, bytes,
                                        final, &consumer->packet);
}

static iree_status_t loom_serve_text_http_publish(
    loom_serve_text_sink_t* base, loom_service_publication_t* out_result) {
  loom_serve_text_http_consumer_t* consumer =
      (loom_serve_text_http_consumer_t*)base;
  const iree_string_view_t packet = iree_string_builder_view(&consumer->packet);
  if (!packet.size) {
    *out_result = LOOM_SERVICE_PUBLICATION_EMPTY;
    return iree_ok_status();
  }

  const loom_serve_http_packet_t body =
      consumer->stream && consumer->stage == LOOM_SERVE_TEXT_HTTP_STAGE_ERROR
          ? (loom_serve_http_packet_t){
                .generated_length =
                    loom_serve_text_http_error_event_size(packet.size),
                .write = loom_serve_text_http_write_error_event,
                .write_self = &consumer->packet,
            }
          : loom_serve_http_packet_from_bytes(packet);
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  iree_status_t status = iree_ok_status();
  if (consumer->stream) {
    status = loom_serve_http_stream_send(consumer->stream, &body, &delivery);
  } else if (consumer->stage == LOOM_SERVE_TEXT_HTTP_STAGE_EVENTS) {
    const loom_serve_http_response_head_t head =
        loom_serve_text_http_initial_head(consumer->stage);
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
        loom_serve_text_http_initial_head(consumer->stage);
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
    *out_result = LOOM_SERVICE_PUBLICATION_BLOCKED;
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
    *out_result = LOOM_SERVICE_PUBLICATION_CLOSED;
  } else {
    *out_result = LOOM_SERVICE_PUBLICATION_MOVED;
  }
  iree_string_builder_reset(&consumer->packet);
  return iree_ok_status();
}

static void loom_serve_text_http_release(
    loom_serve_text_http_consumer_t* consumer) {
  iree_string_builder_deinitialize(&consumer->packet);
  iree_allocator_free(consumer->host_allocator, consumer);
}

static iree_status_t loom_serve_text_http_sink_reply_error(
    loom_serve_text_sink_t* base, iree_status_code_t code,
    iree_string_view_t explanation, bool* out_delivered) {
  loom_serve_text_http_consumer_t* consumer =
      (loom_serve_text_http_consumer_t*)base;
  loom_serve_http_status_t response_status =
      LOOM_SERVE_HTTP_STATUS_INTERNAL_SERVER_ERROR;
  if (code == IREE_STATUS_INVALID_ARGUMENT ||
      code == IREE_STATUS_OUT_OF_RANGE) {
    response_status = LOOM_SERVE_HTTP_STATUS_BAD_REQUEST;
  } else if (code == IREE_STATUS_UNIMPLEMENTED) {
    response_status = LOOM_SERVE_HTTP_STATUS_NOT_IMPLEMENTED;
  } else if (code == IREE_STATUS_NOT_FOUND) {
    response_status = LOOM_SERVE_HTTP_STATUS_NOT_FOUND;
  } else if (code == IREE_STATUS_FAILED_PRECONDITION) {
    response_status = LOOM_SERVE_HTTP_STATUS_CONFLICT;
  } else if (code == IREE_STATUS_RESOURCE_EXHAUSTED ||
             code == IREE_STATUS_UNAVAILABLE || code == IREE_STATUS_CANCELLED) {
    // Queued work rejected during overload or service shutdown can be retried
    // against an available deployment. Other failures are not availability.
    response_status = LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE;
  }
  // A queued request cannot have published or exchanged its claim yet.
  iree_status_t status = loom_serve_text_http_reply_error(
      consumer->claim, response_status, code, explanation,
      consumer->host_allocator, out_delivered);
  consumer->claim = NULL;
  return status;
}

// A started event stream cannot change its HTTP status. Submit one terminal
// error if the carrier still has credit. A stalled peer cannot hold up model
// retirement and must never receive a success terminator for partial output.
static iree_status_t loom_serve_text_http_fail_stream(
    loom_serve_text_http_consumer_t* consumer, iree_status_code_t code,
    bool* out_delivered) {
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
  *out_delivered = delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED;
  if (*out_delivered) {
    loom_serve_http_stream_finish(consumer->stream);
  } else {
    loom_serve_http_stream_abort(consumer->stream);
  }
  return status;
}

static void loom_serve_text_http_end(loom_serve_text_sink_t* base,
                                     bool published, iree_status_t work_status,
                                     iree_status_t delivery_status,
                                     const iree_status_t model_failure) {
  loom_serve_text_http_consumer_t* consumer =
      (loom_serve_text_http_consumer_t*)base;
  if (consumer->stream) {
    if (published) {
      loom_serve_http_stream_finish(consumer->stream);
    } else {
      loom_serve_http_stream_abort(consumer->stream);
    }
  } else if (consumer->claim) {
    loom_serve_http_claim_abort(consumer->claim);
  }
  iree_status_free(work_status);
  iree_status_free(delivery_status);
  loom_serve_text_http_release(consumer);
}

static iree_status_t loom_serve_text_http_sink_unavailable(
    loom_serve_text_sink_t* base, iree_status_code_t code,
    bool* out_delivered) {
  loom_serve_text_http_consumer_t* consumer =
      (loom_serve_text_http_consumer_t*)base;
  *out_delivered = false;
  iree_status_t status = iree_ok_status();
  if (consumer->stream) {
    status = loom_serve_text_http_fail_stream(consumer, code, out_delivered);
    consumer->stream = NULL;
  } else if (consumer->claim) {
    status =
        loom_serve_text_http_unavailable(consumer->claim, code, out_delivered);
    consumer->claim = NULL;
  }
  return status;
}

static const loom_serve_text_sink_vtable_t loom_serve_text_http_vtable = {
    .is_open = loom_serve_text_http_open,
    .is_blocked = loom_serve_text_http_blocked,
    .begin = loom_serve_text_http_begin,
    .append = loom_serve_text_http_append,
    .complete = loom_serve_text_http_complete,
    .stage_error = loom_serve_text_http_stage_error,
    .publish = loom_serve_text_http_publish,
    .reply_error = loom_serve_text_http_sink_reply_error,
    .end = loom_serve_text_http_end,
    .unavailable = loom_serve_text_http_sink_unavailable,
};

static const loom_serve_text_sink_vtable_t
    loom_serve_text_http_sequence_vtable = {
        .is_open = loom_serve_text_http_open,
        .is_blocked = loom_serve_text_http_blocked,
        .begin_sequence = loom_serve_text_http_begin_sequence,
        .append_sequence = loom_serve_text_http_append_sequence,
        .publish = loom_serve_text_http_publish,
        .reply_error = loom_serve_text_http_sink_reply_error,
        .end = loom_serve_text_http_end,
        .unavailable = loom_serve_text_http_sink_unavailable,
};

iree_status_t loom_serve_text_http_sink_allocate(
    loom_serve_http_claim_t* claim, loom_serve_text_protocol_t protocol,
    iree_allocator_t host_allocator, loom_serve_text_sink_t** out_sink) {
  *out_sink = NULL;
  loom_serve_text_http_consumer_t* consumer = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, sizeof(*consumer),
                                             (void**)&consumer));
  *consumer = (loom_serve_text_http_consumer_t){
      .host_allocator = host_allocator,
      .claim = claim,
      .protocol = protocol,
  };
  iree_string_builder_initialize(host_allocator, &consumer->packet);
  consumer->base.vtable = protocol == LOOM_SERVE_TEXT_PROTOCOL_SEQUENCE
                              ? &loom_serve_text_http_sequence_vtable
                              : &loom_serve_text_http_vtable;
  *out_sink = &consumer->base;
  return iree_ok_status();
}
