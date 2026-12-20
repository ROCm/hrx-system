// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/http.h"

#include <stdio.h>

#include "iree/base/internal/base64.h"
#include "loom/serve/http/json_error.h"
#include "loom/serve/service/speech/output.h"
#include "loom/service/outcome.h"
#include "loom/util/json.h"

enum {
  // Bounded terminal JSON and framing storage. The stable schema is less than
  // half this size even when every integer uses its maximum decimal width.
  LOOM_SERVE_SPEECH_HTTP_TERMINAL_CAPACITY = 4096,
};

static const iree_string_pair_t loom_serve_speech_http_no_store[] = {
    {.key = IREE_SVL("Cache-Control"), .value = IREE_SVL("no-store")},
};

static const iree_string_view_t loom_serve_speech_http_trailer_names[] = {
    IREE_SVL("Loom-Request-Metrics"),
};

typedef enum loom_serve_speech_http_mode_e {
  LOOM_SERVE_SPEECH_HTTP_PCM,
  LOOM_SERVE_SPEECH_HTTP_EVENTS,
  LOOM_SERVE_SPEECH_HTTP_VOICE,
} loom_serve_speech_http_mode_t;

typedef struct loom_serve_speech_http_consumer_t {
  // Service-owned receipt through the last source and encoding release.
  loom_serve_speech_consumer_t base;
  // Allocator owning this receipt and its bounded encoded output.
  iree_allocator_t host_allocator;
  // Owner-only claim before the first audio packet or finite voice reply.
  loom_serve_http_claim_t* claim;
  // Sole chunked stream after its response head has been accepted.
  loom_serve_http_chunked_stream_t* stream;
  // Sole event stream after its first accepted event.
  loom_serve_http_stream_t* events;
  // Immutable response type, shared by credit checks and submissions.
  loom_serve_speech_http_mode_t mode;
  // Prepared interleaved waveform format.
  loom_serve_speech_format_t format;
  // Response head borrowed from this receipt through terminal delivery.
  loom_serve_http_response_head_t head;
  // Content type storage for the two decimal uint32_t geometry fields.
  char media_type[sizeof("audio/pcm;rate=4294967295;channels=4294967295")];
  // Maximum encoded bytes in one waveform publication.
  iree_host_size_t packet_capacity;
  // An empty final PCM block still publishes the response head.
  bool start_ready;
  // Bounded waveform packet or growable voice receipt. Submission copies it.
  iree_string_builder_t response;
  // SSE uses this for PCM16 conversion and then for its final event. Only
  // successful source release permits publication of that event.
  iree_string_builder_t event_storage;
} loom_serve_speech_http_consumer_t;

iree_status_t loom_serve_speech_http_reject(
    loom_serve_http_claim_t* claim, loom_serve_http_status_t response_status,
    iree_status_code_t code, iree_string_view_t explanation,
    iree_allocator_t host_allocator, bool* out_delivered) {
  *out_delivered = false;
  iree_string_builder_t response;
  iree_string_builder_initialize(host_allocator, &response);
  iree_status_t status = loom_serve_http_json_error_format(
      IREE_SV("speech_request_error"), iree_string_view_empty(),
      loom_serve_http_error_message(code, explanation), &response);
  if (iree_status_is_ok(status)) {
    const loom_serve_http_response_head_t head = {
        .status = response_status,
        .content_type = IREE_SV("application/json"),
    };
    const loom_serve_http_packet_t body =
        loom_serve_http_packet_from_bytes(iree_string_builder_view(&response));
    status = loom_serve_http_claim_reply(claim, &head, &body, out_delivered);
  } else {
    loom_serve_http_claim_abort(claim);
  }
  iree_string_builder_deinitialize(&response);
  return status;
}

static loom_serve_http_response_head_t loom_serve_speech_http_head(
    iree_string_view_t content_type) {
  return (loom_serve_http_response_head_t){
      .status = LOOM_SERVE_HTTP_STATUS_OK,
      .content_type = content_type,
      .fields = {IREE_ARRAYSIZE(loom_serve_speech_http_no_store),
                 loom_serve_speech_http_no_store},
  };
}

static bool loom_serve_speech_http_open(
    const loom_serve_speech_consumer_t* base) {
  const loom_serve_speech_http_consumer_t* consumer =
      (const loom_serve_speech_http_consumer_t*)base;
  if (consumer->stream) {
    return loom_serve_http_chunked_stream_is_open(consumer->stream);
  }
  if (consumer->events) {
    return loom_serve_http_stream_is_open(consumer->events);
  }
  return consumer->claim && loom_serve_http_claim_is_open(consumer->claim);
}

static bool loom_serve_speech_http_event_credit(
    const loom_serve_speech_http_consumer_t* consumer, iree_host_size_t size) {
  if (consumer->events) {
    return loom_serve_http_stream_can_send(consumer->events, size);
  }
  return consumer->claim && loom_serve_http_claim_can_start_stream(
                                consumer->claim, &consumer->head, size);
}

static bool loom_serve_speech_http_credit(
    const loom_serve_speech_consumer_t* base) {
  const loom_serve_speech_http_consumer_t* consumer =
      (const loom_serve_speech_http_consumer_t*)base;
  if (consumer->mode == LOOM_SERVE_SPEECH_HTTP_VOICE) {
    return consumer->claim && loom_serve_http_claim_is_open(consumer->claim);
  }
  if (consumer->mode == LOOM_SERVE_SPEECH_HTTP_EVENTS) {
    return loom_serve_speech_http_event_credit(consumer,
                                               consumer->packet_capacity);
  }
  if (consumer->stream) {
    return loom_serve_http_chunked_stream_can_send(consumer->stream,
                                                   consumer->packet_capacity);
  }
  return consumer->claim &&
         loom_serve_http_claim_can_start_chunked_stream(
             consumer->claim, &consumer->head,
             (iree_string_view_list_t){
                 IREE_ARRAYSIZE(loom_serve_speech_http_trailer_names),
                 loom_serve_speech_http_trailer_names},
             consumer->packet_capacity);
}

static bool loom_serve_speech_http_end_credit(
    const loom_serve_speech_consumer_t* base) {
  const loom_serve_speech_http_consumer_t* consumer =
      (const loom_serve_speech_http_consumer_t*)base;
  if (consumer->stream) {
    return loom_serve_http_chunked_stream_can_finish(
        consumer->stream, LOOM_SERVE_SPEECH_HTTP_TERMINAL_CAPACITY);
  }
  if (consumer->mode == LOOM_SERVE_SPEECH_HTTP_EVENTS) {
    return loom_serve_speech_http_event_credit(
        consumer, iree_string_builder_size(&consumer->event_storage));
  }
  if (consumer->mode == LOOM_SERVE_SPEECH_HTTP_VOICE && consumer->claim) {
    return loom_serve_http_claim_can_reply(
        consumer->claim, &consumer->head,
        iree_string_builder_size(&consumer->response));
  }
  return true;
}

static iree_status_t loom_serve_speech_http_base64(
    iree_const_byte_span_t bytes, iree_string_builder_t* output) {
  char* target = NULL;
  iree_host_size_t capacity = 0;
  iree_host_size_t length = 0;
  // Reserve the closing quote, brace, and optional SSE terminator with the
  // binary payload to avoid doubling a large take for its last few bytes.
  iree_host_size_t extent = 0;
  if (!iree_host_size_checked_add(iree_base64_encoded_size(bytes.data_length),
                                  4, &extent)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "speech payload is too large for base64");
  }
  IREE_RETURN_IF_ERROR(iree_string_builder_reserve_for_append(
      output, extent, &target, &capacity));
  IREE_RETURN_IF_ERROR(iree_base64_encode(
      bytes, iree_make_mutable_string_view(target, capacity), &length));
  iree_string_builder_commit_append(output, length);
  return iree_ok_status();
}

static iree_status_t loom_serve_speech_http_append_take(
    iree_const_byte_span_t take, iree_string_builder_t* response) {
  if (!take.data_length) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(response, ",\"take\":\""));
  IREE_RETURN_IF_ERROR(loom_serve_speech_http_base64(take, response));
  return iree_string_builder_append_cstring(response, "\"");
}

static iree_status_t loom_serve_speech_http_encode_events(
    loom_serve_speech_http_consumer_t* consumer,
    const loom_serve_speech_block_t* block) {
  if (block->frame_count) {
    iree_const_byte_span_t samples = block->samples;
    if (!block->pcm16) {
      iree_string_builder_reset(&consumer->event_storage);
      IREE_RETURN_IF_ERROR(
          loom_serve_speech_encode_pcm16(samples, &consumer->event_storage));
      const iree_string_view_t pcm =
          iree_string_builder_view(&consumer->event_storage);
      samples = iree_make_const_byte_span(pcm.data, pcm.size);
    }
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        &consumer->response,
        "event: speech.audio.delta\ndata: {\"position\":%" PRIu64
        ",\"frames\":%zu,\"sample_rate\":%" PRIu32 ",\"channels\":%" PRIu32
        ",\"audio\":\"",
        block->position, block->frame_count, consumer->format.sample_rate,
        consumer->format.channels));
    IREE_RETURN_IF_ERROR(
        loom_serve_speech_http_base64(samples, &consumer->response));
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(&consumer->response, "\"}\n\n"));
  }
  if (block->complete) {
    iree_string_builder_reset(&consumer->event_storage);
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        &consumer->event_storage,
        "event: speech.audio.done\ndata: {\"frames\":%" PRIu64,
        block->position + block->frame_count));
    if (block->context_capacity) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          &consumer->event_storage,
          ",\"finish_reason\":\"%s\",\"usage\":{\"prompt_positions\":%" PRIu64
          ",\"generated_positions\":%" PRIu64 ",\"context_capacity\":%" PRIu64
          "}",
          block->context_exhausted ? "length" : "stop", block->prompt_positions,
          block->generated_positions, block->context_capacity));
    }
    IREE_RETURN_IF_ERROR(loom_serve_speech_http_append_take(
        block->take, &consumer->event_storage));
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(&consumer->event_storage, "}\n\n"));
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_speech_http_encode(
    loom_serve_speech_consumer_t* base,
    const loom_serve_speech_block_t* block) {
  loom_serve_speech_http_consumer_t* consumer =
      (loom_serve_speech_http_consumer_t*)base;
  if (consumer->mode == LOOM_SERVE_SPEECH_HTTP_VOICE) {
    if (!block->take.data_length) {
      return iree_ok_status();
    }
    // Upload and removal share a complete ID receipt. Only an upload that
    // exported a take extends the object on its final block.
    --consumer->response.size;
    consumer->response.buffer[consumer->response.size] = 0;
    IREE_RETURN_IF_ERROR(
        loom_serve_speech_http_append_take(block->take, &consumer->response));
    return iree_string_builder_append_cstring(&consumer->response, "}");
  }
  iree_string_builder_reset(&consumer->response);
  if (consumer->mode == LOOM_SERVE_SPEECH_HTTP_EVENTS) {
    return loom_serve_speech_http_encode_events(consumer, block);
  }
  consumer->start_ready = block->frame_count || block->complete;
  if (block->pcm16) {
    return iree_string_builder_append_string(
        &consumer->response,
        iree_make_string_view((const char*)block->samples.data,
                              block->samples.data_length));
  }
  return loom_serve_speech_encode_pcm16(block->samples, &consumer->response);
}

static iree_status_t loom_serve_speech_http_send_event(
    loom_serve_speech_http_consumer_t* consumer, iree_string_view_t bytes,
    loom_serve_transport_delivery_t* out_delivery) {
  const loom_serve_http_packet_t packet =
      loom_serve_http_packet_from_bytes(bytes);
  if (consumer->events) {
    return loom_serve_http_stream_send(consumer->events, &packet, out_delivery);
  }
  IREE_RETURN_IF_ERROR(loom_serve_http_claim_start_event_stream(
      consumer->claim, &consumer->head, &packet, &consumer->events,
      out_delivery));
  if (*out_delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED) {
    consumer->claim = NULL;
  }
  return iree_ok_status();
}

static void loom_serve_speech_http_cancel(loom_serve_speech_consumer_t* base) {
  loom_serve_speech_http_consumer_t* consumer =
      (loom_serve_speech_http_consumer_t*)base;
  if (consumer->stream) {
    loom_serve_http_chunked_stream_abort(consumer->stream);
    consumer->stream = NULL;
  } else if (consumer->events) {
    loom_serve_http_stream_abort(consumer->events);
    consumer->events = NULL;
  } else if (consumer->claim) {
    loom_serve_http_claim_abort(consumer->claim);
    consumer->claim = NULL;
  }
}

static iree_status_t loom_serve_speech_http_publish(
    loom_serve_speech_consumer_t* base,
    loom_service_publication_t* out_result) {
  loom_serve_speech_http_consumer_t* consumer =
      (loom_serve_speech_http_consumer_t*)base;
  if (consumer->mode == LOOM_SERVE_SPEECH_HTTP_VOICE) {
    *out_result = LOOM_SERVICE_PUBLICATION_EMPTY;
    return iree_ok_status();
  }
  const iree_string_view_t bytes =
      iree_string_builder_view(&consumer->response);
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  iree_status_t status = iree_ok_status();
  if (consumer->mode == LOOM_SERVE_SPEECH_HTTP_EVENTS && bytes.size) {
    status = loom_serve_speech_http_send_event(consumer, bytes, &delivery);
  } else if (consumer->stream && bytes.size) {
    status =
        loom_serve_http_chunked_stream_send(consumer->stream, bytes, &delivery);
  } else if (!consumer->stream && consumer->start_ready) {
    loom_serve_http_chunked_stream_t* stream = NULL;
    status = loom_serve_http_claim_start_chunked_stream(
        consumer->claim, &consumer->head,
        (iree_string_view_list_t){
            IREE_ARRAYSIZE(loom_serve_speech_http_trailer_names),
            loom_serve_speech_http_trailer_names},
        bytes, &stream, &delivery);
    if (iree_status_is_ok(status) &&
        delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED) {
      consumer->claim = NULL;
      consumer->stream = stream;
    }
  } else {
    *out_result = LOOM_SERVICE_PUBLICATION_EMPTY;
    return iree_ok_status();
  }
  if (!iree_status_is_ok(status)) {
    return status;
  }
  switch (delivery) {
    case LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED:
      iree_string_builder_reset(&consumer->response);
      consumer->start_ready = false;
      *out_result = LOOM_SERVICE_PUBLICATION_MOVED;
      break;
    case LOOM_SERVE_TRANSPORT_DELIVERY_BACKPRESSURED:
      *out_result = LOOM_SERVICE_PUBLICATION_BLOCKED;
      return iree_ok_status();
    case LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED:
      *out_result = LOOM_SERVICE_PUBLICATION_CLOSED;
      loom_serve_speech_http_cancel(base);
      break;
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_speech_http_end(
    loom_serve_speech_consumer_t* base, loom_service_work_result_t work,
    const loom_serve_speech_request_statistics_t* statistics,
    const iree_status_t request_status, iree_string_view_t explanation,
    bool* out_delivered) {
  *out_delivered = false;
  loom_serve_speech_http_consumer_t* consumer =
      (loom_serve_speech_http_consumer_t*)base;
  iree_status_t status = iree_ok_status();
  if (work == LOOM_SERVICE_WORK_COMPLETED) {
    if (consumer->mode == LOOM_SERVE_SPEECH_HTTP_VOICE) {
      const loom_serve_http_packet_t body = loom_serve_http_packet_from_bytes(
          iree_string_builder_view(&consumer->response));
      status = loom_serve_http_claim_reply(consumer->claim, &consumer->head,
                                           &body, out_delivered);
      consumer->claim = NULL;
    } else if (consumer->mode == LOOM_SERVE_SPEECH_HTTP_EVENTS) {
      loom_serve_transport_delivery_t delivery;
      status = loom_serve_speech_http_send_event(
          consumer, iree_string_builder_view(&consumer->event_storage),
          &delivery);
      if (iree_status_is_ok(status) &&
          delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED) {
        loom_serve_http_stream_finish(consumer->events);
        consumer->events = NULL;
        *out_delivered = true;
      } else if (iree_status_is_ok(status) &&
                 delivery == LOOM_SERVE_TRANSPORT_DELIVERY_BACKPRESSURED) {
        status = iree_make_status(
            IREE_STATUS_RESOURCE_EXHAUSTED,
            "reserved speech terminal event credit was unavailable");
      }
    } else if (consumer->stream) {
      IREE_ASSERT(statistics);
      iree_string_builder_reset(&consumer->response);
      status = loom_serve_speech_request_statistics_append_json(
          statistics, &consumer->response);
      const iree_string_pair_t trailer = {
          .key = loom_serve_speech_http_trailer_names[0],
          .value = iree_string_builder_view(&consumer->response),
      };
      if (iree_status_is_ok(status)) {
        loom_serve_http_chunked_stream_t* stream = consumer->stream;
        consumer->stream = NULL;
        status = loom_serve_http_chunked_stream_finish(
            stream, (iree_string_pair_list_t){1, &trailer}, out_delivered);
      }
    } else {
      status = iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "completed HTTP speech request never started its chunked response");
    }
  } else if ((work == LOOM_SERVICE_WORK_DECLINED ||
              work == LOOM_SERVICE_WORK_FAILED) &&
             consumer->claim) {
    const loom_serve_http_status_t response_status =
        iree_status_is_resource_exhausted(request_status)
            ? LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE
        : work == LOOM_SERVICE_WORK_DECLINED
            ? LOOM_SERVE_HTTP_STATUS_BAD_REQUEST
            : LOOM_SERVE_HTTP_STATUS_INTERNAL_SERVER_ERROR;
    loom_serve_http_claim_t* claim = consumer->claim;
    consumer->claim = NULL;
    status = loom_serve_speech_http_reject(
        claim, response_status, iree_status_code(request_status), explanation,
        consumer->host_allocator, out_delivered);
  }
  loom_serve_speech_http_cancel(base);
  iree_string_builder_deinitialize(&consumer->event_storage);
  iree_string_builder_deinitialize(&consumer->response);
  iree_allocator_free(consumer->host_allocator, consumer);
  return status;
}

static const loom_serve_speech_consumer_vtable_t loom_serve_speech_http_vtable =
    {
        .is_open = loom_serve_speech_http_open,
        .can_write = loom_serve_speech_http_credit,
        .can_end = loom_serve_speech_http_end_credit,
        .encode = loom_serve_speech_http_encode,
        .publish = loom_serve_speech_http_publish,
        .cancel = loom_serve_speech_http_cancel,
        .end = loom_serve_speech_http_end,
};

iree_status_t loom_serve_speech_http_consumer_allocate(
    loom_serve_http_claim_t* claim, loom_serve_speech_format_t format,
    iree_host_size_t block_capacity, iree_allocator_t host_allocator,
    loom_serve_speech_consumer_t** out_consumer) {
  return loom_serve_speech_http_consumer_allocate_profile(
      claim, format, block_capacity, (loom_serve_speech_http_profile_t){0},
      host_allocator, out_consumer);
}

iree_status_t loom_serve_speech_http_consumer_allocate_profile(
    loom_serve_http_claim_t* claim, loom_serve_speech_format_t format,
    iree_host_size_t block_capacity, loom_serve_speech_http_profile_t profile,
    iree_allocator_t host_allocator,
    loom_serve_speech_consumer_t** out_consumer) {
  *out_consumer = NULL;
  if (!profile.native_pcm &&
      (format.sample_rate != 24000 || format.channels != 1)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "response_format='pcm' requires 24000 Hz mono; "
                            "select 'pcm_native' for this model");
  }
  const bool event_stream = profile.event_stream;
  iree_host_size_t sample_count = 0;
  iree_host_size_t pcm_bytes = 0;
  if (!iree_host_size_checked_mul(block_capacity, format.channels,
                                  &sample_count) ||
      !iree_host_size_checked_mul(sample_count, sizeof(int16_t), &pcm_bytes)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "HTTP speech block is too large");
  }
  // 256 bytes bound the delta wrapper with maximum-width decimal fields.
  // The terminal event has independent credit for its variable-size take.
  iree_host_size_t packet_capacity = pcm_bytes;
  if (event_stream &&
      !iree_host_size_checked_add(iree_base64_encoded_size(pcm_bytes), 256,
                                  &packet_capacity)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "HTTP speech event is too large");
  }
  const iree_host_size_t capacity =
      event_stream
          ? packet_capacity
          : iree_max(
                packet_capacity,
                (iree_host_size_t)LOOM_SERVE_SPEECH_HTTP_TERMINAL_CAPACITY);
  loom_serve_speech_http_consumer_t* consumer = NULL;
  iree_host_size_t allocation_size = 0;
  if (!iree_host_size_checked_add(sizeof(*consumer) + 1, capacity,
                                  &allocation_size)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "HTTP speech output allocation is too large");
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, allocation_size,
                                             (void**)&consumer));
  *consumer = (loom_serve_speech_http_consumer_t){
      .host_allocator = host_allocator,
      .claim = claim,
      .packet_capacity = packet_capacity,
      .mode = event_stream ? LOOM_SERVE_SPEECH_HTTP_EVENTS
                           : LOOM_SERVE_SPEECH_HTTP_PCM,
      .format = format,
  };
  if (event_stream) {
    consumer->head = loom_serve_speech_http_head(IREE_SV("text/event-stream"));
    iree_string_builder_initialize(host_allocator, &consumer->event_storage);
  } else {
    snprintf(consumer->media_type, sizeof(consumer->media_type),
             "audio/pcm;rate=%" PRIu32 ";channels=%" PRIu32, format.sample_rate,
             format.channels);
    consumer->head = loom_serve_speech_http_head(
        iree_make_cstring_view(consumer->media_type));
  }
  iree_string_builder_initialize_with_storage(
      (char*)(consumer + 1), capacity + 1, &consumer->response);
  consumer->base.vtable = &loom_serve_speech_http_vtable;
  *out_consumer = &consumer->base;
  return iree_ok_status();
}

iree_status_t loom_serve_speech_http_voice_consumer_allocate(
    loom_serve_http_claim_t* claim, iree_string_view_t id,
    iree_allocator_t host_allocator,
    loom_serve_speech_consumer_t** out_consumer) {
  *out_consumer = NULL;
  loom_serve_speech_http_consumer_t* consumer = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, sizeof(*consumer),
                                             (void**)&consumer));
  *consumer = (loom_serve_speech_http_consumer_t){
      .host_allocator = host_allocator,
      .claim = claim,
      .mode = LOOM_SERVE_SPEECH_HTTP_VOICE,
      .head = loom_serve_speech_http_head(IREE_SV("application/json")),
  };
  iree_string_builder_initialize(host_allocator, &consumer->response);
  iree_status_t status =
      iree_string_builder_append_cstring(&consumer->response, "{\"id\":");
  if (iree_status_is_ok(status)) {
    loom_output_stream_t output;
    loom_output_stream_for_builder(&consumer->response, &output);
    status = loom_json_write_escaped_string(&output, id);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(&consumer->response, "}");
  }
  if (iree_status_is_ok(status)) {
    consumer->base.vtable = &loom_serve_speech_http_vtable;
    *out_consumer = &consumer->base;
  } else {
    iree_string_builder_deinitialize(&consumer->response);
    iree_allocator_free(host_allocator, consumer);
  }
  return status;
}
