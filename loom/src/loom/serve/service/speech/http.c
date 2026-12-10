// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/http.h"

#include "loom/serve/http/json_error.h"
#include "loom/serve/service/speech/output.h"
#include "loom/service/telemetry/record.h"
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

typedef struct loom_serve_speech_http_consumer_t {
  // Allocator owning this receipt and its bounded encoded output.
  iree_allocator_t host_allocator;
  // Owner-only claim before the first audio packet or finite voice reply.
  loom_serve_http_claim_t* claim;
  // Sole chunked stream after its response head has been accepted.
  loom_serve_http_chunked_stream_t* stream;
  // Maximum encoded PCM bytes in one publication.
  iree_host_size_t packet_capacity;
  // One-time registration produces a JSON receipt only after source release.
  bool voice_upload;
  // An empty completed block still publishes the audio response head.
  bool start_ready;
  // CPU-written PCM or owner-written terminal metadata. The fixed storage is
  // borrowed only during synchronous transport submission.
  iree_string_builder_t response;
} loom_serve_speech_http_consumer_t;

iree_status_t loom_serve_speech_http_reject(
    loom_serve_http_claim_t* claim, loom_serve_http_status_t response_status,
    iree_string_view_t message, iree_allocator_t host_allocator) {
  iree_string_builder_t response;
  iree_string_builder_initialize(host_allocator, &response);
  iree_status_t status = loom_serve_http_json_error_format(
      IREE_SV("speech_request_error"), iree_string_view_empty(), message,
      &response);
  if (iree_status_is_ok(status)) {
    const loom_serve_http_response_head_t head = {
        .status = response_status,
        .content_type = IREE_SV("application/json"),
    };
    const loom_serve_http_packet_t body =
        loom_serve_http_packet_from_bytes(iree_string_builder_view(&response));
    bool delivered = false;
    status = loom_serve_http_claim_reply(claim, &head, &body, &delivered);
  } else {
    loom_serve_http_claim_abort(claim);
  }
  iree_string_builder_deinitialize(&response);
  return status;
}

static bool loom_serve_speech_http_open(void* self) {
  const loom_serve_speech_http_consumer_t* consumer = self;
  return consumer->stream
             ? loom_serve_http_chunked_stream_is_open(consumer->stream)
             : consumer->claim &&
                   loom_serve_http_claim_is_open(consumer->claim);
}

static bool loom_serve_speech_http_credit(void* self) {
  const loom_serve_speech_http_consumer_t* consumer = self;
  if (consumer->voice_upload) {
    return consumer->claim && loom_serve_http_claim_is_open(consumer->claim);
  }
  if (consumer->stream) {
    return loom_serve_http_chunked_stream_can_send(consumer->stream,
                                                   consumer->packet_capacity);
  }
  if (!consumer->claim) {
    return false;
  }
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
      .content_type = IREE_SV("audio/pcm;rate=24000;channels=1"),
      .fields = {IREE_ARRAYSIZE(loom_serve_speech_http_no_store),
                 loom_serve_speech_http_no_store},
  };
  return loom_serve_http_claim_can_start_chunked_stream(
      consumer->claim, &head,
      (iree_string_view_list_t){
          IREE_ARRAYSIZE(loom_serve_speech_http_trailer_names),
          loom_serve_speech_http_trailer_names},
      consumer->packet_capacity);
}

static bool loom_serve_speech_http_end_credit(void* self) {
  const loom_serve_speech_http_consumer_t* consumer = self;
  if (consumer->stream) {
    return loom_serve_http_chunked_stream_can_finish(
        consumer->stream, LOOM_SERVE_SPEECH_HTTP_TERMINAL_CAPACITY);
  }
  if (!consumer->claim || !loom_serve_http_claim_is_open(consumer->claim)) {
    return true;
  }
  if (!consumer->voice_upload) {
    // A completed synthesis always publishes its source-complete block before
    // retirement, even when that block has no PCM frames.
    return true;
  }
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
      .content_type = IREE_SV("application/json"),
      .fields = {IREE_ARRAYSIZE(loom_serve_speech_http_no_store),
                 loom_serve_speech_http_no_store},
  };
  return loom_serve_http_claim_can_reply(
      consumer->claim, &head, iree_string_builder_size(&consumer->response));
}

static iree_status_t loom_serve_speech_http_encode(
    void* self, const loom_serve_speech_block_t* block) {
  loom_serve_speech_http_consumer_t* consumer = self;
  if (consumer->voice_upload) {
    return iree_ok_status();
  }
  iree_string_builder_reset(&consumer->response);
  consumer->start_ready |= block->frame_count || block->complete;
  return loom_serve_speech_encode_pcm16(block->samples, &consumer->response);
}

static iree_status_t loom_serve_speech_http_publish(void* self,
                                                    bool* out_published) {
  loom_serve_speech_http_consumer_t* consumer = self;
  *out_published = false;
  if (consumer->voice_upload) {
    *out_published = true;
    return iree_ok_status();
  }
  const iree_string_view_t bytes =
      iree_string_builder_view(&consumer->response);
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  iree_status_t status = iree_ok_status();
  if (consumer->stream && bytes.size) {
    status =
        loom_serve_http_chunked_stream_send(consumer->stream, bytes, &delivery);
  } else if (!consumer->stream && consumer->start_ready) {
    const loom_serve_http_response_head_t head = {
        .status = LOOM_SERVE_HTTP_STATUS_OK,
        .content_type = IREE_SV("audio/pcm;rate=24000;channels=1"),
        .fields = {IREE_ARRAYSIZE(loom_serve_speech_http_no_store),
                   loom_serve_speech_http_no_store},
    };
    loom_serve_http_chunked_stream_t* stream = NULL;
    status = loom_serve_http_claim_start_chunked_stream(
        consumer->claim, &head,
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
    *out_published = true;
    return iree_ok_status();
  }
  if (!iree_status_is_ok(status)) {
    return status;
  }
  switch (delivery) {
    case LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED:
      iree_string_builder_reset(&consumer->response);
      consumer->start_ready = false;
      *out_published = true;
      break;
    case LOOM_SERVE_TRANSPORT_DELIVERY_BACKPRESSURED:
      return iree_ok_status();
    case LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED:
      if (consumer->stream) {
        loom_serve_http_chunked_stream_abort(consumer->stream);
        consumer->stream = NULL;
      } else if (consumer->claim) {
        loom_serve_http_claim_abort(consumer->claim);
        consumer->claim = NULL;
      }
      break;
  }
  return iree_ok_status();
}

static void loom_serve_speech_http_cancel(void* self) {
  loom_serve_speech_http_consumer_t* consumer = self;
  if (consumer->stream) {
    loom_serve_http_chunked_stream_abort(consumer->stream);
    consumer->stream = NULL;
  } else if (consumer->claim) {
    loom_serve_http_claim_abort(consumer->claim);
    consumer->claim = NULL;
  }
}

static iree_status_t loom_serve_speech_http_end(
    void* self, loom_service_telemetry_outcome_t outcome,
    const loom_serve_speech_request_statistics_t* statistics,
    const iree_status_t request_status) {
  loom_serve_speech_http_consumer_t* consumer = self;
  iree_status_t status = iree_ok_status();
  if (outcome == LOOM_SERVICE_TELEMETRY_COMPLETED) {
    if (consumer->voice_upload) {
      if (consumer->claim) {
        const loom_serve_http_response_head_t head = {
            .status = LOOM_SERVE_HTTP_STATUS_OK,
            .content_type = IREE_SV("application/json"),
            .fields = {IREE_ARRAYSIZE(loom_serve_speech_http_no_store),
                       loom_serve_speech_http_no_store},
        };
        const loom_serve_http_packet_t body = loom_serve_http_packet_from_bytes(
            iree_string_builder_view(&consumer->response));
        bool delivered = false;
        loom_serve_http_claim_t* claim = consumer->claim;
        consumer->claim = NULL;
        status = loom_serve_http_claim_reply(claim, &head, &body, &delivered);
      } else {
        status = iree_make_status(
            IREE_STATUS_FAILED_PRECONDITION,
            "completed HTTP voice upload has no response claim");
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
        bool delivered = false;
        loom_serve_http_chunked_stream_t* stream = consumer->stream;
        consumer->stream = NULL;
        status = loom_serve_http_chunked_stream_finish(
            stream, (iree_string_pair_list_t){1, &trailer}, &delivered);
      } else {
        loom_serve_http_chunked_stream_abort(consumer->stream);
        consumer->stream = NULL;
      }
    } else {
      if (consumer->claim) {
        loom_serve_http_claim_abort(consumer->claim);
        consumer->claim = NULL;
      }
      status = iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "completed HTTP speech request never started its chunked response");
    }
  } else if ((outcome == LOOM_SERVICE_TELEMETRY_REJECTED ||
              outcome == LOOM_SERVICE_TELEMETRY_FAILED) &&
             consumer->claim) {
    iree_string_view_t message = iree_status_message(request_status);
    if (!message.size) {
      message = iree_make_cstring_view(
          iree_status_code_string(iree_status_code(request_status)));
    }
    const loom_serve_http_status_t response_status =
        iree_status_is_resource_exhausted(request_status)
            ? LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE
        : outcome == LOOM_SERVICE_TELEMETRY_REJECTED
            ? LOOM_SERVE_HTTP_STATUS_BAD_REQUEST
            : LOOM_SERVE_HTTP_STATUS_INTERNAL_SERVER_ERROR;
    loom_serve_http_claim_t* claim = consumer->claim;
    consumer->claim = NULL;
    status = loom_serve_speech_http_reject(claim, response_status, message,
                                           consumer->host_allocator);
  } else if (consumer->stream) {
    loom_serve_http_chunked_stream_abort(consumer->stream);
    consumer->stream = NULL;
  } else if (consumer->claim) {
    loom_serve_http_claim_abort(consumer->claim);
    consumer->claim = NULL;
  }
  iree_string_builder_deinitialize(&consumer->response);
  iree_allocator_free(consumer->host_allocator, consumer);
  return status;
}

iree_status_t loom_serve_speech_http_consumer_allocate(
    loom_serve_http_claim_t* claim, loom_serve_speech_format_t format,
    iree_host_size_t block_capacity, iree_allocator_t host_allocator,
    loom_serve_speech_consumer_t* out_consumer) {
  *out_consumer = (loom_serve_speech_consumer_t){0};
  if (format.sample_rate != 24000 || format.channels != 1) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "PCM speech responses require 24000 Hz mono output");
  }
  if (block_capacity >
      (SIZE_MAX - sizeof(loom_serve_speech_http_consumer_t) - 1) /
          sizeof(int16_t)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "HTTP speech output allocation is too large");
  }
  const iree_host_size_t packet_capacity = block_capacity * sizeof(int16_t);
  const iree_host_size_t capacity =
      iree_max(packet_capacity,
               (iree_host_size_t)LOOM_SERVE_SPEECH_HTTP_TERMINAL_CAPACITY);
  loom_serve_speech_http_consumer_t* consumer = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*consumer) + capacity + 1, (void**)&consumer));
  *consumer = (loom_serve_speech_http_consumer_t){
      .host_allocator = host_allocator,
      .claim = claim,
      .packet_capacity = packet_capacity,
  };
  iree_string_builder_initialize_with_storage(
      (char*)(consumer + 1), capacity + 1, &consumer->response);
  *out_consumer = (loom_serve_speech_consumer_t){
      .self = consumer,
      .is_open = loom_serve_speech_http_open,
      .can_write = loom_serve_speech_http_credit,
      .can_end = loom_serve_speech_http_end_credit,
      .encode = loom_serve_speech_http_encode,
      .publish = loom_serve_speech_http_publish,
      .cancel = loom_serve_speech_http_cancel,
      .end = loom_serve_speech_http_end,
  };
  return iree_ok_status();
}

iree_status_t loom_serve_speech_http_voice_consumer_allocate(
    loom_serve_http_claim_t* claim, iree_string_view_t id,
    iree_allocator_t host_allocator,
    loom_serve_speech_consumer_t* out_consumer) {
  *out_consumer = (loom_serve_speech_consumer_t){0};
  loom_serve_speech_http_consumer_t* consumer = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, sizeof(*consumer),
                                             (void**)&consumer));
  *consumer = (loom_serve_speech_http_consumer_t){
      .host_allocator = host_allocator,
      .claim = claim,
      .voice_upload = true,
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
    *out_consumer = (loom_serve_speech_consumer_t){
        .self = consumer,
        .is_open = loom_serve_speech_http_open,
        .can_write = loom_serve_speech_http_credit,
        .can_end = loom_serve_speech_http_end_credit,
        .encode = loom_serve_speech_http_encode,
        .publish = loom_serve_speech_http_publish,
        .cancel = loom_serve_speech_http_cancel,
        .end = loom_serve_speech_http_end,
    };
  } else {
    iree_string_builder_deinitialize(&consumer->response);
    iree_allocator_free(host_allocator, consumer);
  }
  return status;
}
