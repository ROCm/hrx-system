// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/recognition/http.h"

#include <inttypes.h>
#include <math.h>
#include <stdlib.h>

#include "iree/base/internal/unicode.h"
#include "loom/serve/http/json_error.h"
#include "loom/serve/service/endpoint.h"
#include "loom/serve/transport/http/request.h"
#include "loom/serve/transport/http/server.h"
#include "loom/service/kind.h"
#include "loom/service/outcome.h"
#include "loom/util/json.h"

iree_status_t loom_serve_transcription_parse(
    loom_serve_http_part_list_t parts,
    const loom_serve_transcription_options_t* options,
    loom_serve_transcription_t* out_transcription,
    loom_serve_transcription_response_format_t* out_response_format) {
  *out_transcription = (loom_serve_transcription_t){0};
  *out_response_format = LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_JSON;
  static const char* const names[] = {
      "model",           "file",  "language", "prompt", "temperature",
      "response_format", "stream"};
  const loom_serve_http_part_t* fields[IREE_ARRAYSIZE(names)] = {0};
  iree_string_view_t values[IREE_ARRAYSIZE(names)] = {0};
  iree_string_view_t content_type = iree_string_view_empty();
  uint32_t present = 0;
  uint64_t text_length = 0;
  for (iree_host_size_t i = 0; i < parts.count; ++i) {
    const loom_serve_http_part_t* part = &parts.values[i];
    iree_host_size_t field = 0;
    for (; field < IREE_ARRAYSIZE(names); ++field) {
      if (iree_string_view_equal(part->name,
                                 iree_make_cstring_view(names[field]))) {
        break;
      }
    }
    if (field == IREE_ARRAYSIZE(names)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unsupported transcription field '%.*s'",
                              (int)part->name.size, part->name.data);
    }
    if (!part->contents) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "transcription field '%s' has no contents",
                              names[field]);
    }
    if (fields[field] || (field != 1 && part->filename.data)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "duplicate or file-valued transcription field '%s'", names[field]);
    }
    fields[field] = part;
    if (field != 1 &&
        !iree_checked_add_u64(text_length,
                              iree_byte_sequence_length(part->contents),
                              &text_length)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "transcription text fields are too large");
    }
    if (field == 1) {
      content_type = part->content_type;
    }
    present |= 1u << field;
  }
  if (!fields[0] || !fields[1] ||
      !iree_byte_sequence_length(fields[1]->contents)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "transcription requires the selected model and a nonempty file");
  }
  if (text_length > IREE_HOST_SIZE_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "transcription text fields exceed host storage");
  }
  iree_byte_span_t text_storage = iree_byte_span_empty();
  iree_status_t status = iree_ok_status();
  if (text_length) {
    status = iree_allocator_malloc(options->host_allocator,
                                   (iree_host_size_t)text_length,
                                   (void**)&text_storage.data);
    text_storage.data_length = (iree_host_size_t)text_length;
  }
  iree_host_size_t text_offset = 0;
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(names) && iree_status_is_ok(status); ++i) {
    if (!fields[i] || i == 1) {
      continue;
    }
    const iree_host_size_t length =
        (iree_host_size_t)iree_byte_sequence_length(fields[i]->contents);
    uint8_t* target =
        length ? text_storage.data + text_offset : text_storage.data;
    status = iree_byte_sequence_read(fields[i]->contents, 0,
                                     iree_make_byte_span(target, length));
    if (iree_status_is_ok(status)) {
      values[i] =
          iree_make_string_view(target ? (const char*)target : "", length);
      if (!iree_unicode_utf8_validate(values[i])) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "transcription field '%s' must be UTF-8",
                                  names[i]);
      }
      text_offset += length;
    }
  }
  if (iree_status_is_ok(status) &&
      !iree_string_view_equal(values[0], options->model)) {
    status = iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "transcription requires the selected model and a nonempty file");
  }
  float temperature = 0;
  if (iree_status_is_ok(status) && (present & (1u << 4)) &&
      (!iree_string_view_atof(values[4], &temperature) ||
       !isfinite(temperature) || temperature < 0 || temperature > 1)) {
    status = iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "temperature must be a finite number from zero to one");
  }
  const bool text_response = iree_string_view_equal(values[5], IREE_SV("text"));
  if (iree_status_is_ok(status) && (present & (1u << 5)) && !text_response &&
      !iree_string_view_equal(values[5], IREE_SV("json"))) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "select response_format=json or text");
  }
  if (iree_status_is_ok(status) && (present & (1u << 6)) &&
      !iree_string_view_equal(values[6], IREE_SV("false"))) {
    status =
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "this transcription profile requires stream=false");
  }
  iree_byte_span_t audio_storage = iree_byte_span_empty();
  if (iree_status_is_ok(status)) {
    status = iree_byte_sequence_clone(fields[1]->contents,
                                      options->host_allocator, &audio_storage);
  }
  iree_codec_audio_source_t source = {0};
  if (iree_status_is_ok(status)) {
    status = iree_codec_audio_source_parse(
        content_type,
        iree_make_const_byte_span(audio_storage.data,
                                  audio_storage.data_length),
        &source);
  }
  uint64_t normalized_frame_count = 0;
  if (iree_status_is_ok(status) &&
      source.encoding != IREE_CODEC_AUDIO_ENCODING_CONTAINER) {
    if (source.channels != options->format.channels) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "audio/pcm requires channels=%u",
                                options->format.channels);
    }
    if (iree_status_is_ok(status)) {
      status = iree_codec_audio_frame_count(
          source.frame_count, source.sample_rate, options->format.sample_rate,
          &normalized_frame_count);
    }
  }
  if (iree_status_is_ok(status)) {
    *out_transcription = (loom_serve_transcription_t){
        .host_allocator = options->host_allocator,
        .text_storage = text_storage,
        .audio_storage = audio_storage,
        .request = {.language = values[2],
                    .prompt = values[3],
                    .temperature = temperature,
                    .outputs = LOOM_SERVE_RECOGNITION_OUTPUT_TRANSCRIPT},
        .audio = source,
        .normalized_frame_count = normalized_frame_count};
    *out_response_format = text_response
                               ? LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_TEXT
                               : LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_JSON;
  } else {
    iree_allocator_free(options->host_allocator, text_storage.data);
    iree_allocator_free(options->host_allocator, audio_storage.data);
  }
  return status;
}

static int loom_serve_transcription_compare(const void* lhs, const void* rhs) {
  const loom_serve_recognition_transcript_t* a =
      *(const loom_serve_recognition_transcript_t* const*)lhs;
  const loom_serve_recognition_transcript_t* b =
      *(const loom_serve_recognition_transcript_t* const*)rhs;
  if (a->begin != b->begin) {
    return a->begin < b->begin ? -1 : 1;
  }
  return (a->segment > b->segment) - (a->segment < b->segment);
}

iree_status_t loom_serve_transcription_format(
    const loom_serve_recognition_document_t* document,
    loom_serve_transcription_response_format_t response_format,
    iree_string_builder_t* output) {
  const loom_serve_recognition_transcript_t** ordered = NULL;
  if (document->count) {
    IREE_RETURN_IF_ERROR(
        iree_allocator_malloc_array(output->allocator, document->count,
                                    sizeof(*ordered), (void**)&ordered));
  }
  for (iree_host_size_t i = 0; i < document->count; ++i) {
    ordered[i] = loom_serve_recognition_document_at(document, i);
  }
  if (document->count > 1) {
    qsort(ordered, document->count, sizeof(*ordered),
          loom_serve_transcription_compare);
  }
  iree_string_builder_t text;
  iree_string_builder_initialize(output->allocator, &text);
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < document->count && iree_status_is_ok(status);
       ++i) {
    if (!ordered[i]->text.size) {
      continue;
    }
    if (iree_string_builder_size(&text)) {
      status = iree_string_builder_append_cstring(&text, "\n");
    }
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_string(&text, ordered[i]->text);
    }
  }
  if (iree_status_is_ok(status) &&
      response_format == LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_TEXT) {
    status = iree_string_builder_append_string(output,
                                               iree_string_builder_view(&text));
  } else if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(output, "{\"text\":");
    if (iree_status_is_ok(status)) {
      loom_output_stream_t stream;
      loom_output_stream_for_builder(output, &stream);
      status = loom_json_write_escaped_string(&stream,
                                              iree_string_builder_view(&text));
    }
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_cstring(output, "}");
    }
  }
  iree_string_builder_deinitialize(&text);
  iree_allocator_free(output->allocator, ordered);
  return status;
}

static double loom_serve_recognition_duration_ms(uint64_t duration_ns) {
  return (double)duration_ns / 1000000.0;
}

static iree_status_t loom_serve_transcription_append_statistics(
    const loom_serve_recognition_stream_statistics_t* stream,
    const loom_serve_transcription_statistics_t* request,
    iree_string_builder_t* output) {
  const double input_audio_ms =
      (double)stream->input_frames * 1000.0 / stream->sample_rate;
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      output,
      "{\"sample_rate\":%" PRIu32 ",\"channels\":%" PRIu32
      ",\"uploaded_bytes\":%" PRIu64 ",\"input_frames\":%" PRIu64
      ",\"input_audio_ms\":%.9g,\"event_n\":%" PRIu64
      ",\"transcript_event_n\":%" PRIu64 ",\"transcript_segment_n\":%" PRIu64
      ",\"transcript_bytes\":%" PRIu64 ",\"batch_n\":%" PRIu64
      ",\"batch_size_sum\":%" PRIu64 ",\"batch_size_min\":%" PRIu64
      ",\"batch_size_max\":%" PRIu64
      ",\"request_queue_ms\":%.9g,\"decode_ms\":%.9g"
      ",\"input_backpressure_ms\":%.9g,\"queue_ms\":%.9g"
      ",\"prepare_ms\":%.9g,\"admission_ms\":%.9g"
      ",\"input_wait_ms\":%.9g,\"batch_prepare_ms\":%.9g"
      ",\"submission_ms\":%.9g,\"completion_wait_ms\":%.9g"
      ",\"collection_ms\":%.9g,\"output_wait_ms\":%.9g"
      ",\"release_ms\":%.9g",
      stream->sample_rate, stream->channels, request->uploaded_bytes,
      stream->input_frames, input_audio_ms, stream->event_count,
      stream->transcript_event_count, stream->transcript_segment_count,
      stream->transcript_bytes, stream->batch_count, stream->batch_size_sum,
      stream->batch_size_min, stream->batch_size_max,
      loom_serve_recognition_duration_ms(request->request_queue_ns),
      loom_serve_recognition_duration_ms(request->decode_ns),
      loom_serve_recognition_duration_ms(request->input_backpressure_ns),
      loom_serve_recognition_duration_ms(stream->queue_ns),
      loom_serve_recognition_duration_ms(stream->prepare_ns),
      loom_serve_recognition_duration_ms(stream->admission_ns),
      loom_serve_recognition_duration_ms(stream->input_wait_ns),
      loom_serve_recognition_duration_ms(stream->batch_prepare_ns),
      loom_serve_recognition_duration_ms(stream->submit_ns),
      loom_serve_recognition_duration_ms(stream->completion_wait_ns),
      loom_serve_recognition_duration_ms(stream->collect_ns),
      loom_serve_recognition_duration_ms(stream->output_wait_ns),
      loom_serve_recognition_duration_ms(stream->release_ns)));
  if (stream->has_first_transcript) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output, ",\"first_transcript_ms\":%.9g",
        loom_serve_recognition_duration_ms(request->request_queue_ns +
                                           stream->first_transcript_ns)));
  }
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      output,
      ",\"recognition_complete_ms\":%.9g,\"stream_service_ms\":%.9g"
      ",\"response_encode_ms\":%.9g,\"service_ms\":%.9g",
      loom_serve_recognition_duration_ms(request->request_queue_ns +
                                         stream->recognition_complete_ns),
      loom_serve_recognition_duration_ms(stream->service_ns),
      loom_serve_recognition_duration_ms(request->response_encode_ns),
      loom_serve_recognition_duration_ms(request->service_ns)));
  if (stream->input_frames) {
    const double realtime_factor =
        (double)request->service_ns * stream->sample_rate /
        ((double)stream->input_frames * 1000000000.0);
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output, ",\"service_realtime_factor\":%.9g", realtime_factor));
  }
  return iree_string_builder_append_cstring(output, "}");
}

static bool loom_serve_transcription_http_is_open(void* self) {
  return loom_serve_http_claim_is_open(self);
}

static void loom_serve_transcription_http_discard(void* self) {
  loom_serve_http_claim_abort(self);
}

static iree_status_t loom_serve_transcription_http_send(
    loom_serve_http_claim_t* claim, loom_serve_http_status_t response_status,
    iree_string_view_t content_type, iree_string_view_t request_metrics,
    iree_string_view_t response, bool* out_delivered) {
  const iree_string_pair_t metrics_field = {
      .key = IREE_SV("Loom-Request-Metrics"),
      .value = request_metrics,
  };
  const loom_serve_http_response_head_t head = {
      .status = response_status,
      .content_type = content_type,
      .fields = request_metrics.size
                    ? (iree_string_pair_list_t){1, &metrics_field}
                    : (iree_string_pair_list_t){0},
  };
  const loom_serve_http_packet_t body =
      loom_serve_http_packet_from_bytes(response);
  return loom_serve_http_claim_reply(claim, &head, &body, out_delivered);
}

static loom_serve_http_status_t loom_serve_transcription_http_error_status(
    loom_service_work_result_t work, const iree_status_t status) {
  if (work == LOOM_SERVICE_WORK_DECLINED) {
    if (iree_status_is_not_found(status)) {
      return LOOM_SERVE_HTTP_STATUS_NOT_FOUND;
    }
    if (iree_status_is_failed_precondition(status)) {
      return LOOM_SERVE_HTTP_STATUS_UNSUPPORTED_MEDIA_TYPE;
    }
  }
  switch (iree_status_code(status)) {
    case IREE_STATUS_INVALID_ARGUMENT:
    case IREE_STATUS_OUT_OF_RANGE:
    case IREE_STATUS_UNIMPLEMENTED:
      return LOOM_SERVE_HTTP_STATUS_BAD_REQUEST;
    case IREE_STATUS_RESOURCE_EXHAUSTED:
    case IREE_STATUS_UNAVAILABLE:
      return LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE;
    default:
      return LOOM_SERVE_HTTP_STATUS_INTERNAL_SERVER_ERROR;
  }
}

static iree_status_t loom_serve_transcription_http_end(
    void* self, const loom_serve_recognition_document_t* document,
    loom_service_work_result_t work,
    const loom_serve_recognition_stream_statistics_t* stream_statistics,
    const loom_serve_transcription_statistics_t* statistics,
    iree_time_t arrival_time, const iree_status_t status,
    iree_string_view_t explanation,
    loom_serve_transcription_response_format_t response_format,
    loom_serve_transcription_consumer_scratch_t* scratch, bool* out_delivered) {
  loom_serve_http_claim_t* claim = self;
  *out_delivered = false;
  if (work == LOOM_SERVICE_WORK_CANCELLED ||
      !loom_serve_http_claim_is_open(claim)) {
    loom_serve_http_claim_abort(claim);
    return iree_ok_status();
  }
  loom_serve_http_status_t response_status = LOOM_SERVE_HTTP_STATUS_OK;
  iree_string_view_t content_type = IREE_SV("application/json");
  iree_string_view_t request_metrics = iree_string_view_empty();
  iree_string_view_t response = iree_string_view_empty();
  if (work == LOOM_SERVICE_WORK_COMPLETED) {
    IREE_ASSERT(stream_statistics);
    IREE_ASSERT(stream_statistics->has_recognition_complete);
    IREE_ASSERT(statistics);
    content_type =
        response_format == LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_TEXT
            ? IREE_SV("text/plain; charset=utf-8")
            : IREE_SV("application/json");
    iree_string_builder_reset(&scratch->body);
    const iree_time_t encode_start = iree_time_now();
    iree_status_t format_status = loom_serve_transcription_format(
        document, response_format, &scratch->body);
    const iree_time_t body_ready = iree_time_now();
    loom_serve_transcription_statistics_t completed = *statistics;
    completed.response_encode_ns = body_ready - encode_start;
    completed.service_ns = body_ready - arrival_time;
    iree_string_builder_reset(&scratch->metadata);
    if (iree_status_is_ok(format_status)) {
      format_status = loom_serve_transcription_append_statistics(
          stream_statistics, &completed, &scratch->metadata);
    }
    if (iree_status_is_ok(format_status) &&
        response_format == LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_JSON) {
      --scratch->body.size;
      scratch->body.buffer[scratch->body.size] = 0;
      format_status =
          iree_string_builder_append_cstring(&scratch->body, ",\"timings\":");
      if (iree_status_is_ok(format_status)) {
        format_status = iree_string_builder_append_string(
            &scratch->body, iree_string_builder_view(&scratch->metadata));
      }
      if (iree_status_is_ok(format_status)) {
        format_status = iree_string_builder_append_cstring(&scratch->body, "}");
      }
    }
    if (!iree_status_is_ok(format_status)) {
      loom_serve_http_claim_abort(claim);
      return format_status;
    }
    request_metrics = iree_string_builder_view(&scratch->metadata);
    response = iree_string_builder_view(&scratch->body);
  } else {
    const iree_string_view_t message =
        loom_serve_http_error_message(iree_status_code(status), explanation);
    response_status = loom_serve_transcription_http_error_status(work, status);
    iree_string_builder_reset(&scratch->response);
    iree_status_t format_status = loom_serve_http_json_error_format(
        IREE_SV("transcription_request_error"), iree_string_view_empty(),
        message, &scratch->response);
    if (!iree_status_is_ok(format_status)) {
      loom_serve_http_claim_abort(claim);
      return format_status;
    }
    response = iree_string_builder_view(&scratch->response);
  }
  return loom_serve_transcription_http_send(claim, response_status,
                                            content_type, request_metrics,
                                            response, out_delivered);
}

static iree_status_t loom_serve_transcription_http_end_json(
    void* self, const loom_serve_recognition_document_t* document,
    loom_service_work_result_t work,
    const loom_serve_recognition_stream_statistics_t* stream_statistics,
    const loom_serve_transcription_statistics_t* statistics,
    iree_time_t arrival_time, const iree_status_t status,
    iree_string_view_t explanation,
    loom_serve_transcription_consumer_scratch_t* scratch, bool* out_delivered) {
  return loom_serve_transcription_http_end(
      self, document, work, stream_statistics, statistics, arrival_time, status,
      explanation, LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_JSON, scratch,
      out_delivered);
}

static iree_status_t loom_serve_transcription_http_end_text(
    void* self, const loom_serve_recognition_document_t* document,
    loom_service_work_result_t work,
    const loom_serve_recognition_stream_statistics_t* stream_statistics,
    const loom_serve_transcription_statistics_t* statistics,
    iree_time_t arrival_time, const iree_status_t status,
    iree_string_view_t explanation,
    loom_serve_transcription_consumer_scratch_t* scratch, bool* out_delivered) {
  return loom_serve_transcription_http_end(
      self, document, work, stream_statistics, statistics, arrival_time, status,
      explanation, LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_TEXT, scratch,
      out_delivered);
}

static loom_serve_transcription_consumer_t
loom_serve_transcription_http_consumer(
    loom_serve_http_claim_t* claim,
    loom_serve_transcription_response_format_t response_format) {
  static const loom_serve_transcription_consumer_vtable_t vtables[] = {
      [LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_JSON] =
          {
              .is_open = loom_serve_transcription_http_is_open,
              .discard = loom_serve_transcription_http_discard,
              .end = loom_serve_transcription_http_end_json,
          },
      [LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_TEXT] =
          {
              .is_open = loom_serve_transcription_http_is_open,
              .discard = loom_serve_transcription_http_discard,
              .end = loom_serve_transcription_http_end_text,
          },
  };
  return (loom_serve_transcription_consumer_t){
      .self = claim, .vtable = &vtables[response_format]};
}

static void loom_serve_transcription_http_decline(
    loom_serve_recognition_service_t* service, iree_time_t arrival_time,
    loom_serve_http_claim_t* claim, iree_status_code_t code,
    const char* message) {
  loom_serve_transcription_consumer_t consumer =
      loom_serve_transcription_http_consumer(
          claim, LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_JSON);
  loom_serve_recognition_service_decline_transcription(
      service, arrival_time, &consumer, LOOM_SERVICE_WORK_DECLINED, code,
      iree_make_cstring_view(message), iree_ok_status());
}

static void loom_serve_transcription_http_accept(
    void* self, loom_serve_http_claim_t* claim,
    loom_runtime_service_flags_t flags) {
  loom_serve_recognition_service_t* service = self;
  const loom_serve_http_request_t* request =
      loom_serve_http_claim_request(claim);
  const iree_time_t arrival_time = iree_time_now();
  if (flags & LOOM_RUNTIME_SERVICE_FLAG_STOPPING) {
    loom_serve_transcription_http_decline(service, arrival_time, claim,
                                          IREE_STATUS_UNAVAILABLE,
                                          "transcription is stopping");
    return;
  }
  if (!iree_string_view_equal(request->method, IREE_SV("POST")) ||
      !iree_string_view_equal(request->path,
                              IREE_SV("/v1/audio/transcriptions"))) {
    loom_serve_transcription_http_decline(service, arrival_time, claim,
                                          IREE_STATUS_NOT_FOUND,
                                          "unknown transcription endpoint");
    return;
  }
  if (!request->multipart) {
    loom_serve_transcription_http_decline(service, arrival_time, claim,
                                          IREE_STATUS_FAILED_PRECONDITION,
                                          "use multipart/form-data");
    return;
  }
  loom_serve_transcription_t transcription = {0};
  loom_serve_transcription_response_format_t response_format =
      LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_JSON;
  const loom_serve_transcription_options_t options =
      loom_serve_recognition_service_transcription_options(service);
  iree_status_t request_status = loom_serve_transcription_parse(
      loom_serve_http_multipart_parts(request->multipart), &options,
      &transcription, &response_format);
  loom_serve_transcription_consumer_t consumer =
      loom_serve_transcription_http_consumer(claim, response_format);
  // Validation is a refusal. A read or allocation failure while taking
  // ownership of the multipart body is a request failure. Admission below
  // can independently refuse a valid request for lack of queue space.
  const loom_service_work_result_t work =
      iree_status_is_ok(request_status) ||
              iree_status_is_invalid_argument(request_status) ||
              iree_status_is_out_of_range(request_status)
          ? LOOM_SERVICE_WORK_DECLINED
          : LOOM_SERVICE_WORK_FAILED;
  bool accepted = false;
  if (iree_status_is_ok(request_status)) {
    request_status = loom_serve_recognition_service_try_accept_transcription(
        service, &transcription, arrival_time, &consumer, &accepted);
  }
  if (accepted) {
    iree_status_free(request_status);
    return;
  }
  iree_status_code_t code = iree_status_code(request_status);
  iree_string_view_t explanation = iree_string_view_empty();
  if (iree_status_is_ok(request_status)) {
    code = IREE_STATUS_RESOURCE_EXHAUSTED;
    explanation = IREE_SV("transcription admission queue is full");
  } else if (work == LOOM_SERVICE_WORK_DECLINED) {
    explanation = iree_status_message(request_status);
  }
  loom_serve_recognition_service_decline_transcription(
      service, arrival_time, &consumer, work, code, explanation,
      request_status);
  loom_serve_transcription_deinitialize(&transcription);
  iree_status_free(request_status);
}

loom_serve_service_t loom_serve_recognition_http_interface(
    loom_serve_recognition_service_t* service) {
  loom_serve_service_t interface =
      loom_serve_recognition_service_interface(service);
  if (interface.kind == LOOM_SERVICE_KIND_RECOGNITION) {
    interface.http = (loom_serve_http_service_t){
        .self = service,
        .endpoint = loom_serve_service_endpoint(interface.kind),
        .accept = loom_serve_transcription_http_accept,
    };
  }
  return interface;
}
