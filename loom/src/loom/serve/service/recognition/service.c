// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/recognition/service.h"

#include <inttypes.h>
#include <string.h>

#include "iree/base/threading/mutex.h"
#include "loom/runtime/parameter/telemetry.h"
#include "loom/serve/media/audio_decoder.h"
#include "loom/serve/media/audio_resampler.h"
#include "loom/serve/media/audio_source.h"
#include "loom/serve/service/endpoint.h"
#include "loom/serve/service/recognition/transcription.h"
#include "loom/service/kind.h"
#include "loom/service/telemetry/record.h"
#include "loom/util/json.h"

typedef struct loom_serve_transcription_statistics_t {
  // Multipart file payload bytes accepted at the public request boundary.
  uint64_t uploaded_bytes;
  // HTTP receipt through acceptance of the bounded recognition stream.
  uint64_t request_queue_ns;
  // Container decode, conversion, resampling, and F32LE normalization work.
  uint64_t decode_ns;
  // Time staged decoded frames remain blocked on stream input credit.
  uint64_t input_backpressure_ns;
  // Final semantic text or JSON encoding before timing metadata.
  uint64_t response_encode_ns;
  // HTTP receipt through the semantic response body becoming complete.
  uint64_t service_ns;
} loom_serve_transcription_statistics_t;

typedef struct loom_serve_recognition_job_t {
  // Common owner retained through native stream completion.
  loom_serve_recognition_service_t* owner;
  // Claimed HTTP connection, or NULL for a native conversation.
  loom_serve_http_connection_t* connection;
  // Borrowed immutable multipart views, retained by the connection claim.
  loom_serve_transcription_t request;
  // Monotonic request identity and FIFO order; zero denotes a reusable slot.
  uint64_t id;
  // Owner receipt time, including host queue residence.
  iree_time_t arrival;
  // Finite-adapter work and direct request-wall observations.
  loom_serve_transcription_statistics_t statistics;
  // Active decoded-input pressure interval, or zero when unblocked.
  iree_time_t input_backpressure_start;
  // HTTP caller handle, or a native handle borrowed through core completion.
  // NULL before admission or after the HTTP caller has closed it.
  loom_serve_recognition_stream_t* stream;
  // Input state selected by the checked request's PCM declaration.
  union {
    // Independent codec/resampler state borrowing this upload's file bytes.
    loom_serve_audio_decoder_t* decoder;
    // PCM conversion retained independently of the model's encoder history.
    struct {
      // Upload frames converted by retired or currently accepted CPU work.
      iree_host_size_t offset;
      // Immutable rate conversion, initialized only for a rate mismatch.
      loom_serve_audio_resampler_filter_t filter;
      // Independent history borrowing the stable filter in this request slot.
      loom_serve_audio_resampler_t resampler;
    } pcm;
  } input;
  // Owned bounded F32LE staging, written only by a captured CPU task.
  float* samples;
  // Whole decoded frames still awaiting the typed stream's input credit.
  iree_host_size_t frame_count;
  // Frames already copied from the current staging block.
  iree_host_size_t frame_offset;
  // Input decoding reached EOF, independently of staged input consumption.
  bool decoded;
  // All decoded samples and explicit EOF have reached the typed stream.
  bool finished;
} loom_serve_recognition_job_t;

struct loom_serve_recognition_service_t {
  // Allocator owning this adapter, request slots, and decoded staging.
  iree_allocator_t host_allocator;
  // Immutable bounds and deployment identity.
  loom_serve_recognition_service_options_t options;
  // Borrowed source metadata and tokenizer; execution belongs to recognition.
  loom_serve_recognition_generator_t generator;
  // Owned stream execution, independent of HTTP upload/decode lifetimes.
  loom_serve_recognition_stream_service_t* streams;
  // Shared workers for finite decode operations.
  iree_task_executor_t* executor;
  // Stable HTTP/native request ledger, including the bounded admission queue.
  loom_serve_recognition_job_t* rows;
  // Number of allocated request ledger slots.
  iree_host_size_t capacity;
  // Rotating input selection; one stalled input cannot monopolize the worker.
  iree_host_size_t cursor;
  // No new decode or source admission is accepted after stopping.
  bool stopping;
  // Reused owner-side response storage; transport copies before the next use.
  iree_string_builder_t response;
  // Reused semantic response body, completed before metadata and framing.
  iree_string_builder_t body;
  // Reused deterministic request-metrics JSON object.
  iree_string_builder_t metrics;
  // Borrowed registration-wide history, or NULL when observation is omitted.
  loom_runtime_telemetry_stream_t* telemetry;
  // Cumulative outcomes independent of bounded history retention.
  loom_service_telemetry_counters_t counters;
  // Receipt-to-completion observations independent of event history.
  loom_service_telemetry_latency_t latency;
  // One accepted conversion operation, separate from the typed model CPU owner.
  struct {
    // Intrusive storage reused only after the task's final release callback.
    iree_task_process_t process;
    // Borrowed stable upload, held through release publication.
    loom_serve_recognition_job_t* row;
  } cpu;
  // Final task publication joins observer replacement and adapter destruction.
  struct {
    // Serializes completion publication with the serving owner.
    iree_slim_mutex_t mutex;
    // Nonblocking owner wake installed before the first task.
    loom_runtime_wake_callback_t observer;
    // The accepted conversion task no longer borrows its row or process
    // storage.
    bool ready;
    // Owned conversion failure, published before final release.
    iree_status_t status;
  } events;
};

static void loom_serve_recognition_request_end(
    loom_serve_recognition_service_t* service,
    const loom_serve_recognition_job_t* row,
    loom_service_telemetry_outcome_t outcome,
    const iree_status_t borrowed_status) {
  const iree_time_t now = iree_time_now();
  loom_service_telemetry_count_outcome(&service->counters, outcome);
  loom_service_telemetry_latency_observe(&service->latency.outcomes[outcome],
                                         now - row->arrival);
  if (service->telemetry) {
    loom_runtime_telemetry_record_t record = {
        .time_ns = now,
        .request = row->id,
        .event = &LOOM_SERVICE_TELEMETRY_REQUEST_END};
    loom_service_telemetry_end_record_t telemetry_payload = {0};
    telemetry_payload.outcome = outcome;
    telemetry_payload.duration_ns = now - row->arrival;
    loom_service_telemetry_diagnostic_capture(borrowed_status,
                                              &telemetry_payload.diagnostic);
    memcpy(record.data.words, &telemetry_payload, sizeof(telemetry_payload));
    loom_runtime_telemetry_stream_append(service->telemetry, &record);
    if (service->generator.parameter_activity) {
      const loom_runtime_parameter_activity_t activity =
          service->generator.parameter_activity(service->generator.self);
      loom_runtime_parameter_record_activity(service->telemetry, now,
                                             &activity);
    }
  }
}

static loom_serve_recognition_job_t loom_serve_recognition_request_begin(
    loom_serve_recognition_service_t* service) {
  const loom_serve_recognition_job_t job = {.owner = service,
                                            .id = ++service->counters.requests,
                                            .arrival = iree_time_now()};
  if (service->telemetry) {
    const loom_runtime_telemetry_record_t record = {
        .time_ns = job.arrival,
        .request = job.id,
        .event = &LOOM_SERVICE_TELEMETRY_REQUEST_BEGIN};
    loom_runtime_telemetry_stream_append(service->telemetry, &record);
  }
  return job;
}

static double loom_serve_recognition_duration_ms(uint64_t duration_ns) {
  return (double)duration_ns / 1000000.0;
}

static void loom_serve_transcription_end_input_backpressure(
    loom_serve_recognition_job_t* row, iree_time_t now) {
  if (row->input_backpressure_start) {
    row->statistics.input_backpressure_ns +=
        now - row->input_backpressure_start;
    row->input_backpressure_start = 0;
  }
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

static void loom_serve_recognition_native_end(
    void* self, loom_service_telemetry_outcome_t outcome,
    const loom_serve_recognition_stream_statistics_t* statistics,
    const iree_status_t status) {
  loom_serve_recognition_job_t* job = self;
  (void)statistics;
  loom_serve_recognition_request_end(job->owner, job, outcome, status);
  memset(job, 0, sizeof(*job));
}

static iree_status_t loom_serve_recognition_try_open(
    void* self, const loom_serve_recognition_request_t* request,
    loom_serve_recognition_stream_t** out_stream) {
  loom_serve_recognition_service_t* service = self;
  *out_stream = NULL;
  if (service->stopping) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "recognition service is stopping");
  }
  loom_serve_recognition_job_t* available = NULL;
  for (iree_host_size_t i = 0; i < service->capacity; ++i) {
    loom_serve_recognition_job_t* job = &service->rows[i];
    if (job->connection && !job->stream) {
      return iree_ok_status();
    }
    if (!job->id && !available) {
      available = job;
    }
  }
  if (!available) {
    return iree_ok_status();
  }
  const loom_serve_recognition_completion_t completion = {
      .self = available, .end = loom_serve_recognition_native_end};
  IREE_RETURN_IF_ERROR(loom_serve_recognition_stream_service_try_open(
      service->streams, request, completion, out_stream));
  if (*out_stream) {
    *available = loom_serve_recognition_request_begin(service);
    available->stream = *out_stream;
  }
  return iree_ok_status();
}

// The CPU owner has retired before this relinquishes borrowed upload bytes.
static void loom_serve_transcription_release(
    loom_serve_recognition_service_t* service,
    loom_serve_recognition_job_t* row, bool finish,
    loom_service_telemetry_outcome_t outcome,
    const iree_status_t borrowed_status) {
  loom_serve_transcription_end_input_backpressure(row, iree_time_now());
  loom_serve_recognition_request_end(service, row, outcome, borrowed_status);
  if (row->stream) {
    loom_serve_recognition_stream_close(row->stream);
  }
  if (row->request.audio.sample_rate) {
    loom_serve_audio_resampler_deinitialize(&row->input.pcm.resampler);
    loom_serve_audio_resampler_filter_deinitialize(&row->input.pcm.filter);
  } else {
    loom_serve_audio_decoder_free(row->input.decoder);
  }
  loom_serve_transcription_deinitialize(&row->request);
  iree_allocator_free(service->host_allocator, row->samples);
  if (finish) {
    loom_serve_http_connection_finish(row->connection);
  } else {
    loom_serve_http_connection_abort(row->connection);
  }
  memset(row, 0, sizeof(*row));
}

// Sends a complete finite response. No partial carrier message or borrowed
// transcript survives this call, including failed/reset peers.
static void loom_serve_transcription_send(
    loom_serve_recognition_service_t* service,
    loom_serve_recognition_job_t* row, loom_service_telemetry_outcome_t outcome,
    const iree_status_t borrowed_status) {
  if (loom_serve_http_connection_failed(row->connection) ||
      !loom_serve_http_connection_can_send(row->connection)) {
    loom_serve_transcription_release(
        service, row, false, LOOM_SERVICE_TELEMETRY_CANCELLED, borrowed_status);
    return;
  }
  iree_status_t status = loom_serve_http_connection_send(
      row->connection, iree_string_builder_view(&service->response));
  if (iree_status_is_ok(status)) {
    loom_serve_transcription_release(service, row, true, outcome,
                                     borrowed_status);
  } else {
    loom_serve_transcription_release(service, row, false,
                                     LOOM_SERVICE_TELEMETRY_FAILED, status);
    iree_status_free(status);
  }
}

static iree_status_t loom_serve_transcription_reject(
    loom_serve_recognition_service_t* service,
    loom_serve_recognition_job_t* row, const char* code,
    const iree_status_t borrowed_status, iree_string_view_t message) {
  iree_string_builder_reset(&service->response);
  iree_status_t status = iree_string_builder_append_format(
      &service->response,
      "HTTP/1.1 %s\r\nContent-Type: application/json\r\nConnection: "
      "close\r\n\r\n"
      "{\"error\":{\"type\":\"transcription_request_error\",\"message\":",
      code);
  if (iree_status_is_ok(status)) {
    loom_output_stream_t output;
    loom_output_stream_for_builder(&service->response, &output);
    status = loom_json_write_escaped_string(&output, message);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(&service->response, "}}");
  }
  if (iree_status_is_ok(status)) {
    loom_serve_transcription_send(service, row, LOOM_SERVICE_TELEMETRY_REJECTED,
                                  borrowed_status);
  } else {
    loom_serve_transcription_release(service, row, false,
                                     LOOM_SERVICE_TELEMETRY_FAILED, status);
  }
  return status;
}

static iree_status_t loom_serve_transcription_fail(
    loom_serve_recognition_service_t* service,
    loom_serve_recognition_job_t* row, const iree_status_t borrowed_status) {
  iree_string_view_t message = iree_status_message(borrowed_status);
  if (!message.size) {
    message = iree_make_cstring_view(
        iree_status_code_string(iree_status_code(borrowed_status)));
  }
  const char* code = "500 Internal Server Error";
  switch (iree_status_code(borrowed_status)) {
    case IREE_STATUS_INVALID_ARGUMENT:
    case IREE_STATUS_OUT_OF_RANGE:
    case IREE_STATUS_UNIMPLEMENTED:
      code = "400 Bad Request";
      break;
    case IREE_STATUS_RESOURCE_EXHAUSTED:
    case IREE_STATUS_UNAVAILABLE:
      code = "503 Service Unavailable";
      break;
    default:
      break;
  }
  return loom_serve_transcription_reject(service, row, code, borrowed_status,
                                         message);
}

static iree_status_t loom_serve_transcription_read_pcm(
    loom_serve_recognition_service_t* service,
    loom_serve_recognition_job_t* row) {
  const loom_serve_recognition_format_t format = service->generator.format;
  if (row->request.audio.sample_rate == format.sample_rate) {
    const uint64_t remaining =
        row->request.audio.frame_count - row->input.pcm.offset;
    row->frame_count = iree_min(service->options.decode_frames, remaining);
    IREE_RETURN_IF_ERROR(
        loom_serve_audio_source_read(&row->request.audio, row->input.pcm.offset,
                                     row->frame_count, row->samples));
    row->input.pcm.offset += row->frame_count;
    row->decoded = row->input.pcm.offset == row->request.audio.frame_count;
    return iree_ok_status();
  }
  loom_serve_audio_resampler_t* resampler = &row->input.pcm.resampler;
  if (!resampler->samples) {
    IREE_RETURN_IF_ERROR(loom_serve_audio_resampler_filter_initialize(
        row->request.audio.sample_rate, format.sample_rate,
        service->options.conversion_limit, service->host_allocator,
        &row->input.pcm.filter));
    IREE_RETURN_IF_ERROR(loom_serve_audio_resampler_initialize(
        &row->input.pcm.filter, format.channels, service->options.decode_frames,
        service->options.conversion_limit - row->input.pcm.filter.storage_size,
        service->host_allocator, resampler));
  }
  iree_host_size_t received = 0;
  row->frame_count = 0;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status) &&
         row->frame_count < service->options.decode_frames) {
    row->frame_count += loom_serve_audio_resampler_read(
        resampler, service->options.decode_frames - row->frame_count,
        row->samples + row->frame_count * format.channels);
    row->decoded = loom_serve_audio_resampler_is_complete(resampler);
    if (row->decoded || row->frame_count == service->options.decode_frames ||
        received == service->options.decode_frames) {
      break;
    }
    iree_host_size_t capacity = 0;
    float* input = loom_serve_audio_resampler_reserve(resampler, &capacity);
    const uint64_t remaining =
        row->request.audio.frame_count - row->input.pcm.offset;
    const iree_host_size_t count =
        iree_min(remaining,
                 iree_min(capacity, service->options.decode_frames - received));
    status = loom_serve_audio_source_read(&row->request.audio,
                                          row->input.pcm.offset, count, input);
    if (iree_status_is_ok(status)) {
      loom_serve_audio_resampler_commit(resampler, count);
      row->input.pcm.offset += count;
      received += count;
      if (row->input.pcm.offset == row->request.audio.frame_count) {
        loom_serve_audio_resampler_finish(resampler);
      }
    }
  }
  return status;
}

static iree_status_t loom_serve_transcription_cpu_run(
    iree_task_process_t* process, const iree_task_worker_context_t* context,
    iree_task_process_drain_result_t* result) {
  loom_serve_recognition_service_t* service = process->user_data;
  loom_serve_recognition_job_t* row = service->cpu.row;
  const iree_time_t start = iree_time_now();
  result->completed = true;
  result->did_work = true;
  iree_status_t status = iree_ok_status();
  if (row->request.audio.sample_rate) {
    status = loom_serve_transcription_read_pcm(service, row);
  } else {
    if (!row->input.decoder) {
      status = loom_serve_audio_decoder_allocate(
          row->request.audio.data, service->generator.format.sample_rate,
          service->generator.format.channels, service->host_allocator,
          &row->input.decoder);
    }
    if (iree_status_is_ok(status)) {
      status = loom_serve_audio_decoder_read(
          row->input.decoder, service->options.decode_frames, row->samples,
          &row->frame_count, &row->decoded);
    }
  }
  // Decoded native F32 representation becomes the source ABI's F32LE at
  // this producer boundary. Little-endian targets eliminate these stores.
  if (iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0;
         i < row->frame_count * service->generator.format.channels; ++i) {
      iree_unaligned_store_le_f32(row->samples + i, row->samples[i]);
    }
  }
  row->statistics.decode_ns += iree_time_now() - start;
  return status;
}

static void loom_serve_transcription_cpu_complete(iree_task_process_t* process,
                                                  iree_status_t status) {
  loom_serve_recognition_service_t* service = process->user_data;
  iree_slim_mutex_lock(&service->events.mutex);
  service->events.status = status;
  iree_slim_mutex_unlock(&service->events.mutex);
}

static void loom_serve_transcription_cpu_release(iree_task_process_t* process) {
  loom_serve_recognition_service_t* service = process->user_data;
  iree_slim_mutex_lock(&service->events.mutex);
  service->events.ready = true;
  service->events.observer.wake(service->events.observer.user_data);
  iree_slim_mutex_unlock(&service->events.mutex);
}

static void loom_serve_transcription_decode(
    loom_serve_recognition_service_t* service) {
  for (iree_host_size_t i = 0; i < service->capacity; ++i) {
    const iree_host_size_t index = (service->cursor + i) % service->capacity;
    loom_serve_recognition_job_t* row = &service->rows[index];
    if (!row->connection || !row->stream || row->decoded || row->frame_count ||
        loom_serve_recognition_stream_is_complete(row->stream)) {
      continue;
    }
    service->cursor = (index + 1) % service->capacity;
    service->cpu.row = row;
    iree_task_process_initialize(loom_serve_transcription_cpu_run, 0, 1,
                                 &service->cpu.process);
    service->cpu.process.user_data = service;
    service->cpu.process.completion_fn = loom_serve_transcription_cpu_complete;
    service->cpu.process.release_fn = loom_serve_transcription_cpu_release;
    iree_task_executor_schedule_process(service->executor,
                                        &service->cpu.process);
    break;
  }
}

static iree_status_t loom_serve_transcription_accept(
    void* self, loom_serve_http_connection_t* connection,
    const loom_serve_http_request_t* request,
    loom_runtime_service_flags_t flags) {
  loom_serve_recognition_service_t* service = self;
  loom_serve_recognition_job_t pending =
      loom_serve_recognition_request_begin(service);
  pending.connection = connection;
  if (service->stopping || (flags & LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
    return loom_serve_transcription_reject(
        service, &pending, "503 Service Unavailable", iree_ok_status(),
        IREE_SV("transcription is stopping"));
  }
  if (!iree_string_view_equal(request->method, IREE_SV("POST")) ||
      !iree_string_view_equal(request->path,
                              IREE_SV("/v1/audio/transcriptions"))) {
    return loom_serve_transcription_reject(
        service, &pending, "404 Not Found", iree_ok_status(),
        IREE_SV("unknown transcription endpoint"));
  }
  if (!request->multipart) {
    return loom_serve_transcription_reject(
        service, &pending, "415 Unsupported Media Type", iree_ok_status(),
        IREE_SV("use multipart/form-data"));
  }
  iree_status_t status = loom_serve_transcription_parse(
      loom_serve_http_multipart_parts(request->multipart),
      service->options.name, service->generator.format, service->host_allocator,
      &pending.request);
  if (iree_status_is_ok(status)) {
    pending.statistics.uploaded_bytes =
        pending.request.audio_storage.data_length;
  }
  if (iree_status_is_ok(status) &&
      pending.request.normalized_frame_count > service->generator.frame_limit) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "PCM upload exceeds the model input frame limit");
  }
  if (!iree_status_is_ok(status)) {
    iree_status_t response =
        loom_serve_transcription_fail(service, &pending, status);
    iree_status_free(status);
    return response;
  }
  for (iree_host_size_t i = 0; i < service->capacity; ++i) {
    if (!service->rows[i].id) {
      service->rows[i] = pending;
      return iree_ok_status();
    }
  }
  return loom_serve_transcription_reject(
      service, &pending, "503 Service Unavailable", iree_ok_status(),
      IREE_SV("transcription admission queue is full"));
}

static void loom_serve_transcription_deliver(
    loom_serve_recognition_service_t* service,
    loom_serve_recognition_job_t* row) {
  // Typed sources may terminate an input session themselves. A finite upload
  // cannot report success while its input tail has never reached the model.
  if (!row->finished) {
    iree_status_t status = iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "recognition completed before the uploaded audio reached end-of-input");
    iree_status_t response =
        loom_serve_transcription_fail(service, row, status);
    iree_status_free(status);
    iree_status_free(response);
    return;
  }
  const loom_serve_recognition_stream_statistics_t* stream_statistics =
      loom_serve_recognition_stream_statistics(row->stream);
  IREE_ASSERT(stream_statistics);
  IREE_ASSERT(stream_statistics->has_recognition_complete);
  iree_string_builder_reset(&service->body);
  const iree_time_t encode_start = iree_time_now();
  iree_status_t status = loom_serve_transcription_format(
      loom_serve_recognition_stream_document(row->stream),
      row->request.text_response, &service->body);
  const iree_time_t body_ready = iree_time_now();
  row->statistics.response_encode_ns = body_ready - encode_start;
  row->statistics.service_ns = body_ready - row->arrival;
  iree_string_builder_reset(&service->metrics);
  if (iree_status_is_ok(status)) {
    status = loom_serve_transcription_append_statistics(
        stream_statistics, &row->statistics, &service->metrics);
  }
  if (iree_status_is_ok(status) && !row->request.text_response) {
    --service->body.size;
    service->body.buffer[service->body.size] = 0;
    status =
        iree_string_builder_append_cstring(&service->body, ",\"timings\":");
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_string(
          &service->body, iree_string_builder_view(&service->metrics));
    }
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_cstring(&service->body, "}");
    }
  }
  iree_string_builder_reset(&service->response);
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_format(
        &service->response,
        "HTTP/1.1 200 OK\r\nContent-Type: %s\r\nLoom-Request-Metrics: ",
        row->request.text_response ? "text/plain; charset=utf-8"
                                   : "application/json");
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(
        &service->response, iree_string_builder_view(&service->metrics));
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(
        &service->response, "\r\nConnection: close\r\n\r\n");
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(
        &service->response, iree_string_builder_view(&service->body));
  }
  if (iree_status_is_ok(status)) {
    loom_serve_transcription_send(
        service, row, LOOM_SERVICE_TELEMETRY_COMPLETED, iree_ok_status());
  } else {
    loom_serve_transcription_release(service, row, false,
                                     LOOM_SERVICE_TELEMETRY_FAILED, status);
    iree_status_free(status);
  }
}

static iree_status_t loom_serve_recognition_advance(
    void* self, loom_runtime_service_flags_t flags, bool* out_progress) {
  loom_serve_recognition_service_t* service = self;
  *out_progress = false;
  service->stopping |= (flags & LOOM_RUNTIME_SERVICE_FLAG_STOPPING) != 0;
  iree_slim_mutex_lock(&service->events.mutex);
  const bool ready = service->events.ready;
  iree_status_t cpu_status = iree_ok_status();
  if (ready) {
    service->events.ready = false;
    cpu_status = service->events.status;
    service->events.status = iree_ok_status();
  }
  iree_slim_mutex_unlock(&service->events.mutex);
  iree_status_t status = iree_ok_status();
  if (ready) {
    loom_serve_recognition_job_t* row = service->cpu.row;
    service->cpu.row = NULL;
    *out_progress = true;
    if (!iree_status_is_ok(cpu_status)) {
      if (service->stopping ||
          loom_serve_http_connection_failed(row->connection)) {
        loom_serve_transcription_release(
            service, row, false, LOOM_SERVICE_TELEMETRY_CANCELLED, cpu_status);
      } else {
        status = loom_serve_transcription_fail(service, row, cpu_status);
      }
      iree_status_free(cpu_status);
    }
  }
  for (iree_host_size_t i = 0;
       i < service->capacity && iree_status_is_ok(status); ++i) {
    loom_serve_recognition_job_t* row = &service->rows[i];
    if (!row->connection) {
      continue;
    }
    if (service->stopping ||
        loom_serve_http_connection_failed(row->connection)) {
      if (row->stream) {
        loom_serve_recognition_stream_close(row->stream);
        row->stream = NULL;
        *out_progress = true;
      }
      if (row != service->cpu.row) {
        loom_serve_transcription_release(service, row, false,
                                         LOOM_SERVICE_TELEMETRY_CANCELLED,
                                         iree_ok_status());
        *out_progress = true;
      }
      continue;
    }
    if (!row->stream || row == service->cpu.row) {
      continue;
    }
    // A source failure stops input before asynchronous release completes.
    // Preserve that result instead of replacing it with a late-write error.
    iree_status_t stream_status =
        loom_serve_recognition_stream_status(row->stream);
    if (!iree_status_is_ok(stream_status)) {
      status = loom_serve_transcription_fail(service, row, stream_status);
      iree_status_free(stream_status);
      *out_progress = true;
      continue;
    }
    if (loom_serve_recognition_stream_peek(row->stream)) {
      loom_serve_recognition_stream_consume(row->stream);
      *out_progress = true;
    }
    if (loom_serve_recognition_stream_is_complete(row->stream)) {
      loom_serve_transcription_deliver(service, row);
      *out_progress = true;
      continue;
    }
    if (row->frame_count) {
      const iree_host_size_t channels = service->generator.format.channels;
      iree_host_size_t accepted = 0;
      iree_status_t input_status = loom_serve_recognition_stream_write(
          row->stream,
          iree_make_const_byte_span(
              row->samples + row->frame_offset * channels,
              row->frame_count * channels * sizeof(float)),
          &accepted);
      if (!iree_status_is_ok(input_status)) {
        status = loom_serve_transcription_fail(service, row, input_status);
        iree_status_free(input_status);
        *out_progress = true;
        continue;
      }
      row->frame_count -= accepted;
      row->frame_offset = row->frame_count ? row->frame_offset + accepted : 0;
      const iree_time_t now = iree_time_now();
      if (row->frame_count && !row->input_backpressure_start) {
        row->input_backpressure_start = now;
      } else if (!row->frame_count) {
        loom_serve_transcription_end_input_backpressure(row, now);
      }
      *out_progress |= accepted != 0;
    }
    if (row->decoded && !row->frame_count && !row->finished) {
      loom_serve_recognition_stream_finish(row->stream);
      row->finished = true;
      *out_progress = true;
    }
  }
  // FIFO host admission is independent of resident numerical batch order.
  bool admission_full = service->stopping;
  while (!admission_full && iree_status_is_ok(status)) {
    loom_serve_recognition_job_t* queued = NULL;
    for (iree_host_size_t i = 0; i < service->capacity; ++i) {
      loom_serve_recognition_job_t* row = &service->rows[i];
      if (row->connection && !row->stream && row != service->cpu.row &&
          (!queued || row->id < queued->id)) {
        queued = row;
      }
    }
    if (!queued) {
      break;
    }
    iree_status_t admission = loom_serve_recognition_stream_service_try_open(
        service->streams, &queued->request.request,
        (loom_serve_recognition_completion_t){0}, &queued->stream);
    if (iree_status_is_ok(admission) && queued->stream) {
      queued->statistics.request_queue_ns =
          loom_serve_recognition_stream_acceptance_time(queued->stream) -
          queued->arrival;
      admission = iree_allocator_malloc_array(
          service->host_allocator,
          service->options.decode_frames * service->generator.format.channels,
          sizeof(float), (void**)&queued->samples);
    }
    if (!iree_status_is_ok(admission)) {
      status = loom_serve_transcription_fail(service, queued, admission);
      iree_status_free(admission);
      *out_progress = true;
    } else {
      admission_full = queued->stream == NULL;
      *out_progress |= !admission_full;
    }
  }
  if (iree_status_is_ok(status)) {
    bool progress = false;
    status = loom_serve_recognition_stream_service_advance(
        service->streams, service->stopping, &progress);
    *out_progress |= progress;
  }
  if (iree_status_is_ok(status) && !service->stopping && !service->cpu.row) {
    loom_serve_transcription_decode(service);
    *out_progress |= service->cpu.row != NULL;
  }
  return status;
}

static void loom_serve_recognition_set_observer(
    void* self, loom_runtime_wake_callback_t observer) {
  loom_serve_recognition_service_t* service = self;
  iree_slim_mutex_lock(&service->events.mutex);
  service->events.observer = observer;
  iree_slim_mutex_unlock(&service->events.mutex);
  loom_serve_recognition_stream_service_set_observer(service->streams,
                                                     observer);
}

static bool loom_serve_recognition_is_active(void* self) {
  loom_serve_recognition_service_t* service = self;
  return service->cpu.row ||
         loom_serve_recognition_stream_service_is_active(service->streams);
}

static bool loom_serve_recognition_has_requests(void* self) {
  loom_serve_recognition_service_t* service = self;
  for (iree_host_size_t i = 0; i < service->capacity; ++i) {
    if (service->rows[i].id) {
      return true;
    }
  }
  return false;
}

static bool loom_serve_recognition_is_pending(void* self) {
  return loom_serve_recognition_has_requests(self) ||
         loom_serve_recognition_is_active(self);
}

static loom_service_snapshot_t loom_serve_recognition_snapshot(void* self) {
  loom_serve_recognition_service_t* service = self;
  loom_service_snapshot_t snapshot = {.phase = "idle"};
  const iree_time_t now = iree_time_now();
  for (iree_host_size_t i = 0; i < service->capacity; ++i) {
    const loom_serve_recognition_job_t* row = &service->rows[i];
    if (!row->id) {
      continue;
    }
    if (row->stream || row == service->cpu.row) {
      ++snapshot.active_requests;
      snapshot.oldest_active_age =
          iree_max(snapshot.oldest_active_age, now - row->arrival);
    } else {
      ++snapshot.queued_requests;
      snapshot.oldest_queued_age =
          iree_max(snapshot.oldest_queued_age, now - row->arrival);
    }
  }
  snapshot.phase = snapshot.active_requests   ? "recognizing"
                   : snapshot.queued_requests ? "queued"
                                              : "idle";
  return snapshot;
}

loom_serve_service_t loom_serve_recognition_service_interface(
    loom_serve_recognition_service_t* service) {
  static const loom_runtime_service_vtable_t vtable = {
      .set_observer = loom_serve_recognition_set_observer,
      .has_requests = loom_serve_recognition_has_requests,
      .is_pending = loom_serve_recognition_is_pending,
      .is_active = loom_serve_recognition_is_active,
      .advance = loom_serve_recognition_advance,
  };
  static const iree_string_view_t input[] = {IREE_SVL("audio")};
  static const iree_string_view_t output[] = {IREE_SVL("text"),
                                              IREE_SVL("activity")};
  static const iree_string_view_list_t outputs[] = {
      [LOOM_SERVE_RECOGNITION_OUTPUT_TRANSCRIPT] = {1, output},
      [LOOM_SERVE_RECOGNITION_OUTPUT_ACTIVITY] = {1, output + 1},
      [LOOM_SERVE_RECOGNITION_OUTPUT_ALL] = {2, output},
  };
  return (loom_serve_service_t){
      .name = service->options.name,
      .runtime = {.self = service, .vtable = &vtable},
      .accept = service->options.kind == LOOM_SERVICE_KIND_RECOGNITION
                    ? loom_serve_transcription_accept
                    : NULL,
      .try_open_recognition = loom_serve_recognition_try_open,
      .tokenizer = service->generator.tokenizer,
      .kind = service->options.kind,
      .endpoint = loom_serve_service_endpoint(service->options.kind),
      .capabilities = {.input_modalities = {IREE_ARRAYSIZE(input), input},
                       .output_modalities =
                           outputs[service->generator.outputs]},
      .snapshot = loom_serve_recognition_snapshot,
      .telemetry = {.stream = service->telemetry,
                    .counters = &service->counters,
                    .latency = &service->latency}};
}

void loom_serve_recognition_service_free(
    loom_serve_recognition_service_t* service) {
  if (!service) {
    return;
  }
  IREE_ASSERT(!service->cpu.row);
  loom_serve_recognition_stream_service_free(service->streams);
  for (iree_host_size_t i = 0; service->rows && i < service->capacity; ++i) {
    IREE_ASSERT(!service->rows[i].id);
  }
  iree_string_builder_deinitialize(&service->response);
  iree_string_builder_deinitialize(&service->body);
  iree_string_builder_deinitialize(&service->metrics);
  iree_status_free(service->events.status);
  iree_slim_mutex_deinitialize(&service->events.mutex);
  iree_allocator_free(service->host_allocator, service->rows);
  iree_allocator_free_aligned(service->host_allocator, service);
}

iree_status_t loom_serve_recognition_service_allocate(
    loom_runtime_host_t* host, loom_serve_recognition_generator_t generator,
    const loom_serve_recognition_service_options_t* options,
    loom_runtime_telemetry_stream_t* telemetry, iree_allocator_t host_allocator,
    loom_serve_recognition_service_t** out_service) {
  *out_service = NULL;
  if (options->kind != LOOM_SERVICE_KIND_RECOGNITION &&
      options->kind != LOOM_SERVICE_KIND_ACTIVITY) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "recognition owner requires recognition or "
                            "activity deployment kind");
  }
  const loom_serve_recognition_output_flags_t required =
      options->kind == LOOM_SERVICE_KIND_RECOGNITION
          ? LOOM_SERVE_RECOGNITION_OUTPUT_TRANSCRIPT
          : LOOM_SERVE_RECOGNITION_OUTPUT_ACTIVITY;
  if (!(generator.outputs & required)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "source outputs do not support '%s' deployment",
                            loom_service_kind_name(options->kind));
  }
  if (!options->name.size || !options->pending_capacity ||
      !options->decode_frames || !options->conversion_limit ||
      !generator.format.channels ||
      options->decode_frames >
          SIZE_MAX / sizeof(float) / generator.format.channels ||
      generator.request_capacity >
          SIZE_MAX / sizeof(loom_serve_recognition_job_t) ||
      options->pending_capacity >
          SIZE_MAX / sizeof(loom_serve_recognition_job_t) -
              generator.request_capacity) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "recognition requires a name and bounded request/decode capacity and "
        "conversion storage");
  }
  loom_serve_recognition_service_t* service = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_aligned(
      host_allocator, sizeof(*service),
      iree_alignof(loom_serve_recognition_service_t), 0, (void**)&service));
  service->host_allocator = host_allocator;
  service->options = *options;
  service->generator = generator;
  service->executor = loom_runtime_host_executor(host);
  service->telemetry = telemetry;
  service->capacity = generator.request_capacity + options->pending_capacity;
  iree_slim_mutex_initialize(&service->events.mutex);
  iree_string_builder_initialize(host_allocator, &service->response);
  iree_string_builder_initialize(host_allocator, &service->body);
  iree_string_builder_initialize(host_allocator, &service->metrics);
  const loom_serve_recognition_stream_service_options_t recognition_options = {
      .name = options->name,
      .request_limit = options->request_limit,
      .document_limit = options->document_limit};
  iree_status_t status = loom_serve_recognition_stream_service_allocate(
      host, generator, &recognition_options, host_allocator, &service->streams);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, service->capacity,
                                         sizeof(*service->rows),
                                         (void**)&service->rows);
  }
  if (iree_status_is_ok(status)) {
    *out_service = service;
  } else {
    loom_serve_recognition_service_free(service);
  }
  return status;
}
