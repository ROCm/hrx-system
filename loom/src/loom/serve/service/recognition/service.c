// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/recognition/service.h"

#include <string.h>

#include "iree/base/threading/mutex.h"
#include "iree/codec/audio/decoder.h"
#include "iree/codec/audio/resampler.h"
#include "iree/codec/audio/source.h"
#include "loom/runtime/parameter/telemetry.h"
#include "loom/service/kind.h"
#include "loom/service/outcome.h"
#include "loom/service/telemetry/record.h"

typedef struct loom_serve_recognition_job_t {
  // Common owner retained through native stream completion.
  loom_serve_recognition_service_t* owner;
  // Owned semantic finite input, empty for a native conversation.
  loom_serve_transcription_t transcription;
  // Owned finite output destination, empty after discard or for native work.
  loom_serve_transcription_consumer_t consumer;
  // Monotonic request identity and FIFO order; zero denotes a reusable slot.
  uint64_t id;
  // Owner receipt time, including host queue residence.
  iree_time_t arrival;
  // Finite-adapter work and direct request-wall observations.
  loom_serve_transcription_statistics_t statistics;
  // Active decoded-input pressure interval, or zero when unblocked.
  iree_time_t input_backpressure_start;
  // Caller handle, or a native handle borrowed through core completion. NULL
  // only before stream admission. Withdrawal retains this handle until release.
  loom_serve_recognition_stream_t* stream;
  // Input state selected by the checked request's PCM declaration.
  union {
    // Independent codec/resampler state borrowing this upload's file bytes.
    iree_codec_audio_decoder_t* decoder;
    // PCM conversion retained independently of the model's encoder history.
    struct {
      // Upload frames converted by retired or currently accepted CPU work.
      iree_host_size_t offset;
      // Immutable rate conversion, initialized only for a rate mismatch.
      iree_codec_audio_resampler_filter_t filter;
      // Independent history borrowing the stable filter in this request slot.
      iree_codec_audio_resampler_t resampler;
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
  // True when this row owns finite transcription input instead of a native
  // continuing-input stream.
  bool owns_transcription;
  // Owned input error retained until all accepted model work retires.
  iree_status_t input_failure;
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
  // Stable request ledger shared by finite and continuing-input admission.
  loom_serve_recognition_job_t* rows;
  // Number of allocated request ledger slots.
  iree_host_size_t capacity;
  // Rotating input selection; one stalled input cannot monopolize the worker.
  iree_host_size_t cursor;
  // No new decode or source admission is accepted after stopping.
  bool stopping;
  // Owned shared failure for requests still queued outside the stream service.
  iree_status_t failure;
  // Reused owner-side delivery storage, borrowed only by one consumer call.
  loom_serve_transcription_consumer_scratch_t delivery_scratch;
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

static void loom_serve_recognition_diagnose(
    loom_serve_recognition_service_t* service, uint64_t request,
    const iree_status_t failure) {
  if (!service->telemetry) {
    return;
  }
  loom_runtime_telemetry_record_t record = {
      .time_ns = iree_time_now(),
      .request = request,
      .event = &LOOM_SERVICE_TELEMETRY_ERROR};
  loom_service_telemetry_diagnostic_t telemetry_payload = {0};
  loom_service_telemetry_diagnostic_capture(failure, &telemetry_payload);
  memcpy(record.data.words, &telemetry_payload, sizeof(telemetry_payload));
  loom_runtime_telemetry_stream_append(service->telemetry, &record);
}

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
    loom_serve_recognition_service_t* service, iree_time_t arrival) {
  const loom_serve_recognition_job_t job = {
      .owner = service, .id = ++service->counters.requests, .arrival = arrival};
  if (service->telemetry) {
    const loom_runtime_telemetry_record_t record = {
        .time_ns = job.arrival,
        .request = job.id,
        .event = &LOOM_SERVICE_TELEMETRY_REQUEST_BEGIN};
    loom_runtime_telemetry_stream_append(service->telemetry, &record);
  }
  return job;
}

static void loom_serve_transcription_end_input_backpressure(
    loom_serve_recognition_job_t* row, iree_time_t now) {
  if (row->input_backpressure_start) {
    row->statistics.input_backpressure_ns +=
        now - row->input_backpressure_start;
    row->input_backpressure_start = 0;
  }
}

static void loom_serve_recognition_native_end(
    void* self, loom_service_work_result_t work, bool delivered,
    const loom_serve_recognition_stream_statistics_t* statistics,
    const iree_status_t status) {
  loom_serve_recognition_job_t* job = self;
  (void)statistics;
  if (work == LOOM_SERVICE_WORK_FAILED) {
    loom_serve_recognition_diagnose(job->owner, job->id, status);
  }
  loom_serve_recognition_request_end(
      job->owner, job,
      loom_service_request_outcome(
          work, loom_service_delivery_result(delivered, iree_ok_status())),
      status);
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
    if (job->id && !job->stream) {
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
    *available = loom_serve_recognition_request_begin(service, iree_time_now());
    available->stream = *out_stream;
  }
  return iree_ok_status();
}

static void loom_serve_transcription_consumer_discard(
    loom_serve_transcription_consumer_t* consumer) {
  if (!consumer->vtable) {
    return;
  }
  consumer->vtable->discard(consumer->self);
  *consumer = (loom_serve_transcription_consumer_t){0};
}

// The CPU owner has retired before this relinquishes owned transcription input.
static void loom_serve_transcription_release(
    loom_serve_recognition_service_t* service,
    loom_serve_recognition_job_t* row) {
  iree_status_free(row->input_failure);
  if (row->stream) {
    loom_serve_recognition_stream_close(row->stream);
  }
  if (row->transcription.audio.sample_rate) {
    iree_codec_audio_resampler_deinitialize(&row->input.pcm.resampler);
    iree_codec_audio_resampler_filter_deinitialize(&row->input.pcm.filter);
  } else {
    iree_codec_audio_decoder_free(row->input.decoder);
  }
  loom_serve_transcription_deinitialize(&row->transcription);
  iree_allocator_free(service->host_allocator, row->samples);
  memset(row, 0, sizeof(*row));
}

static iree_status_t loom_serve_transcription_consumer_end(
    loom_serve_recognition_service_t* service,
    loom_serve_transcription_consumer_t* consumer,
    const loom_serve_recognition_document_t* document,
    loom_service_work_result_t work,
    const loom_serve_recognition_stream_statistics_t* stream_statistics,
    const loom_serve_transcription_statistics_t* statistics,
    iree_time_t arrival_time, const iree_status_t borrowed_status,
    bool* out_delivered) {
  *out_delivered = false;
  if (!consumer->vtable) {
    return iree_ok_status();
  }
  if (!consumer->vtable->is_open(consumer->self)) {
    loom_serve_transcription_consumer_discard(consumer);
    return iree_ok_status();
  }
  iree_status_t delivery_status = consumer->vtable->end(
      consumer->self, document, work, stream_statistics, statistics,
      arrival_time, borrowed_status, &service->delivery_scratch, out_delivered);
  *consumer = (loom_serve_transcription_consumer_t){0};
  return delivery_status;
}

// Settle exactly once, after input and stream release. Neither an abandoned
// receipt nor a failed reply can erase the work owner's diagnostic.
static void loom_serve_transcription_end(
    loom_serve_recognition_service_t* service,
    loom_serve_recognition_job_t* row,
    const loom_serve_recognition_document_t* document,
    loom_service_work_result_t work, const iree_status_t work_status) {
  loom_serve_transcription_end_input_backpressure(row, iree_time_now());
  const bool completed = work == LOOM_SERVICE_WORK_COMPLETED;
  bool delivered = false;
  iree_status_t delivery_status = loom_serve_transcription_consumer_end(
      service, &row->consumer, document, work,
      completed ? loom_serve_recognition_stream_statistics(row->stream) : NULL,
      completed ? &row->statistics : NULL, row->arrival, work_status,
      &delivered);
  const loom_service_telemetry_outcome_t outcome = loom_service_request_outcome(
      work, loom_service_delivery_result(delivered, delivery_status));
  if (work == LOOM_SERVICE_WORK_FAILED ||
      (!iree_status_is_ok(delivery_status) &&
       !iree_status_is_ok(work_status))) {
    loom_serve_recognition_diagnose(service, row->id, work_status);
  }
  if (!iree_status_is_ok(delivery_status)) {
    loom_serve_recognition_diagnose(service, row->id, delivery_status);
  }
  loom_serve_recognition_request_end(
      service, row, outcome,
      work == LOOM_SERVICE_WORK_FAILED || iree_status_is_ok(delivery_status)
          ? work_status
          : delivery_status);
  iree_status_free(delivery_status);
  if (row->owns_transcription) {
    loom_serve_transcription_release(service, row);
  }
}

static iree_status_t loom_serve_transcription_read_pcm(
    loom_serve_recognition_service_t* service,
    loom_serve_recognition_job_t* row) {
  const loom_serve_recognition_format_t format = service->generator.format;
  if (row->transcription.audio.sample_rate == format.sample_rate) {
    const uint64_t remaining =
        row->transcription.audio.frame_count - row->input.pcm.offset;
    row->frame_count = iree_min(service->options.decode_frames, remaining);
    IREE_RETURN_IF_ERROR(iree_codec_audio_source_read(
        &row->transcription.audio, row->input.pcm.offset, row->frame_count,
        row->samples));
    row->input.pcm.offset += row->frame_count;
    row->decoded =
        row->input.pcm.offset == row->transcription.audio.frame_count;
    return iree_ok_status();
  }
  iree_codec_audio_resampler_t* resampler = &row->input.pcm.resampler;
  if (!resampler->samples) {
    IREE_RETURN_IF_ERROR(iree_codec_audio_resampler_filter_initialize(
        row->transcription.audio.sample_rate, format.sample_rate,
        service->options.conversion_limit, service->host_allocator,
        &row->input.pcm.filter));
    IREE_RETURN_IF_ERROR(iree_codec_audio_resampler_initialize(
        &row->input.pcm.filter, format.channels, service->options.decode_frames,
        service->options.conversion_limit - row->input.pcm.filter.storage_size,
        service->host_allocator, resampler));
  }
  iree_host_size_t received = 0;
  row->frame_count = 0;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status) &&
         row->frame_count < service->options.decode_frames) {
    row->frame_count += iree_codec_audio_resampler_read(
        resampler, service->options.decode_frames - row->frame_count,
        row->samples + row->frame_count * format.channels);
    row->decoded = iree_codec_audio_resampler_is_complete(resampler);
    if (row->decoded || row->frame_count == service->options.decode_frames ||
        received == service->options.decode_frames) {
      break;
    }
    iree_host_size_t capacity = 0;
    float* input = iree_codec_audio_resampler_reserve(resampler, &capacity);
    const uint64_t remaining =
        row->transcription.audio.frame_count - row->input.pcm.offset;
    const iree_host_size_t count =
        iree_min(remaining,
                 iree_min(capacity, service->options.decode_frames - received));
    status = iree_codec_audio_source_read(&row->transcription.audio,
                                          row->input.pcm.offset, count, input);
    if (iree_status_is_ok(status)) {
      iree_codec_audio_resampler_commit(resampler, count);
      row->input.pcm.offset += count;
      received += count;
      if (row->input.pcm.offset == row->transcription.audio.frame_count) {
        iree_codec_audio_resampler_finish(resampler);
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
  if (row->transcription.audio.sample_rate) {
    status = loom_serve_transcription_read_pcm(service, row);
  } else {
    if (!row->input.decoder) {
      status = iree_codec_audio_decoder_allocate(
          row->transcription.audio.data, service->generator.format.sample_rate,
          service->generator.format.channels, service->host_allocator,
          &row->input.decoder);
    }
    if (iree_status_is_ok(status)) {
      status = iree_codec_audio_decoder_read(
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
    if (!row->id || !row->owns_transcription || !row->stream || row->decoded ||
        row->frame_count ||
        !loom_serve_recognition_stream_accepts_input(row->stream)) {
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

loom_serve_transcription_options_t
loom_serve_recognition_service_transcription_options(
    const loom_serve_recognition_service_t* service) {
  return (loom_serve_transcription_options_t){
      .model = service->options.name,
      .format = service->generator.format,
      .host_allocator = service->host_allocator};
}

iree_status_t loom_serve_recognition_service_try_accept_transcription(
    loom_serve_recognition_service_t* service,
    loom_serve_transcription_t* transcription, iree_time_t arrival_time,
    loom_serve_transcription_consumer_t* consumer, bool* out_accepted) {
  *out_accepted = false;
  if (service->stopping) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "transcription is stopping");
  }
  if (transcription->normalized_frame_count > service->generator.frame_limit) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "PCM upload exceeds the model input frame limit");
  }
  for (iree_host_size_t i = 0; i < service->capacity; ++i) {
    if (!service->rows[i].id) {
      service->rows[i] =
          loom_serve_recognition_request_begin(service, arrival_time);
      service->rows[i].statistics.uploaded_bytes =
          transcription->audio_storage.data_length;
      service->rows[i].transcription = *transcription;
      service->rows[i].consumer = *consumer;
      service->rows[i].owns_transcription = true;
      *transcription = (loom_serve_transcription_t){0};
      *consumer = (loom_serve_transcription_consumer_t){0};
      *out_accepted = true;
      return iree_ok_status();
    }
  }
  return iree_ok_status();
}

void loom_serve_recognition_service_decline_transcription(
    loom_serve_recognition_service_t* service, iree_time_t arrival_time,
    loom_serve_transcription_consumer_t* consumer,
    loom_service_work_result_t work, const iree_status_t request_status) {
  loom_serve_recognition_job_t row =
      loom_serve_recognition_request_begin(service, arrival_time);
  row.consumer = *consumer;
  *consumer = (loom_serve_transcription_consumer_t){0};
  loom_serve_transcription_end(service, &row, NULL, work, request_status);
}

// Stops new input without losing the result of a pending device or release
// operation. The input task and stream each relinquish their own borrow.
static void loom_serve_transcription_fail_input(
    loom_serve_recognition_job_t* row, iree_status_t failure) {
  row->input_failure = failure;
  loom_serve_recognition_stream_cancel(row->stream);
}

static void loom_serve_transcription_deliver(
    loom_serve_recognition_service_t* service,
    loom_serve_recognition_job_t* row) {
  loom_service_work_result_t work =
      loom_serve_recognition_stream_work_result(row->stream);
  iree_status_t status = iree_ok_status();
  if (!iree_status_is_ok(row->input_failure)) {
    status = row->input_failure;
    row->input_failure = iree_ok_status();
    if (work == LOOM_SERVICE_WORK_FAILED ||
        work == LOOM_SERVICE_WORK_DECLINED) {
      status = iree_status_join(
          status, loom_serve_recognition_stream_status(row->stream));
    }
    work = LOOM_SERVICE_WORK_FAILED;
  } else if (work != LOOM_SERVICE_WORK_COMPLETED) {
    status = loom_serve_recognition_stream_status(row->stream);
  } else if (!row->finished) {
    // A source may finish early. A finite upload cannot report success
    // without having submitted the entire audio file.
    status = iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "recognition completed before the uploaded audio reached end-of-input");
    work = LOOM_SERVICE_WORK_FAILED;
  }
  loom_serve_transcription_end(
      service, row,
      work == LOOM_SERVICE_WORK_COMPLETED
          ? loom_serve_recognition_stream_document(row->stream)
          : NULL,
      work, status);
  iree_status_free(status);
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
  if (ready) {
    loom_serve_recognition_job_t* row = service->cpu.row;
    service->cpu.row = NULL;
    *out_progress = true;
    if (!iree_status_is_ok(cpu_status)) {
      loom_serve_transcription_fail_input(row, cpu_status);
    }
  }
  for (iree_host_size_t i = 0; i < service->capacity; ++i) {
    loom_serve_recognition_job_t* row = &service->rows[i];
    if (!row->owns_transcription) {
      continue;
    }
    if (row->consumer.vtable &&
        ((service->stopping && iree_status_is_ok(service->failure)) ||
         !row->consumer.vtable->is_open(row->consumer.self))) {
      loom_serve_transcription_consumer_discard(&row->consumer);
      if (row->stream) {
        loom_serve_recognition_stream_cancel(row->stream);
      }
      *out_progress = true;
    }
    if (row == service->cpu.row) {
      continue;
    }
    if (!row->stream) {
      if (!iree_status_is_ok(service->failure)) {
        loom_serve_transcription_end(
            service, row, NULL, LOOM_SERVICE_WORK_FAILED, service->failure);
        *out_progress = true;
      } else if (!row->consumer.vtable) {
        loom_serve_transcription_end(
            service, row, NULL, LOOM_SERVICE_WORK_CANCELLED, iree_ok_status());
        *out_progress = true;
      }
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
    if (!loom_serve_recognition_stream_accepts_input(row->stream)) {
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
        loom_serve_transcription_fail_input(row, input_status);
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
  while (!admission_full) {
    loom_serve_recognition_job_t* queued = NULL;
    for (iree_host_size_t i = 0; i < service->capacity; ++i) {
      loom_serve_recognition_job_t* row = &service->rows[i];
      if (row->id && row->owns_transcription && !row->stream &&
          row != service->cpu.row && (!queued || row->id < queued->id)) {
        queued = row;
      }
    }
    if (!queued) {
      break;
    }
    iree_status_t admission = loom_serve_recognition_stream_service_try_open(
        service->streams, &queued->transcription.request,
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
      if (queued->stream) {
        loom_serve_transcription_fail_input(queued, admission);
      } else {
        loom_serve_transcription_end(service, queued, NULL,
                                     iree_status_is_invalid_argument(admission)
                                         ? LOOM_SERVICE_WORK_DECLINED
                                         : LOOM_SERVICE_WORK_FAILED,
                                     admission);
        iree_status_free(admission);
      }
      *out_progress = true;
    } else {
      admission_full = queued->stream == NULL;
      *out_progress |= !admission_full;
    }
  }
  bool progress = false;
  iree_status_t status = loom_serve_recognition_stream_service_advance(
      service->streams, service->stopping, &progress);
  *out_progress |= progress;
  if (!iree_status_is_ok(status)) {
    service->stopping = true;
    service->failure =
        iree_status_join(service->failure, iree_status_clone(status));
  } else if (!service->stopping && !service->cpu.row) {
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
      .try_open_recognition = loom_serve_recognition_try_open,
      .tokenizer = service->generator.tokenizer,
      .kind = service->options.kind,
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
  iree_string_builder_deinitialize(&service->delivery_scratch.response);
  iree_string_builder_deinitialize(&service->delivery_scratch.metadata);
  iree_string_builder_deinitialize(&service->delivery_scratch.body);
  iree_status_free(service->failure);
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
  iree_string_builder_initialize(host_allocator,
                                 &service->delivery_scratch.body);
  iree_string_builder_initialize(host_allocator,
                                 &service->delivery_scratch.metadata);
  iree_string_builder_initialize(host_allocator,
                                 &service->delivery_scratch.response);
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
