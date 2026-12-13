// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/image/service.h"

#include <string.h>

#include "iree/async/operations/semaphore.h"
#include "iree/base/threading/mutex.h"
#include "iree/vm/buffer.h"
#include "loom/runtime/host/timer.h"
#include "loom/runtime/parameter/telemetry.h"
#include "loom/runtime/wake.h"
#include "loom/serve/media/image_codec.h"
#include "loom/serve/media/image_request.h"
#include "loom/serve/service/image/output.h"
#include "loom/service/execution_reconfiguration.h"
#include "loom/service/image/telemetry.h"
#include "loom/service/kind.h"
#include "loom/service/telemetry/record.h"
#include "loom/service/telemetry/tracing.h"

typedef struct loom_serve_image_job_t {
  // Monotonic process-local request identity.
  uint64_t id;
  // Owned delivery receipt, independent of semantic request state.
  loom_serve_image_consumer_t consumer;
  // Immutable monotonic receipt time, preserved through queue and invocation.
  iree_time_t arrival_time;
  // Owned decoded input, stable until the CPU preparation task retires.
  loom_serve_image_request_t request;
  // Request work returned by CPU tasks through their existing release handoff.
  loom_service_image_work_t work;
  // Owned source bytes and compatibility facts, published by CPU preparation.
  loom_service_prepared_request_t prepared;
  // Owned input rejection, published by CPU preparation.
  iree_status_t status;
  // Stable byte offset in the complete cohort RGBA8 result.
  iree_host_size_t output_offset;
  // Protocol-validated RGBA8 byte length for this request.
  iree_host_size_t output_length;
  // Forecasted decoded device media packet length for cohort budgeting.
  iree_host_size_t media_bytes;
  // Successfully completed model command parts, excluding cancellation cleanup.
  uint64_t completed_parts;
  // True once LOOM_SERVICE_IMAGE_STARTED and queue wait have been recorded.
  bool started;
} loom_serve_image_job_t;

typedef enum loom_serve_image_phase_e {
  IMAGE_PHASE_IDLE = 0,
  IMAGE_PHASE_PREPARING,
  IMAGE_PHASE_BATCHING,
  IMAGE_PHASE_SPECIALIZING,
  IMAGE_PHASE_WAITING,
  IMAGE_PHASE_READY,
  IMAGE_PHASE_GENERATING,
  IMAGE_PHASE_ENCODING,
} loom_serve_image_phase_t;

static const char* const image_phases[] = {
    "idle",    "preparing", "batching",   "specializing",
    "waiting", "ready",     "generating", "encoding"};

enum { IMAGE_EVENT_CPU = 1u << 0, IMAGE_EVENT_DEVICE = 1u << 1 };

struct loom_serve_image_service_t {
  // Allocator for queued inputs and encoded response storage.
  iree_allocator_t host_allocator;
  // Borrowed, serialized native model invocation.
  loom_serve_image_generator_t generator;
  // Candidate ownership and pending selection, retired before the generator.
  loom_service_execution_reconfiguration_t* reconfiguration;
  // Copied model geometry and policy; the route name is borrowed.
  loom_serve_image_service_options_t options;
  // Borrowed application executor, shared with JIT and all CPU/model work.
  iree_task_executor_t* executor;
  // Borrowed host proactor for model multi-waits and heartbeat timers.
  iree_async_proactor_t* proactor;
  // Current invocation phase, mutated only by scheduler turns.
  loom_serve_image_phase_t phase;
  // Stops admission while accepted tasks and model work finish naturally.
  bool stopping;
  // Owned failure accumulated on a turn, transferred to the router on return.
  iree_status_t status;
  // Owned terminal service failure retained through accepted job retirement.
  iree_status_t failure;
  // Total host request credit shared by queued and active requests.
  iree_host_size_t capacity;
  // Owned jobs across the pending queue and active cohort.
  iree_host_size_t count;
  // Completion publication shared by CPU workers, proactor and scheduler.
  struct {
    // Joins publication callbacks' final access before owner destruction.
    iree_slim_mutex_t mutex;
    // Borrowed router wake, joined by mutex when detached after retirement.
    loom_runtime_wake_callback_t observer;
    // CPU/device completions awaiting consumption on the scheduler.
    uint32_t ready;
    // Joined asynchronous outcomes awaiting consumption by the scheduler.
    iree_status_t status;
    // CPU result consumed only with its release event, before classifying input
    // rejection separately from terminal device/timer/encoding failures.
    iree_status_t cpu_status;
  } events;
  // Exclusive finite CPU job, reused only after the process release callback.
  struct {
    // Source preparation or image encoding, never device waiting.
    iree_task_process_t process;
    // Immutable operation selector while the CPU process is live.
    loom_serve_image_phase_t phase;
    // Actual CPU preparation/capture work, counted once per released task.
    iree_duration_t elapsed_ns;
    // Decoded media batch wall time accumulated inside IMAGE_PHASE_BATCHING.
    uint64_t media_decode_ns;
    // Owned source-declared cohort rejection, separate from CPU task failure.
    iree_status_t rejection;
    // Borrowed successful model output, retained through encoding.
    iree_const_byte_span_t rgba;
    // Immutable consumer projection copied before scheduling the CPU loan.
    iree_status_t (*encode)(const loom_serve_image_request_t* request,
                            iree_const_byte_span_t png,
                            iree_host_size_t batch_size,
                            uint64_t submission_count, iree_time_t arrival_time,
                            loom_service_image_work_t* work,
                            iree_string_builder_t* output);
    // Owned complete delivery body, independent of owner-side rejection work.
    iree_string_builder_t response;
  } cpu;
  // Intrusive proactor wait storage, never reused before its final callback.
  struct {
    // Waits for both model work and feedback without occupying a task worker.
    iree_async_semaphore_wait_operation_t operation;
    // Borrowed HAL handles and values from the accepted model invocation.
    loom_runtime_execution_frontier_t frontier;
    // Toll-free async semaphore handles used by the public proactor API.
    iree_async_semaphore_t* semaphores[2];
    // The accepted part releases invocation resources at its final frontier.
    bool complete;
    // The accepted part performs cancellation cleanup instead of model work.
    bool cancelled;
    // Accepted model part through readiness; cancellation cleanup is untraced.
    IREE_TRACE(iree_section_id_t section;)
  } device;
  // Periodic readiness and owned cancellation, independent of device waits.
  loom_runtime_timer_t timer;
  // Bounded FIFO of owned host requests, excluding the preparation/cohort
  // snapshot.
  loom_serve_image_job_t** pending;
  // Number of occupied FIFO entries.
  iree_host_size_t pending_count;
  // Stable preparation snapshot or selected cohort, never compacted while
  // borrowed.
  struct {
    // Owned jobs in source packing order.
    loom_serve_image_job_t** jobs;
    // Snapshot/cohort length, including cancelled slots until retirement.
    iree_host_size_t count;
    // Next terminal encoding slot; earlier jobs have already retired.
    iree_host_size_t next;
    // Borrowed prepared values, contiguous for source batch capture.
    loom_service_prepared_request_t* requests;
    // Borrowed job requests, contiguous for ABI v2 cohort media decoding.
    const loom_serve_image_request_t** inputs;
    // Per-item media decode rejections emitted by prepare_batch.
    iree_status_t* item_rejections;
    // Protocol-validated byte lengths in the same source packing order.
    iree_host_size_t* output_lengths;
    // Copied source selection, published by CPU batch capture.
    loom_service_image_prepared_t prepared;
    // Borrowed complete model output, retained through the final CPU encoder.
    iree_const_byte_span_t rgba;
  } cohort;
  // Start of the current admission wait or submitted device execution.
  iree_time_t phase_start;
  // Single-owner observation, independent of CPU borrowers and log readers.
  struct {
    // Registration-borrowed or service-owned history through retirement.
    loom_runtime_telemetry_stream_t* stream;
    // Only standalone services destroy their history with the producer.
    bool owns_stream;
    // Protocol outcomes and completed device work, never reconstructed from
    // logs.
    loom_service_telemetry_counters_t counters;
    // Request latency distributions retained independently of log readers.
    loom_service_telemetry_latency_t latency;
    // Image-specific units, deliberately separate from token counters.
    loom_service_image_totals_t totals;
    // This model's terminal failure, distinct from a sibling's shutdown.
    iree_status_code_t failure_code;
  } telemetry;
  // Reusable owner-side delivery storage, separate from an active CPU encoder.
  iree_string_builder_t response;
};

static uint64_t loom_serve_image_active(
    const loom_serve_image_service_t* service) {
  return service->cohort.next < service->cohort.count
             ? service->cohort.jobs[service->cohort.next]->id
             : 0;
}

static bool loom_serve_image_consumer_is_open(
    const loom_serve_image_consumer_t* consumer) {
  return consumer->vtable && consumer->vtable->is_open(consumer->self);
}

static void loom_serve_image_consumer_discard(
    loom_serve_image_consumer_t* consumer) {
  if (!consumer->vtable) {
    return;
  }
  consumer->vtable->discard(consumer->self);
  *consumer = (loom_serve_image_consumer_t){0};
}

static bool loom_serve_image_has_peer(
    const loom_serve_image_service_t* service) {
  for (iree_host_size_t i = service->cohort.next; i < service->cohort.count;
       ++i) {
    if (loom_serve_image_consumer_is_open(&service->cohort.jobs[i]->consumer)) {
      return true;
    }
  }
  return false;
}

static void loom_serve_image_event(loom_serve_image_service_t* service,
                                   const loom_runtime_telemetry_event_t* event,
                                   uint64_t request) {
  const loom_runtime_telemetry_record_t record = {
      .time_ns = iree_time_now(), .request = request, .event = event};
  loom_runtime_telemetry_stream_append(service->telemetry.stream, &record);
}

static void loom_serve_image_record_weights(loom_serve_image_service_t* service,
                                            iree_time_t time_ns) {
  if (service->generator.parameter_activity) {
    const loom_runtime_parameter_activity_t activity =
        service->generator.parameter_activity(service->generator.self);
    loom_runtime_parameter_record_activity(service->telemetry.stream, time_ns,
                                           &activity);
  }
}

// Copies a borrowed status before it propagates or is consumed at a boundary.
static void loom_serve_image_diagnose(loom_serve_image_service_t* service,
                                      uint64_t request,
                                      const iree_status_t failure) {
  loom_runtime_telemetry_record_t record = {
      .time_ns = iree_time_now(),
      .request = request,
      .event = &LOOM_SERVICE_TELEMETRY_ERROR};
  loom_service_telemetry_diagnostic_t telemetry_payload = {0};
  loom_service_telemetry_diagnostic_capture(failure, &telemetry_payload);
  memcpy(record.data.words, &telemetry_payload, sizeof(telemetry_payload));
  loom_runtime_telemetry_stream_append(service->telemetry.stream, &record);
}

static uint64_t loom_serve_image_request_begin(
    loom_serve_image_service_t* service, iree_time_t arrival_time) {
  const uint64_t request = ++service->telemetry.counters.requests;
  const loom_runtime_telemetry_record_t record = {
      .time_ns = arrival_time,
      .request = request,
      .event = &LOOM_SERVICE_TELEMETRY_REQUEST_BEGIN};
  loom_runtime_telemetry_stream_append(service->telemetry.stream, &record);
  return request;
}

static void loom_serve_image_request_end(
    loom_serve_image_service_t* service, uint64_t request,
    iree_time_t arrival_time, const loom_service_image_work_t* work,
    loom_service_telemetry_outcome_t outcome,
    const iree_status_t borrowed_status) {
  loom_service_telemetry_count_outcome(&service->telemetry.counters, outcome);
  if (work) {
    loom_service_image_record_work(service->telemetry.stream, request, work);
  }
  loom_runtime_telemetry_record_t record = {
      .time_ns = iree_time_now(),
      .request = request,
      .event = &LOOM_SERVICE_TELEMETRY_REQUEST_END};
  loom_service_telemetry_end_record_t telemetry_payload = {0};
  telemetry_payload.outcome = outcome;
  telemetry_payload.duration_ns = record.time_ns - arrival_time;
  loom_service_telemetry_latency_observe(
      &service->telemetry.latency.outcomes[outcome],
      telemetry_payload.duration_ns);
  loom_service_telemetry_diagnostic_capture(borrowed_status,
                                            &telemetry_payload.diagnostic);
  memcpy(record.data.words, &telemetry_payload, sizeof(telemetry_payload));
  loom_runtime_telemetry_stream_append(service->telemetry.stream, &record);
  loom_service_image_record_totals(service->telemetry.stream,
                                   &service->telemetry.totals);
  loom_serve_image_record_weights(service, record.time_ns);
}

static iree_status_t loom_serve_image_cpu_run(
    iree_task_process_t* process, const iree_task_worker_context_t* context,
    iree_task_process_drain_result_t* result) {
  loom_serve_image_service_t* service = process->user_data;
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, service->options.name.data,
                              service->options.name.size);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, image_phases[service->cpu.phase]);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(
      z0, loom_runtime_telemetry_stream_identity(service->telemetry.stream)
              .ordinal);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, loom_serve_image_active(service));
  result->completed = true;
  result->did_work = true;
  if (service->cpu.phase == IMAGE_PHASE_PREPARING) {
    const iree_time_t begin = iree_time_now();
    iree_status_t status = iree_ok_status();
    for (iree_host_size_t i = 0;
         i < service->cohort.count && iree_status_is_ok(status); ++i) {
      loom_serve_image_job_t* job = service->cohort.jobs[i];
      if (job->prepared.bytes) {
        continue;
      }
      const iree_time_t request_begin = iree_time_now();
      uint32_t resolved_width = 0;
      uint32_t resolved_height = 0;
      iree_status_t rejection = iree_ok_status();
      status = service->generator.prepare(
          service->generator.self, &job->request, &job->prepared,
          &resolved_width, &resolved_height, &rejection);
      job->work.prepare_ns = iree_time_now() - request_begin;
      if (iree_status_is_ok(status)) {
        job->status = rejection;
        if (iree_status_is_ok(rejection)) {
          iree_host_size_t pixel_count = 0;
          iree_host_size_t output_length = 0;
          if (!iree_host_size_checked_mul(resolved_width, resolved_height,
                                          &pixel_count) ||
              !iree_host_size_checked_mul(pixel_count, 4, &output_length)) {
            iree_vm_buffer_release(job->prepared.bytes);
            job->prepared = (loom_service_prepared_request_t){0};
            job->status =
                iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                 "resolved image output exceeds host storage");
          } else {
            job->request.width = resolved_width;
            job->request.height = resolved_height;
            job->output_length = output_length;
          }
        }
      } else {
        iree_status_free(rejection);
      }
    }
    service->cpu.elapsed_ns = iree_time_now() - begin;
    IREE_RETURN_AND_END_ZONE(z0, status);
  }
  if (service->cpu.phase == IMAGE_PHASE_BATCHING) {
    const iree_time_t begin = iree_time_now();
    service->cpu.media_decode_ns = 0;
    for (iree_host_size_t i = 0; i < service->cohort.count; ++i) {
      iree_status_free(service->cohort.item_rejections[i]);
      service->cohort.item_rejections[i] = iree_ok_status();
    }
    const iree_status_t status = service->generator.prepare_batch(
        service->generator.self, service->cohort.count,
        service->cohort.requests, service->cohort.inputs,
        service->cohort.output_lengths, &service->cohort.prepared,
        &service->cpu.media_decode_ns, service->cohort.item_rejections,
        &service->cpu.rejection);
    service->cpu.elapsed_ns = iree_time_now() - begin;
    IREE_RETURN_AND_END_ZONE(z0, status);
  }
  loom_serve_image_job_t* job = service->cohort.jobs[service->cohort.next];
  const iree_time_t begin = iree_time_now();
  iree_byte_span_t png = iree_byte_span_empty();
  IREE_TRACE_ZONE_BEGIN_NAMED(z_png, "loom_serve_image_encode_png");
  iree_status_t status = loom_serve_image_encode_rgba8_png(
      job->request.width, job->request.height, service->cpu.rgba,
      service->host_allocator, &png);
  IREE_TRACE_ZONE_END(z_png);
  const iree_time_t encoded = iree_time_now();
  job->work.png_ns = encoded - begin;
  job->work.image_ready_ns = encoded - job->arrival_time;
  if (iree_status_is_ok(status)) {
    job->work.png_bytes = png.data_length;
    IREE_TRACE_ZONE_BEGIN_NAMED(z_json, "loom_serve_image_encode_json");
    iree_string_builder_reset(&service->cpu.response);
    status = service->cpu.encode(
        &job->request, iree_make_const_byte_span(png.data, png.data_length),
        service->cohort.count, job->completed_parts, job->arrival_time,
        &job->work, &service->cpu.response);
    IREE_TRACE_ZONE_END(z_json);
  }
  iree_allocator_free(service->host_allocator, png.data);
  job->work.json_ns = iree_time_now() - encoded;
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void loom_serve_image_cpu_completed(iree_task_process_t* process,
                                           iree_status_t status) {
  loom_serve_image_service_t* service = process->user_data;
  iree_slim_mutex_lock(&service->events.mutex);
  service->events.cpu_status = status;
  iree_slim_mutex_unlock(&service->events.mutex);
}

static void loom_serve_image_cpu_released(iree_task_process_t* process) {
  loom_serve_image_service_t* service = process->user_data;
  iree_slim_mutex_lock(&service->events.mutex);
  service->events.ready |= IMAGE_EVENT_CPU;
  service->events.observer.wake(service->events.observer.user_data);
  iree_slim_mutex_unlock(&service->events.mutex);
}

static void loom_serve_image_schedule_cpu(loom_serve_image_service_t* service,
                                          loom_serve_image_phase_t phase) {
  service->phase = phase;
  service->cpu.phase = phase;
  iree_task_process_initialize(loom_serve_image_cpu_run, 0, 1,
                               &service->cpu.process);
  service->cpu.process.user_data = service;
  service->cpu.process.completion_fn = loom_serve_image_cpu_completed;
  service->cpu.process.release_fn = loom_serve_image_cpu_released;
  iree_task_executor_schedule_process(service->executor, &service->cpu.process);
}

static void loom_serve_image_device_completed(
    void* user_data, iree_async_operation_t* operation, iree_status_t status,
    iree_async_completion_flags_t flags) {
  loom_serve_image_service_t* service = user_data;
  iree_slim_mutex_lock(&service->events.mutex);
  service->events.status = iree_status_join(service->events.status, status);
  service->events.ready |= IMAGE_EVENT_DEVICE;
  service->events.observer.wake(service->events.observer.user_data);
  iree_slim_mutex_unlock(&service->events.mutex);
}

static iree_status_t loom_serve_image_service_submit(
    loom_serve_image_service_t* service) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, service->options.name.data,
                              service->options.name.size);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(
      z0, loom_runtime_telemetry_stream_identity(service->telemetry.stream)
              .ordinal);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, loom_serve_image_active(service));
  const iree_time_t begin = iree_time_now();
  if (service->phase == IMAGE_PHASE_WAITING) {
    const iree_duration_t admission_ns = begin - service->phase_start;
    for (iree_host_size_t i = 0; i < service->cohort.count; ++i) {
      service->cohort.jobs[i]->work.admission_ns = admission_ns;
    }
    service->telemetry.totals.work.admission_ns += admission_ns;
  }
  service->device.cancelled =
      service->stopping || !loom_serve_image_has_peer(service);
  const loom_serve_image_submit_flags_t flags =
      service->device.cancelled ? LOOM_SERVE_IMAGE_SUBMIT_FLAG_CANCEL : 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, service->generator.submit(service->generator.self, flags,
                                    &service->device.frontier,
                                    &service->device.complete));
  service->phase_start = iree_time_now();
  const iree_duration_t submit_ns = service->phase_start - begin;
  for (iree_host_size_t i = 0; i < service->cohort.count; ++i) {
    service->cohort.jobs[i]->work.submit_ns += submit_ns;
    loom_serve_image_event(service, &LOOM_SERVICE_IMAGE_SUBMITTED,
                           service->cohort.jobs[i]->id);
  }
  service->telemetry.totals.work.submit_ns += submit_ns;
  iree_async_semaphore_wait_operation_t* wait = &service->device.operation;
  memset(wait, 0, sizeof(*wait));
  iree_async_operation_initialize(&wait->base,
                                  IREE_ASYNC_OPERATION_TYPE_SEMAPHORE_WAIT,
                                  IREE_ASYNC_OPERATION_FLAG_NONE,
                                  loom_serve_image_device_completed, service);
  for (iree_host_size_t i = 0; i < 2; ++i) {
    service->device.semaphores[i] =
        (iree_async_semaphore_t*)service->device.frontier.semaphores[i];
  }
  wait->semaphores = service->device.semaphores;
  wait->values = service->device.frontier.values;
  wait->count = 2;
  wait->mode = IREE_ASYNC_WAIT_MODE_ALL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_async_proactor_submit_one(service->proactor, &wait->base));
  service->phase = IMAGE_PHASE_GENERATING;
  IREE_TRACE({
    if (!service->device.cancelled) {
      service->device.section = loom_service_trace_section_enter(
          LOOM_SERVICE_TRACE_SECTION_EXECUTE, service->options.name);
    }
  });
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static iree_status_t loom_serve_image_consumer_end(
    loom_serve_image_consumer_t* consumer, loom_serve_image_result_t result,
    const iree_status_t borrowed_status, iree_string_builder_t* output,
    bool* out_delivered) {
  *out_delivered = false;
  if (!consumer->vtable) {
    return iree_ok_status();
  }
  if (!consumer->vtable->is_open(consumer->self)) {
    loom_serve_image_consumer_discard(consumer);
    return iree_ok_status();
  }
  iree_status_t delivery_status = consumer->vtable->end(
      consumer->self, result, borrowed_status, output, out_delivered);
  *consumer = (loom_serve_image_consumer_t){0};
  return delivery_status;
}

static loom_service_telemetry_outcome_t loom_serve_image_result_outcome(
    loom_serve_image_result_t result, bool delivered, bool delivery_failed) {
  if (result == LOOM_SERVE_IMAGE_RESULT_GENERATION_FAILED) {
    return LOOM_SERVICE_TELEMETRY_FAILED;
  }
  if (delivery_failed) {
    return LOOM_SERVICE_TELEMETRY_FAILED;
  }
  if (!delivered || result == LOOM_SERVE_IMAGE_RESULT_CANCELLED) {
    return LOOM_SERVICE_TELEMETRY_CANCELLED;
  }
  return result == LOOM_SERVE_IMAGE_RESULT_COMPLETED
             ? LOOM_SERVICE_TELEMETRY_COMPLETED
             : LOOM_SERVICE_TELEMETRY_REJECTED;
}

static void loom_serve_image_job_finish_with_status(
    loom_serve_image_service_t* service, loom_serve_image_job_t* job,
    loom_serve_image_result_t result, const iree_status_t borrowed_status) {
  iree_string_builder_t* output = result == LOOM_SERVE_IMAGE_RESULT_COMPLETED
                                      ? &service->cpu.response
                                      : &service->response;
  bool delivered = false;
  iree_status_t delivery_status = loom_serve_image_consumer_end(
      &job->consumer, result, borrowed_status, output, &delivered);
  const bool delivery_failed = !iree_status_is_ok(delivery_status);
  const loom_service_telemetry_outcome_t outcome =
      loom_serve_image_result_outcome(result, delivered, delivery_failed);
  if (outcome == LOOM_SERVICE_TELEMETRY_COMPLETED) {
    loom_service_telemetry_latency_publish_output(&service->telemetry.latency,
                                                  service->telemetry.stream,
                                                  job->id, job->arrival_time);
  }
  if (result == LOOM_SERVE_IMAGE_RESULT_GENERATION_FAILED) {
    loom_serve_image_request_end(service, job->id, job->arrival_time,
                                 &job->work, outcome, borrowed_status);
  } else if (delivery_failed) {
    loom_serve_image_diagnose(service, job->id, delivery_status);
    loom_serve_image_request_end(service, job->id, job->arrival_time,
                                 &job->work, outcome, delivery_status);
  } else {
    loom_serve_image_request_end(service, job->id, job->arrival_time,
                                 &job->work, outcome, borrowed_status);
  }
  iree_status_free(delivery_status);
  iree_status_free(job->status);
  iree_vm_buffer_release(job->prepared.bytes);
  loom_serve_image_request_deinitialize(&job->request);
  iree_allocator_free(service->host_allocator, job);
  --service->count;
}

static void loom_serve_image_job_finish(loom_serve_image_service_t* service,
                                        loom_serve_image_job_t* job,
                                        loom_serve_image_result_t result,
                                        const iree_status_t borrowed_status) {
  // Delivery may retire before a captured semantic row. Preserve a terminal
  // work-owner failure instead of misclassifying the later safe release as
  // peer cancellation merely because the receipt is already empty.
  const bool delivery_retired = !job->consumer.vtable;
  const bool terminal_service_failure =
      delivery_retired && service->telemetry.failure_code;
  if (terminal_service_failure) {
    result = LOOM_SERVE_IMAGE_RESULT_GENERATION_FAILED;
  } else if (delivery_retired && result == LOOM_SERVE_IMAGE_RESULT_COMPLETED) {
    result = LOOM_SERVE_IMAGE_RESULT_CANCELLED;
  }
  if (!iree_status_is_ok(job->status)) {
    loom_serve_image_job_finish_with_status(service, job, result, job->status);
  } else if (terminal_service_failure) {
    loom_serve_image_job_finish_with_status(service, job, result,
                                            service->failure);
  } else {
    loom_serve_image_job_finish_with_status(service, job, result,
                                            borrowed_status);
  }
}

static void loom_serve_image_clear_item_rejections(
    loom_serve_image_service_t* service) {
  if (!service->cohort.item_rejections) {
    return;
  }
  for (iree_host_size_t i = 0; i < service->cohort.count; ++i) {
    iree_status_free(service->cohort.item_rejections[i]);
    service->cohort.item_rejections[i] = iree_ok_status();
  }
}

static void loom_serve_image_finish(loom_serve_image_service_t* service,
                                    loom_serve_image_result_t result,
                                    const iree_status_t borrowed_status) {
  loom_serve_image_clear_item_rejections(service);
  for (iree_host_size_t i = service->cohort.next; i < service->cohort.count;
       ++i) {
    loom_serve_image_job_finish(service, service->cohort.jobs[i], result,
                                borrowed_status);
  }
  service->cohort.count = 0;
  service->cohort.next = 0;
  service->phase = IMAGE_PHASE_IDLE;
}

static void loom_serve_image_reject_cohort(
    loom_serve_image_service_t* service, loom_serve_image_result_t result,
    const iree_status_t borrowed_status) {
  loom_serve_image_clear_item_rejections(service);
  for (iree_host_size_t i = 0; i < service->cohort.count; ++i) {
    loom_serve_image_job_finish(service, service->cohort.jobs[i], result,
                                borrowed_status);
  }
  service->cohort.count = 0;
  service->cohort.next = 0;
  service->phase = IMAGE_PHASE_IDLE;
}

// Requeue the prepared snapshot ahead of arrivals that came while CPU work was
// live. Request-local rejection cannot invalidate another request's source
// bytes.
static void loom_serve_image_preparation_complete(
    loom_serve_image_service_t* service) {
  iree_host_size_t retained = 0;
  for (iree_host_size_t i = 0; i < service->cohort.count; ++i) {
    loom_serve_image_job_t* job = service->cohort.jobs[i];
    if (!job->consumer.vtable || service->stopping) {
      loom_serve_image_job_finish(
          service, job,
          service->telemetry.failure_code
              ? LOOM_SERVE_IMAGE_RESULT_GENERATION_FAILED
              : LOOM_SERVE_IMAGE_RESULT_CANCELLED,
          service->failure);
    } else if (!iree_status_is_ok(job->status)) {
      loom_serve_image_diagnose(service, job->id, job->status);
      loom_serve_image_job_finish(
          service, job, LOOM_SERVE_IMAGE_RESULT_REQUEST_REJECTED, job->status);
    } else {
      service->cohort.jobs[retained++] = job;
    }
  }
  memmove(service->pending + retained, service->pending,
          service->pending_count * sizeof(*service->pending));
  memcpy(service->pending, service->cohort.jobs,
         retained * sizeof(*service->pending));
  service->pending_count += retained;
  service->cohort.count = 0;
  service->cohort.next = 0;
  service->phase = IMAGE_PHASE_IDLE;
}

static void loom_serve_image_select(loom_serve_image_service_t* service) {
  uint64_t remaining = service->generator.batch_limit;
  uint64_t remaining_media = service->generator.media.max_media_bytes;
  const uint64_t tag = service->pending[0]->prepared.tag;
  const iree_time_t now = iree_time_now();
  iree_host_size_t retained = 0;
  for (iree_host_size_t i = 0; i < service->pending_count; ++i) {
    loom_serve_image_job_t* job = service->pending[i];
    if (job->prepared.bytes && job->prepared.tag == tag &&
        job->prepared.units <= remaining &&
        (!job->media_bytes || job->media_bytes <= remaining_media)) {
      remaining -= job->prepared.units;
      remaining_media -= job->media_bytes;
      const iree_host_size_t index = service->cohort.count++;
      service->cohort.jobs[index] = job;
      service->cohort.requests[index] = job->prepared;
      service->cohort.inputs[index] = &job->request;
      service->cohort.output_lengths[index] = job->output_length;
      if (!job->started) {
        job->work.queue_ns = now - job->arrival_time - job->work.prepare_ns;
        service->telemetry.totals.work.queue_ns += job->work.queue_ns;
        loom_serve_image_event(service, &LOOM_SERVICE_IMAGE_STARTED, job->id);
        job->started = true;
      }
    } else {
      service->pending[retained++] = job;
    }
  }
  service->pending_count = retained;
  loom_serve_image_schedule_cpu(service, IMAGE_PHASE_BATCHING);
}

// Device work has retired, but its complete RGBA8 result remains borrowed until
// the last surviving encoder releases it. Only one PNG/body workspace is live.
static void loom_serve_image_encode_next(loom_serve_image_service_t* service) {
  while (service->cohort.next < service->cohort.count &&
         !service->cohort.jobs[service->cohort.next]->consumer.vtable) {
    loom_serve_image_job_finish(
        service, service->cohort.jobs[service->cohort.next++],
        LOOM_SERVE_IMAGE_RESULT_COMPLETED, iree_ok_status());
  }
  if (service->cohort.next == service->cohort.count) {
    loom_serve_image_finish(service, LOOM_SERVE_IMAGE_RESULT_COMPLETED,
                            iree_ok_status());
  } else {
    const loom_serve_image_job_t* job =
        service->cohort.jobs[service->cohort.next];
    service->cpu.rgba = iree_make_const_byte_span(
        service->cohort.rgba.data + job->output_offset, job->output_length);
    service->cpu.encode = job->consumer.vtable->encode;
    loom_serve_image_schedule_cpu(service, IMAGE_PHASE_ENCODING);
  }
}

static void loom_serve_image_prepared(loom_serve_image_service_t* service,
                                      bool* progress) {
  if (service->stopping || !loom_serve_image_has_peer(service)) {
    service->generator.discard_batch(service->generator.self);
    loom_serve_image_finish(service,
                            service->telemetry.failure_code
                                ? LOOM_SERVE_IMAGE_RESULT_GENERATION_FAILED
                                : LOOM_SERVE_IMAGE_RESULT_CANCELLED,
                            service->failure);
    *progress = true;
    return;
  }
  loom_runtime_residency_admission_t admission;
  service->status =
      service->generator.try_admit(service->generator.self, &admission);
  if (iree_status_is_ok(service->status) &&
      admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_DEFERRED) {
    return;
  }
  if (iree_status_is_ok(service->status) &&
      admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY) {
    // No eligible release can satisfy admission; waiting on queued peers
    // would deadlock mutually inadmissible requests.
    service->generator.discard_batch(service->generator.self);
    iree_status_t status =
        iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                         "model parameters exceed available capacity");
    loom_serve_image_reject_cohort(
        service, LOOM_SERVE_IMAGE_RESULT_REQUEST_REJECTED, status);
    iree_status_free(status);
    *progress = true;
    return;
  } else if (iree_status_is_ok(service->status)) {
    service->status = loom_serve_image_service_submit(service);
  }
  *progress = true;
  if (!iree_status_is_ok(service->status)) {
    loom_serve_image_finish(service, LOOM_SERVE_IMAGE_RESULT_GENERATION_FAILED,
                            service->status);
  }
}

static void loom_serve_image_collect(loom_serve_image_service_t* service,
                                     bool* progress) {
  iree_slim_mutex_lock(&service->events.mutex);
  uint32_t ready = service->events.ready;
  service->events.ready = 0;
  service->status = iree_status_join(service->status, service->events.status);
  service->events.status = iree_ok_status();
  iree_status_t cpu_status = iree_ok_status();
  iree_status_t cpu_rejection = iree_ok_status();
  if (iree_any_bit_set(ready, IMAGE_EVENT_CPU)) {
    cpu_status = service->events.cpu_status;
    service->events.cpu_status = iree_ok_status();
    cpu_rejection = service->cpu.rejection;
    service->cpu.rejection = iree_ok_status();
  }
  iree_slim_mutex_unlock(&service->events.mutex);
  if (!ready) {
    return;
  }
  *progress = true;
  IREE_TRACE({
    if (iree_any_bit_set(ready, IMAGE_EVENT_DEVICE)) {
      IREE_TRACE_SECTION_LEAVE(service->device.section);
      service->device.section = 0;
    }
  });
  bool any_item_rejection = false;
  if (iree_any_bit_set(ready, IMAGE_EVENT_CPU) &&
      service->phase == IMAGE_PHASE_BATCHING && iree_status_is_ok(cpu_status) &&
      iree_status_is_ok(service->status)) {
    for (iree_host_size_t i = 0; i < service->cohort.count; ++i) {
      if (!iree_status_is_ok(service->cohort.item_rejections[i])) {
        any_item_rejection = true;
        break;
      }
    }
  }
  if (iree_any_bit_set(ready, IMAGE_EVENT_CPU)) {
    if (service->phase == IMAGE_PHASE_PREPARING ||
        service->phase == IMAGE_PHASE_BATCHING) {
      service->telemetry.totals.work.prepare_ns += service->cpu.elapsed_ns;
      if (service->phase == IMAGE_PHASE_BATCHING) {
        service->telemetry.totals.work.media_decode_ns +=
            service->cpu.media_decode_ns;
        if (!any_item_rejection) {
          for (iree_host_size_t i = 0; i < service->cohort.count; ++i) {
            service->cohort.jobs[i]->work.prepare_ns += service->cpu.elapsed_ns;
            if (service->cohort.jobs[i]->request.image_count > 0) {
              service->cohort.jobs[i]->work.media_decode_ns +=
                  service->cpu.media_decode_ns;
            }
          }
        }
      }
    } else {
      const loom_service_image_work_t* work =
          &service->cohort.jobs[service->cohort.next]->work;
      service->telemetry.totals.work.png_ns += work->png_ns;
      service->telemetry.totals.work.base64_ns += work->base64_ns;
      service->telemetry.totals.work.image_ready_ns += work->image_ready_ns;
      service->telemetry.totals.work.service_ns += work->service_ns;
      service->telemetry.totals.work.json_ns += work->json_ns;
      service->telemetry.totals.work.png_bytes += work->png_bytes;
    }
  }
  if (any_item_rejection) {
    iree_status_free(cpu_rejection);
    iree_host_size_t retained = 0;
    for (iree_host_size_t i = 0; i < service->cohort.count; ++i) {
      loom_serve_image_job_t* job = service->cohort.jobs[i];
      iree_status_t item_status = service->cohort.item_rejections[i];
      service->cohort.item_rejections[i] = iree_ok_status();
      if (!iree_status_is_ok(item_status)) {
        job->work.prepare_ns += service->cpu.elapsed_ns;
        if (job->request.image_count > 0) {
          job->work.media_decode_ns += service->cpu.media_decode_ns;
        }
        loom_serve_image_diagnose(service, job->id, item_status);
        loom_serve_image_job_finish(service, job,
                                    LOOM_SERVE_IMAGE_RESULT_REQUEST_REJECTED,
                                    item_status);
        iree_status_free(item_status);
      } else if (!job->consumer.vtable || service->stopping) {
        loom_serve_image_job_finish(
            service, job,
            service->telemetry.failure_code
                ? LOOM_SERVE_IMAGE_RESULT_GENERATION_FAILED
                : LOOM_SERVE_IMAGE_RESULT_CANCELLED,
            service->failure);
      } else {
        service->cohort.jobs[retained++] = job;
      }
    }
    memmove(service->pending + retained, service->pending,
            service->pending_count * sizeof(*service->pending));
    memcpy(service->pending, service->cohort.jobs,
           retained * sizeof(*service->pending));
    service->pending_count += retained;
    service->cohort.count = 0;
    service->cohort.next = 0;
    service->phase = IMAGE_PHASE_IDLE;
    return;
  }
  if (service->phase == IMAGE_PHASE_BATCHING && iree_status_is_ok(cpu_status) &&
      !iree_status_is_ok(cpu_rejection) && iree_status_is_ok(service->status)) {
    loom_serve_image_diagnose(service, loom_serve_image_active(service),
                              cpu_rejection);
    loom_serve_image_reject_cohort(
        service, LOOM_SERVE_IMAGE_RESULT_REQUEST_REJECTED, cpu_rejection);
    iree_status_free(cpu_rejection);
    return;
  }
  loom_serve_image_clear_item_rejections(service);
  iree_status_free(cpu_rejection);
  if (service->phase == IMAGE_PHASE_ENCODING &&
      !iree_status_is_ok(cpu_status) && iree_status_is_ok(service->status)) {
    loom_serve_image_job_t* job = service->cohort.jobs[service->cohort.next++];
    job->status = cpu_status;
    loom_serve_image_diagnose(service, job->id, job->status);
    loom_serve_image_job_finish(
        service, job, LOOM_SERVE_IMAGE_RESULT_GENERATION_FAILED, job->status);
    loom_serve_image_encode_next(service);
    return;
  }
  service->status = iree_status_join(service->status, cpu_status);
  if (!iree_status_is_ok(service->status)) {
    loom_serve_image_finish(service, LOOM_SERVE_IMAGE_RESULT_GENERATION_FAILED,
                            service->status);
    return;
  }
  if (iree_any_bit_set(ready, IMAGE_EVENT_DEVICE)) {
    const iree_duration_t execution_ns = iree_time_now() - service->phase_start;
    for (iree_host_size_t i = 0; i < service->cohort.count; ++i) {
      service->cohort.jobs[i]->work.execution_ns += execution_ns;
      if (!service->device.cancelled) {
        ++service->cohort.jobs[i]->completed_parts;
      }
    }
    service->telemetry.totals.work.execution_ns += execution_ns;
    if (!service->device.cancelled) {
      ++service->telemetry.counters.batches;
    }
    if (!service->device.complete) {
      service->phase = IMAGE_PHASE_READY;
      return;
    }
    IREE_TRACE_ZONE_BEGIN_NAMED(z_complete, "loom_serve_image_complete");
    IREE_TRACE_ZONE_APPEND_TEXT(z_complete, service->options.name.data,
                                service->options.name.size);
    IREE_TRACE_ZONE_APPEND_VALUE_I64(
        z_complete,
        loom_runtime_telemetry_stream_identity(service->telemetry.stream)
            .ordinal);
    IREE_TRACE_ZONE_APPEND_VALUE_I64(z_complete,
                                     loom_serve_image_active(service));
    service->cohort.rgba = service->generator.complete(service->generator.self);
    IREE_TRACE_ZONE_END(z_complete);
    if (service->device.cancelled) {
      loom_serve_image_finish(service, LOOM_SERVE_IMAGE_RESULT_CANCELLED,
                              iree_ok_status());
      return;
    }
    service->telemetry.totals.generated_images += service->cohort.count;
    for (iree_host_size_t i = 0; i < service->cohort.count; ++i) {
      const loom_serve_image_job_t* job = service->cohort.jobs[i];
      service->telemetry.totals.generated_pixels +=
          (uint64_t)job->request.width * job->request.height;
      loom_serve_image_event(service, &LOOM_SERVICE_IMAGE_GENERATED, job->id);
    }
    loom_serve_image_encode_next(service);
  } else if (service->phase == IMAGE_PHASE_PREPARING) {
    loom_serve_image_preparation_complete(service);
  } else if (service->phase == IMAGE_PHASE_BATCHING) {
    // The generator checked the total output extent before accepting capture.
    iree_host_size_t offset = 0;
    for (iree_host_size_t i = 0; i < service->cohort.count; ++i) {
      loom_serve_image_job_t* job = service->cohort.jobs[i];
      job->output_offset = offset;
      offset += job->output_length;
      // Capture owns the packed payload and realized media packets; release
      // request-local source and compressed media storage.
      iree_vm_buffer_release(job->prepared.bytes);
      job->prepared.bytes = NULL;
      loom_serve_image_request_release_media(&job->request);
      loom_service_image_record_prepared(service->telemetry.stream, job->id,
                                         &service->cohort.prepared);
    }
    service->phase = IMAGE_PHASE_SPECIALIZING;
    service->phase_start = iree_time_now();
  } else {
    loom_serve_image_job_finish(
        service, service->cohort.jobs[service->cohort.next++],
        LOOM_SERVE_IMAGE_RESULT_COMPLETED, iree_ok_status());
    loom_serve_image_encode_next(service);
  }
}

static void loom_serve_image_prune(loom_serve_image_service_t* service,
                                   bool* progress) {
  for (iree_host_size_t i = service->cohort.next; i < service->cohort.count;
       ++i) {
    loom_serve_image_job_t* job = service->cohort.jobs[i];
    if (job->consumer.vtable &&
        !loom_serve_image_consumer_is_open(&job->consumer)) {
      loom_serve_image_consumer_discard(&job->consumer);
      *progress = true;
    }
  }
  iree_host_size_t retained = 0;
  for (iree_host_size_t i = 0; i < service->pending_count; ++i) {
    loom_serve_image_job_t* job = service->pending[i];
    if (!loom_serve_image_consumer_is_open(&job->consumer)) {
      loom_serve_image_consumer_discard(&job->consumer);
      loom_serve_image_job_finish(
          service, job, LOOM_SERVE_IMAGE_RESULT_CANCELLED, iree_ok_status());
      *progress = true;
    } else {
      service->pending[retained++] = job;
    }
  }
  service->pending_count = retained;
}

loom_serve_image_request_options_t loom_serve_image_service_request_options(
    const loom_serve_image_service_t* service) {
  return (loom_serve_image_request_options_t){
      .model = service->options.name,
      .width = service->options.width,
      .height = service->options.height,
      .media = service->generator.media,
      .supports_v2_options = service->generator.abi_version >= 2,
      .host_allocator = service->host_allocator,
  };
}

iree_status_t loom_serve_image_service_try_accept(
    loom_serve_image_service_t* service, loom_serve_image_request_t* request,
    iree_time_t arrival_time, loom_serve_image_consumer_t* consumer,
    bool* out_accepted) {
  *out_accepted = false;
  if (service->stopping) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "image generation is stopping");
  }
  const bool auto_size =
      !request->width && !request->height && request->image_count > 0 &&
      iree_any_bit_set(service->generator.media.flags,
                       LOOM_SERVE_IMAGE_MEDIA_FLAG_SUPPORTS_AUTO_SIZE);
  if (!auto_size) {
    iree_host_size_t png_length = 0;
    IREE_RETURN_IF_ERROR(loom_serve_image_rgba8_png_size(
        request->width, request->height, &png_length));
  }
  iree_host_size_t media_bytes = 0;
  if (request->image_count > 0) {
    if (!request->media_inputs) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "image edit request missing media inputs");
    }
    const iree_host_size_t plane_count =
        (iree_host_size_t)request->image_count + (request->has_mask ? 1u : 0u);
    const loom_serve_media_image_request_t media_request = {
        .image_count = plane_count,
        .images = request->media_inputs,
        .image_stride = sizeof(*request->media_inputs),
        .metadata = {.data_length = LOOM_SERVE_IMAGE_MEDIA_METADATA_BYTES},
    };
    IREE_RETURN_IF_ERROR(
        loom_serve_media_image_request_size(&media_request, &media_bytes));
    if ((uint64_t)media_bytes > service->generator.media.max_media_bytes) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "image edit request media exceeds cohort max_media_bytes");
    }
  }
  if (service->count == service->capacity) {
    return iree_ok_status();
  }
  loom_serve_image_job_t* job = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(service->host_allocator,
                                             sizeof(*job), (void**)&job));
  *job = (loom_serve_image_job_t){
      .id = loom_serve_image_request_begin(service, arrival_time),
      .consumer = *consumer,
      .arrival_time = arrival_time,
      .request = *request,
      .output_length =
          auto_size ? 0
                    : (iree_host_size_t)request->width * request->height * 4,
      .media_bytes = media_bytes};
  *request = (loom_serve_image_request_t){0};
  *consumer = (loom_serve_image_consumer_t){0};
  service->pending[service->pending_count++] = job;
  ++service->count;
  *out_accepted = true;
  return iree_ok_status();
}

void loom_serve_image_service_decline(loom_serve_image_service_t* service,
                                      iree_time_t arrival_time,
                                      loom_serve_image_consumer_t* consumer,
                                      loom_serve_image_result_t result,
                                      const iree_status_t request_status) {
  const uint64_t request =
      loom_serve_image_request_begin(service, arrival_time);
  bool delivered = false;
  iree_status_t delivery_status = loom_serve_image_consumer_end(
      consumer, result, request_status, &service->response, &delivered);
  const bool delivery_failed = !iree_status_is_ok(delivery_status);
  const loom_service_telemetry_outcome_t outcome =
      loom_serve_image_result_outcome(result, delivered, delivery_failed);
  if (delivery_failed) {
    loom_serve_image_diagnose(service, request, delivery_status);
    loom_serve_image_request_end(service, request, arrival_time, NULL, outcome,
                                 delivery_status);
  } else {
    loom_serve_image_request_end(service, request, arrival_time, NULL, outcome,
                                 request_status);
  }
  iree_status_free(delivery_status);
}

static iree_status_t loom_serve_image_sample(
    void* self, loom_runtime_telemetry_sample_sink_t sink) {
  loom_serve_image_service_t* service = self;
  return loom_service_image_sample_totals(&service->telemetry.totals, sink);
}

static loom_service_snapshot_t loom_serve_image_snapshot(void* self) {
  const loom_serve_image_service_t* service = self;
  const iree_time_t now = iree_time_now();
  return (loom_service_snapshot_t){
      .phase = image_phases[service->phase],
      .queued_requests = service->pending_count,
      .active_requests = service->cohort.count - service->cohort.next,
      .oldest_queued_age =
          service->pending_count ? now - service->pending[0]->arrival_time : 0,
      .oldest_active_age =
          service->cohort.count
              ? now - service->cohort.jobs[service->cohort.next]->arrival_time
              : 0};
}

static bool loom_serve_image_request_at(
    void* self, iree_host_size_t index,
    loom_service_request_snapshot_t* out_snapshot) {
  const loom_serve_image_service_t* service = self;
  const loom_serve_image_job_t* job = NULL;
  const char* phase = "queued";
  if (index < service->pending_count) {
    job = service->pending[index];
  } else if (index - service->pending_count <
             service->cohort.count - service->cohort.next) {
    job = service->cohort
              .jobs[service->cohort.next + index - service->pending_count];
    phase = image_phases[service->phase];
  } else {
    return false;
  }
  *out_snapshot = (loom_service_request_snapshot_t){
      .id = job->id,
      .phase = phase,
      .arrival_time = job->arrival_time,
      .counters = {.requests = 1, .batches = job->completed_parts}};
  return true;
}

// Heartbeat work is a scheduler turn, woken by an asynchronous timer. These
// phases describe ownership, not individual completed device dispatches.
static void loom_serve_image_heartbeat(loom_serve_image_service_t* service) {
  const loom_service_snapshot_t state = loom_serve_image_snapshot(service);
  loom_runtime_telemetry_record_t record = {
      .time_ns = iree_time_now(),
      .request = loom_serve_image_active(service),
      .event = &LOOM_SERVICE_TELEMETRY_SNAPSHOT};
  loom_service_telemetry_snapshot_record_t telemetry_payload = {
      .counters = service->telemetry.counters,
      .queued = state.queued_requests,
      .active = state.active_requests};
  memcpy(telemetry_payload.phase, state.phase, strlen(state.phase));
  memcpy(record.data.words, &telemetry_payload, sizeof(telemetry_payload));
  loom_runtime_telemetry_stream_append(service->telemetry.stream, &record);
  loom_service_image_record_totals(service->telemetry.stream,
                                   &service->telemetry.totals);
  loom_serve_image_record_weights(service, record.time_ns);
}

static void loom_serve_image_stop(loom_serve_image_service_t* service) {
  service->stopping = true;
  if (service->telemetry.stream) {
    loom_serve_image_event(service, &LOOM_SERVICE_IMAGE_SHUTDOWN,
                           loom_serve_image_active(service));
  }
  const loom_serve_image_result_t result =
      service->telemetry.failure_code
          ? LOOM_SERVE_IMAGE_RESULT_GENERATION_FAILED
          : LOOM_SERVE_IMAGE_RESULT_CANCELLED;
  for (iree_host_size_t i = 0; i < service->pending_count; ++i) {
    loom_serve_image_job_finish(service, service->pending[i], result,
                                service->failure);
  }
  service->pending_count = 0;
  for (iree_host_size_t i = service->cohort.next; i < service->cohort.count;
       ++i) {
    loom_serve_image_job_t* job = service->cohort.jobs[i];
    bool delivered = false;
    iree_status_t delivery_status =
        loom_serve_image_consumer_end(&job->consumer, result, service->failure,
                                      &service->response, &delivered);
    if (!iree_status_is_ok(delivery_status)) {
      loom_serve_image_diagnose(service, job->id, delivery_status);
    }
    iree_status_free(delivery_status);
  }
}

static void loom_serve_image_set_observer(
    void* self, loom_runtime_wake_callback_t observer) {
  loom_serve_image_service_t* service = self;
  iree_slim_mutex_lock(&service->events.mutex);
  service->events.observer = observer;
  iree_slim_mutex_unlock(&service->events.mutex);
  loom_runtime_timer_set_observer(&service->timer, observer);
  loom_service_execution_reconfiguration_set_observer(service->reconfiguration,
                                                      observer);
  service->generator.set_observer(service->generator.self, observer);
}

static bool loom_serve_image_has_requests(void* self) {
  const loom_serve_image_service_t* service = self;
  return service->pending_count ||
         service->cohort.count != service->cohort.next;
}

static bool loom_serve_image_is_active(void* self) {
  const loom_serve_image_service_t* service = self;
  return service->phase == IMAGE_PHASE_PREPARING ||
         service->phase == IMAGE_PHASE_BATCHING ||
         service->phase == IMAGE_PHASE_SPECIALIZING ||
         service->phase == IMAGE_PHASE_READY ||
         service->phase == IMAGE_PHASE_GENERATING ||
         service->phase == IMAGE_PHASE_ENCODING;
}

static bool loom_serve_image_is_pending(void* self) {
  loom_serve_image_service_t* service = self;
  return loom_serve_image_is_active(service) ||
         (service->generator.is_pending &&
          service->generator.is_pending(service->generator.self)) ||
         loom_service_execution_reconfiguration_pending(
             service->reconfiguration) ||
         loom_runtime_timer_is_pending(&service->timer);
}

static iree_status_t loom_serve_image_advance(
    void* self, loom_runtime_service_flags_t flags, bool* out_progress) {
  loom_serve_image_service_t* service = self;
  *out_progress = false;
  if (!service->stopping &&
      iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
    loom_serve_image_stop(service);
    *out_progress = true;
  }
  loom_serve_image_prune(service, out_progress);
  loom_serve_image_collect(service, out_progress);
  if (service->generator.query_status) {
    service->status = iree_status_join(
        service->status,
        service->generator.query_status(service->generator.self));
  }
  *out_progress |= loom_service_execution_reconfiguration_advance(
      service->reconfiguration,
      iree_status_is_ok(service->status) &&
          (service->phase == IMAGE_PHASE_IDLE ||
           service->phase == IMAGE_PHASE_WAITING),
      service->stopping || !iree_status_is_ok(service->status));
  if (!service->stopping && !iree_status_is_ok(service->status)) {
    service->telemetry.failure_code = iree_status_code(service->status);
    service->failure = iree_status_clone(service->status);
    loom_serve_image_stop(service);
    *out_progress = true;
  }
  if (service->phase == IMAGE_PHASE_SPECIALIZING) {
    const bool cancel =
        service->stopping || !loom_serve_image_has_peer(service);
    loom_service_specialization_result_t result;
    const loom_service_specialization_flags_t specialization_flags =
        cancel ? LOOM_SERVICE_SPECIALIZATION_FLAG_CANCEL
               : LOOM_SERVICE_SPECIALIZATION_FLAG_NONE;
    iree_status_t status = service->generator.advance_batch(
        service->generator.self, specialization_flags, &result);
    if (!iree_status_is_ok(status)) {
      service->generator.discard_batch(service->generator.self);
      loom_serve_image_diagnose(service, loom_serve_image_active(service),
                                status);
      service->status = iree_status_join(service->status, status);
      loom_serve_image_finish(
          service, LOOM_SERVE_IMAGE_RESULT_GENERATION_FAILED, service->status);
      *out_progress = true;
    } else if (!iree_status_is_ok(result.rejection)) {
      service->generator.discard_batch(service->generator.self);
      loom_serve_image_diagnose(service, loom_serve_image_active(service),
                                result.rejection);
      loom_serve_image_reject_cohort(
          service, LOOM_SERVE_IMAGE_RESULT_GENERATION_REJECTED,
          result.rejection);
      iree_status_free(result.rejection);
      *out_progress = true;
    } else if (result.complete) {
      if (cancel) {
        service->generator.discard_batch(service->generator.self);
        loom_serve_image_finish(service, LOOM_SERVE_IMAGE_RESULT_CANCELLED,
                                iree_ok_status());
      } else {
        const iree_time_t now = iree_time_now();
        const iree_duration_t specialization_ns = now - service->phase_start;
        for (iree_host_size_t i = 0; i < service->cohort.count; ++i) {
          service->cohort.jobs[i]->work.specialization_ns = specialization_ns;
        }
        service->telemetry.totals.work.specialization_ns += specialization_ns;
        service->phase = IMAGE_PHASE_WAITING;
        service->phase_start = now;
      }
      *out_progress = true;
    }
  }
  if (service->phase == IMAGE_PHASE_WAITING) {
    loom_serve_image_prepared(service, out_progress);
  } else if (service->phase == IMAGE_PHASE_READY) {
    service->status = loom_serve_image_service_submit(service);
    *out_progress = true;
    if (!iree_status_is_ok(service->status)) {
      loom_serve_image_finish(
          service, LOOM_SERVE_IMAGE_RESULT_GENERATION_FAILED, service->status);
    }
  }
  if (!service->stopping && iree_status_is_ok(service->status) &&
      service->phase == IMAGE_PHASE_IDLE && service->pending_count) {
    if (service->pending[0]->prepared.bytes) {
      loom_serve_image_select(service);
    } else {
      memcpy(service->cohort.jobs, service->pending,
             service->pending_count * sizeof(*service->cohort.jobs));
      service->cohort.count = service->pending_count;
      service->pending_count = 0;
      loom_serve_image_schedule_cpu(service, IMAGE_PHASE_PREPARING);
    }
    *out_progress = true;
  }
  bool timer_progress = false;
  bool tick = false;
  service->status = iree_status_join(
      service->status,
      loom_runtime_timer_advance(&service->timer,
                                 service->stopping && !service->cohort.count,
                                 true, &timer_progress, &tick));
  *out_progress |= timer_progress;
  if (tick) {
    loom_serve_image_heartbeat(service);
  }
  if (!service->stopping && !iree_status_is_ok(service->status)) {
    service->telemetry.failure_code = iree_status_code(service->status);
    service->failure = iree_status_clone(service->status);
    loom_serve_image_stop(service);
    *out_progress = true;
  }
  iree_status_t status = service->status;
  service->status = iree_ok_status();
  if (!iree_status_is_ok(status)) {
    service->telemetry.failure_code = iree_status_code(status);
    if (iree_status_is_ok(service->failure)) {
      service->failure = iree_status_clone(status);
    }
    loom_serve_image_diagnose(service, loom_serve_image_active(service),
                              status);
  }
  return status;
}

loom_serve_service_t loom_serve_image_service_interface(
    loom_serve_image_service_t* service) {
  static const loom_runtime_service_vtable_t vtable = {
      .set_observer = loom_serve_image_set_observer,
      .has_requests = loom_serve_image_has_requests,
      .is_pending = loom_serve_image_is_pending,
      .is_active = loom_serve_image_is_active,
      .advance = loom_serve_image_advance,
  };
  static const iree_string_view_t text_only_modalities[] = {IREE_SVL("text")};
  static const iree_string_view_t image_edit_modalities[] = {IREE_SVL("text"),
                                                             IREE_SVL("image")};
  static const iree_string_view_t output_modalities[] = {IREE_SVL("image")};
  const loom_serve_media_image_codec_t* const* codecs = NULL;
  const loom_serve_image_media_capabilities_t media = service->generator.media;
  const bool image_edit =
      media.max_images > 0 && loom_serve_media_image_codecs(&codecs) > 0;
  const loom_serve_image_edit_capabilities_t edit_capabilities =
      image_edit
          ? (loom_serve_image_edit_capabilities_t){
                .max_images = media.max_images,
                .mask = iree_any_bit_set(
                    media.flags, LOOM_SERVE_IMAGE_MEDIA_FLAG_ACCEPTS_MASK),
                .auto_size = iree_any_bit_set(
                    media.flags,
                    LOOM_SERVE_IMAGE_MEDIA_FLAG_SUPPORTS_AUTO_SIZE),
                .max_width = media.limits.width,
                .max_height = media.limits.height,
                .max_pixels = media.limits.pixels,
                .max_compressed_bytes = media.limits.compressed_bytes,
                .max_media_bytes = media.max_media_bytes,
            }
          : (loom_serve_image_edit_capabilities_t){0};
  return (loom_serve_service_t){
      .name = service->options.name,
      .runtime = {.self = service, .vtable = &vtable},
      .tokenizer = service->generator.tokenizer,
      .kind = LOOM_SERVICE_KIND_IMAGE,
      .capabilities = {.input_modalities =
                           {image_edit ? IREE_ARRAYSIZE(image_edit_modalities)
                                       : IREE_ARRAYSIZE(text_only_modalities),
                            image_edit ? image_edit_modalities
                                       : text_only_modalities},
                       .output_modalities = {IREE_ARRAYSIZE(output_modalities),
                                             output_modalities},
                       .image_edit = edit_capabilities},
      .snapshot = loom_serve_image_snapshot,
      .inspection = {.request_at = loom_serve_image_request_at},
      .reconfiguration = loom_service_execution_reconfiguration_interface(
          service->reconfiguration),
      .telemetry = {.stream = service->telemetry.stream,
                    .counters = &service->telemetry.counters,
                    .latency = &service->telemetry.latency,
                    .sample = loom_serve_image_sample}};
}

void loom_serve_image_service_free(loom_serve_image_service_t* service) {
  if (!service) {
    return;
  }
  IREE_ASSERT(!loom_serve_image_is_pending(service));
  const iree_allocator_t host_allocator = service->host_allocator;
  if (!service->stopping) {
    loom_serve_image_stop(service);
  }
  if (service->phase == IMAGE_PHASE_WAITING) {
    service->generator.discard_batch(service->generator.self);
    loom_serve_image_finish(service,
                            service->telemetry.failure_code
                                ? LOOM_SERVE_IMAGE_RESULT_GENERATION_FAILED
                                : LOOM_SERVE_IMAGE_RESULT_CANCELLED,
                            service->failure);
  }
  loom_service_execution_reconfiguration_free(service->reconfiguration);
  service->generator.set_observer(service->generator.self,
                                  (loom_runtime_wake_callback_t){0});
  loom_runtime_timer_deinitialize(&service->timer);
  iree_status_free(service->cpu.rejection);
  iree_string_builder_deinitialize(&service->cpu.response);
  iree_string_builder_deinitialize(&service->response);
  iree_allocator_free(host_allocator, service->pending);
  iree_allocator_free(host_allocator, service->cohort.jobs);
  iree_allocator_free(host_allocator, service->cohort.requests);
  iree_allocator_free(host_allocator, service->cohort.inputs);
  if (service->cohort.item_rejections) {
    for (iree_host_size_t i = 0; i < service->capacity; ++i) {
      iree_status_free(service->cohort.item_rejections[i]);
    }
    iree_allocator_free(host_allocator, service->cohort.item_rejections);
  }
  iree_allocator_free(host_allocator, service->cohort.output_lengths);
  iree_slim_mutex_deinitialize(&service->events.mutex);
  if (service->telemetry.stream) {
    loom_serve_image_heartbeat(service);
  }
  if (service->telemetry.owns_stream) {
    loom_runtime_telemetry_stream_free(service->telemetry.stream);
  }
  iree_status_free(service->failure);
  iree_allocator_free_aligned(host_allocator, service);
}

iree_status_t loom_serve_image_service_allocate(
    loom_runtime_host_t* host, loom_serve_image_generator_t generator,
    const loom_serve_image_service_options_t* options,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_image_service_t** out_service) {
  *out_service = NULL;
  if (!generator.try_admit || !generator.batch_limit || !generator.prepare ||
      !generator.prepare_batch || !generator.set_observer ||
      !generator.advance_batch || !generator.discard_batch ||
      !generator.submit || !generator.complete || !options->width ||
      !options->height || !options->name.size || !options->pending_capacity ||
      options->heartbeat_interval < 0 ||
      options->pending_capacity >=
          IREE_HOST_SIZE_MAX / sizeof(loom_service_prepared_request_t)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "image service requires a generator, geometry, "
                            "name and queue capacity");
  }
  loom_serve_image_service_t* service = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_aligned(
      host_allocator, sizeof(*service),
      iree_alignof(loom_serve_image_service_t), 0, (void**)&service));
  service->host_allocator = host_allocator;
  service->generator = generator;
  service->options = *options;
  service->capacity = options->pending_capacity + 1;
  service->telemetry.stream = stream;
  service->executor = loom_runtime_host_executor(host);
  iree_slim_mutex_initialize(&service->events.mutex);
  loom_runtime_timer_initialize(&service->timer);
  iree_string_builder_initialize(host_allocator, &service->response);
  iree_string_builder_initialize(host_allocator, &service->cpu.response);
  iree_status_t status = iree_allocator_malloc_array(
      host_allocator, service->capacity, sizeof(*service->pending),
      (void**)&service->pending);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, service->capacity,
                                         sizeof(*service->cohort.jobs),
                                         (void**)&service->cohort.jobs);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, service->capacity,
                                         sizeof(*service->cohort.requests),
                                         (void**)&service->cohort.requests);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, service->capacity,
                                         sizeof(*service->cohort.inputs),
                                         (void**)&service->cohort.inputs);
  }
  if (iree_status_is_ok(status)) {
    status =
        iree_allocator_malloc_array(host_allocator, service->capacity,
                                    sizeof(*service->cohort.item_rejections),
                                    (void**)&service->cohort.item_rejections);
    if (iree_status_is_ok(status)) {
      for (iree_host_size_t i = 0; i < service->capacity; ++i) {
        service->cohort.item_rejections[i] = iree_ok_status();
      }
    }
  }
  if (iree_status_is_ok(status)) {
    status =
        iree_allocator_malloc_array(host_allocator, service->capacity,
                                    sizeof(*service->cohort.output_lengths),
                                    (void**)&service->cohort.output_lengths);
  }
  if (iree_status_is_ok(status)) {
    status = loom_service_execution_reconfiguration_allocate(
        generator.execution_update, options->variant_capacity, host_allocator,
        &service->reconfiguration);
  }
  if (iree_status_is_ok(status) && !stream) {
    status = loom_runtime_telemetry_stream_allocate(128, host_allocator,
                                                    &service->telemetry.stream);
    service->telemetry.owns_stream = iree_status_is_ok(status);
  }
  if (iree_status_is_ok(status)) {
    if (stream) {
      loom_serve_image_heartbeat(service);
    } else {
      loom_serve_image_event(service, &LOOM_SERVICE_TELEMETRY_STREAM_BEGIN, 0);
    }
    status = iree_async_proactor_pool_get(loom_runtime_host_proactor_pool(host),
                                          0, &service->proactor);
  }
  if (iree_status_is_ok(status)) {
    loom_runtime_timer_configure(&service->timer, service->proactor,
                                 options->heartbeat_interval);
    *out_service = service;
  } else {
    loom_serve_image_service_free(service);
  }
  return status;
}
