// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/service.h"

#include <string.h>

#include "iree/async/operations/semaphore.h"
#include "iree/base/threading/mutex.h"
#include "loom/runtime/host/timer.h"
#include "loom/runtime/parameter/telemetry.h"
#include "loom/serve/service/endpoint.h"
#include "loom/serve/service/speech/checkpoint.h"
#include "loom/serve/service/speech/http.h"
#include "loom/serve/service/speech/stream.h"
#include "loom/serve/service/speech/voice_http.h"
#include "loom/serve/service/speech/voice_registry.h"
#include "loom/service/kind.h"
#include "loom/service/outcome.h"
#include "loom/service/telemetry/heartbeat.h"
#include "loom/service/telemetry/latency.h"
#include "loom/service/telemetry/lifecycle.h"
#include "loom/service/telemetry/record.h"
#include "loom/service/telemetry/tracing.h"

typedef struct loom_serve_speech_job_t {
  // Monotonic request identity within this registration.
  uint64_t id;
  // Receipt time retained across queueing, execution and retirement.
  iree_time_t arrival_time;
  // Selects the upload or synthesis ownership below.
  bool uploading;
  // Whether an individual preparation refusal explains this input.
  bool has_explanation;
  union {
    // An enrollment retains its registration until publication or cancellation.
    loom_serve_speech_voice_t* enrollment;
    // Synthesis keeps every selected registration through final retirement.
    loom_serve_speech_voice_captures_t voices;
  };
  union {
    // Owned synthesis input retained through CPU preparation.
    loom_serve_speech_request_t request;
    // Owned original recording retained through upload preparation.
    loom_serve_speech_voice_request_t upload;
  };

  // Completed model units, independently of waveform block count.
  uint64_t completed_parts;
  // Owned submission error from a waveform block, retained through release.
  iree_status_t publication_failure;
  // Completed synthesis work and host observations; uploads leave this zero.
  loom_serve_speech_request_statistics_t statistics;
} loom_serve_speech_job_t;

typedef struct loom_serve_speech_pending_t {
  // Output owner retained until rejection, cancellation, or source retirement.
  loom_serve_speech_consumer_t* consumer;
  // Owned queued request, moved into a resident row without copying strings.
  loom_serve_speech_job_t job;
} loom_serve_speech_pending_t;

typedef enum loom_serve_speech_row_phase_e {
  SPEECH_ROW_EMPTY = 0,
  SPEECH_ROW_QUEUED,
  SPEECH_ROW_WAITING,
  SPEECH_ROW_READY,
  SPEECH_ROW_EXECUTING,
  SPEECH_ROW_DELIVERING,
  SPEECH_ROW_COMPLETE,
  SPEECH_ROW_FINISHING,
} loom_serve_speech_row_phase_t;

static const char* const speech_row_phases[] = {
    "idle",       "queued",     "waiting",  "ready",
    "generating", "delivering", "complete", "finishing"};

typedef struct loom_serve_speech_row_t {
  // Stable resident row, independent of selected batch ordinal.
  iree_host_size_t index;
  // Request lifecycle; shared CPU/device work separately owns borrower cuts.
  loom_serve_speech_row_phase_t phase;
  // Immutable receipt and owned decoded request retained through preparation.
  loom_serve_speech_job_t job;
  // Independent output owner, retained through all accepted CPU borrowers.
  loom_serve_speech_consumer_t* consumer;
  // Owner has withdrawn publication; accepted work still retains this row.
  bool cancelled;
  // Explicit source handle, transferred to model teardown on terminal failure.
  void* invocation;
  // CPU-published EOF for the current encoded block.
  bool last_block;
  // Frames in the encoded block, published only after its CPU borrower joins.
  iree_host_size_t frame_count;
  // Start of residency admission after request preparation retires.
  iree_time_t admission_start;
  // Last owner observation of a ready row's output-credit classification.
  iree_time_t ready_start;
  // The ready interval beginning at ready_start lacks consumer credit.
  bool output_blocked;
  // Whether release_start owns a live final source-release interval.
  bool release_started;
  // First owner entry into final source/model-state release.
  iree_time_t release_start;
  // Request-local source/output error retained through asynchronous release.
  // A CPU writer is joined before the owner reads this status.
  iree_status_t status;
  // Work result published with the CPU loan.
  loom_service_work_result_t work;
} loom_serve_speech_row_t;

typedef enum loom_serve_speech_phase_e {
  SPEECH_PHASE_IDLE = 0,
  SPEECH_PHASE_PREPARING,
  SPEECH_PHASE_RESERVING,
  SPEECH_PHASE_PREPARING_BATCH,
  SPEECH_PHASE_BACKING_BATCH,
  SPEECH_PHASE_GENERATING,
  SPEECH_PHASE_ENCODING,
  SPEECH_PHASE_RELEASING,
} loom_serve_speech_phase_t;

static const char* const speech_phases[] = {
    "idle",          "preparing",  "reserving", "preparing_batch",
    "backing_batch", "generating", "encoding",  "releasing"};

enum { SPEECH_EVENT_CPU = 1u << 0, SPEECH_EVENT_DEVICE = 1u << 1 };

struct loom_serve_speech_service_t {
  // Allocator owning queued requests and per-row bounded output storage.
  iree_allocator_t host_allocator;
  // Borrowed source model, outliving every accepted operation.
  loom_serve_speech_generator_t generator;
  // Copied policy; deployment name remains borrowed.
  loom_serve_speech_service_options_t options;
  // Shared host executor for finite source CPU and waveform encoding tasks.
  iree_task_executor_t* executor;
  // Shared host proactor for device waits and observation timers.
  iree_async_proactor_t* proactor;
  // One model CPU/device operation. IDLE has no service borrower; terminal
  // device failure leaves actual retirement with the model owner.
  loom_serve_speech_phase_t phase;
  // Stops new work while accepted CPU/device borrowers retire.
  bool stopping;
  // Start of the shared CPU or device phase currently in flight.
  iree_time_t phase_start;
  // Owned failure accumulated on this turn and transferred to the router.
  iree_status_t status;
  // Terminal failure retained for request results on subsequent draining turns.
  iree_status_t failure;
  // Voice names are independent of the number of live numerical rows.
  loom_serve_speech_voice_registry_t voices;
  // Stable source-capacity slots, independent of output consumer ownership.
  loom_serve_speech_row_t* rows;
  // Occupied host slots, including queued and unadmitted requests.
  iree_host_size_t occupied_count;
  // At most one prepared admission waiter, retaining FIFO position on pressure.
  loom_serve_speech_row_t* admission;
  // Request retained through asynchronous row-backing release readiness.
  loom_serve_speech_row_t* retiring;
  // Next ready row considered first when selecting compatible numerical work.
  iree_host_size_t cursor;
  // Admission gets at most one turn between batches when work is ready.
  bool admit_next;
  // Completion publication, joined before the service can be destroyed.
  struct {
    // Serializes final callback accesses with collection and observer removal.
    iree_slim_mutex_t mutex;
    // Nonblocking owner wake installed before asynchronous submission.
    loom_runtime_wake_callback_t observer;
    // Completed CPU/device operations awaiting owner consumption.
    uint32_t ready;
    // Joined device outcomes awaiting consumption.
    iree_status_t status;
    // CPU outcome kept separate to classify source input rejection.
    iree_status_t cpu_status;
  } events;
  // One finite task, never blocked on device work, IO, or send credit.
  struct {
    // Intrusive task storage, reused only after its release callback.
    iree_task_process_t process;
    // Immutable operation selector while the task is live.
    loom_serve_speech_phase_t phase;
  } cpu;
  // Candidate snapshot becomes the original selected numerical cohort.
  struct {
    // CPU task compacts candidates to selected members before publishing.
    loom_serve_speech_row_t** rows;
    // Selected source arguments, retained through the batch's completion.
    void** invocations;
    // Candidate/selected count; only the CPU task mutates while it is live.
    iree_host_size_t count;
  } batch;
  // One accepted ALL wait, including admission uploads and batch retirement.
  struct {
    // Wait storage retained through its final callback.
    iree_async_semaphore_wait_operation_t operation;
    // Last accepted frontier; an idle cut has successfully consumed it.
    loom_runtime_execution_frontier_t frontier;
    // Toll-free semaphore handles for the proactor API.
    iree_async_semaphore_t* semaphores[2];
    // Accepted numerical batch through readiness; zero for admission/release.
    IREE_TRACE(iree_section_id_t section;)
  } device;
  // Periodic observation and its independently retired cancellation receipt.
  loom_runtime_timer_t timer;
  // Bounded host-only FIFO, excluding requests assigned to resident slots.
  loom_serve_speech_pending_t* pending;
  // Occupied queue entries in arrival order.
  iree_host_size_t pending_count;
  // Owner-only counters and bounded immutable observation history.
  loom_service_telemetry_t telemetry;
};

static void loom_serve_speech_job_release_input(loom_serve_speech_job_t* job) {
  if (job->uploading) {
    loom_serve_speech_voice_request_deinitialize(&job->upload);
  } else {
    loom_serve_speech_request_deinitialize(&job->request);
  }
}

static void loom_serve_speech_job_deinitialize(
    loom_serve_speech_service_t* service, loom_serve_speech_job_t* job) {
  if (job->uploading) {
    loom_serve_speech_voice_registry_release(&service->voices, job->enrollment);
    job->enrollment = NULL;
  } else {
    loom_serve_speech_voice_registry_release_all(&service->voices,
                                                 &job->voices);
  }
  loom_serve_speech_job_release_input(job);
}

iree_status_t loom_serve_speech_service_remove_voice(
    loom_serve_speech_service_t* service, iree_string_view_t id) {
  return loom_serve_speech_voice_registry_remove(&service->voices, id);
}

static void loom_serve_speech_record_weights(
    loom_serve_speech_service_t* service, iree_time_t time_ns) {
  if (service->telemetry.stream && service->generator.parameter_activity) {
    const loom_runtime_parameter_activity_t activity =
        service->generator.parameter_activity(service->generator.self);
    loom_runtime_parameter_record_activity(service->telemetry.stream, time_ns,
                                           &activity);
  }
}

static void loom_serve_speech_settle(loom_serve_speech_service_t* service,
                                     loom_serve_speech_job_t* job,
                                     loom_service_work_result_t work,
                                     const iree_status_t work_status,
                                     iree_string_view_t reason, bool delivered,
                                     iree_status_t delivery_status) {
  if (!iree_status_is_ok(delivery_status)) {
    loom_service_telemetry_error(
        &service->telemetry, job->id,
        reason.size ? reason : IREE_SV("response delivery failed"),
        iree_status_code(delivery_status));
  }
  // A failed block send closed the consumer before model release. Preserve
  // that delivery error independently of any work or cleanup failure.
  if (!iree_status_is_ok(job->publication_failure)) {
    delivery_status =
        iree_status_join(job->publication_failure, delivery_status);
    job->publication_failure = iree_ok_status();
  }
  const loom_service_request_result_t request_result =
      loom_service_request_result(work, work_status, delivered,
                                  delivery_status);
  const loom_service_telemetry_completion_t completion = {
      .request = job->id,
      .arrival_time = job->arrival_time,
      .outcome = request_result.outcome};
  const iree_time_t now = loom_service_telemetry_request_end(
      &service->telemetry, &completion,
      iree_status_code(request_result.primary_status));
  loom_serve_speech_record_weights(service, now);
  if (loom_service_request_has_diagnostic(work, work_status,
                                          request_result.delivery)) {
    loom_service_request_report(
        service->options.diagnostic_sink, service->options.name,
        service->telemetry.stream, job->id, work, reason, work_status,
        request_result.delivery, delivery_status);
  }
  iree_status_free(delivery_status);
}

static void loom_serve_speech_consumer_end(
    loom_serve_speech_service_t* service, loom_serve_speech_job_t* job,
    loom_serve_speech_consumer_t* consumer, loom_service_work_result_t work,
    const loom_serve_speech_request_statistics_t* statistics,
    const iree_status_t status) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, service->options.name.data,
                              service->options.name.size);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, job->id);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, work);
  const iree_string_view_t explanation =
      work == LOOM_SERVICE_WORK_DECLINED
          ? loom_service_input_explanation(status, job->has_explanation)
          : iree_string_view_empty();
  bool delivered = false;
  iree_status_t delivery_status = consumer->vtable->end(
      consumer, work, statistics, status, explanation, &delivered);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, delivered);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, iree_status_code(delivery_status));
  IREE_TRACE_ZONE_END(z0);
  loom_serve_speech_settle(service, job, work, status, iree_string_view_empty(),
                           delivered, delivery_status);
}

// Before admission, the HTTP owner still holds the claim. The reply can
// itself fail or lose its recipient, independently of the refusal.
static void loom_serve_speech_reject(loom_serve_speech_service_t* service,
                                     loom_serve_http_claim_t* claim,
                                     loom_serve_speech_job_t* job,
                                     loom_service_work_result_t work,
                                     loom_serve_http_status_t response_status,
                                     iree_string_view_t message,
                                     const iree_status_t status) {
  bool delivered = false;
  iree_status_t delivery_status = loom_serve_speech_http_reject(
      claim, response_status, iree_status_code(status), message,
      service->host_allocator, &delivered);
  // A fixed preflight refusal has no status of its own. Keep its public
  // reason if the response fails. Parsed diagnostics were recorded separately.
  const iree_string_view_t reason =
      iree_status_is_ok(status) ? message : iree_string_view_empty();
  loom_serve_speech_settle(service, job, work, status, reason, delivered,
                           delivery_status);
}

static void loom_serve_speech_decline(loom_serve_speech_service_t* service,
                                      loom_serve_http_claim_t* claim,
                                      loom_serve_speech_job_t* job,
                                      loom_serve_http_status_t response_status,
                                      iree_string_view_t message) {
  loom_serve_speech_reject(service, claim, job, LOOM_SERVICE_WORK_DECLINED,
                           response_status, message, iree_ok_status());
}

// The worker borrows one immutable selection. Existing generators see the
// same prepared speaker pointer and fixed enrollment slot as before.
static iree_status_t loom_serve_speech_prepare_row(
    const loom_serve_speech_generator_t* generator,
    loom_serve_speech_row_t* row, loom_service_input_rejection_t* rejection) {
  if (row->job.uploading) {
    loom_serve_speech_voice_t* enrollment = row->job.enrollment;
    const loom_serve_speech_voice_request_t* upload = &row->job.upload;
    const iree_string_view_t transcript =
        iree_string_builder_view(&upload->transcript);
    if (upload->return_take && !generator->portable_takes) {
      rejection->has_explanation = true;
      rejection->status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                           "this speech model does not support portable takes");
      return iree_ok_status();
    }
    if (generator->prepare_recording) {
      return generator->prepare_recording(
          generator->self, row->index, enrollment->ordinal, &upload->audio,
          transcript, upload->return_take, &row->invocation,
          &enrollment->prepared, rejection);
    }
    if (transcript.size) {
      rejection->has_explanation = true;
      rejection->status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                           "voice transcripts require speech ABI 3");
      return iree_ok_status();
    }
    return generator->prepare_voice(
        generator->self, row->index, enrollment->ordinal, &upload->audio,
        &row->invocation, &enrollment->prepared, rejection);
  }
  if (generator->prepare_selection) {
    return generator->prepare_selection(generator->self, row->index,
                                        &row->job.request, &row->job.voices,
                                        &row->invocation, rejection);
  }
  return generator->prepare(
      generator->self, row->index, &row->job.request,
      loom_serve_speech_voice_captures_at(&row->job.voices, 0),
      &row->invocation, rejection);
}

static iree_status_t loom_serve_speech_cpu_run(
    iree_task_process_t* process, const iree_task_worker_context_t* context,
    iree_task_process_drain_result_t* result) {
  loom_serve_speech_service_t* service = process->user_data;
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, service->options.name.data,
                              service->options.name.size);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, speech_phases[service->cpu.phase]);
  IREE_TRACE(loom_service_telemetry_trace(&service->telemetry, z0));
  result->completed = true;
  result->did_work = true;
  if (service->cpu.phase == SPEECH_PHASE_PREPARING) {
    loom_serve_speech_row_t* row = service->admission;
    IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, row->job.id);
    const iree_time_t prepare_start = iree_time_now();
    loom_service_input_rejection_t rejection = {0};
    const iree_status_t status =
        loom_serve_speech_prepare_row(&service->generator, row, &rejection);
    if (iree_status_is_ok(status)) {
      row->status = rejection.status;
      if (!iree_status_is_ok(rejection.status)) {
        row->job.has_explanation = rejection.has_explanation;
        row->work = LOOM_SERVICE_WORK_DECLINED;
      }
    } else {
      iree_status_free(rejection.status);
    }
    row->job.statistics.prepare_ns += iree_time_now() - prepare_start;
    IREE_RETURN_AND_END_ZONE(z0, status);
  }
  if (service->cpu.phase == SPEECH_PHASE_PREPARING_BATCH) {
    uint64_t tag = 0;
    uint64_t remaining = service->generator.batch_units;
    iree_host_size_t selected = 0;
    iree_status_t status = iree_ok_status();
    for (iree_host_size_t i = 0;
         i < service->batch.count && iree_status_is_ok(status); ++i) {
      loom_serve_speech_row_t* row = service->batch.rows[i];
      loom_serve_speech_work_t work;
      status = service->generator.prepare_work(service->generator.self,
                                               row->invocation, &work);
      if (iree_status_is_ok(status)) {
        if (!selected) {
          tag = work.tag;
        }
        if (work.tag == tag && work.units <= remaining) {
          remaining -= work.units;
          service->batch.rows[selected] = row;
          service->batch.invocations[selected++] = row->invocation;
        }
      }
    }
    service->batch.count = selected;
    if (iree_status_is_ok(status)) {
      status = service->generator.prepare_batch(
          service->generator.self, selected, service->batch.invocations);
    }
    IREE_RETURN_AND_END_ZONE(z0, status);
  }
  for (iree_host_size_t i = 0; i < service->batch.count; ++i) {
    loom_serve_speech_row_t* row = service->batch.rows[i];
    loom_serve_speech_block_t block;
    const iree_time_t collect_start = iree_time_now();
    row->status =
        service->generator.collect(service->generator.self, i, &block);
    row->job.statistics.collect_ns += iree_time_now() - collect_start;
    if (iree_status_is_ok(row->status)) {
      const iree_time_t output_prepare_start = iree_time_now();
      row->status = row->consumer->vtable->encode(row->consumer, &block);
      row->job.statistics.output_prepare_ns +=
          iree_time_now() - output_prepare_start;
      row->last_block = block.complete;
      row->frame_count = block.frame_count;
    }
    if (!iree_status_is_ok(row->status)) {
      row->work = LOOM_SERVICE_WORK_FAILED;
    }
  }
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void loom_serve_speech_cpu_completed(iree_task_process_t* process,
                                            iree_status_t status) {
  loom_serve_speech_service_t* service = process->user_data;
  iree_slim_mutex_lock(&service->events.mutex);
  service->events.cpu_status = status;
  iree_slim_mutex_unlock(&service->events.mutex);
}

static void loom_serve_speech_cpu_released(iree_task_process_t* process) {
  loom_serve_speech_service_t* service = process->user_data;
  iree_slim_mutex_lock(&service->events.mutex);
  service->events.ready |= SPEECH_EVENT_CPU;
  service->events.observer.wake(service->events.observer.user_data);
  iree_slim_mutex_unlock(&service->events.mutex);
}

static void loom_serve_speech_schedule_cpu(loom_serve_speech_service_t* service,
                                           loom_serve_speech_phase_t phase) {
  service->phase = phase;
  service->phase_start = iree_time_now();
  service->cpu.phase = phase;
  iree_task_process_initialize(loom_serve_speech_cpu_run, 0, 1,
                               &service->cpu.process);
  service->cpu.process.user_data = service;
  service->cpu.process.completion_fn = loom_serve_speech_cpu_completed;
  service->cpu.process.release_fn = loom_serve_speech_cpu_released;
  iree_task_executor_schedule_process(service->executor, &service->cpu.process);
}

static void loom_serve_speech_set_ready(loom_serve_speech_row_t* row,
                                        iree_time_t now) {
  row->phase = SPEECH_ROW_READY;
  row->ready_start = now;
  row->output_blocked = !row->consumer->vtable->can_write(row->consumer);
}

// Attributes a ready interval using the credit state last observed by the
// serialized owner, then publishes the current state for the next interval.
static bool loom_serve_speech_observe_ready(loom_serve_speech_row_t* row,
                                            iree_time_t now) {
  const bool can_write = row->consumer->vtable->can_write(row->consumer);
  const uint64_t duration_ns = now - row->ready_start;
  if (row->output_blocked) {
    row->job.statistics.output_pressure_ns += duration_ns;
  } else {
    row->job.statistics.batch_queue_ns += duration_ns;
  }
  row->ready_start = now;
  row->output_blocked = !can_write;
  return can_write;
}

static void loom_serve_speech_start(loom_serve_speech_service_t* service,
                                    loom_serve_speech_row_t* row) {
  const iree_time_t now = iree_time_now();
  row->job.statistics.queue_ns += now - row->job.arrival_time;
  row->phase = SPEECH_ROW_WAITING;
  service->admission = row;
  service->admit_next = false;
  loom_serve_speech_schedule_cpu(service, SPEECH_PHASE_PREPARING);
}

static void loom_serve_speech_device_completed(
    void* user_data, iree_async_operation_t* operation, iree_status_t status,
    iree_async_completion_flags_t flags) {
  loom_serve_speech_service_t* service = user_data;
  iree_slim_mutex_lock(&service->events.mutex);
  service->events.status = iree_status_join(service->events.status, status);
  service->events.ready |= SPEECH_EVENT_DEVICE;
  service->events.observer.wake(service->events.observer.user_data);
  iree_slim_mutex_unlock(&service->events.mutex);
}

static iree_status_t loom_serve_speech_wait(
    loom_serve_speech_service_t* service, loom_serve_speech_phase_t phase) {
  const iree_time_t phase_start = iree_time_now();
  iree_async_semaphore_wait_operation_t* wait = &service->device.operation;
  memset(wait, 0, sizeof(*wait));
  iree_async_operation_initialize(&wait->base,
                                  IREE_ASYNC_OPERATION_TYPE_SEMAPHORE_WAIT,
                                  IREE_ASYNC_OPERATION_FLAG_NONE,
                                  loom_serve_speech_device_completed, service);
  for (iree_host_size_t i = 0; i < 2; ++i) {
    service->device.semaphores[i] =
        (iree_async_semaphore_t*)service->device.frontier.semaphores[i];
  }
  wait->semaphores = service->device.semaphores;
  wait->values = service->device.frontier.values;
  wait->count = 2;
  wait->mode = IREE_ASYNC_WAIT_MODE_ALL;
  IREE_RETURN_IF_ERROR(
      iree_async_proactor_submit_one(service->proactor, &wait->base));
  service->phase = phase;
  service->phase_start = phase_start;
  IREE_TRACE({
    if (phase == SPEECH_PHASE_GENERATING) {
      service->device.section = loom_service_trace_section_enter(
          LOOM_SERVICE_TRACE_SECTION_EXECUTE, service->options.name);
    }
  });
  return iree_ok_status();
}

static void loom_serve_speech_batch_event(
    loom_serve_speech_service_t* service,
    const loom_runtime_telemetry_event_t* event, uint64_t id) {
  if (!service->telemetry.stream) {
    return;
  }
  loom_runtime_telemetry_record_t record = {.time_ns = iree_time_now(),
                                            .event = event};
  loom_service_telemetry_batch_record_t telemetry_payload = {
      .id = id, .requests = service->batch.count};
  memcpy(record.data.words, &telemetry_payload, sizeof(telemetry_payload));
  loom_runtime_telemetry_stream_append(service->telemetry.stream, &record);
}

// The caller has either released source ownership at a retired cut, or left
// every accepted handle with terminal model teardown.
static void loom_serve_speech_finish(loom_serve_speech_service_t* service,
                                     loom_serve_speech_row_t* row,
                                     loom_service_work_result_t work,
                                     const iree_status_t status) {
  if (row->job.uploading && work == LOOM_SERVICE_WORK_COMPLETED) {
    row->job.enrollment->ready = true;
  }
  const loom_serve_speech_request_statistics_t* statistics =
      work == LOOM_SERVICE_WORK_COMPLETED && !row->job.uploading
          ? &row->job.statistics
          : NULL;
  loom_serve_speech_consumer_end(service, &row->job, row->consumer, work,
                                 statistics, status);
  row->consumer = NULL;
  row->cancelled = false;
  iree_status_free(row->status);
  row->status = iree_ok_status();
  row->work = LOOM_SERVICE_WORK_COMPLETED;
  loom_serve_speech_job_deinitialize(service, &row->job);
  memset(&row->job, 0, sizeof(row->job));
  row->invocation = NULL;
  row->phase = SPEECH_ROW_EMPTY;
  row->last_block = false;
  row->frame_count = 0;
  row->admission_start = 0;
  row->ready_start = 0;
  row->output_blocked = false;
  row->release_started = false;
  row->release_start = 0;
  if (service->admission == row) {
    service->admission = NULL;
  }
  --service->occupied_count;
}

// Returns false while the model still owns asynchronous row release. The
// existing wait retains the request independently of its connection lifetime.
static bool loom_serve_speech_release(loom_serve_speech_service_t* service,
                                      loom_serve_speech_row_t* row) {
  if (!row->release_started) {
    row->release_started = true;
    row->release_start = iree_time_now();
  }
  bool complete = false;
  service->status =
      service->generator.release(service->generator.self, row->invocation,
                                 &complete, &service->device.frontier);
  if (iree_status_is_ok(service->status) && !complete) {
    service->retiring = row;
    service->status = loom_serve_speech_wait(service, SPEECH_PHASE_RELEASING);
    if (iree_status_is_ok(service->status)) {
      return false;
    }
    service->retiring = NULL;
  }
  if (iree_status_is_ok(service->status) && complete) {
    const iree_time_t now = iree_time_now();
    row->job.statistics.release_ns += now - row->release_start;
    row->job.statistics.service_ns = now - row->job.arrival_time;
    row->invocation = NULL;
    row->phase = SPEECH_ROW_FINISHING;
  }
  return true;
}

// Whole-arena roots can be borrowed by another row's accepted batch. All
// source releases therefore happen at a retired model cut, even for peers
// whose final encoded output was delivered while that batch was running.
static void loom_serve_speech_release_finished(
    loom_serve_speech_service_t* service, bool* progress) {
  for (iree_host_size_t i = 0;
       service->rows && i < service->generator.request_capacity &&
       service->phase == SPEECH_PHASE_IDLE;
       ++i) {
    loom_serve_speech_row_t* row = &service->rows[i];
    if (row->phase == SPEECH_ROW_EMPTY) {
      continue;
    }
    const bool open =
        !service->stopping && row->consumer->vtable->is_open(row->consumer);
    if (row->phase != SPEECH_ROW_FINISHING) {
      if (open && row->phase != SPEECH_ROW_COMPLETE) {
        continue;
      }
      if (iree_status_is_ok(service->failure) &&
          iree_status_is_ok(service->status)) {
        if (row->phase == SPEECH_ROW_WAITING) {
          service->generator.discard(service->generator.self, row->invocation);
        } else if (row->phase != SPEECH_ROW_QUEUED) {
          *progress = true;
          if (!loom_serve_speech_release(service, row)) {
            continue;
          }
        }
      }
    }
    // Only successful metadata delivery can wait on final credit. A failed
    // block still owes source release, even when its consumer is gone.
    if (row->work == LOOM_SERVICE_WORK_FAILED) {
      // At an idle cut, a started release that did not reach FINISHING
      // failed on this row. Preserve its cleanup error behind the original
      // block failure. Other rows' model failures stay with the service.
      if (row->release_started && row->phase != SPEECH_ROW_FINISHING) {
        row->status =
            iree_status_join(row->status, iree_status_clone(service->status));
      }
      loom_serve_speech_finish(service, row, row->work, row->status);
    } else if (!iree_status_is_ok(service->status) ||
               !iree_status_is_ok(service->failure)) {
      loom_serve_speech_finish(service, row, LOOM_SERVICE_WORK_FAILED,
                               iree_status_is_ok(service->status)
                                   ? service->failure
                                   : service->status);
    } else if (!open) {
      loom_serve_speech_finish(service, row, LOOM_SERVICE_WORK_CANCELLED,
                               iree_ok_status());
    } else if (!row->consumer->vtable->can_end(row->consumer)) {
      continue;
    } else {
      loom_serve_speech_finish(service, row, LOOM_SERVICE_WORK_COMPLETED,
                               iree_ok_status());
    }
    *progress = true;
  }
}

static bool loom_serve_speech_has_resident(
    const loom_serve_speech_service_t* service) {
  for (iree_host_size_t i = 0;
       service->rows && i < service->generator.request_capacity; ++i) {
    if (service->rows[i].phase >= SPEECH_ROW_READY &&
        service->rows[i].phase <= SPEECH_ROW_COMPLETE) {
      return true;
    }
  }
  return false;
}

static void loom_serve_speech_prepared(loom_serve_speech_service_t* service,
                                       bool* progress) {
  loom_serve_speech_row_t* row = service->admission;
  loom_runtime_residency_admission_t admission;
  const loom_runtime_execution_frontier_t previous = service->device.frontier;
  loom_runtime_execution_frontier_t frontier;
  service->status = service->generator.try_admit(
      service->generator.self, row->invocation, &admission, &frontier);
  if (iree_status_is_ok(service->status) &&
      admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_DEFERRED) {
    return;
  }
  if (iree_status_is_ok(service->status) &&
      admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
    // An unchanged, successfully consumed frontier needs no new wait.
    const bool complete = previous.semaphores[0] == frontier.semaphores[0] &&
                          previous.semaphores[1] == frontier.semaphores[1] &&
                          previous.values[0] == frontier.values[0] &&
                          previous.values[1] == frontier.values[1];
    if (!complete) {
      service->device.frontier = frontier;
      service->status = loom_serve_speech_wait(service, SPEECH_PHASE_RESERVING);
    } else {
      service->generator.complete_admit(service->generator.self,
                                        row->invocation);
      const iree_time_t now = iree_time_now();
      row->job.statistics.admission_ns += now - row->admission_start;
      loom_serve_speech_set_ready(row, now);
      service->admission = NULL;
    }
  }
  if (iree_status_is_ok(service->status) &&
      admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY) {
    if (loom_serve_speech_has_resident(service)) {
      return;
    }
    service->generator.discard(service->generator.self, row->invocation);
    iree_status_t status = iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "model parameters and request state exceed available capacity");
    loom_service_telemetry_error(&service->telemetry, row->job.id,
                                 IREE_SV("speech capacity exceeded"),
                                 iree_status_code(status));
    row->job.has_explanation = true;
    loom_serve_speech_finish(service, row, LOOM_SERVICE_WORK_DECLINED, status);
    iree_status_free(status);
  }
  *progress = true;
}

// A prepared cohort owns no submission yet. A pending map in another
// service wakes the router when it retires. A capacity denial can be split
// without touching numerical cursors or the live device directory.
static void loom_serve_speech_submit_prepared(
    loom_serve_speech_service_t* service, bool* progress) {
  bool cancelled = service->stopping;
  for (iree_host_size_t i = 0; i < service->batch.count; ++i) {
    const loom_serve_speech_row_t* row = service->batch.rows[i];
    cancelled |=
        row->cancelled || !row->consumer->vtable->is_open(row->consumer);
  }
  if (cancelled) {
    service->generator.release_batch(service->generator.self);
    service->batch.count = 0;
    service->phase = SPEECH_PHASE_IDLE;
    *progress = true;
    return;
  }
  loom_runtime_memory_admission_t admission =
      LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE;
  loom_runtime_execution_frontier_t frontier;
  const iree_time_t submit_start = iree_time_now();
  if (service->generator.try_grow) {
    service->status =
        service->generator.try_grow(service->generator.self, &admission);
  }
  if (iree_status_is_ok(service->status) &&
      admission == LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE) {
    service->status =
        service->generator.submit(service->generator.self, &frontier);
  }
  const uint64_t submit_ns = iree_time_now() - submit_start;
  for (iree_host_size_t i = 0; i < service->batch.count; ++i) {
    service->batch.rows[i]->job.statistics.submit_ns += submit_ns;
  }
  if (!iree_status_is_ok(service->status)) {
    service->phase = SPEECH_PHASE_IDLE;
    return;
  }
  if (admission == LOOM_RUNTIME_MEMORY_ADMISSION_DEFERRED) {
    return;
  }
  *progress = true;
  if (admission == LOOM_RUNTIME_MEMORY_ADMISSION_CAPACITY) {
    service->generator.release_batch(service->generator.self);
    if (service->batch.count > 1) {
      service->batch.count = (service->batch.count + 1) / 2;
      loom_serve_speech_schedule_cpu(service, SPEECH_PHASE_PREPARING_BATCH);
    } else {
      loom_serve_speech_row_t* row = service->batch.rows[0];
      row->status = iree_make_status(
          IREE_STATUS_RESOURCE_EXHAUSTED,
          "available device memory cannot hold the next speech step");
      row->work = LOOM_SERVICE_WORK_FAILED;
      loom_service_telemetry_error(&service->telemetry, row->job.id,
                                   IREE_SV("speech capacity exceeded"),
                                   iree_status_code(row->status));
      row->phase = SPEECH_ROW_COMPLETE;
      service->batch.count = 0;
      service->phase = SPEECH_PHASE_IDLE;
    }
    return;
  }
  for (iree_host_size_t i = 0; i < service->batch.count; ++i) {
    service->batch.rows[i]->phase = SPEECH_ROW_EXECUTING;
  }
  service->cursor =
      (service->batch.rows[0]->index + 1) % service->generator.request_capacity;
  service->device.frontier = frontier;
  loom_serve_speech_batch_event(service, &LOOM_SERVICE_TELEMETRY_BATCH_SUBMIT,
                                service->telemetry.counters.batches + 1);
  service->status = loom_serve_speech_wait(service, SPEECH_PHASE_GENERATING);
}

static void loom_serve_speech_collect(loom_serve_speech_service_t* service,
                                      bool* progress) {
  iree_slim_mutex_lock(&service->events.mutex);
  const uint32_t ready = service->events.ready;
  service->events.ready = 0;
  service->status = iree_status_join(service->status, service->events.status);
  service->events.status = iree_ok_status();
  iree_status_t cpu_status = iree_ok_status();
  if (iree_any_bit_set(ready, SPEECH_EVENT_CPU)) {
    cpu_status = service->events.cpu_status;
    service->events.cpu_status = iree_ok_status();
  }
  iree_slim_mutex_unlock(&service->events.mutex);
  if (!ready) {
    return;
  }
  *progress = true;
  const loom_serve_speech_phase_t phase = service->phase;
  service->phase = SPEECH_PHASE_IDLE;
  IREE_TRACE_SECTION_LEAVE(service->device.section);
  IREE_TRACE(service->device.section = 0);
  if (phase == SPEECH_PHASE_PREPARING && iree_status_is_ok(cpu_status) &&
      service->admission->work == LOOM_SERVICE_WORK_DECLINED &&
      iree_status_is_ok(service->status)) {
    loom_serve_speech_row_t* row = service->admission;
    loom_service_telemetry_error(&service->telemetry, row->job.id,
                                 IREE_SV("request preparation declined"),
                                 iree_status_code(row->status));
    loom_serve_speech_finish(service, row, row->work, row->status);
    return;
  }
  service->status = iree_status_join(service->status, cpu_status);
  if (!iree_status_is_ok(service->status)) {
    service->retiring = NULL;
    return;
  }
  if (phase == SPEECH_PHASE_PREPARING) {
    // Uploads and ordered selections own all bytes that survive the call.
    // Single-voice generators can still borrow request text until retirement.
    if (service->admission->job.uploading ||
        service->generator.prepare_selection) {
      loom_serve_speech_job_release_input(&service->admission->job);
    }
    service->admission->admission_start = iree_time_now();
  }
  if (phase == SPEECH_PHASE_RELEASING) {
    loom_serve_speech_row_t* row = service->retiring;
    service->retiring = NULL;
    // A synchronous result joins the same retirement pass as the initial
    // release. An asynchronous continuation establishes the next wait.
    loom_serve_speech_release(service, row);
  } else if (phase == SPEECH_PHASE_RESERVING) {
    loom_serve_speech_row_t* row = service->admission;
    service->generator.complete_admit(service->generator.self, row->invocation);
    const iree_time_t now = iree_time_now();
    row->job.statistics.admission_ns += now - row->admission_start;
    loom_serve_speech_set_ready(row, now);
    service->admission = NULL;
  } else if (phase == SPEECH_PHASE_GENERATING) {
    const iree_time_t now = iree_time_now();
    const uint64_t completion_wait_ns = now - service->phase_start;
    const uint64_t batch_size = service->batch.count;
    ++service->telemetry.counters.batches;
    for (iree_host_size_t i = 0; i < service->batch.count; ++i) {
      loom_serve_speech_job_t* job = &service->batch.rows[i]->job;
      ++job->completed_parts;
      ++job->statistics.batch_count;
      job->statistics.batch_size_sum += batch_size;
      if (!job->statistics.batch_size_min ||
          batch_size < job->statistics.batch_size_min) {
        job->statistics.batch_size_min = batch_size;
      }
      if (batch_size > job->statistics.batch_size_max) {
        job->statistics.batch_size_max = batch_size;
      }
      job->statistics.completion_wait_ns += completion_wait_ns;
    }
    loom_serve_speech_batch_event(service, &LOOM_SERVICE_TELEMETRY_BATCH_END,
                                  service->telemetry.counters.batches);
    loom_serve_speech_schedule_cpu(service, SPEECH_PHASE_ENCODING);
  } else if (phase == SPEECH_PHASE_PREPARING_BATCH) {
    const uint64_t prepare_ns = iree_time_now() - service->phase_start;
    for (iree_host_size_t i = 0; i < service->batch.count; ++i) {
      service->batch.rows[i]->job.statistics.batch_prepare_ns += prepare_ns;
    }
    service->phase = SPEECH_PHASE_BACKING_BATCH;
  } else if (phase == SPEECH_PHASE_ENCODING) {
    service->generator.release_batch(service->generator.self);
    for (iree_host_size_t i = 0; i < service->batch.count; ++i) {
      loom_serve_speech_row_t* row = service->batch.rows[i];
      if (row->work == LOOM_SERVICE_WORK_FAILED) {
        loom_service_telemetry_error(&service->telemetry, row->job.id,
                                     IREE_SV("speech encoding failed"),
                                     iree_status_code(row->status));
        row->phase = SPEECH_ROW_COMPLETE;
      } else {
        row->phase = SPEECH_ROW_DELIVERING;
      }
    }
    service->batch.count = 0;
    service->admit_next = true;
  }
}

static iree_status_t loom_serve_speech_consumer_publish(
    loom_serve_speech_service_t* service, loom_serve_speech_row_t* row,
    loom_service_publication_t* out_result) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, service->options.name.data,
                              service->options.name.size);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, row->job.id);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, row->frame_count);
  iree_status_t status =
      row->consumer->vtable->publish(row->consumer, out_result);
  IREE_TRACE_ZONE_APPEND_TEXT(
      z0, iree_status_is_ok(status)
              ? loom_service_publication_name(*out_result)
              : iree_status_code_string(iree_status_code(status)));
  IREE_RETURN_AND_END_ZONE(z0, status);
}

// Publication only touches consumers whose finite encoding borrower has joined.
// A consumer owns its copied output independently of source feedback lifetime.
static void loom_serve_speech_deliver(loom_serve_speech_service_t* service,
                                      bool* progress) {
  for (iree_host_size_t i = 0; i < service->generator.request_capacity &&
                               iree_status_is_ok(service->status);
       ++i) {
    loom_serve_speech_row_t* row = &service->rows[i];
    if (row->phase != SPEECH_ROW_DELIVERING || row->cancelled ||
        service->stopping) {
      continue;
    }
    loom_service_publication_t publication;
    iree_status_t status =
        loom_serve_speech_consumer_publish(service, row, &publication);
    if (!iree_status_is_ok(status)) {
      loom_service_telemetry_error(&service->telemetry, row->job.id,
                                   IREE_SV("response publication failed"),
                                   iree_status_code(status));
      row->job.publication_failure = status;
      row->consumer->vtable->cancel(row->consumer);
      row->cancelled = true;
      *progress = true;
    } else if (publication == LOOM_SERVICE_PUBLICATION_CLOSED) {
      // Interest may close after the turn's initial prune but during
      // authoritative publication. Retire it here without counting the block
      // or making the row eligible for another source step.
      row->consumer->vtable->cancel(row->consumer);
      row->cancelled = true;
      *progress = true;
    } else if (publication != LOOM_SERVICE_PUBLICATION_BLOCKED) {
      const iree_time_t now = iree_time_now();
      if (row->frame_count) {
        ++row->job.statistics.output_block_count;
        row->job.statistics.output_frames += row->frame_count;
      }
      if (row->frame_count && !row->job.statistics.has_first_audio) {
        loom_service_telemetry_latency_publish_output(
            &service->telemetry.latency, service->telemetry.stream, row->job.id,
            row->job.arrival_time);
        row->job.statistics.has_first_audio = true;
        row->job.statistics.first_audio_ns = now - row->job.arrival_time;
      }
      if (row->last_block) {
        row->job.statistics.audio_complete_ns = now - row->job.arrival_time;
        row->phase = SPEECH_ROW_COMPLETE;
      } else {
        loom_serve_speech_set_ready(row, now);
      }
      *progress = true;
    }
  }
}

static void loom_serve_speech_prune(loom_serve_speech_service_t* service,
                                    bool* progress) {
  for (iree_host_size_t i = 0; i < service->generator.request_capacity; ++i) {
    loom_serve_speech_row_t* row = &service->rows[i];
    if (row->phase != SPEECH_ROW_EMPTY && !row->cancelled &&
        !row->consumer->vtable->is_open(row->consumer)) {
      row->consumer->vtable->cancel(row->consumer);
      row->cancelled = true;
      *progress = true;
    }
  }
  iree_host_size_t retained = 0;
  for (iree_host_size_t i = 0; i < service->pending_count; ++i) {
    loom_serve_speech_pending_t pending = service->pending[i];
    if (!pending.consumer->vtable->is_open(pending.consumer)) {
      loom_serve_speech_consumer_end(service, &pending.job, pending.consumer,
                                     LOOM_SERVICE_WORK_CANCELLED, NULL,
                                     iree_ok_status());
      loom_serve_speech_job_deinitialize(service, &pending.job);
      *progress = true;
    } else {
      service->pending[retained++] = pending;
    }
  }
  service->pending_count = retained;
}

static loom_serve_speech_row_t* loom_serve_speech_free_row(
    loom_serve_speech_service_t* service) {
  for (iree_host_size_t i = 0; i < service->generator.request_capacity; ++i) {
    if (service->rows[i].phase == SPEECH_ROW_EMPTY) {
      return &service->rows[i];
    }
  }
  return NULL;
}

static void loom_serve_speech_assign(
    loom_serve_speech_service_t* service, loom_serve_speech_row_t* row,
    const loom_serve_speech_pending_t* pending) {
  row->consumer = pending->consumer;
  row->job = pending->job;
  row->phase = SPEECH_ROW_QUEUED;
  ++service->occupied_count;
}

// Moving a host-only queued receipt borrows no model state. Existing CPU tasks
// hold stable rows, never pointers into this compact FIFO.
static void loom_serve_speech_fill_rows(loom_serve_speech_service_t* service) {
  loom_serve_speech_row_t* row = NULL;
  while (service->pending_count &&
         (row = loom_serve_speech_free_row(service)) != NULL) {
    loom_serve_speech_assign(service, row, &service->pending[0]);
    --service->pending_count;
    memmove(service->pending, service->pending + 1,
            service->pending_count * sizeof(*service->pending));
  }
}

// Older requests take idle rows first. Only this owner admits work, so
// the row or pending slot remains available until enqueue or rejection.
static bool loom_serve_speech_can_admit(loom_serve_speech_service_t* service,
                                        loom_serve_speech_row_t** out_row) {
  loom_serve_speech_fill_rows(service);
  *out_row = loom_serve_speech_free_row(service);
  return *out_row || service->pending_count < service->options.pending_capacity;
}

static void loom_serve_speech_enqueue(loom_serve_speech_service_t* service,
                                      loom_serve_speech_row_t* row,
                                      loom_serve_speech_pending_t* pending) {
  if (!pending->job.uploading) {
    pending->job.statistics.sample_rate = service->generator.format.sample_rate;
    pending->job.statistics.channels = service->generator.format.channels;
  }
  if (row) {
    loom_serve_speech_assign(service, row, pending);
  } else {
    service->pending[service->pending_count++] = *pending;
  }
}

static iree_status_t loom_serve_speech_validate_request(
    const loom_serve_speech_service_t* service,
    const loom_serve_speech_request_t* request) {
  if (!service->generator.prepare_selection &&
      loom_serve_speech_voice_count(request) > 1) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "this speech model accepts one voice per request; received %zu",
        loom_serve_speech_voice_count(request));
  }
  if (!service->generator.portable_takes &&
      (request->return_take || iree_string_builder_size(&request->references) ||
       iree_string_builder_size(&request->history))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "this speech model does not support portable takes");
  }
  return iree_ok_status();
}

iree_status_t loom_serve_speech_service_try_open(
    loom_serve_speech_service_t* service, loom_serve_speech_request_t* request,
    loom_serve_speech_stream_t** out_stream) {
  *out_stream = NULL;
  if (service->stopping) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "speech service is stopping");
  }
  IREE_RETURN_IF_ERROR(loom_serve_speech_validate_request(service, request));
  loom_serve_speech_row_t* row = NULL;
  if (!loom_serve_speech_can_admit(service, &row)) {
    return iree_ok_status();
  }
  loom_serve_speech_pending_t pending = {0};
  IREE_RETURN_IF_ERROR(loom_serve_speech_voice_registry_capture_all(
      &service->voices, request, &pending.job.voices));
  const iree_status_t status = loom_serve_speech_stream_allocate_profile(
      service->generator.format, service->generator.block_capacity,
      request->profile.native_pcm, service->host_allocator, out_stream,
      &pending.consumer);
  if (!iree_status_is_ok(status)) {
    loom_serve_speech_job_deinitialize(service, &pending.job);
    return status;
  }
  pending.job.arrival_time = iree_time_now();
  pending.job.request = *request;
  *request = (loom_serve_speech_request_t){0};
  pending.job.id = loom_service_telemetry_request_begin(
      &service->telemetry, pending.job.arrival_time);
  loom_serve_speech_enqueue(service, row, &pending);
  return iree_ok_status();
}

iree_status_t loom_serve_speech_service_try_upload_voice(
    loom_serve_speech_service_t* service,
    loom_serve_speech_voice_request_t* request,
    loom_serve_speech_voice_upload_t** out_upload) {
  *out_upload = NULL;
  if (service->stopping) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "speech service is stopping");
  }
  loom_serve_speech_row_t* row = NULL;
  if (!loom_serve_speech_can_admit(service, &row)) {
    return iree_ok_status();
  }
  loom_serve_speech_pending_t pending = {.job = {.uploading = true}};
  IREE_RETURN_IF_ERROR(loom_serve_speech_voice_registry_reserve(
      &service->voices, iree_string_builder_view(&request->id),
      &pending.job.enrollment));
  if (!pending.job.enrollment) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "all voice slots are occupied; remove an unused voice");
  }
  const iree_status_t status = loom_serve_speech_voice_upload_allocate(
      service->host_allocator, out_upload, &pending.consumer);
  if (!iree_status_is_ok(status)) {
    loom_serve_speech_job_deinitialize(service, &pending.job);
    return status;
  }
  pending.job.arrival_time = iree_time_now();
  pending.job.upload = *request;
  *request = (loom_serve_speech_voice_request_t){0};
  pending.job.id = loom_service_telemetry_request_begin(
      &service->telemetry, pending.job.arrival_time);
  loom_serve_speech_enqueue(service, row, &pending);
  return iree_ok_status();
}

// Parsing and catalog lookups report invalid selections to the frontend.
// A local storage failure may use the same wire response as a full queue.
static void loom_serve_speech_admission_error(
    loom_serve_speech_service_t* service, loom_serve_http_claim_t* claim,
    loom_serve_speech_job_t* job, loom_service_work_result_t work,
    iree_status_t status) {
  loom_serve_http_status_t response_status = LOOM_SERVE_HTTP_STATUS_BAD_REQUEST;
  switch (iree_status_code(status)) {
    case IREE_STATUS_INVALID_ARGUMENT:
    case IREE_STATUS_OUT_OF_RANGE:
      break;
    case IREE_STATUS_NOT_FOUND:
      response_status = LOOM_SERVE_HTTP_STATUS_NOT_FOUND;
      break;
    case IREE_STATUS_ALREADY_EXISTS:
      response_status = LOOM_SERVE_HTTP_STATUS_CONFLICT;
      break;
    case IREE_STATUS_UNIMPLEMENTED:
      response_status = LOOM_SERVE_HTTP_STATUS_NOT_IMPLEMENTED;
      break;
    default:
      response_status = iree_status_is_resource_exhausted(status)
                            ? LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE
                            : LOOM_SERVE_HTTP_STATUS_INTERNAL_SERVER_ERROR;
      break;
  }
  loom_service_telemetry_error(&service->telemetry, job->id,
                               IREE_SV("speech admission failed"),
                               iree_status_code(status));
  const iree_string_view_t message = work == LOOM_SERVICE_WORK_DECLINED
                                         ? iree_status_message(status)
                                         : iree_string_view_empty();
  loom_serve_speech_reject(service, claim, job, work, response_status, message,
                           status);
  iree_status_free(status);
}

static void loom_serve_speech_accept_voice(
    loom_serve_speech_service_t* service, loom_serve_http_claim_t* claim,
    const loom_serve_http_request_t* request,
    loom_serve_speech_pending_t* pending, bool removing) {
  iree_status_t status = iree_ok_status();
  if (removing) {
    iree_string_builder_t id;
    iree_string_builder_initialize(service->host_allocator, &id);
    loom_service_preparation_result_t parsed =
        loom_serve_speech_voice_http_remove_parse(request,
                                                  service->options.name, &id);
    if (parsed.work != LOOM_SERVICE_WORK_COMPLETED) {
      iree_string_builder_deinitialize(&id);
      loom_serve_speech_admission_error(service, claim, &pending->job,
                                        parsed.work, parsed.status);
      return;
    }
    status = loom_serve_speech_service_remove_voice(
        service, iree_string_builder_view(&id));
    if (iree_status_is_ok(status)) {
      status = loom_serve_speech_http_voice_consumer_allocate(
          claim, iree_string_builder_view(&id), service->host_allocator,
          &pending->consumer);
    }
    iree_string_builder_deinitialize(&id);
    if (iree_status_is_ok(status)) {
      loom_serve_speech_consumer_end(service, &pending->job, pending->consumer,
                                     LOOM_SERVICE_WORK_COMPLETED, NULL, status);
      return;
    }
  } else {
    pending->job.uploading = true;
    status = loom_serve_speech_voice_http_parse(request, service->options.name,
                                                service->host_allocator,
                                                &pending->job.upload);
    loom_serve_speech_row_t* row = NULL;
    if (iree_status_is_ok(status) &&
        !loom_serve_speech_can_admit(service, &row)) {
      loom_serve_speech_job_deinitialize(service, &pending->job);
      loom_serve_speech_decline(service, claim, &pending->job,
                                LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
                                IREE_SV("speech admission queue is full"));
      return;
    }
    if (iree_status_is_ok(status)) {
      status = loom_serve_speech_voice_registry_reserve(
          &service->voices, iree_string_builder_view(&pending->job.upload.id),
          &pending->job.enrollment);
      if (iree_status_is_ok(status) && !pending->job.enrollment) {
        loom_serve_speech_job_deinitialize(service, &pending->job);
        loom_serve_speech_decline(
            service, claim, &pending->job,
            LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
            IREE_SV("all voice slots are occupied; remove an unused voice"));
        return;
      }
    }
    if (iree_status_is_ok(status)) {
      status = loom_serve_speech_http_voice_consumer_allocate(
          claim, iree_string_builder_view(&pending->job.upload.id),
          service->host_allocator, &pending->consumer);
    }
    if (iree_status_is_ok(status)) {
      loom_serve_speech_enqueue(service, row, pending);
      iree_status_free(status);
      return;
    }
    loom_serve_speech_job_deinitialize(service, &pending->job);
  }
  // Multipart validation and catalog selection are the only remaining
  // rejection points. Slot and response allocation failures are local.
  const bool declined = iree_status_is_invalid_argument(status) ||
                        iree_status_is_out_of_range(status) ||
                        iree_status_is_not_found(status) ||
                        iree_status_is_already_exists(status) ||
                        iree_status_is_unimplemented(status);
  loom_serve_speech_admission_error(
      service, claim, &pending->job,
      declined ? LOOM_SERVICE_WORK_DECLINED : LOOM_SERVICE_WORK_FAILED, status);
}

static void loom_serve_speech_accept(void* self, loom_serve_http_claim_t* claim,
                                     loom_runtime_service_flags_t flags) {
  loom_serve_speech_service_t* service = self;
  const loom_serve_http_request_t* request =
      loom_serve_http_claim_request(claim);
  loom_serve_speech_pending_t pending = {
      .job = {.arrival_time = iree_time_now()}};
  pending.job.id = loom_service_telemetry_request_begin(
      &service->telemetry, pending.job.arrival_time);
  if (service->stopping ||
      iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
    loom_serve_speech_decline(service, claim, &pending.job,
                              LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
                              IREE_SV("speech service is stopping"));
    return;
  }
  const bool post = iree_string_view_equal(request->method, IREE_SV("POST"));
  const bool remove_voice =
      iree_string_view_equal(request->path, IREE_SV("/v1/audio/voices/remove"));
  if (post &&
      (remove_voice ||
       iree_string_view_equal(request->path, IREE_SV("/v1/audio/voices")))) {
    loom_serve_speech_accept_voice(service, claim, request, &pending,
                                   remove_voice);
    return;
  }
  if (!post ||
      !iree_string_view_equal(request->path, IREE_SV("/v1/audio/speech"))) {
    loom_serve_speech_decline(service, claim, &pending.job,
                              LOOM_SERVE_HTTP_STATUS_NOT_FOUND,
                              IREE_SV("unknown speech endpoint"));
    return;
  }
  if (!iree_string_view_equal_case(loom_serve_http_request_media_type(request),
                                   IREE_SV("application/json"))) {
    loom_serve_speech_decline(service, claim, &pending.job,
                              LOOM_SERVE_HTTP_STATUS_UNSUPPORTED_MEDIA_TYPE,
                              IREE_SV("Content-Type must be application/json"));
    return;
  }
  loom_service_preparation_result_t parsed =
      loom_serve_speech_request_initialize(
          loom_serve_http_request_body_text(request), service->options.name,
          service->host_allocator, &pending.job.request);
  if (parsed.work != LOOM_SERVICE_WORK_COMPLETED) {
    loom_serve_speech_admission_error(service, claim, &pending.job, parsed.work,
                                      parsed.status);
    return;
  }
  iree_status_t status =
      loom_serve_speech_validate_request(service, &pending.job.request);
  if (iree_status_is_ok(status)) {
    status = loom_serve_speech_voice_registry_capture_all(
        &service->voices, &pending.job.request, &pending.job.voices);
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_speech_job_deinitialize(service, &pending.job);
    const bool declined = iree_status_is_invalid_argument(status) ||
                          iree_status_is_not_found(status);
    loom_serve_speech_admission_error(
        service, claim, &pending.job,
        declined ? LOOM_SERVICE_WORK_DECLINED : LOOM_SERVICE_WORK_FAILED,
        status);
    return;
  }
  loom_serve_speech_row_t* row = NULL;
  if (!loom_serve_speech_can_admit(service, &row)) {
    loom_serve_speech_job_deinitialize(service, &pending.job);
    loom_serve_speech_decline(service, claim, &pending.job,
                              LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
                              IREE_SV("speech admission queue is full"));
    iree_status_free(status);
    return;
  }
  status = loom_serve_speech_http_consumer_allocate_profile(
      claim, service->generator.format, service->generator.block_capacity,
      pending.job.request.profile, service->host_allocator, &pending.consumer);
  if (!iree_status_is_ok(status)) {
    loom_serve_speech_job_deinitialize(service, &pending.job);
    loom_serve_speech_admission_error(service, claim, &pending.job,
                                      iree_status_is_invalid_argument(status)
                                          ? LOOM_SERVICE_WORK_DECLINED
                                          : LOOM_SERVICE_WORK_FAILED,
                                      status);
    return;
  }
  loom_serve_speech_enqueue(service, row, &pending);
  iree_status_free(status);
}

static const char* loom_serve_speech_row_phase(
    const loom_serve_speech_row_t* row) {
  if (row->phase == SPEECH_ROW_READY && !row->cancelled &&
      !row->consumer->vtable->can_write(row->consumer)) {
    return "delivering";
  }
  return speech_row_phases[row->phase];
}

static loom_service_snapshot_t loom_serve_speech_snapshot(void* self) {
  const loom_serve_speech_service_t* service = self;
  const iree_time_t now = iree_time_now();
  loom_service_snapshot_t snapshot = {
      .phase = speech_phases[service->phase],
      .queued_requests = service->pending_count,
      .oldest_queued_age = service->pending_count
                               ? now - service->pending[0].job.arrival_time
                               : 0};
  for (iree_host_size_t i = 0;
       service->rows && i < service->generator.request_capacity; ++i) {
    const loom_serve_speech_row_t* row = &service->rows[i];
    if (row->phase == SPEECH_ROW_EMPTY) {
      continue;
    }
    const iree_duration_t age = now - row->job.arrival_time;
    if (row->phase == SPEECH_ROW_QUEUED) {
      ++snapshot.queued_requests;
      snapshot.oldest_queued_age = iree_max(snapshot.oldest_queued_age, age);
    } else {
      ++snapshot.active_requests;
      snapshot.oldest_active_age = iree_max(snapshot.oldest_active_age, age);
    }
    if (service->phase == SPEECH_PHASE_IDLE &&
        (row->phase == SPEECH_ROW_READY || !strcmp(snapshot.phase, "idle"))) {
      snapshot.phase = loom_serve_speech_row_phase(row);
    }
  }
  return snapshot;
}

static bool loom_serve_speech_request_at(
    void* self, iree_host_size_t index,
    loom_service_request_snapshot_t* out_snapshot) {
  const loom_serve_speech_service_t* service = self;
  const loom_serve_speech_job_t* job = NULL;
  const char* phase = "queued";
  if (index < service->pending_count) {
    job = &service->pending[index].job;
  } else {
    index -= service->pending_count;
    for (iree_host_size_t i = 0; i < service->generator.request_capacity; ++i) {
      const loom_serve_speech_row_t* row = &service->rows[i];
      if (row->phase == SPEECH_ROW_EMPTY) {
        continue;
      }
      if (index) {
        --index;
        continue;
      }
      job = &row->job;
      phase =
          service->admission == row && service->phase == SPEECH_PHASE_PREPARING
              ? "preparing"
              : loom_serve_speech_row_phase(row);
      break;
    }
  }
  if (!job) {
    return false;
  }
  *out_snapshot = (loom_service_request_snapshot_t){
      .id = job->id,
      .phase = phase,
      .arrival_time = job->arrival_time,
      .counters = {.requests = 1, .batches = job->completed_parts}};
  return true;
}

static void loom_serve_speech_heartbeat(loom_serve_speech_service_t* service) {
  const loom_service_snapshot_t state = loom_serve_speech_snapshot(service);
  loom_runtime_telemetry_record_t record = {
      .time_ns = iree_time_now(), .event = &LOOM_SERVICE_TELEMETRY_SNAPSHOT};
  loom_service_telemetry_snapshot_record_t telemetry_payload = {
      .counters = service->telemetry.counters,
      .queued = state.queued_requests,
      .active = state.active_requests};
  memcpy(telemetry_payload.phase, state.phase, strlen(state.phase));
  memcpy(record.data.words, &telemetry_payload, sizeof(telemetry_payload));
  loom_runtime_telemetry_stream_append(service->telemetry.stream, &record);
  loom_serve_speech_record_weights(service, record.time_ns);
}

static void loom_serve_speech_stop(loom_serve_speech_service_t* service) {
  // A borrower can fail after orderly shutdown has already started. Preserve
  // that first terminal failure through later drain turns and result
  // detachment.
  if (iree_status_is_ok(service->failure) &&
      !iree_status_is_ok(service->status)) {
    service->failure = iree_status_clone(service->status);
  }
  service->stopping = true;
  const loom_service_work_result_t work = !iree_status_is_ok(service->failure)
                                              ? LOOM_SERVICE_WORK_FAILED
                                              : LOOM_SERVICE_WORK_CANCELLED;
  for (iree_host_size_t i = 0; i < service->pending_count; ++i) {
    loom_serve_speech_pending_t* pending = &service->pending[i];
    loom_serve_speech_consumer_end(service, &pending->job, pending->consumer,
                                   work, NULL, service->failure);
    loom_serve_speech_job_deinitialize(service, &pending->job);
  }
  service->pending_count = 0;
  for (iree_host_size_t i = 0;
       service->rows && i < service->generator.request_capacity; ++i) {
    loom_serve_speech_row_t* row = &service->rows[i];
    if (row->phase != SPEECH_ROW_EMPTY && !row->cancelled) {
      row->consumer->vtable->cancel(row->consumer);
      row->cancelled = true;
    }
  }
}

static void loom_serve_speech_set_observer(
    void* self, loom_runtime_wake_callback_t observer) {
  loom_serve_speech_service_t* service = self;
  iree_slim_mutex_lock(&service->events.mutex);
  service->events.observer = observer;
  iree_slim_mutex_unlock(&service->events.mutex);
  if (service->generator.checkpoints) {
    loom_serve_speech_checkpoint_set_observer(service->generator.checkpoints,
                                              observer);
  }
  loom_runtime_timer_set_observer(&service->timer, observer);
}

static bool loom_serve_speech_has_requests(void* self) {
  const loom_serve_speech_service_t* service = self;
  if (service->pending_count) {
    return true;
  }
  for (iree_host_size_t i = 0;
       service->rows && i < service->generator.request_capacity; ++i) {
    if (service->rows[i].phase != SPEECH_ROW_EMPTY) {
      return true;
    }
  }
  return false;
}

static bool loom_serve_speech_is_active(void* self) {
  const loom_serve_speech_service_t* service = self;
  return service->phase != SPEECH_PHASE_IDLE ||
         loom_serve_speech_has_resident(service);
}

static bool loom_serve_speech_is_pending(void* self) {
  loom_serve_speech_service_t* service = self;
  return (iree_status_is_ok(service->failure) &&
          service->generator.checkpoints &&
          loom_serve_speech_checkpoint_is_pending(
              service->generator.checkpoints)) ||
         loom_serve_speech_has_requests(service) ||
         loom_runtime_timer_is_pending(&service->timer);
}

// Offers are queried from a fresh snapshot on the CPU. A blocked output row
// never enters this snapshot; neighbors continue using their own send credit.
static void loom_serve_speech_schedule(loom_serve_speech_service_t* service,
                                       bool* progress) {
  if (service->admission) {
    loom_serve_speech_prepared(service, progress);
    if (service->phase != SPEECH_PHASE_IDLE ||
        !iree_status_is_ok(service->status)) {
      return;
    }
  }
  loom_serve_speech_row_t* queued = NULL;
  service->batch.count = 0;
  const iree_time_t now = iree_time_now();
  for (iree_host_size_t i = 0; i < service->generator.request_capacity; ++i) {
    const iree_host_size_t index =
        (service->cursor + i) % service->generator.request_capacity;
    loom_serve_speech_row_t* row = &service->rows[index];
    if (row->phase == SPEECH_ROW_QUEUED &&
        (!queued || row->job.id < queued->job.id)) {
      queued = row;
    }
    if (row->phase == SPEECH_ROW_READY && !row->cancelled &&
        loom_serve_speech_observe_ready(row, now)) {
      service->batch.rows[service->batch.count++] = row;
    }
  }
  if (!service->admission && queued &&
      (service->admit_next || !service->batch.count)) {
    service->batch.count = 0;
    loom_serve_speech_start(service, queued);
    *progress = true;
  } else if (service->batch.count) {
    loom_serve_speech_schedule_cpu(service, SPEECH_PHASE_PREPARING_BATCH);
    *progress = true;
  }
}

static iree_status_t loom_serve_speech_advance(
    void* self, loom_runtime_service_flags_t flags, bool* out_progress) {
  loom_serve_speech_service_t* service = self;
  *out_progress = false;
  if (!service->stopping &&
      iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
    loom_serve_speech_stop(service);
    *out_progress = true;
  }
  if (service->generator.checkpoints && iree_status_is_ok(service->failure)) {
    service->status = iree_status_join(
        service->status, loom_serve_speech_checkpoint_advance(
                             service->generator.checkpoints, out_progress));
  }
  loom_serve_speech_prune(service, out_progress);
  loom_serve_speech_collect(service, out_progress);
  if (service->phase == SPEECH_PHASE_BACKING_BATCH &&
      iree_status_is_ok(service->status)) {
    loom_serve_speech_submit_prepared(service, out_progress);
  }
  if (!iree_status_is_ok(service->status)) {
    loom_serve_speech_stop(service);
    *out_progress = true;
  }
  bool delivered = false;
  if (iree_status_is_ok(service->status)) {
    loom_serve_speech_deliver(service, &delivered);
    *out_progress |= delivered;
  }
  if (service->phase == SPEECH_PHASE_IDLE) {
    loom_serve_speech_release_finished(service, out_progress);
    if (!service->stopping && iree_status_is_ok(service->status) &&
        service->phase == SPEECH_PHASE_IDLE) {
      loom_serve_speech_fill_rows(service);
      // Delivery publication ends this bounded owner turn. The router observes
      // progress and rotates before the next admission/numerical selection.
      if (!delivered) {
        loom_serve_speech_schedule(service, out_progress);
      }
    }
  }
  if (loom_service_telemetry_heartbeat_advance(
          &service->timer, service->telemetry.stream,
          service->stopping && !service->occupied_count, out_progress)) {
    loom_serve_speech_heartbeat(service);
  }
  if (!iree_status_is_ok(service->status)) {
    loom_serve_speech_stop(service);
    *out_progress = true;
  }
  if (service->stopping && service->phase == SPEECH_PHASE_IDLE) {
    loom_serve_speech_release_finished(service, out_progress);
  }
  if (!iree_status_is_ok(service->status)) {
    loom_serve_speech_stop(service);
    loom_service_telemetry_error(&service->telemetry, 0,
                                 IREE_SV("speech model failed"),
                                 iree_status_code(service->status));
  }
  iree_status_t status = service->status;
  service->status = iree_ok_status();
  return status;
}

static iree_status_t loom_serve_speech_open(
    void* self, loom_serve_speech_request_t* request,
    loom_serve_speech_stream_t** out_stream) {
  return loom_serve_speech_service_try_open(self, request, out_stream);
}

static iree_status_t loom_serve_speech_upload_voice(
    void* self, loom_serve_speech_voice_request_t* request,
    loom_serve_speech_voice_upload_t** out_upload) {
  return loom_serve_speech_service_try_upload_voice(self, request, out_upload);
}

static iree_status_t loom_serve_speech_remove_voice(void* self,
                                                    iree_string_view_t id) {
  return loom_serve_speech_service_remove_voice(self, id);
}

loom_serve_service_t loom_serve_speech_service_interface(
    loom_serve_speech_service_t* service) {
  static const loom_runtime_service_vtable_t vtable = {
      .set_observer = loom_serve_speech_set_observer,
      .has_requests = loom_serve_speech_has_requests,
      .is_pending = loom_serve_speech_is_pending,
      .is_active = loom_serve_speech_is_active,
      .advance = loom_serve_speech_advance,
  };
  static const iree_string_view_t input_modalities[] = {IREE_SVL("text"),
                                                        IREE_SVL("audio")};
  static const iree_string_view_t output_modalities[] = {IREE_SVL("audio")};
  return (loom_serve_service_t){
      .name = service->options.name,
      .runtime = {.self = service, .vtable = &vtable},
      .http = {.self = service,
               .endpoint =
                   loom_serve_service_endpoint(LOOM_SERVICE_KIND_SPEECH),
               .accept = loom_serve_speech_accept},
      .try_open_speech = loom_serve_speech_open,
      .try_upload_voice =
          service->voices.release ? loom_serve_speech_upload_voice : NULL,
      .remove_voice =
          service->voices.release ? loom_serve_speech_remove_voice : NULL,
      .tokenizer = service->generator.tokenizer,
      .kind = LOOM_SERVICE_KIND_SPEECH,
      .capabilities = {.context_length = service->generator.context_capacity,
                       .ordered_voices =
                           service->generator.prepare_selection != NULL,
                       .input_modalities = {service->voices.release ? 2 : 1,
                                            input_modalities},
                       .output_modalities = {IREE_ARRAYSIZE(output_modalities),
                                             output_modalities}},
      .snapshot = loom_serve_speech_snapshot,
      .inspection = {.request_at = loom_serve_speech_request_at},
      .telemetry = {.stream = service->telemetry.stream,
                    .counters = &service->telemetry.counters,
                    .latency = &service->telemetry.latency}};
}

void loom_serve_speech_service_free(loom_serve_speech_service_t* service) {
  if (!service) {
    return;
  }
  IREE_ASSERT(!loom_serve_speech_is_pending(service));
  const iree_allocator_t host_allocator = service->host_allocator;
  if (!service->stopping) {
    loom_serve_speech_stop(service);
  }
  bool progress = false;
  loom_serve_speech_release_finished(service, &progress);
  loom_runtime_timer_deinitialize(&service->timer);
  if (service->telemetry.stream) {
    loom_serve_speech_heartbeat(service);
  }
  iree_status_free(service->failure);
  loom_serve_speech_voice_registry_deinitialize(&service->voices);
  iree_allocator_free(host_allocator, service->rows);
  iree_allocator_free(host_allocator, service->batch.rows);
  iree_allocator_free(host_allocator, service->batch.invocations);
  iree_allocator_free(host_allocator, service->pending);
  iree_slim_mutex_deinitialize(&service->events.mutex);
  loom_service_telemetry_deinitialize(&service->telemetry);
  iree_allocator_free_aligned(host_allocator, service);
}

iree_status_t loom_serve_speech_service_allocate(
    loom_runtime_host_t* host, loom_serve_speech_generator_t generator,
    const loom_serve_speech_service_options_t* options,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_speech_service_t** out_service) {
  *out_service = NULL;
  if (!generator.prepare || !generator.discard || !generator.try_admit ||
      !generator.complete_admit || !generator.prepare_work ||
      !generator.prepare_batch || !generator.submit || !generator.collect ||
      !generator.release_batch || !generator.release ||
      !generator.block_capacity || !generator.request_capacity ||
      !generator.batch_units || !generator.format.sample_rate ||
      (generator.voice_capacity &&
       (!generator.prepare_voice || !generator.release_voice)) ||
      (generator.prepare_recording && !generator.release_voice) ||
      !generator.format.channels ||
      generator.request_capacity > SIZE_MAX / sizeof(loom_serve_speech_row_t) ||
      generator.request_capacity > SIZE_MAX / sizeof(void*) ||
      !options->name.size || !options->pending_capacity ||
      options->pending_capacity >
          SIZE_MAX / sizeof(loom_serve_speech_pending_t)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "speech service requires a complete generator, "
                            "bounded blocks, name and queue capacity");
  }
  loom_serve_speech_service_t* service = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_aligned(
      host_allocator, sizeof(*service),
      iree_alignof(loom_serve_speech_service_t), 0, (void**)&service));
  service->host_allocator = host_allocator;
  service->generator = generator;
  service->options = *options;
  service->executor = loom_runtime_host_executor(host);
  service->admit_next = true;
  iree_slim_mutex_initialize(&service->events.mutex);
  loom_runtime_timer_initialize(&service->timer);
  iree_status_t status = iree_allocator_malloc_array(
      host_allocator, generator.request_capacity, sizeof(*service->rows),
      (void**)&service->rows);
  if (iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0; i < generator.request_capacity; ++i) {
      service->rows[i].index = i;
    }
    status = iree_allocator_malloc_array(
        host_allocator, generator.request_capacity,
        sizeof(*service->batch.rows), (void**)&service->batch.rows);
  }
  if (iree_status_is_ok(status)) {
    status =
        iree_allocator_malloc_array(host_allocator, generator.request_capacity,
                                    sizeof(*service->batch.invocations),
                                    (void**)&service->batch.invocations);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(
        host_allocator, options->pending_capacity, sizeof(*service->pending),
        (void**)&service->pending);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_speech_voice_registry_initialize(
        host_allocator, generator.self,
        (generator.voice_capacity || generator.prepare_recording)
            ? generator.release_voice
            : NULL,
        generator.voice_capacity, &service->voices);
  }
  if (iree_status_is_ok(status)) {
    status = loom_service_telemetry_initialize(
        options->history_mode, stream, 128, options->heartbeat_interval,
        host_allocator, &service->telemetry);
  }
  if (iree_status_is_ok(status)) {
    if (stream) {
      loom_serve_speech_heartbeat(service);
    }
    status = iree_async_proactor_pool_get(loom_runtime_host_proactor_pool(host),
                                          0, &service->proactor);
  }
  if (iree_status_is_ok(status)) {
    loom_runtime_timer_configure(&service->timer, service->proactor,
                                 options->heartbeat_interval);
    *out_service = service;
  } else {
    loom_serve_speech_service_free(service);
  }
  return status;
}
