// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/service/finite/service.h"

#include <string.h>

#include "loom/runtime/execution/wait.h"
#include "loom/runtime/host/readiness.h"
#include "loom/runtime/host/timer.h"
#include "loom/runtime/wake.h"
#include "loom/service/execution_reconfiguration.h"
#include "loom/service/finite/accumulation.h"
#include "loom/service/finite/result.h"
#include "loom/service/finite/statistics.h"
#include "loom/service/kind.h"
#include "loom/service/outcome.h"
#include "loom/service/telemetry/heartbeat.h"
#include "loom/service/telemetry/lifecycle.h"
#include "loom/service/telemetry/record.h"
#include "loom/service/telemetry/tracing.h"

typedef struct loom_service_finite_job_t {
  // Immutable monotonic receipt time, preserved through every cohort phase.
  iree_time_t arrival_time;
  // Start of the current pending interval, renewed after every continuation.
  iree_time_t queue_start;
  // Monotonic request lifetime ID; never reused with a queue slot.
  uint64_t id;
  // Completed semantic work and host phases retained through terminal handoff.
  loom_service_finite_request_statistics_t statistics;
  // Result of the request's own work, independent of consumer interest.
  // Successful preparation and partial rows can still lead to another epoch.
  loom_service_work_result_t work;
  // Whether an individual preparation refusal can explain this input.
  bool has_explanation;
  // CPU-selected membership, consumed after its preparation loan releases.
  bool selected;
  // Owner-captured host-output interest, stable through collection CPU work.
  bool host_output;
  // Immutable input borrowed from the consumer through preparation release.
  iree_string_view_t body;
  // Owned receipt; interest and source/CPU input lifetime are independent.
  loom_service_finite_consumer_t consumer;
  // Protocol input packet retained through the full cohort lifecycle.
  loom_service_finite_request_t* request;
  // Source preparation retained across admission waits and incompatible
  // cohorts.
  loom_service_prepared_request_t prepared;
  // Owned cause of a declined or failed operation, borrowed through end.
  iree_status_t status;
  // Borrowed row views populated only during result encoding.
  iree_const_byte_span_t* rows;
  // Independently retained output rows from preceding numerical cohorts.
  loom_service_finite_accumulation_t output;
  // Owned encoded response, transferred to the consumer before job retirement.
  iree_string_builder_t response;
} loom_service_finite_job_t;

typedef enum loom_service_finite_phase_e {
  FINITE_IDLE = 0,
  FINITE_PREPARING,
  FINITE_SPECIALIZING,
  FINITE_WAITING,
  FINITE_RUNNING,
  FINITE_COLLECTING,
} loom_service_finite_phase_t;

static const char finite_phases[][16] = {"idle",    "preparing", "specializing",
                                         "waiting", "running",   "collecting"};

struct loom_service_finite_service_t {
  // Allocator owning the queue, jobs and encoded results.
  iree_allocator_t host_allocator;
  // Shared source residency, borrowing the device owner through model lifetime.
  loom_service_finite_generator_t generator;
  // Candidate pool and selection, retired before the borrowed model.
  loom_service_execution_reconfiguration_t* reconfiguration;
  // Immutable native modality contract, borrowed through service lifetime.
  const loom_service_finite_protocol_t* protocol;
  // Borrowed deployment identifier.
  iree_string_view_t name;
  // Bound on total accepted requests across all ownership phases.
  iree_host_size_t capacity;
  // Accepted jobs still owned by this service.
  iree_host_size_t count;
  // Common worker/proactor publication, independent of model phase.
  loom_runtime_readiness_t readiness;
  // Scheduler-owned exclusive model invocation phase.
  loom_service_finite_phase_t phase;
  // Start of the current shared specialization, admission, or execution wait.
  iree_time_t phase_start;
  // Stops new work while accepted CPU/device obligations retire.
  bool stopping;
  // First terminal failure retained across outstanding CPU/source borrowers.
  iree_status_t failure;
  // Pending jobs in FIFO order; arrivals do not alter a live CPU snapshot.
  loom_service_finite_job_t** pending;
  // Number of pending jobs.
  iree_host_size_t pending_count;
  // Stable CPU preparation snapshot or selected device cohort.
  loom_service_finite_job_t** cohort;
  // Number of live entries in cohort.
  iree_host_size_t cohort_count;
  // CPU-produced selection size, consumed only after preparation releases.
  iree_host_size_t prepared_count;
  // Capacity-empty selection snapshots, invalidated by arrivals or releases.
  struct {
    // Last selection admitted no numerical member.
    bool blocked;
    // Owner-only count of accepted arrivals.
    uint64_t arrivals;
    // Arrival generation captured before lending the CPU preparation snapshot.
    uint64_t selected_arrivals;
    // Capacity generation captured before probing source requests.
    uint64_t selected_capacity;
  } admission;
  // Contiguous source request arguments captured for batch preparation.
  loom_service_prepared_request_t* prepared;
  // Protocol result row counts captured alongside the cohort.
  iree_host_size_t* rows;
  // Exclusive finite CPU borrower, recycled after its result is consumed.
  loom_runtime_readiness_task_t cpu_task;
  // CPU-loan durations consumed only after the corresponding task releases.
  struct {
    // Shared selection, capacity probing, and cohort capture preparation.
    uint64_t prepare_ns;
    // Shared source result collection before per-request response encoding.
    uint64_t collect_ns;
  } cpu;
  // Checked device-cohort metadata retained until successful readiness or
  // failure collection. Input work is counted only at that boundary.
  loom_service_finite_result_t* result;
  // Explicit host materialization retained through CPU encoding release.
  loom_service_finite_snapshot_t* snapshot;
  // Captured execution readiness, independent of the CPU operation record.
  struct {
    // Stable work/feedback snapshot through terminal readiness consumption.
    loom_runtime_execution_wait_t wait;
    // Accepted batch through readiness collection, including result download.
    IREE_TRACE(iree_section_id_t section;)
  } device;
  // Independent heartbeat readiness, drained before service destruction.
  loom_runtime_timer_t timer;
  // Producer-owned observation; neither counters nor publication wait on sinks.
  loom_service_telemetry_t telemetry;
  // Optional trusted host destination, borrowed through retirement.
  loom_service_request_diagnostic_sink_t diagnostic_sink;
};

static void loom_service_finite_batch_event(
    loom_service_finite_service_t* service,
    const loom_runtime_telemetry_event_t* event, uint64_t id) {
  if (!service->telemetry.stream) {
    return;
  }
  loom_runtime_telemetry_record_t record = {.time_ns = iree_time_now(),
                                            .event = event};
  loom_service_telemetry_batch_record_t telemetry_payload = {
      .id = id, .requests = service->cohort_count};
  memcpy(record.data.words, &telemetry_payload, sizeof(telemetry_payload));
  loom_runtime_telemetry_stream_append(service->telemetry.stream, &record);
}

// Build the borrowed view after final accounting, off the successful request's
// stack. Both causes still belong to the owner.
IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD static void
loom_service_finite_report_request(const loom_service_finite_service_t* service,
                                   uint64_t id, loom_service_work_result_t work,
                                   iree_string_view_t work_summary,
                                   const iree_status_t work_status,
                                   loom_service_delivery_result_t delivery,
                                   const iree_status_t delivery_status) {
  if (!service->diagnostic_sink.fn) {
    return;
  }
  const loom_service_request_diagnostic_t diagnostic = {
      .model = service->name,
      .stream_ordinal = service->telemetry.stream
                            ? loom_runtime_telemetry_stream_identity(
                                  service->telemetry.stream)
                                  .ordinal
                            : 0,
      .request = id,
      .work = work,
      .delivery = delivery,
      .work_summary = work_summary,
      .work_status = work_status,
      .delivery_status = delivery_status};
  service->diagnostic_sink.fn(service->diagnostic_sink.user_data, &diagnostic);
}

void loom_service_finite_service_record_admission(
    loom_service_finite_service_t* service, iree_time_t arrival_time,
    loom_service_work_result_t work, const iree_status_t work_status,
    iree_string_view_t reason, bool delivered,
    const iree_status_t delivery_status) {
  const uint64_t id =
      loom_service_telemetry_request_begin(&service->telemetry, arrival_time);
  const loom_service_request_result_t result = loom_service_request_result(
      work, work_status, delivered, delivery_status);
  const iree_status_code_t code = iree_status_code(result.primary_status);
  if (result.outcome == LOOM_SERVICE_TELEMETRY_FAILED) {
    loom_service_telemetry_error(&service->telemetry, id, reason, code);
  }
  const loom_service_telemetry_completion_t completion = {
      .request = id, .arrival_time = arrival_time, .outcome = result.outcome};
  loom_service_telemetry_request_end(&service->telemetry, &completion, code);
  if (result.outcome == LOOM_SERVICE_TELEMETRY_FAILED) {
    loom_service_finite_report_request(service, id, work, reason, work_status,
                                       result.delivery, delivery_status);
  }
}

static void loom_service_finite_job_fail(loom_service_finite_job_t* job,
                                         iree_status_t status) {
  job->work = LOOM_SERVICE_WORK_FAILED;
  job->status = status;
}

static void loom_service_finite_job_destroy(
    loom_service_finite_service_t* service, loom_service_finite_job_t* job,
    const iree_status_t terminal_status, iree_string_view_t explanation) {
  service->generator.vtable->release_request(service->generator.self,
                                             &job->prepared);
  service->protocol->deinitialize(job->request);
  const bool shared_failure = !iree_status_is_ok(terminal_status) ||
                              !iree_status_is_ok(service->failure);
  const bool already_failed = job->work == LOOM_SERVICE_WORK_FAILED;
  if (shared_failure) {
    explanation = iree_string_view_empty();
    // The shared cause is primary unless this job already failed locally.
    iree_status_t failure = !iree_status_is_ok(terminal_status)
                                ? iree_status_clone(terminal_status)
                                : iree_status_clone(service->failure);
    job->status = already_failed ? iree_status_join(job->status, failure)
                                 : iree_status_join(failure, job->status);
    job->work = LOOM_SERVICE_WORK_FAILED;
  } else if (job->work == LOOM_SERVICE_WORK_COMPLETED) {
    if (service->stopping ||
        !job->consumer.vtable->is_open(job->consumer.self)) {
      job->work = LOOM_SERVICE_WORK_CANCELLED;
      job->status = iree_status_from_code(IREE_STATUS_CANCELLED);
    } else if (job->consumer.vtable->prepare_output) {
      iree_status_t status = loom_service_finite_response_append_statistics(
          &job->statistics, &job->response);
      if (!iree_status_is_ok(status)) {
        loom_service_finite_job_fail(job, status);
      }
    }
  }

  const loom_service_work_result_t work = job->work;
  bool delivered = false;
  iree_status_t delivery_status = job->consumer.vtable->end(
      job->consumer.self, service->protocol, job->status, work, explanation,
      work == LOOM_SERVICE_WORK_COMPLETED ? &job->statistics : NULL,
      &job->response, &delivered);
  const loom_service_request_result_t request_result =
      loom_service_request_result(work, job->status, delivered,
                                  delivery_status);
  const loom_service_telemetry_completion_t completion = {
      .request = job->id,
      .arrival_time = job->arrival_time,
      .input_tokens = job->statistics.input_tokens,
      .outcome = request_result.outcome};
  if (request_result.outcome == LOOM_SERVICE_TELEMETRY_COMPLETED) {
    loom_service_telemetry_latency_publish_output(&service->telemetry.latency,
                                                  service->telemetry.stream,
                                                  job->id, job->arrival_time);
  }
  const bool has_diagnostic =
      work == LOOM_SERVICE_WORK_DECLINED ||
      request_result.outcome == LOOM_SERVICE_TELEMETRY_FAILED;
  iree_string_view_t work_summary = iree_string_view_empty();
  if (has_diagnostic) {
    const bool delivery_failed =
        request_result.delivery == LOOM_SERVICE_DELIVERY_FAILED;
    if (work == LOOM_SERVICE_WORK_DECLINED) {
      work_summary = IREE_SV("request declined");
    } else if (work == LOOM_SERVICE_WORK_FAILED) {
      work_summary = IREE_SV("request failed");
    }
    if (already_failed ||
        (work == LOOM_SERVICE_WORK_FAILED && !shared_failure) ||
        (work == LOOM_SERVICE_WORK_DECLINED && delivery_failed)) {
      loom_service_telemetry_error(&service->telemetry, job->id, work_summary,
                                   iree_status_code(job->status));
    }
    if (delivery_failed) {
      loom_service_telemetry_error(&service->telemetry, job->id,
                                   IREE_SV("response delivery failed"),
                                   iree_status_code(delivery_status));
    }
  }
  loom_service_telemetry_request_end(
      &service->telemetry, &completion,
      iree_status_code(request_result.primary_status));
  if (has_diagnostic) {
    loom_service_finite_report_request(service, job->id, work, work_summary,
                                       job->status, request_result.delivery,
                                       delivery_status);
  }
  iree_status_free(delivery_status);
  iree_status_free(job->status);
  iree_string_builder_deinitialize(&job->response);
  loom_service_finite_accumulation_deinitialize(&job->output);
  iree_allocator_free(service->host_allocator, job->rows);
  iree_allocator_free(service->host_allocator, job);
  --service->count;
}

static void loom_service_finite_retire_cohort(
    loom_service_finite_service_t* service, const iree_status_t terminal_status,
    iree_string_view_t explanation) {
  loom_service_finite_result_release(service->result);
  service->result = NULL;
  loom_service_finite_snapshot_release(service->snapshot);
  service->snapshot = NULL;
  loom_runtime_residency_cancel_admission(
      service->generator.vtable->residency(service->generator.self));
  for (iree_host_size_t i = 0; i < service->cohort_count; ++i) {
    loom_service_finite_job_destroy(service, service->cohort[i],
                                    terminal_status, explanation);
  }
  service->cohort_count = 0;
  service->phase = FINITE_IDLE;
}

static void loom_service_finite_finish(loom_service_finite_service_t* service,
                                       const iree_status_t terminal_status) {
  loom_service_finite_retire_cohort(service, terminal_status,
                                    iree_string_view_empty());
}

// A prepared cohort can exceed the configured capacity without invalidating
// the model or its queues. No device work has been submitted for these jobs.
static void loom_service_finite_reject_cohort(
    loom_service_finite_service_t* service, const iree_status_t failure,
    iree_string_view_t explanation) {
  for (iree_host_size_t i = 0; i < service->cohort_count; ++i) {
    loom_service_finite_job_t* job = service->cohort[i];
    job->work = LOOM_SERVICE_WORK_DECLINED;
    job->status = iree_status_clone(failure);
  }
  service->generator.vtable->release_batch(service->generator.self);
  loom_service_finite_retire_cohort(service, iree_ok_status(), explanation);
}

static iree_status_t loom_service_finite_cpu_run(void* user_data) {
  loom_service_finite_service_t* service = user_data;
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, service->name.data, service->name.size);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, finite_phases[service->phase]);
  IREE_TRACE(loom_service_telemetry_trace(&service->telemetry, z0));
  if (service->phase == FINITE_COLLECTING) {
    const iree_time_t collect_begin = iree_time_now();
    iree_status_t status = service->generator.vtable->collect(
        service->generator.self, service->cohort_count, service->prepared,
        service->result);
    service->cpu.collect_ns = iree_time_now() - collect_begin;
    IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, status);
    for (iree_host_size_t i = 0; i < service->cohort_count; ++i) {
      loom_service_finite_job_t* job = service->cohort[i];
      if (service->prepared[i].units || !job->host_output) {
        continue;
      }
      const iree_const_byte_span_t* rows = job->output.host_rows;
      if (!rows) {
        for (iree_host_size_t row = 0; row < job->request->count; ++row) {
          job->rows[row] =
              loom_service_finite_snapshot_row(service->snapshot, i, row);
        }
        rows = job->rows;
      }
      iree_status_t output_status = job->consumer.vtable->prepare_output(
          job->consumer.self, &job->response);
      if (iree_status_is_ok(output_status)) {
        const iree_time_t encode_begin = iree_time_now();
        output_status = service->protocol->response(
            job->request, service->name, rows,
            job->statistics.input_tokens +
                loom_service_finite_result_input_tokens(service->result, i),
            &job->response);
        job->statistics.response_encode_ns += iree_time_now() - encode_begin;
      }
      if (!iree_status_is_ok(output_status)) {
        loom_service_finite_job_fail(job, output_status);
      }
    }
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < service->cohort_count && iree_status_is_ok(status); ++i) {
    loom_service_finite_job_t* job = service->cohort[i];
    IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, job->id);
    if (job->prepared.bytes) {
      continue;
    }
    const iree_time_t request_begin = iree_time_now();
    loom_service_preparation_result_t result = service->protocol->initialize(
        job->body, service->host_allocator, job->request);
    if (result.work != LOOM_SERVICE_WORK_COMPLETED) {
      job->work = result.work;
      job->status = result.status;
      job->has_explanation = result.work == LOOM_SERVICE_WORK_DECLINED;
    } else {
      // Only the generator can invalidate shared preparation state. Host
      // parsing and row-view storage belong exclusively to this request.
      loom_service_input_rejection_t rejection = {0};
      status = service->generator.vtable->prepare_request(
          service->generator.self, job->request->input, &job->prepared,
          &rejection);
      if (iree_status_is_ok(status) && iree_status_is_ok(rejection.status) &&
          job->consumer.vtable->prepare_output) {
        iree_status_t request_status = iree_allocator_malloc_array(
            service->host_allocator, job->request->count, sizeof(*job->rows),
            (void**)&job->rows);
        if (!iree_status_is_ok(request_status)) {
          loom_service_finite_job_fail(job, request_status);
        }
      }
      if (!iree_status_is_ok(rejection.status)) {
        job->work = LOOM_SERVICE_WORK_DECLINED;
        job->status = rejection.status;
        job->has_explanation = rejection.has_explanation;
      }
    }
    job->body = iree_string_view_empty();
    job->statistics.prepare_ns += iree_time_now() - request_begin;
  }
  const iree_time_t shared_prepare_begin = iree_time_now();
  service->prepared_count = 0;
  service->admission.selected_capacity =
      service->generator.vtable->capacity_generation
          ? service->generator.vtable->capacity_generation(
                service->generator.self)
          : 0;
  uint64_t remaining =
      service->generator.vtable->batch_limit(service->generator.self);
  uint64_t tag = 0;
  for (iree_host_size_t i = 0;
       i < service->cohort_count && iree_status_is_ok(status); ++i) {
    loom_service_finite_job_t* job = service->cohort[i];
    job->selected = false;
    if (job->work != LOOM_SERVICE_WORK_COMPLETED) {
      continue;
    }
    if (!service->prepared_count) {
      tag = job->prepared.tag;
    }
    if (job->prepared.tag == tag && job->prepared.units <= remaining) {
      bool acquired = true;
      if (service->generator.vtable->try_admit_request) {
        loom_service_input_rejection_t rejection = {0};
        status = service->generator.vtable->try_admit_request(
            service->generator.self, &job->prepared, &acquired, &rejection);
        if (iree_status_is_ok(status) && !iree_status_is_ok(rejection.status)) {
          job->work = LOOM_SERVICE_WORK_DECLINED;
          job->status = rejection.status;
          job->has_explanation = rejection.has_explanation;
          acquired = false;
        } else {
          iree_status_free(rejection.status);
        }
      }
      if (!iree_status_is_ok(status) || !acquired) {
        continue;
      }
      remaining -= job->prepared.units;
      const iree_host_size_t index = service->prepared_count++;
      job->selected = true;
      service->prepared[index] = job->prepared;
      service->rows[index] = job->request->count - job->output.count;
    }
  }
  if (iree_status_is_ok(status) && service->prepared_count) {
    status = service->generator.vtable->prepare_batch(
        service->generator.self, service->prepared_count, service->prepared,
        service->rows);
  }
  service->cpu.prepare_ns = iree_time_now() - shared_prepare_begin;
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void loom_service_finite_schedule_cpu(
    loom_service_finite_service_t* service, loom_service_finite_phase_t phase) {
  service->phase = phase;
  loom_runtime_readiness_schedule(&service->readiness,
                                  loom_service_finite_cpu_run, service,
                                  &service->cpu_task);
}

static iree_status_t loom_service_finite_submit(
    loom_service_finite_service_t* service) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, service->name.data, service->name.size);
  IREE_TRACE(loom_service_telemetry_trace(&service->telemetry, z0));
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, service->telemetry.counters.batches + 1);
  const iree_time_t begin = iree_time_now();
  loom_runtime_execution_frontier_t frontier;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, service->generator.vtable->submit(service->generator.self,
                                            &service->result, &frontier));
  loom_service_finite_result_t* result = service->result;
  bool needs_host = false;
  for (iree_host_size_t i = 0; i < service->cohort_count; ++i) {
    loom_service_finite_job_t* job = service->cohort[i];
    needs_host |= loom_service_finite_result_row_count(result, i) &&
                  job->consumer.vtable->prepare_output &&
                  job->consumer.vtable->is_open(job->consumer.self);
  }
  if (needs_host) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, loom_service_finite_result_download(result, &service->snapshot,
                                                &frontier));
  }
  // A logical result can fail to retain its rows after device submission.
  // Collect the original cohort, including failed ordinals, in all cases.
  for (iree_host_size_t i = 0; i < service->cohort_count; ++i) {
    loom_service_finite_job_t* job = service->cohort[i];
    const iree_host_size_t rows =
        loom_service_finite_result_row_count(result, i);
    if (rows && (job->output.count || rows < job->request->count) &&
        job->consumer.vtable->is_open(job->consumer.self)) {
      const loom_service_finite_output_flags_t flags =
          (job->consumer.vtable->publish
               ? LOOM_SERVICE_FINITE_OUTPUT_FLAG_DEVICE
               : 0) |
          (job->consumer.vtable->prepare_output
               ? LOOM_SERVICE_FINITE_OUTPUT_FLAG_HOST
               : 0);
      iree_status_t row_status = loom_service_finite_accumulation_append(
          &job->output, job->request->count, flags, result, service->snapshot,
          i, service->host_allocator);
      if (!iree_status_is_ok(row_status)) {
        loom_service_finite_job_fail(job, row_status);
      }
    }
  }
  for (iree_host_size_t i = 0; i < service->cohort_count; ++i) {
    loom_service_finite_job_t* job = service->cohort[i];
    if (job->work == LOOM_SERVICE_WORK_COMPLETED &&
        loom_service_finite_result_completes_request(result, i) &&
        job->consumer.vtable->publish &&
        job->consumer.vtable->is_open(job->consumer.self)) {
      if (job->output.count) {
        loom_service_finite_result_t* combined = NULL;
        iree_status_t row_status = loom_service_finite_accumulation_result(
            &job->output,
            job->statistics.input_tokens +
                loom_service_finite_result_input_tokens(result, i),
            &combined);
        if (!iree_status_is_ok(row_status)) {
          loom_service_finite_job_fail(job, row_status);
        } else {
          job->consumer.vtable->publish(job->consumer.self, combined, 0,
                                        job->request->count);
        }
        loom_service_finite_result_release(combined);
      } else {
        job->consumer.vtable->publish(job->consumer.self, result, i,
                                      job->request->count);
      }
    }
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, loom_runtime_execution_await(&service->readiness, &frontier,
                                       &service->device.wait));
  const iree_time_t submitted = iree_time_now();
  const iree_duration_t submit_ns = submitted - begin;
  for (iree_host_size_t i = 0; i < service->cohort_count; ++i) {
    service->cohort[i]->statistics.submit_ns += submit_ns;
  }
  service->phase = FINITE_RUNNING;
  service->phase_start = submitted;
  IREE_TRACE(service->device.section = loom_service_trace_section_enter(
                 LOOM_SERVICE_TRACE_SECTION_EXECUTE, service->name));
  loom_service_finite_batch_event(service, &LOOM_SERVICE_TELEMETRY_BATCH_SUBMIT,
                                  service->telemetry.counters.batches + 1);
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

// CPU selection preserves stable source ordinals, including peers cancelled
// during preparation. Unselected survivors precede later arrivals.
static void loom_service_finite_prepared(
    loom_service_finite_service_t* service) {
  const iree_time_t now = iree_time_now();
  memmove(service->pending + service->cohort_count, service->pending,
          service->pending_count * sizeof(*service->pending));
  iree_host_size_t retained = 0;
  iree_host_size_t selected = 0;
  for (iree_host_size_t i = 0; i < service->cohort_count; ++i) {
    loom_service_finite_job_t* job = service->cohort[i];
    job->statistics.prepare_ns += service->cpu.prepare_ns;
    if (job->selected) {
      service->cohort[selected++] = job;
    } else if (job->work != LOOM_SERVICE_WORK_COMPLETED ||
               !job->consumer.vtable->is_open(job->consumer.self) ||
               service->stopping) {
      // The single-input producer decides whether to explain a refusal.
      // Later specialization refusals belong to the entire cohort.
      const iree_string_view_t explanation =
          job->work == LOOM_SERVICE_WORK_DECLINED
              ? loom_service_input_explanation(job->status,
                                               job->has_explanation)
              : iree_string_view_empty();
      loom_service_finite_job_destroy(service, job, iree_ok_status(),
                                      explanation);
    } else {
      job->queue_start = now;
      service->pending[retained++] = job;
    }
  }
  memmove(service->pending + retained, service->pending + service->cohort_count,
          service->pending_count * sizeof(*service->pending));
  service->pending_count += retained;
  service->cohort_count = selected;
  service->admission.blocked = selected == 0;
  service->phase = selected ? FINITE_SPECIALIZING : FINITE_IDLE;
  if (selected) {
    service->phase_start = now;
  }
}

static bool loom_service_finite_has_requests(void* self) {
  const loom_service_finite_service_t* service = self;
  return service->pending_count || service->cohort_count;
}

static bool loom_service_finite_is_active(void* self) {
  const loom_service_finite_service_t* service = self;
  return service->phase != FINITE_IDLE && service->phase != FINITE_WAITING;
}

static bool loom_service_finite_is_pending(void* self) {
  loom_service_finite_service_t* service = self;
  return loom_service_finite_is_active(service) ||
         service->generator.vtable->is_pending(service->generator.self) ||
         loom_service_execution_reconfiguration_pending(
             service->reconfiguration) ||
         loom_runtime_timer_is_pending(&service->timer);
}

static loom_service_snapshot_t loom_service_finite_snapshot(void* self) {
  const loom_service_finite_service_t* service = self;
  const iree_time_t now = iree_time_now();
  return (loom_service_snapshot_t){
      .phase = finite_phases[service->phase],
      .queued_requests = service->pending_count,
      .active_requests = service->cohort_count,
      .oldest_queued_age =
          service->pending_count ? now - service->pending[0]->arrival_time : 0,
      .oldest_active_age =
          service->cohort_count ? now - service->cohort[0]->arrival_time : 0};
}

static void loom_service_finite_heartbeat(
    loom_service_finite_service_t* service) {
  loom_runtime_telemetry_record_t record = {
      .time_ns = iree_time_now(), .event = &LOOM_SERVICE_TELEMETRY_SNAPSHOT};
  loom_service_telemetry_snapshot_record_t telemetry_payload = {
      .counters = service->telemetry.counters,
      .queued = service->pending_count,
      .active = service->cohort_count};
  memcpy(telemetry_payload.phase, finite_phases[service->phase],
         sizeof(telemetry_payload.phase));
  memcpy(record.data.words, &telemetry_payload, sizeof(telemetry_payload));
  loom_runtime_telemetry_stream_append(service->telemetry.stream, &record);
}

static bool loom_service_finite_request_at(
    void* self, iree_host_size_t index,
    loom_service_request_snapshot_t* out_snapshot) {
  const loom_service_finite_service_t* service = self;
  const loom_service_finite_job_t* job = NULL;
  const char* phase = "queued";
  if (index < service->pending_count) {
    job = service->pending[index];
  } else if (index - service->pending_count < service->cohort_count) {
    job = service->cohort[index - service->pending_count];
    phase = finite_phases[service->phase];
  } else {
    return false;
  }
  *out_snapshot = (loom_service_request_snapshot_t){
      .id = job->id,
      .phase = phase,
      .arrival_time = job->arrival_time,
      .counters = {.requests = 1,
                   .input_tokens = job->statistics.input_tokens,
                   .batches = index >= service->pending_count &&
                              service->phase == FINITE_COLLECTING}};
  return true;
}

static void loom_service_finite_cancel_peers(
    loom_service_finite_service_t* service) {
  iree_host_size_t retained = 0;
  for (iree_host_size_t i = 0; i < service->pending_count; ++i) {
    loom_service_finite_job_t* job = service->pending[i];
    if (service->stopping ||
        !job->consumer.vtable->is_open(job->consumer.self)) {
      loom_service_finite_job_destroy(service, job, iree_ok_status(),
                                      iree_string_view_empty());
    } else {
      service->pending[retained++] = job;
    }
  }
  service->pending_count = retained;
  if (service->stopping) {
    for (iree_host_size_t i = 0; i < service->cohort_count; ++i) {
      const loom_service_finite_consumer_t consumer =
          service->cohort[i]->consumer;
      if (consumer.vtable->cancel && consumer.vtable->is_open(consumer.self)) {
        consumer.vtable->cancel(consumer.self);
      }
    }
  }
}

static void loom_service_finite_complete_execution(
    loom_service_finite_service_t* service) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, service->name.data, service->name.size);
  IREE_TRACE(loom_service_telemetry_trace(&service->telemetry, z0));
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, service->telemetry.counters.batches + 1);
  service->generator.vtable->complete(service->generator.self);
  loom_service_finite_batch_event(service, &LOOM_SERVICE_TELEMETRY_BATCH_END,
                                  ++service->telemetry.counters.batches);
  const iree_time_t now = iree_time_now();
  const uint64_t batch_size = service->cohort_count;
  iree_host_size_t retained = 0;
  for (iree_host_size_t i = 0; i < service->cohort_count; ++i) {
    loom_service_finite_job_t* job = service->cohort[i];
    const uint64_t input_tokens =
        loom_service_finite_result_input_tokens(service->result, i);
    job->statistics.input_tokens += input_tokens;
    service->telemetry.counters.input_tokens += input_tokens;
    const iree_host_size_t output_rows =
        loom_service_finite_result_row_count(service->result, i);
    job->statistics.output_rows += output_rows;
    for (iree_host_size_t row = 0; row < output_rows; ++row) {
      job->statistics.output_bytes +=
          loom_service_finite_result_row(service->result, i, row).length;
    }
    ++job->statistics.batch_count;
    job->statistics.batch_size_sum += batch_size;
    if (!job->statistics.batch_size_min ||
        batch_size < job->statistics.batch_size_min) {
      job->statistics.batch_size_min = batch_size;
    }
    if (batch_size > job->statistics.batch_size_max) {
      job->statistics.batch_size_max = batch_size;
    }
    job->statistics.collect_ns += service->cpu.collect_ns;
    job->prepared = service->prepared[i];
    if (job->work == LOOM_SERVICE_WORK_COMPLETED && job->prepared.units &&
        !service->stopping &&
        job->consumer.vtable->is_open(job->consumer.self)) {
      job->queue_start = now;
      service->pending[service->pending_count++] = job;
      continue;
    }
    job->statistics.service_ns = now - job->arrival_time;
    service->cohort[retained++] = job;
  }
  service->cohort_count = retained;
  loom_service_finite_finish(service, iree_ok_status());
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t loom_service_finite_collect(
    loom_service_finite_service_t* service, bool* progress) {
  iree_status_t status = iree_ok_status();
  loom_runtime_readiness_result_t* result =
      service->phase == FINITE_RUNNING ? &service->device.wait.wait.result
                                       : &service->cpu_task.result;
  if (!loom_runtime_readiness_take(&service->readiness, result, &status)) {
    return iree_ok_status();
  }
  *progress = true;
  IREE_TRACE_SECTION_LEAVE(service->device.section);
  IREE_TRACE(service->device.section = 0);
  if (!iree_status_is_ok(status)) {
    // Model-owned payload/pin survives partial enqueue or failed readiness.
    loom_service_telemetry_error(
        &service->telemetry, 0,
        iree_make_cstring_view(finite_phases[service->phase]),
        iree_status_code(status));
    loom_service_finite_finish(service, status);
    return status;
  }
  if (service->phase == FINITE_PREPARING) {
    loom_service_finite_prepared(service);
  } else if (service->phase == FINITE_RUNNING) {
    const iree_duration_t completion_wait_ns =
        iree_time_now() - service->phase_start;
    for (iree_host_size_t i = 0; i < service->cohort_count; ++i) {
      loom_service_finite_job_t* job = service->cohort[i];
      job->statistics.completion_wait_ns += completion_wait_ns;
      job->host_output = job->work == LOOM_SERVICE_WORK_COMPLETED &&
                         service->snapshot && !service->stopping &&
                         job->consumer.vtable->prepare_output &&
                         job->consumer.vtable->is_open(job->consumer.self);
    }
    loom_service_finite_schedule_cpu(service, FINITE_COLLECTING);
  } else if (service->phase == FINITE_COLLECTING) {
    loom_service_finite_complete_execution(service);
  }
  return status;
}

static iree_status_t loom_service_finite_advance(
    void* self, loom_runtime_service_flags_t flags, bool* out_progress) {
  loom_service_finite_service_t* service = self;
  *out_progress = false;
  if (iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
    service->stopping = true;
  }
  loom_service_finite_cancel_peers(service);
  iree_status_t status = loom_service_finite_collect(service, out_progress);
  status = iree_status_join(
      status, service->generator.vtable->query_status(service->generator.self));
  *out_progress |= loom_service_execution_reconfiguration_advance(
      service->reconfiguration,
      iree_status_is_ok(status) &&
          (service->phase == FINITE_IDLE || service->phase == FINITE_WAITING),
      service->stopping || !iree_status_is_ok(status));
  if (iree_status_is_ok(status) && service->phase == FINITE_SPECIALIZING) {
    bool has_peer = false;
    for (iree_host_size_t i = 0; i < service->cohort_count; ++i) {
      const loom_service_finite_consumer_t consumer =
          service->cohort[i]->consumer;
      has_peer |= consumer.vtable->is_open(consumer.self);
    }
    const bool cancel = service->stopping || !has_peer;
    loom_service_specialization_result_t result;
    const loom_service_specialization_flags_t specialization_flags =
        cancel ? LOOM_SERVICE_SPECIALIZATION_FLAG_CANCEL
               : LOOM_SERVICE_SPECIALIZATION_FLAG_NONE;
    status = service->generator.vtable->advance_batch(
        service->generator.self, specialization_flags, &result);
    if (iree_status_is_ok(status) && !iree_status_is_ok(result.rejection)) {
      const iree_string_view_t summary =
          iree_make_cstring_view(result.rejection_summary);
      loom_service_telemetry_error(&service->telemetry, 0, summary,
                                   iree_status_code(result.rejection));
      loom_service_finite_reject_cohort(service, result.rejection, summary);
      iree_status_free(result.rejection);
      *out_progress = true;
    } else if (!iree_status_is_ok(status)) {
      service->generator.vtable->release_batch(service->generator.self);
      loom_service_telemetry_error(&service->telemetry, 0,
                                   IREE_SV("batch preparation failed"),
                                   iree_status_code(status));
      loom_service_finite_finish(service, status);
    } else if (result.complete) {
      if (cancel) {
        service->generator.vtable->release_batch(service->generator.self);
        loom_service_finite_finish(service, iree_ok_status());
      } else {
        const iree_time_t now = iree_time_now();
        const iree_duration_t specialization_ns = now - service->phase_start;
        for (iree_host_size_t i = 0; i < service->cohort_count; ++i) {
          service->cohort[i]->statistics.specialization_ns += specialization_ns;
        }
        service->phase = FINITE_WAITING;
        service->phase_start = now;
      }
      *out_progress = true;
    }
  }
  if (iree_status_is_ok(status) && service->phase == FINITE_WAITING) {
    bool has_peer = false;
    for (iree_host_size_t i = 0; i < service->cohort_count; ++i) {
      const loom_service_finite_consumer_t consumer =
          service->cohort[i]->consumer;
      has_peer |= consumer.vtable->is_open(consumer.self);
    }
    if (service->stopping || !has_peer) {
      service->generator.vtable->release_batch(service->generator.self);
      loom_service_finite_finish(service, iree_ok_status());
      *out_progress = true;
    } else {
      loom_runtime_residency_admission_t admission;
      status = loom_runtime_residency_try_admit(
          service->generator.vtable->residency(service->generator.self),
          &admission);
      if (iree_status_is_ok(status) &&
          admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
        const iree_duration_t admission_ns =
            iree_time_now() - service->phase_start;
        for (iree_host_size_t i = 0; i < service->cohort_count; ++i) {
          service->cohort[i]->statistics.admission_ns += admission_ns;
        }
        status = loom_service_finite_submit(service);
        *out_progress = true;
      } else if (iree_status_is_ok(status) &&
                 admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY) {
        const iree_string_view_t explanation =
            IREE_SV("model parameters exceed available capacity");
        iree_status_t rejection =
            iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, explanation.data);
        loom_service_finite_reject_cohort(service, rejection, explanation);
        iree_status_free(rejection);
        *out_progress = true;
      }
      if (!iree_status_is_ok(status)) {
        loom_service_telemetry_error(&service->telemetry, 0,
                                     IREE_SV("batch submission failed"),
                                     iree_status_code(status));
        loom_service_finite_finish(service, status);
      }
    }
  }
  if (iree_status_is_ok(status) && !service->stopping &&
      service->phase == FINITE_IDLE && service->pending_count &&
      (!service->admission.blocked ||
       service->admission.arrivals != service->admission.selected_arrivals ||
       (service->generator.vtable->capacity_generation &&
        service->generator.vtable->capacity_generation(
            service->generator.self) !=
            service->admission.selected_capacity))) {
    service->admission.selected_arrivals = service->admission.arrivals;
    const iree_time_t now = iree_time_now();
    for (iree_host_size_t i = 0; i < service->pending_count; ++i) {
      service->pending[i]->statistics.queue_ns +=
          now - service->pending[i]->queue_start;
    }
    memcpy(service->cohort, service->pending,
           service->pending_count * sizeof(*service->cohort));
    service->cohort_count = service->pending_count;
    service->pending_count = 0;
    loom_service_finite_schedule_cpu(service, FINITE_PREPARING);
    *out_progress = true;
  }
  if (loom_service_telemetry_heartbeat_advance(
          &service->timer, service->telemetry.stream,
          service->stopping || !iree_status_is_ok(status), out_progress)) {
    loom_service_finite_heartbeat(service);
  }
  if (!iree_status_is_ok(status)) {
    service->stopping = true;
    if (iree_status_is_ok(service->failure)) {
      service->failure = iree_status_clone(status);
    }
    loom_service_finite_cancel_peers(service);
  }
  return status;
}

static iree_status_t loom_service_finite_job_allocate(
    loom_service_finite_service_t* service,
    loom_service_finite_job_t** out_job) {
  *out_job = NULL;
  loom_service_finite_job_t* job = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(service->host_allocator,
                            iree_sizeof_struct(loom_service_finite_job_t) +
                                service->protocol->request_size,
                            (void**)&job));
  job->request =
      (loom_service_finite_request_t*)((uint8_t*)job +
                                       iree_sizeof_struct(
                                           loom_service_finite_job_t));
  iree_string_builder_initialize(service->host_allocator, &job->response);
  *out_job = job;
  return iree_ok_status();
}

static void loom_service_finite_job_admit(
    loom_service_finite_service_t* service, loom_service_finite_job_t* job,
    iree_string_view_t body, iree_time_t arrival_time) {
  job->arrival_time = arrival_time;
  job->queue_start = iree_time_now();
  job->id =
      loom_service_telemetry_request_begin(&service->telemetry, arrival_time);
  job->body = body;
  service->pending[service->pending_count++] = job;
  ++service->count;
  ++service->admission.arrivals;
}

iree_status_t loom_service_finite_service_try_accept(
    loom_service_finite_service_t* service, iree_string_view_t body,
    iree_time_t arrival_time, loom_service_finite_consumer_t consumer,
    bool* out_accepted) {
  *out_accepted = false;
  if (service->stopping) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "finite service admission has stopped");
  }
  if (service->count == service->capacity) {
    return iree_ok_status();
  }
  loom_service_finite_job_t* job = NULL;
  IREE_RETURN_IF_ERROR(loom_service_finite_job_allocate(service, &job));
  job->consumer = consumer;
  loom_service_finite_job_admit(service, job, body, arrival_time);
  *out_accepted = true;
  return iree_ok_status();
}

iree_status_t loom_service_finite_service_try_open(
    loom_service_finite_service_t* service, iree_string_builder_t* body,
    loom_service_finite_output_format_t output_format,
    loom_service_finite_call_t** out_call) {
  *out_call = NULL;
  if (service->stopping) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "finite service admission has stopped");
  }
  if (service->count == service->capacity) {
    return iree_ok_status();
  }
  loom_service_finite_job_t* job = NULL;
  IREE_RETURN_IF_ERROR(loom_service_finite_job_allocate(service, &job));
  iree_status_t status = loom_service_finite_call_allocate(
      body, output_format, service->host_allocator, out_call, &job->consumer);
  if (iree_status_is_ok(status)) {
    loom_service_finite_job_admit(service, job,
                                  loom_service_finite_call_body(*out_call),
                                  iree_time_now());
  } else {
    iree_string_builder_deinitialize(&job->response);
    iree_allocator_free(service->host_allocator, job);
  }
  return status;
}

static void loom_service_finite_set_observer(
    void* self, loom_runtime_wake_callback_t observer) {
  loom_service_finite_service_t* service = self;
  loom_runtime_readiness_set_observer(&service->readiness, observer);
  loom_runtime_timer_set_observer(&service->timer, observer);
  service->generator.vtable->set_observer(service->generator.self, observer);
  loom_service_execution_reconfiguration_set_observer(service->reconfiguration,
                                                      observer);
}

loom_service_finite_service_interface_t loom_service_finite_service_interface(
    loom_service_finite_service_t* service) {
  static const loom_runtime_service_vtable_t vtable = {
      .set_observer = loom_service_finite_set_observer,
      .has_requests = loom_service_finite_has_requests,
      .is_pending = loom_service_finite_is_pending,
      .is_active = loom_service_finite_is_active,
      .advance = loom_service_finite_advance,
  };
  return (loom_service_finite_service_interface_t){
      .name = service->name,
      .runtime = {.self = service, .vtable = &vtable},
      .kind = service->protocol->kind,
      .tokenizer =
          service->generator.vtable->tokenizer(service->generator.self),
      .output_modality = &service->protocol->output_modality,
      .snapshot = loom_service_finite_snapshot,
      .inspection = {.request_at = loom_service_finite_request_at},
      .reconfiguration = loom_service_execution_reconfiguration_interface(
          service->reconfiguration),
      .telemetry = {.stream = service->telemetry.stream,
                    .counters = &service->telemetry.counters,
                    .latency = &service->telemetry.latency}};
}

loom_service_kind_t loom_service_finite_service_kind(
    const loom_service_finite_service_t* service) {
  return service->protocol->kind;
}

void loom_service_finite_service_free(loom_service_finite_service_t* service) {
  if (!service) {
    return;
  }
  IREE_ASSERT(!loom_service_finite_is_pending(service));
  service->generator.vtable->set_observer(service->generator.self,
                                          (loom_runtime_wake_callback_t){0});
  service->stopping = true;
  loom_service_finite_cancel_peers(service);
  if (service->phase == FINITE_WAITING) {
    service->generator.vtable->release_batch(service->generator.self);
  }
  loom_service_finite_finish(service, iree_ok_status());
  iree_status_free(service->failure);
  loom_service_execution_reconfiguration_free(service->reconfiguration);
  loom_runtime_timer_deinitialize(&service->timer);
  loom_runtime_readiness_deinitialize(&service->readiness);
  iree_allocator_free(service->host_allocator, service->pending);
  iree_allocator_free(service->host_allocator, service->cohort);
  iree_allocator_free(service->host_allocator, service->prepared);
  iree_allocator_free(service->host_allocator, service->rows);
  loom_service_telemetry_deinitialize(&service->telemetry);
  iree_allocator_free_aligned(service->host_allocator, service);
}

iree_status_t loom_service_finite_service_allocate(
    loom_runtime_host_t* host, loom_service_finite_generator_t generator,
    const loom_service_finite_service_options_t* options,
    iree_allocator_t host_allocator,
    loom_service_finite_service_t** out_service) {
  *out_service = NULL;
  const iree_host_size_t capacity = options->capacity;
  if (!options->name.size || !capacity ||
      capacity > SIZE_MAX / sizeof(loom_service_prepared_request_t)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "finite service requires a name and queue capacity");
  }
  iree_async_proactor_t* proactor = NULL;
  IREE_RETURN_IF_ERROR(iree_async_proactor_pool_get(
      loom_runtime_host_proactor_pool(host), 0, &proactor));
  loom_service_finite_service_t* service = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_aligned(
      host_allocator, sizeof(*service),
      iree_alignof(loom_service_finite_service_t), 0, (void**)&service));
  service->host_allocator = host_allocator;
  service->generator = generator;
  service->protocol = options->protocol;
  service->name = options->name;
  service->diagnostic_sink = options->diagnostic_sink;
  service->capacity = capacity;
  loom_runtime_readiness_initialize(loom_runtime_host_executor(host), proactor,
                                    &service->readiness);
  loom_runtime_timer_initialize(&service->timer);
  iree_status_t status = iree_allocator_malloc_array(host_allocator, capacity,
                                                     sizeof(*service->pending),
                                                     (void**)&service->pending);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, capacity,
                                         sizeof(*service->cohort),
                                         (void**)&service->cohort);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, capacity,
                                         sizeof(*service->prepared),
                                         (void**)&service->prepared);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, capacity,
                                         sizeof(*service->rows),
                                         (void**)&service->rows);
  }
  if (iree_status_is_ok(status)) {
    status = loom_service_execution_reconfiguration_allocate(
        generator.vtable->execution_update(generator.self),
        options->variant_capacity, host_allocator, &service->reconfiguration);
  }
  if (iree_status_is_ok(status)) {
    status = loom_service_telemetry_initialize(
        options->history_mode, options->stream, 128,
        options->heartbeat_interval, host_allocator, &service->telemetry);
  }
  if (iree_status_is_ok(status)) {
    loom_runtime_timer_configure(&service->timer, proactor,
                                 options->heartbeat_interval);
    if (options->stream) {
      loom_service_finite_heartbeat(service);
    }
    *out_service = service;
  } else {
    loom_service_finite_service_free(service);
  }
  return status;
}
