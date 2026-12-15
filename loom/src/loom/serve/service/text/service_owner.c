// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/service_owner.h"

#include <string.h>

#include "iree/async/semaphore.h"
#include "loom/serve/service/text/preemption.h"
#include "loom/serve/service/text/telemetry.h"

bool loom_serve_text_has_work(const loom_serve_text_service_t* service) {
  return service->completion.work != TEXT_WORK_NONE ||
         service->cpu_work != TEXT_CPU_WORK_NONE;
}

iree_status_t loom_serve_text_await_work(loom_serve_text_service_t* service,
                                         loom_serve_text_work_t work) {
  service->completion.start_time = iree_time_now();
  const loom_runtime_execution_frontier_t frontier =
      work == TEXT_WORK_EPOCH_ALLOCATIONS
          ? loom_serve_text_model_allocation_frontier(service->model)
          : service->completion.frontier;
  IREE_RETURN_IF_ERROR(loom_runtime_execution_await(
      &service->readiness, &frontier, &service->device_wait));
  service->completion.work = work;
  IREE_TRACE({
    if (work == TEXT_WORK_EPOCH || work == TEXT_WORK_EPOCH_ALLOCATIONS) {
      service->completion.section = loom_service_trace_section_enter(
          LOOM_SERVICE_TRACE_SECTION_EXECUTE, service->name);
    }
  });
  return iree_ok_status();
}

void loom_serve_text_schedule_cpu(loom_serve_text_service_t* service,
                                  loom_serve_text_cpu_work_t work,
                                  loom_runtime_cpu_work_fn_t run) {
  service->cpu_work = work;
  loom_runtime_readiness_schedule(&service->readiness, run, service,
                                  &service->cpu_task);
}

// A result belongs to its normal consumer even after the producer publishes.
static iree_status_t loom_serve_text_sample_result(
    const char* name, loom_runtime_readiness_t* readiness,
    const loom_runtime_readiness_result_t* result,
    loom_runtime_telemetry_sample_sink_t sink) {
  static const loom_runtime_telemetry_metric_t fields[] = {
      {"published", "results", LOOM_RUNTIME_TELEMETRY_GAUGE},
      {"failure_code", "status_code", LOOM_RUNTIME_TELEMETRY_GAUGE},
  };
  const loom_runtime_telemetry_topic_t topic = {name, 1, IREE_ARRAYSIZE(fields),
                                                fields};
  iree_status_code_t code = IREE_STATUS_OK;
  const bool published = loom_runtime_readiness_peek(readiness, result, &code);
  const uint64_t values[] = {published, code};
  static_assert(IREE_ARRAYSIZE(values) == IREE_ARRAYSIZE(fields),
                "one value per result gauge");
  return sink.emit(sink.self, &topic, values);
}

static iree_status_t loom_serve_text_sample_timeline(
    const loom_serve_text_service_t* service, iree_host_size_t index,
    const char* name, loom_runtime_telemetry_sample_sink_t sink) {
  static const loom_runtime_telemetry_metric_t fields[] = {
      {"submitted", "timepoints", LOOM_RUNTIME_TELEMETRY_GAUGE},
      {"target", "timepoints", LOOM_RUNTIME_TELEMETRY_GAUGE},
      {"observed", "timepoints", LOOM_RUNTIME_TELEMETRY_GAUGE},
      {"failure_code", "status_code", LOOM_RUNTIME_TELEMETRY_GAUGE},
  };
  const loom_runtime_telemetry_topic_t topic = {name, 1, IREE_ARRAYSIZE(fields),
                                                fields};
  iree_async_semaphore_t* semaphore = service->device_wait.semaphores[index];
  const uint64_t observed =
      iree_async_semaphore_query_published_value(semaphore);
  const uint64_t values[] = {service->completion.frontier.values[index],
                             service->device_wait.values[index], observed,
                             iree_async_semaphore_query_status(semaphore)};
  static_assert(IREE_ARRAYSIZE(values) == IREE_ARRAYSIZE(fields),
                "one value per timeline gauge");
  return sink.emit(sink.self, &topic, values);
}

iree_status_t loom_serve_text_sample(
    void* self, loom_runtime_telemetry_sample_sink_t sink) {
  loom_serve_text_service_t* service = self;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_heartbeat_sample(&service->heartbeat, sink));
  if (service->epoch.count) {
    static const loom_runtime_telemetry_metric_t fields[] = {
        {"epoch", "epochs", LOOM_RUNTIME_TELEMETRY_GAUGE},
        {"device_epochs", "epochs", LOOM_RUNTIME_TELEMETRY_GAUGE},
        {"spans", "spans", LOOM_RUNTIME_TELEMETRY_GAUGE},
        {"verifier_spans", "spans", LOOM_RUNTIME_TELEMETRY_GAUGE},
    };
    static const loom_runtime_telemetry_topic_t topic = {
        "text_cohort", 1, IREE_ARRAYSIZE(fields), fields};
    const uint64_t values[] = {
        service->epoch.start.serial, service->epoch.device_epochs,
        service->epoch.count, service->epoch.proposal_count};
    static_assert(IREE_ARRAYSIZE(values) == IREE_ARRAYSIZE(fields),
                  "one value per cohort gauge");
    IREE_RETURN_IF_ERROR(sink.emit(sink.self, &topic, values));
  }
  // The wait borrows both semaphores until its result is consumed. An early
  // allocation wait can target less work than the full submitted frontier.
  if (service->completion.work != TEXT_WORK_NONE) {
    static const char* const names[] = {
        [TEXT_WORK_EPOCH] = "text_device_epoch",
        [TEXT_WORK_EPOCH_ALLOCATIONS] = "text_device_epoch_allocations",
        [TEXT_WORK_CHECKPOINT] = "text_device_checkpoint",
        [TEXT_WORK_TRIM] = "text_device_trim",
        [TEXT_WORK_RESERVE] = "text_device_reserve",
        [TEXT_WORK_RETAIN] = "text_device_retain",
        [TEXT_WORK_PREFIX] = "text_device_prefix_capture",
        [TEXT_WORK_GROW] = "text_device_grow",
        [TEXT_WORK_PARK] = "text_device_park",
        [TEXT_WORK_SUSPEND] = "text_device_suspend",
        [TEXT_WORK_RESUME] = "text_device_resume",
    };
    IREE_RETURN_IF_ERROR(loom_serve_text_sample_result(
        names[service->completion.work], &service->readiness,
        &service->device_wait.wait.result, sink));
    IREE_RETURN_IF_ERROR(
        loom_serve_text_sample_timeline(service, 0, "text_work_wait", sink));
    IREE_RETURN_IF_ERROR(loom_serve_text_sample_timeline(
        service, 1, "text_feedback_wait", sink));
  }
  if (service->cpu_work != TEXT_CPU_WORK_NONE) {
    static const char* const names[] = {
        [TEXT_CPU_WORK_PREPARE] = "text_cpu_prepare",
        [TEXT_CPU_WORK_OUTPUT] = "text_cpu_output",
        [TEXT_CPU_WORK_INPUT_COUNT] = "text_cpu_count_input",
        [TEXT_CPU_WORK_GROW] = "text_cpu_grow",
    };
    IREE_RETURN_IF_ERROR(loom_serve_text_sample_result(
        names[service->cpu_work], &service->readiness,
        &service->cpu_task.result, sink));
  }
  return iree_ok_status();
}

void loom_serve_text_observe(loom_serve_text_service_t* service,
                             const char* phase) {
  const loom_serve_text_pool_usage_t pool =
      loom_serve_text_model_pool_usage(service->model);
  iree_host_size_t active = 0, prefill = 0, decode = 0, backpressured = 0,
                   suspended = 0;
  iree_time_t oldest_active_arrival = IREE_TIME_INFINITE_FUTURE;
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    const loom_serve_text_session_t* session = service->sessions[i];
    if (session->request.consumer.self) {
      ++active;
      const iree_time_t arrival =
          session->request.start_time - session->request.queue_duration;
      oldest_active_arrival = iree_min(oldest_active_arrival, arrival);
      prefill += session->request.phase == LOOM_SERVE_TEXT_REQUEST_PREFILL;
      decode += session->request.phase == LOOM_SERVE_TEXT_REQUEST_DECODE;
      backpressured += session->request.consumer.vtable->is_blocked(
          session->request.consumer.self);
      suspended += loom_serve_text_preemption_is_parked(session);
    }
  }
  iree_slim_mutex_lock(&service->heartbeat.mutex);
  loom_service_text_statistics_t* state = &service->heartbeat.snapshot;
  if (strcmp(state->phase, phase)) {
    state->phase = phase;
    state->phase_start = iree_time_now();
  }
  state->active_rows = active;
  state->session_capacity = service->row_count;
  state->max_sessions = service->max_sessions;
  state->oldest_active_arrival = oldest_active_arrival;
  state->pool.capacity = pool.capacity;
  state->pool.reserved = pool.pending;
  state->pool.resident = pool.capacity - pool.available - pool.pending;
  state->session_cache.capacity = service->cache.capacity;
  state->session_cache.endpoints = service->cache.count;
  state->prefix_cache.capacity = service->prefixes.capacity;
  state->prefix_cache.endpoints = service->prefixes.count;
  state->checkpoint_host_bytes =
      loom_serve_text_model_checkpoint_suspended_bytes(service->model);
  const loom_serve_text_cache_selection_t cache =
      loom_serve_text_model_cache_selection(service->model);
  state->cache_target_bytes = cache.target_bytes;
  state->cache_additional_bytes = cache.additional_bytes;
  state->state_memory = loom_serve_text_model_memory_statistics(service->model);
  state->parameter_memory =
      loom_serve_text_model_weight_statistics(service->model);
  state->parameter_activity =
      loom_serve_text_model_parameter_activity(service->model);
  const loom_runtime_pool_statistics_t pool_memory =
      loom_runtime_pool_statistics(loom_serve_text_model_pool(service->model));
  state->pool_memory = (loom_runtime_storage_shared_memory_record_t){
      .retained_committed_bytes = pool_memory.retained.committed_bytes,
      .workspace_committed_bytes = pool_memory.workspace.bytes_committed,
      .workspace_live_bytes = pool_memory.workspace.bytes_reserved,
      .workspace_slab_count = pool_memory.workspace.slab_count,
      .workspace_reuse_count = pool_memory.workspace.reuse_count};
  state->prefill_rows = prefill;
  state->decode_rows = decode;
  state->backpressured_rows = backpressured;
  state->suspended_rows = suspended;
  state->ring_owed = service->ring_owed.value != 0;
  state->suspensions = service->preemption.suspensions;
  state->resumes = service->preemption.resumes;
  iree_slim_mutex_unlock(&service->heartbeat.mutex);
}

void loom_serve_text_record_spill(loom_serve_text_service_t* service,
                                  const loom_runtime_telemetry_event_t* event,
                                  uint64_t histories, uint64_t bytes) {
  loom_runtime_snapshot_store_stats_t stats;
  loom_serve_text_model_spill_stats(service->model, &stats);
  const loom_service_text_spill_record_t record = {
      .histories = histories,
      .bytes = bytes,
      .ram_bytes = stats.ram_bytes,
      .disk_bytes = stats.disk_bytes,
      .spills = stats.spills,
      .restores = stats.restores,
  };
  loom_service_text_record(service->telemetry.stream, event, 0, &record,
                           sizeof(record));
}
