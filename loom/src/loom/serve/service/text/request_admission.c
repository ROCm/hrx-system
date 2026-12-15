// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/request_admission.h"

#include <string.h>

#include "iree/base/threading/mutex.h"
#include "loom/serve/service/text/eviction.h"
#include "loom/serve/service/text/pending_continuation.h"
#include "loom/serve/service/text/reservation.h"
#include "loom/serve/service/text/retention.h"

// Publication reads only owner-managed entries, never borrowed row/VM state.
void loom_serve_text_pending_observe(loom_serve_text_service_t* service) {
  iree_slim_mutex_lock(&service->heartbeat.mutex);
  service->heartbeat.snapshot.queued_requests =
      service->pending.count + service->input_counts.count;
  service->heartbeat.snapshot.oldest_queued_arrival =
      service->pending.count ? service->pending.values[0]->receipt.arrival_time
                             : 0;
  if (service->input_counts.count) {
    const iree_time_t arrival =
        service->input_counts.requests[0].receipt.arrival_time;
    service->heartbeat.snapshot.oldest_queued_arrival =
        service->pending.count
            ? iree_min(service->heartbeat.snapshot.oldest_queued_arrival,
                       arrival)
            : arrival;
  }
  iree_slim_mutex_unlock(&service->heartbeat.mutex);
}

static void loom_serve_text_pending_release_claim(
    void* self, const loom_serve_text_pending_request_t* pending) {
  loom_serve_text_service_t* service = self;
  if (loom_serve_text_shard_is_ringed(&service->shard) &&
      pending->ring_sequence) {
    service->shard.vtable->release_row(
        service->shard.self, pending->ring_sequence, service->shard.index);
  }
}

static void loom_serve_text_pending_remove(loom_serve_text_service_t* service,
                                           iree_host_size_t index) {
  loom_serve_text_pending_release_claim(service,
                                        service->pending.values[index]);
  loom_serve_text_pending_queue_remove(&service->pending, index);
  loom_serve_text_pending_observe(service);
}

void loom_serve_text_pending_cancel(loom_serve_text_service_t* service,
                                    iree_host_size_t index) {
  loom_serve_text_pending_release_claim(service,
                                        service->pending.values[index]);
  loom_serve_text_pending_queue_cancel(&service->pending, index,
                                       service->projector);
  loom_serve_text_pending_observe(service);
}

void loom_serve_text_pending_cancel_failed(loom_serve_text_service_t* service,
                                           bool* out_progress) {
  const bool candidate_borrowed =
      service->cpu_work == TEXT_CPU_WORK_PREPARE ||
      service->completion.work == TEXT_WORK_RESERVE ||
      service->completion.work == TEXT_WORK_RETAIN;
  if (loom_serve_text_pending_queue_cancel_failed(
          &service->pending,
          candidate_borrowed ? service->pending.prepared.request : NULL,
          service->cpu_work == TEXT_CPU_WORK_PREPARE, service->projector,
          loom_serve_text_pending_release_claim, service)) {
    *out_progress = true;
    loom_serve_text_pending_observe(service);
  }
}

static void loom_serve_text_record_trim(loom_serve_text_service_t* service) {
  const loom_runtime_storage_statistics_t memory =
      loom_serve_text_model_memory_statistics(service->model);
  const loom_service_text_trim_record_t value = {
      .duration_ns = iree_time_now() - service->pool.trim.start_time,
      .moved_blocks = service->pool.trim.result.moved_blocks,
      .copied_bytes = service->pool.trim.result.copied_bytes,
      .released_bytes = service->pool.trim.result.released_bytes,
      .committed_bytes = memory.committed_bytes};
  loom_service_text_record(service->telemetry.stream, &LOOM_SERVICE_TEXT_TRIM,
                           0, &value, sizeof(value));
}

iree_status_t loom_serve_text_collect_reclaim(
    loom_serve_text_service_t* service, bool* out_progress) {
  if (!loom_serve_text_model_is_reclaiming(service->model)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_model_collect_reclaim(service->model));
  if (!loom_serve_text_model_is_reclaiming(service->model)) {
    service->pool.trim.result.released_bytes =
        loom_serve_text_model_memory_statistics(service->model).released_bytes -
        service->pool.trim.result.released_bytes;
    loom_serve_text_record_trim(service);
    *out_progress = true;
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_submit_reclaim(loom_serve_text_service_t* service,
                                             bool* out_progress) {
  if (!service->pool.trim.pending ||
      loom_serve_text_model_is_reclaiming(service->model)) {
    return iree_ok_status();
  }
  service->pool.trim.start_time = iree_time_now();
  service->pool.trim.result = (loom_serve_text_trim_result_t){
      .released_bytes = loom_serve_text_model_memory_statistics(service->model)
                            .released_bytes};
  IREE_RETURN_IF_ERROR(loom_serve_text_model_submit_reclaim(service->model));
  service->pool.trim.pending = false;
  *out_progress = true;
  if (loom_serve_text_model_is_reclaiming(service->model)) {
    return loom_serve_text_collect_reclaim(service, out_progress);
  }
  service->pool.trim.result.released_bytes = 0;
  loom_serve_text_record_trim(service);
  return iree_ok_status();
}

// Reclaim completed ownership at an epoch boundary or after admission denial.
// Compaction itself admits its temporary destinations and may leave a sparse
// map when moving would exceed the shared physical budget.
iree_status_t loom_serve_text_submit_trim(loom_serve_text_service_t* service) {
  if (loom_serve_text_model_is_reclaiming(service->model) ||
      (!service->pool.trim.pending &&
       !loom_serve_text_model_needs_compaction(service->model))) {
    return iree_ok_status();
  }
  loom_serve_text_observe(service, "trim");
  service->pool.trim.start_time = iree_time_now();
  const loom_runtime_execution_frontier_t previous =
      service->completion.frontier;
  IREE_RETURN_IF_ERROR(loom_serve_text_model_submit_trim(
      service->model, &service->pool.trim.result,
      &service->completion.frontier));
  // The owner already consumed this frontier. Empty maintenance needs no
  // asynchronous wait, callback, or extra scheduler turn to consume it again.
  const loom_runtime_execution_frontier_t next = service->completion.frontier;
  if (previous.semaphores[0] == next.semaphores[0] &&
      previous.semaphores[1] == next.semaphores[1] &&
      previous.values[0] == next.values[0] &&
      previous.values[1] == next.values[1]) {
    return loom_serve_text_complete_trim(service);
  }
  return loom_serve_text_await_work(service, TEXT_WORK_TRIM);
}

iree_status_t loom_serve_text_complete_trim(
    loom_serve_text_service_t* service) {
  loom_serve_text_trim_result_t* result = &service->pool.trim.result;
  bool complete = false;
  IREE_RETURN_IF_ERROR(loom_serve_text_model_complete_trim(
      service->model, result, &complete, &service->completion.frontier));
  if (!complete) {
    return loom_serve_text_await_work(service, TEXT_WORK_TRIM);
  }
  service->pool.trim.pending = false;
  loom_serve_text_record_trim(service);
  return iree_ok_status();
}

static void loom_serve_text_reset_session(loom_serve_text_service_t* service,
                                          loom_serve_text_session_t* session) {
  loom_serve_text_telemetry_session_end(&service->telemetry,
                                        &session->lifetime);
  loom_serve_text_row_reset_retired(session->row);
  service->pool.trim.pending = true;
  loom_serve_text_chat_completion_deinitialize(&session->completion);
}

bool loom_serve_text_cache_reclaim_pending(void* self) {
  const loom_serve_text_service_t* service = self;
  return service->pool.trim.pending ||
         loom_serve_text_model_is_reclaiming(service->model);
}

static bool loom_serve_text_cache_can_reclaim(
    const loom_serve_text_service_t* service) {
  return !service->stopping && !loom_serve_text_has_work(service) &&
         !service->control.consumer.self;
}

iree_status_t loom_serve_text_cache_forecast(
    void* self, const loom_runtime_residency_forecast_t* request,
    loom_runtime_residency_projection_t* out_projection) {
  loom_serve_text_service_t* service = self;
  *out_projection = (loom_runtime_residency_projection_t){0};
  if (!loom_serve_text_cache_can_reclaim(service)) {
    // No inspection of borrowed model state. Its entire pool charge remains
    // unclassified and therefore protected by the common forecast.
    return iree_ok_status();
  }
  loom_serve_text_prefix_cache_select_reclaimable(
      &service->prefixes, service->pending.prepared.prefix);
  loom_serve_text_session_cache_select_reclaimable(
      &service->cache, service->row_count, service->sessions,
      service->pending.prepared.session, service->pending.prepared.cached);
  const iree_status_t status =
      request ? request->query(request->self, out_projection)
              : loom_serve_text_retention_forecast(service->model, NULL, false,
                                                   out_projection);
  loom_serve_text_retention_clear(service->model);
  return status;
}

bool loom_serve_text_cache_reclaim_request(void* self) {
  loom_serve_text_service_t* service = self;
  if (!loom_serve_text_cache_can_reclaim(service)) {
    return false;
  }
  if (!loom_serve_text_prefix_cache_evict(&service->prefixes,
                                          service->pending.prepared.prefix) &&
      !loom_serve_text_session_cache_evict(
          &service->cache, service->row_count, service->sessions,
          service->pending.prepared.session, service->pending.prepared.cached,
          &service->telemetry)) {
    return false;
  }
  service->pool.trim.pending = true;
  loom_runtime_readiness_notify(&service->readiness);
  return true;
}

typedef enum loom_serve_text_admission_result_e {
  // Shared working-set pressure; preserve this model's admission turn.
  TEXT_ADMISSION_CAPACITY = 0,
  // Request-specific logical state cannot fit; another request may.
  TEXT_ADMISSION_STATE_CAPACITY,
  // Native retirement or an older admission owner can make progress.
  TEXT_ADMISSION_QUEUED,
  // Parameter activation and state reservation have both completed.
  TEXT_ADMISSION_READY,
} loom_serve_text_admission_result_t;

// Parks the idle detached histories the eviction policy picks for this
// request, which keeps their K/V where releasing the oldest would discard it.
// Success without parking leaves every owner untouched and the caller to
// release as before.
static iree_status_t loom_serve_text_park_idle(
    loom_serve_text_service_t* service,
    const loom_serve_text_session_t* selected,
    loom_serve_text_reserve_mode_t mode, iree_host_size_t extent,
    bool* out_parked) {
  IREE_RETURN_IF_ERROR(loom_serve_text_eviction_park(
      &service->eviction, service->model, &service->cache,
      service->pending.prepared.cached, selected->row, mode, extent,
      &service->completion.frontier, out_parked));
  if (!*out_parked) {
    return iree_ok_status();
  }
  loom_serve_text_observe(service, "park");
  return loom_serve_text_await_work(service, TEXT_WORK_PARK);
}

// Native ownership knows the source geometry and exact physical slab union;
// the service only decides which idle histories may yield. Selected history,
// named endpoints and active reservations remain protected on every denial.
static iree_status_t loom_serve_text_reclaim_idle(
    loom_serve_text_service_t* service, loom_serve_text_session_t* selected,
    const loom_serve_text_checkpoint_t* checkpoint, iree_host_size_t retained,
    iree_host_size_t reservation,
    loom_serve_text_admission_result_t* out_result) {
  *out_result = TEXT_ADMISSION_CAPACITY;
  const loom_serve_text_reserve_mode_t mode =
      checkpoint ? LOOM_SERVE_TEXT_RESERVE_CHECKPOINT
      : retained ? LOOM_SERVE_TEXT_RESERVE_CONTINUE
                 : LOOM_SERVE_TEXT_RESERVE_FRESH;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status)) {
    // Sparse backing is already valid for admission. Fitting requests retain
    // their completion credit while maintenance accumulates across the cohort.
    loom_serve_text_reserve_result_t admission;
    loom_runtime_execution_frontier_t frontier;
    loom_serve_text_pending_continuation_t* continuation =
        &service->pending.prepared.request->continuation;
    loom_serve_text_eviction_wake_begin(
        &service->eviction,
        continuation->session ? continuation->reservation.checkpoint
                              : checkpoint,
        iree_time_now());
    status = continuation->session
                 ? loom_serve_text_reservation_submit(
                       &continuation->reservation, &admission, &frontier)
                 : loom_serve_text_row_submit_reserve(selected->row, mode,
                                                      checkpoint, reservation,
                                                      &admission, &frontier);
    if (iree_status_is_ok(status) &&
        (admission == LOOM_SERVE_TEXT_RESERVE_CAPACITY ||
         admission == LOOM_SERVE_TEXT_RESERVE_DEFERRED)) {
      // Shared admission owns physical pressure and idle-cache reclamation.
      // No parameter activation or partial state reservation was submitted.
      *out_result = admission == LOOM_SERVE_TEXT_RESERVE_DEFERRED
                        ? TEXT_ADMISSION_QUEUED
                        : TEXT_ADMISSION_CAPACITY;
      status = loom_serve_text_submit_trim(service);
      break;
    }
    *out_result = TEXT_ADMISSION_STATE_CAPACITY;
    if (iree_status_is_ok(status) &&
        admission == LOOM_SERVE_TEXT_RESERVE_ACQUIRED) {
      // The previous frontier was consumed successfully before this call. An
      // unchanged pair needs no new wait.
      const loom_runtime_execution_frontier_t previous =
          service->completion.frontier;
      const bool complete = previous.semaphores[0] == frontier.semaphores[0] &&
                            previous.semaphores[1] == frontier.semaphores[1] &&
                            previous.values[0] == frontier.values[0] &&
                            previous.values[1] == frontier.values[1];
      service->completion.frontier = frontier;
      if (complete) {
        loom_serve_text_row_complete_reserve(selected->row);
        *out_result = TEXT_ADMISSION_READY;
      } else {
        status = loom_serve_text_await_work(service, TEXT_WORK_RESERVE);
        break;
      }
    }
    if (!iree_status_is_ok(status) || *out_result == TEXT_ADMISSION_READY) {
      break;
    }
    // Pending local maintenance contributes to shared reclamation readiness.
    // Submit it before parking, or this request could wait on its own trim.
    status = loom_serve_text_submit_trim(service);
    if (!iree_status_is_ok(status) ||
        service->completion.work != TEXT_WORK_NONE) {
      break;
    }
    if (loom_runtime_residency_cache_is_reclaiming(loom_runtime_residency_cache(
            loom_serve_text_model_residency(service->model)))) {
      *out_result = TEXT_ADMISSION_QUEUED;
      break;
    }
    if (!loom_serve_text_prefix_cache_evict(&service->prefixes,
                                            service->pending.prepared.prefix)) {
      bool parked = false;
      status = loom_serve_text_park_idle(service, selected, mode, reservation,
                                         &parked);
      if (!iree_status_is_ok(status) || parked) {
        break;
      }
      if (!loom_serve_text_session_cache_evict(
              &service->cache, service->row_count, service->sessions, selected,
              service->pending.prepared.cached, &service->telemetry)) {
        break;
      }
    }
    service->pool.trim.pending = true;
  }
  return status;
}

// The row one logical request occupies on every shard of its ring.
//
// An unsharded deployment and a request with no ring identity keep the
// candidate ordinary selection chose. For a ring request this offers that
// candidate and then takes whatever the ring answers: the first shard to ask
// establishes the row and every later shard adopts it. Without that adoption
// each shard runs its own LRU over its own arrival order, and two endpoints
// handed the same four requests simultaneously choose different permutations -
// after which the peer reduce sums one request's hidden state into another's,
// each card arithmetically correct for the request IT put in that position.
//
// A ring request claims only once its input is prepared, so the candidate can
// be the row holding its history rather than the oldest idle row.
//
// out_wait distinguishes "no row for this request yet" from "no row at all".
// Capacity pressure is the latter and the caller may evict for it; a pinned row
// a peer still holds is the former and eviction cannot help, because the
// occupant is that peer's view of a request that will retire on its own.
static loom_serve_text_session_t* loom_serve_text_select_row(
    loom_serve_text_service_t* service,
    const loom_serve_text_pending_request_t* pending,
    loom_serve_text_session_t* candidate, bool* out_wait) {
  *out_wait = false;
  if (!loom_serve_text_shard_is_ringed(&service->shard) ||
      !pending->ring_sequence) {
    return candidate;
  }
  const iree_host_size_t candidate_row =
      candidate ? loom_serve_text_row_index(candidate->row)
                : LOOM_SERVE_TEXT_SHARD_ROW_NONE;
  iree_host_size_t row = LOOM_SERVE_TEXT_SHARD_ROW_NONE;
  iree_status_t status = service->shard.vtable->claim_row(
      service->shard.self, pending->ring_sequence, service->shard.index,
      candidate_row, service->row_count, &row);
  if (!iree_status_is_ok(status)) {
    // A full claim table is a configuration fault, not a request fault, and
    // the only safe response is to stop admitting rather than to place this
    // request at a position its peers did not agree to.
    loom_serve_text_telemetry_fail(&service->telemetry, status);
    iree_status_ignore(status);
    *out_wait = true;
    return NULL;
  }
  if (row == LOOM_SERVE_TEXT_SHARD_ROW_NONE) {
    // No shard of the ring has an idle row to offer yet. This is capacity.
    return NULL;
  }
  if (row == candidate_row) {
    return candidate;
  }
  loom_serve_text_session_t* session = loom_serve_text_session_select_row(
      service->row_count, service->sessions, row);
  *out_wait = session == NULL;
  return session;
}

// Places the prepared request in its ring's row of record, matching its input
// against that row when the ring chose a different one than |candidate|.
static loom_serve_text_session_t* loom_serve_text_pin_prepared(
    loom_serve_text_service_t* service, loom_serve_text_session_t* candidate,
    bool* out_wait) {
  loom_serve_text_session_t* session = loom_serve_text_select_row(
      service, service->pending.prepared.request, candidate, out_wait);
  if (session && session != candidate) {
    session =
        loom_serve_text_pending_queue_match_session(&service->pending, session);
  }
  return session;
}

static iree_status_t loom_serve_text_prepare_admission(void* user_data) {
  loom_serve_text_service_t* service = user_data;
  IREE_RETURN_IF_ERROR(loom_serve_text_pending_queue_prepare(
      &service->pending, service->name, service->default_max_tokens,
      service->row_count, service->sessions, &service->pool.geometry,
      &service->cpu_rejection));
  if (iree_status_is_ok(service->cpu_rejection)) {
    bool wait = false;
    service->pending.prepared.resolved_session = loom_serve_text_pin_prepared(
        service, service->pending.prepared.resolved_session, &wait);
  }
  return iree_ok_status();
}

// The detached history a request continues. A parked one that recomputing
// beats is released here, before any input is prepared against it, so the
// request prefills in full instead of waking it.
static loom_serve_text_session_cache_entry_t* loom_serve_text_select_cached(
    loom_serve_text_service_t* service,
    const loom_serve_text_pending_request_t* pending) {
  loom_serve_text_session_cache_entry_t* cached =
      loom_serve_text_session_cache_find(&service->cache, pending->name);
  if (!cached || cached->endpoint.pending || pending->checkpoint ||
      !loom_serve_text_eviction_recomputes_entry(&service->eviction, cached)) {
    return cached;
  }
  loom_serve_text_session_cache_release(&service->cache, cached,
                                        &service->telemetry);
  service->pool.trim.pending = true;
  return NULL;
}

// The owner lends idle rows and the selected request's host storage. A running
// epoch owns active rows and independent transfer buffers; its completion
// remains unconsumed until this job releases the shared model invocation. A
// suspension in flight holds detached histories no request may borrow yet.
static bool loom_serve_text_begin_preparation_at(
    loom_serve_text_service_t* service, iree_host_size_t index) {
  if (!service->pending.count || service->pending.prepared.session ||
      service->completion.work == TEXT_WORK_PARK) {
    return false;
  }
  loom_serve_text_pending_request_t* pending = service->pending.values[index];
  if (pending->prefix.producer) {
    // Reconsider after device retirement, before borrowing an idle row.
    return false;
  }
  if (loom_serve_text_media_projector_borrows(service->projector,
                                              pending->media)) {
    return false;
  }
  if (pending->continuation.session) {
    service->pending.prepared.request = pending;
    service->pending.prepared.index = index;
    service->pending.prepared.session = pending->continuation.session;
    service->pending.prepared.cached = pending->continuation.cached;
    service->pending.prepared.prefix = pending->continuation.prefix;
    service->pending.prepared.restored_bytes =
        pending->continuation.restored_bytes;
    return true;
  }
  loom_serve_text_session_t* session = loom_serve_text_session_select(
      service->row_count, service->sessions, pending->name);
  if (!session) {
    return loom_serve_text_service_capacity_begin(service);
  }
  if (session->preparing) {
    return false;
  }
  service->pending.prepared.request = pending;
  service->pending.prepared.index = index;
  service->pending.prepared.session = session;
  service->pending.prepared.cached =
      loom_serve_text_select_cached(service, pending);
  // Full prompts are independent of row eviction. Pins stay borrowed while
  // queued. Only a sequence append needs to revalidate its live position.
  bool current = pending->input.token_storage != NULL;
  if (current && pending->sequence.append && !pending->checkpoint) {
    const loom_serve_text_input_prefix_t prefix =
        loom_serve_text_pending_queue_prefix(&service->pending, session);
    current =
        prefix.completion && prefix.position == pending->sequence.position;
  }
  if (current) {
    bool wait = false;
    session = loom_serve_text_pin_prepared(
        service,
        loom_serve_text_pending_queue_match(
            &service->pending, service->row_count, service->sessions),
        &wait);
    if (!session) {
      memset(&service->pending.prepared, 0, sizeof(service->pending.prepared));
      // The ring's row of record for this request is still held by a peer, or
      // the claim table is full. Neither is capacity pressure this service can
      // relieve, and both resolve as the occupant retires, so make no progress
      // and let the next owner turn ask again.
      return wait ? false : loom_serve_text_service_capacity_begin(service);
    }
    service->pending.prepared.session = session;
    return true;
  }
  if (service->completion.work == TEXT_WORK_NONE) {
    loom_serve_text_observe(service, "prepare");
  }
  loom_serve_text_schedule_cpu(service, TEXT_CPU_WORK_PREPARE,
                               loom_serve_text_prepare_admission);
  return true;
}

bool loom_serve_text_begin_preparation(loom_serve_text_service_t* service) {
  return loom_serve_text_begin_preparation_at(
      service, service->pending.admission.cursor);
}

static iree_status_t loom_serve_text_retain_selected(
    loom_serve_text_service_t* service, bool* out_ready) {
  *out_ready = true;
  if (service->pending.prepared.request->continuation.session) {
    return iree_ok_status();
  }
  loom_serve_text_session_t* session = service->pending.prepared.session;
  if (!service->cache.capacity || !session->lifetime.name[0] ||
      !loom_serve_text_session_has_history(session) ||
      iree_string_view_equal(service->pending.prepared.request->name,
                             iree_make_cstring_view(session->lifetime.name))) {
    return iree_ok_status();
  }
  *out_ready = false;
  if (service->cache.count > service->cache.capacity) {
    return iree_ok_status();
  }
  if (service->cache.count == service->cache.capacity &&
      !service->pending.prepared.cached) {
    loom_serve_text_session_cache_entry_t* oldest =
        loom_serve_text_session_cache_oldest(&service->cache, NULL);
    if (!oldest) {
      return iree_ok_status();
    }
    loom_serve_text_session_cache_release(&service->cache, oldest,
                                          &service->telemetry);
    service->pool.trim.pending = true;
  }
  loom_serve_text_observe(service, "retain");
  IREE_RETURN_IF_ERROR(loom_serve_text_session_cache_submit(
      &service->cache, session, &service->pending.prepared.detaching,
      &service->completion.frontier));
  return loom_serve_text_await_work(service, TEXT_WORK_RETAIN);
}

void loom_serve_text_complete_retention(loom_serve_text_service_t* service) {
  loom_serve_text_session_t* session = service->pending.prepared.session;
  loom_serve_text_session_cache_publish(service->pending.prepared.detaching,
                                        session);
  service->pending.prepared.detaching = NULL;
  loom_serve_text_row_reset_retired(session->row);
  service->pool.trim.pending = true;
}

// A voluntary delay never prevents probing later arrivals at the FIFO limit.
static bool loom_serve_text_can_defer_prefix(
    const loom_serve_text_pending_queue_t* queue) {
  return queue->count == 1 ||
         queue->admission.overtakes < queue->admission.budget;
}

static bool loom_serve_text_prefill_is_runnable(
    const loom_serve_text_session_t* session) {
  const loom_serve_text_consumer_t consumer = session->request.consumer;
  return consumer.self &&
         session->request.phase == LOOM_SERVE_TEXT_REQUEST_PREFILL &&
         !session->request.publication.diagnostic.code &&
         consumer.vtable->is_open(consumer.self) &&
         !consumer.vtable->is_blocked(consumer.self);
}

// A cold miss may follow one older prefill. Verify enough common input for
// the first eligible capture, then try the last whole window at which the
// producer would still have private input for selection. These comparisons
// bound the delay. Only a retired cache entry establishes actual reuse.
static bool loom_serve_text_follow_prefill(
    const loom_serve_text_service_t* service,
    loom_serve_text_pending_request_t* pending) {
  const iree_host_size_t window =
      loom_serve_text_prefill_window(&service->scheduling);
  const iree_host_size_t first =
      iree_max(window, service->pool.geometry.block_size);
  // A producer's runnability reads its client's backpressure, which only the
  // shard that accepted the request sees, so ring shards would defer apart.
  if (!window || pending->input.count <= first ||
      loom_serve_text_shard_is_ringed(&service->shard) ||
      !loom_serve_text_can_defer_prefix(&service->pending)) {
    return false;
  }
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    const loom_serve_text_session_t* producer = service->sessions[i];
    const iree_host_size_t count = producer->request.input.count;
    if (producer->lifetime.serial >= pending->receipt.serial ||
        producer->request.retained_count || count <= first ||
        producer->request.input.offset >= first ||
        !loom_serve_text_prefill_is_runnable(producer) ||
        !loom_serve_text_chat_media_equal(&producer->request.chat,
                                          &pending->chat)) {
      continue;
    }
    const int32_t* tokens =
        iree_vm_buffer_const_data(producer->request.input.storage);
    if (memcmp(tokens, pending->input.tokens, first * sizeof(*tokens))) {
      continue;
    }
    const iree_host_size_t late = (count - 1) / window * window;
    pending->prefix.producer = producer;
    pending->prefix.serial = producer->lifetime.serial;
    pending->prefix.matched_count = first;
    if (late > first && late < pending->input.count &&
        !memcmp(tokens + first, pending->input.tokens + first,
                (late - first) * sizeof(*tokens))) {
      pending->prefix.matched_count = late;
    }
    return true;
  }
  return false;
}

// Packed peers can shift either cut. After the first opportunity, keep
// following only while the original capture still exists and a full next
// window cannot overrun the verified match and replace a useful endpoint.
static bool loom_serve_text_prefix_pending(
    const loom_serve_text_service_t* service,
    const loom_serve_text_pending_request_t* pending) {
  const loom_serve_text_session_t* producer = pending->prefix.producer;
  if (producer->lifetime.serial != pending->prefix.serial ||
      !loom_serve_text_prefill_is_runnable(producer) ||
      !loom_serve_text_can_defer_prefix(&service->pending)) {
    return false;
  }
  const iree_host_size_t window =
      loom_serve_text_prefill_window(&service->scheduling);
  const iree_host_size_t offset = producer->request.input.offset;
  if (offset < iree_max(window, service->pool.geometry.block_size)) {
    return true;
  }
  return offset <= pending->prefix.matched_count - window &&
         loom_serve_text_prefix_reference_unchanged(
             &producer->request.prefix.created);
}

// Resolves automatic sharing before reserving state or projecting any media.
// A continuation already owns its selected endpoint. Other retries search
// again because the cache can change between attempts.
static bool loom_serve_text_defer_for_prefix(
    loom_serve_text_service_t* service) {
  loom_serve_text_pending_request_t* pending =
      service->pending.prepared.request;
  if (!service->prefixes.capacity || pending->continuation.session ||
      pending->prefix.mode == LOOM_SERVE_TEXT_PENDING_PREFIX_REPLAY ||
      loom_serve_text_pending_session_position(pending) ||
      pending->checkpoint) {
    return false;
  }
  service->pending.prepared.prefix = loom_serve_text_prefix_cache_find(
      &service->prefixes, &pending->chat, pending->input.count,
      pending->input.tokens);
  if (pending->prefix.mode != LOOM_SERVE_TEXT_PENDING_PREFIX_AUTO ||
      service->pending.prepared.index != service->pending.admission.cursor) {
    return false;
  }
  pending->prefix.mode = LOOM_SERVE_TEXT_PENDING_PREFIX_LOOKUP;
  return !service->pending.prepared.prefix &&
         loom_serve_text_follow_prefill(service, pending);
}

// Prepare only the media that remains after prefix elision.
static iree_status_t loom_serve_text_prepare_media(
    loom_serve_text_service_t* service, bool* out_ready,
    bool* out_state_capacity) {
  *out_ready = true;
  *out_state_capacity = false;
  if (service->scheduling.model_mode == LOOM_SERVE_TEXT_MODE_ENCODE) {
    return iree_ok_status();
  }
  loom_serve_text_pending_request_t* pending =
      service->pending.prepared.request;
  const iree_host_size_t consumed =
      loom_serve_text_pending_queue_input_origin(&service->pending);
  if (!pending->media) {
    bool needed = false;
    for (iree_host_size_t i = 0; i < pending->input.media_span_count; ++i) {
      const loom_serve_text_media_span_t* span = &pending->input.media_spans[i];
      needed |=
          (iree_host_size_t)span->input_offset + span->input_count > consumed;
    }
    if (!needed) {
      return iree_ok_status();
    }
    if (!service->image) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "model does not accept image input");
    }
    IREE_RETURN_IF_ERROR(loom_serve_text_media_request_allocate(
        &pending->chat, service->host_allocator, &pending->media));
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_text_media_request_take_status(pending->media));
  *out_ready = loom_serve_text_media_request_bind(pending->media,
                                                  &pending->input, consumed);
  if (*out_ready) {
    return iree_ok_status();
  }
  if (!pending->continuation.session) {
    // Prepared media consumers form a leading contiguous cohort. Reserving
    // past an unprepared request could consume its completion capacity while
    // FIFO/overtake policy prevents the later consumer from releasing it.
    for (iree_host_size_t i = 0; i < service->pending.prepared.index; ++i) {
      if (!service->pending.values[i]->continuation.session) {
        return iree_ok_status();
      }
    }
    // Tokenization may finish alongside an epoch. Protect the native
    // continuation only after that epoch returns the shared model owner.
    if (service->completion.work != TEXT_WORK_NONE) {
      return iree_ok_status();
    }
    bool retained = false;
    IREE_RETURN_IF_ERROR(loom_serve_text_retain_selected(service, &retained));
    if (!retained) {
      *out_state_capacity = service->completion.work == TEXT_WORK_NONE;
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_serve_text_submit_trim(service));
    if (service->completion.work != TEXT_WORK_NONE) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_serve_text_pending_continuation_prepare(
        service->pending.prepared.session, service->pending.prepared.cached,
        service->pending.prepared.prefix,
        pending->checkpoint ? pending->checkpoint->state : NULL,
        loom_serve_text_pending_session_position(pending), pending->reservation,
        &pending->continuation));
    if (!pending->continuation.session) {
      *out_state_capacity = true;
      return iree_ok_status();
    }
    service->pending.prepared.restored_bytes =
        pending->continuation.restored_bytes;
  }
  if (!service->media_preparation_end &&
      loom_serve_text_media_projector_is_collecting(service->projector)) {
    service->media_preparation_end =
        service->pending.values[service->pending.count - 1]->receipt.serial;
  }
  if (!service->projector) {
    loom_service_finite_model_t* model = NULL;
    iree_status_t status =
        loom_service_finite_component_prepare(service->image, &model);
    if (!iree_status_is_ok(status)) {
      // Registration/source preparation is service availability, not a defect
      // in this HTTP payload. Preserve the component's original diagnostic.
      return iree_status_join(
          iree_make_status(IREE_STATUS_UNAVAILABLE,
                           "image component is unavailable"),
          status);
    }
    if (!model) {
      return iree_ok_status();
    }
    iree_host_size_t capacity = 0;
    if (!iree_host_size_checked_mul(service->pending.capacity,
                                    pending->chat.policy->images.maximum_count,
                                    &capacity)) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "image queue extent overflow");
    }
    IREE_RETURN_IF_ERROR(loom_serve_text_media_projector_allocate(
        model, capacity, service->readiness.executor,
        service->readiness.proactor, service->readiness.observer,
        service->host_allocator, &service->projector));
  }
  uint64_t consumer_bytes = 0;
  IREE_RETURN_IF_ERROR(loom_serve_text_reservation_memory_footprint(
      &pending->continuation.reservation, &consumer_bytes));
  loom_serve_text_media_projector_offer(service->projector, pending->media,
                                        consumer_bytes);
  return loom_serve_text_media_request_take_status(pending->media);
}

static void loom_serve_text_reject_prepared(loom_serve_text_service_t* service,
                                            iree_status_t rejection) {
  loom_serve_text_pending_request_t* pending =
      service->pending.prepared.request;
  const iree_host_size_t index = service->pending.prepared.index;
  loom_serve_text_media_projector_cancel(service->projector, pending->media);
  loom_serve_text_pending_request_reject(pending, &service->telemetry,
                                         rejection, service->host_allocator);
  loom_serve_text_pending_remove(service, index);
}

iree_status_t loom_serve_text_complete_preparation(
    loom_serve_text_service_t* service, loom_runtime_service_flags_t flags,
    iree_status_t task_status, iree_status_t rejection) {
  loom_serve_text_pending_request_t* pending =
      service->pending.prepared.request;
  const iree_host_size_t index = service->pending.prepared.index;
  const bool cancelled =
      iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING) ||
      !pending->consumer.vtable->is_open(pending->consumer.self);
  if (!iree_status_is_ok(task_status)) {
    iree_status_free(rejection);
    return task_status;
  }
  if (cancelled) {
    if (!iree_status_is_ok(rejection)) {
      loom_serve_text_telemetry_diagnose(&service->telemetry,
                                         pending->receipt.serial, rejection);
    }
    loom_serve_text_pending_cancel(service, index);
  } else if (!iree_status_is_ok(rejection)) {
    loom_serve_text_reject_prepared(service, rejection);
  } else if (!service->pending.prepared.resolved_session) {
    // The ring has no row this shard can take yet. The request stays queued
    // with its input prepared and asks again on a later turn.
    memset(&service->pending.prepared, 0, sizeof(service->pending.prepared));
  } else {
    service->pending.prepared.session =
        service->pending.prepared.resolved_session;
    const loom_service_text_admission_record_t value = {
        .row =
            loom_serve_text_row_index(service->pending.prepared.session->row),
        .retained_tokens = loom_serve_text_pending_session_position(pending),
        .appended_tokens = pending->input.count - pending->session_prefix_count,
        .reservation_tokens = pending->reservation,
        .max_tokens = pending->input.max_tokens,
        .prepare_ns = pending->prepare_duration};
    loom_service_text_record(service->telemetry.stream,
                             &LOOM_SERVICE_TEXT_PREPARED,
                             pending->receipt.serial, &value, sizeof(value));
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_text_admit_request(
    loom_serve_text_service_t* service, loom_runtime_service_flags_t flags) {
  loom_serve_text_pending_request_t* pending =
      service->pending.prepared.request;
  if (iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING) ||
      !pending->consumer.vtable->is_open(pending->consumer.self)) {
    loom_serve_text_reset_session(service, service->pending.prepared.session);
    loom_serve_text_pending_cancel(service, service->pending.prepared.index);
    return iree_ok_status();
  }
  loom_serve_text_eviction_wake_end(&service->eviction, iree_time_now());
  // Detach obsolete media loans before moving request ownership to the row.
  loom_serve_text_media_projector_cancel(service->projector, pending->media);
  if (service->pending.prepared.prefix) {
    loom_serve_text_prefix_cache_touch(&service->prefixes,
                                       service->pending.prepared.prefix);
  }
  const iree_status_t status = loom_serve_text_pending_queue_admit(
      &service->pending, &service->cache, service->name);
  loom_serve_text_pending_observe(service);
  return status;
}

iree_status_t loom_serve_text_complete_reservation(
    loom_serve_text_service_t* service, loom_runtime_service_flags_t flags) {
  loom_serve_text_row_complete_reserve(service->pending.prepared.session->row);
  return loom_serve_text_admit_request(service, flags);
}

iree_status_t loom_serve_text_admit_pending(loom_serve_text_service_t* service,
                                            loom_runtime_service_flags_t flags,
                                            bool allow_preparation) {
  // A tail can hold an unsubmitted residency turn across several publications.
  // Restore FIFO priority when an earlier follower can revisit the cache.
  for (iree_host_size_t i = 0; i < service->pending.admission.cursor; ++i) {
    loom_serve_text_pending_request_t* earlier = service->pending.values[i];
    if (earlier->prefix.producer &&
        !loom_serve_text_prefix_pending(service, earlier)) {
      earlier->prefix.producer = NULL;
      loom_runtime_residency_cancel_admission(
          loom_serve_text_model_residency(service->model));
      memset(&service->pending.prepared, 0, sizeof(service->pending.prepared));
      service->pending.admission.cursor = 0;
      break;
    }
  }
  // Cancellation can leave a completed full-cache exchange without its
  // incoming admission. Settle that excess here, never in terminal teardown's
  // host-only pending removal while device ownership may remain unresolved.
  if (!service->pending.prepared.session &&
      service->cache.count > service->cache.capacity) {
    // A media continuation can own the incoming endpoint between selected
    // attempts. Its eventual admission consumes that entry and settles the
    // exchange without evicting the outgoing history.
    bool incoming = false;
    for (iree_host_size_t i = 0; i < service->pending.count; ++i) {
      incoming |= service->pending.values[i]->continuation.cached != NULL;
    }
    loom_serve_text_session_cache_entry_t* oldest =
        incoming ? NULL
                 : loom_serve_text_session_cache_oldest(&service->cache, NULL);
    if (oldest) {
      loom_serve_text_session_cache_release(&service->cache, oldest,
                                            &service->telemetry);
      service->pool.trim.pending = true;
    }
  }
  iree_status_t status = iree_ok_status();
  while (service->pending.count && iree_status_is_ok(status)) {
    if (!service->pending.prepared.session) {
      loom_serve_text_pending_request_t* selected =
          service->pending.values[service->pending.admission.cursor];
      if (selected->prefix.producer) {
        if (loom_serve_text_prefix_pending(service, selected)) {
          if (loom_serve_text_admission_blocked(&service->pending.admission,
                                                service->pending.count)) {
            continue;
          }
          break;
        }
        selected->prefix.producer = NULL;
      }
      if (allow_preparation) {
        loom_serve_text_begin_preparation(service);
      }
      if (!service->pending.prepared.session ||
          loom_serve_text_has_work(service)) {
        break;
      }
    }
    loom_serve_text_pending_request_t* pending =
        service->pending.prepared.request;
    if (loom_serve_text_defer_for_prefix(service)) {
      memset(&service->pending.prepared, 0, sizeof(service->pending.prepared));
      continue;
    }
    loom_serve_text_session_t* session = service->pending.prepared.session;
    const iree_host_size_t retained_count =
        loom_serve_text_pending_session_position(pending);
    const iree_host_size_t reservation = pending->reservation;
    bool media_ready = true;
    bool state_capacity = false;
    const iree_status_t media_status =
        loom_serve_text_prepare_media(service, &media_ready, &state_capacity);
    if (!iree_status_is_ok(media_status)) {
      loom_serve_text_reject_prepared(service, media_status);
      continue;
    }
    if (service->completion.work != TEXT_WORK_NONE) {
      break;
    }
    if (service->pending.prepared.index != service->pending.admission.cursor) {
      // Lookahead may reserve a future consumer and gather its images, but it
      // cannot admit text work or spend admission-policy overtaking credit.
      if (state_capacity && service->projector) {
        service->media_preparation_end = 0;
        loom_serve_text_media_projector_start(service->projector);
      }
      memset(&service->pending.prepared, 0, sizeof(service->pending.prepared));
      continue;
    }
    if (!media_ready && !state_capacity) {
      memset(&service->pending.prepared, 0, sizeof(service->pending.prepared));
      if (loom_serve_text_admission_blocked(&service->pending.admission,
                                            service->pending.count)) {
        continue;
      }
      break;
    }
    bool retained = false;
    if (!state_capacity) {
      status = loom_serve_text_retain_selected(service, &retained);
      state_capacity = !retained;
    }
    if (!iree_status_is_ok(status) ||
        service->completion.work != TEXT_WORK_NONE) {
      break;
    }
    const loom_serve_text_checkpoint_t* checkpoint =
        pending->checkpoint ? pending->checkpoint->state : NULL;
    if (!checkpoint && retained_count && service->pending.prepared.cached) {
      checkpoint = service->pending.prepared.cached->endpoint.state;
    }
    if (!checkpoint && !retained_count) {
      if (service->pending.prepared.prefix) {
        checkpoint = service->pending.prepared.prefix->state;
      }
    }
    if (!pending->continuation.session) {
      service->pending.prepared.restored_bytes =
          checkpoint ? loom_serve_text_checkpoint_suspended_bytes(checkpoint)
                     : 0;
    }
    loom_serve_text_admission_result_t admission =
        TEXT_ADMISSION_STATE_CAPACITY;
    if (!state_capacity) {
      status =
          loom_serve_text_reclaim_idle(service, session, checkpoint,
                                       retained_count, reservation, &admission);
    }
    if (iree_status_is_data_loss(status)) {
      status = loom_serve_text_reject_prepared(service, status);
      continue;
    }
    if (!iree_status_is_ok(status) ||
        service->completion.work != TEXT_WORK_NONE) {
      break;
    }
    if (admission == TEXT_ADMISSION_QUEUED) {
      break;
    }
    if (admission == TEXT_ADMISSION_CAPACITY ||
        admission == TEXT_ADMISSION_STATE_CAPACITY) {
      if (service->pending.prepared.prefix) {
        // Opportunistic sharing must not make an otherwise fitting request
        // impossible. The original full replay tokens remain unchanged.
        loom_serve_text_pending_continuation_deinitialize(
            &pending->continuation);
        if (!service->pending.prepared.prefix->pending) {
          loom_serve_text_prefix_cache_release(
              &service->prefixes, service->pending.prepared.prefix);
        }
        service->pending.prepared.prefix = NULL;
        pending->prefix.mode = LOOM_SERVE_TEXT_PENDING_PREFIX_REPLAY;
        service->pool.trim.pending = true;
        continue;
      }
      if (state_capacity &&
          (loom_serve_text_prefix_cache_evict(&service->prefixes, NULL) ||
           loom_serve_text_session_cache_evict(
               &service->cache, service->row_count, service->sessions, session,
               service->pending.prepared.cached, &service->telemetry))) {
        service->pool.trim.pending = true;
        continue;
      }
      if (state_capacity && service->projector) {
        service->media_preparation_end = 0;
        loom_serve_text_media_projector_start(service->projector);
      }
      bool active =
          loom_serve_text_media_projector_is_pending(service->projector);
      for (iree_host_size_t i = 0; i < service->pending.count; ++i) {
        active |= service->pending.values[i] != pending &&
                  service->pending.values[i]->continuation.session != NULL;
      }
      for (iree_host_size_t i = 0; i < service->row_count; ++i) {
        active |= service->sessions[i]->request.consumer.self != NULL;
      }
      if (active) {
        if (admission == TEXT_ADMISSION_CAPACITY) {
          break;
        }
        const iree_host_size_t previous = service->pending.admission.cursor;
        const bool probe = loom_serve_text_admission_blocked(
            &service->pending.admission, service->pending.count);
        if (previous != service->pending.admission.cursor) {
          loom_runtime_residency_cancel_admission(
              loom_serve_text_model_residency(service->model));
          memset(&service->pending.prepared, 0,
                 sizeof(service->pending.prepared));
        }
        if (probe) {
          continue;
        }
        break;
      }
      loom_serve_text_reject_prepared(
          service,
          iree_make_status(
              IREE_STATUS_RESOURCE_EXHAUSTED,
              "retained state leaves insufficient completion capacity; "
              "release a checkpoint, lower max_tokens, or use elastic backing "
              "with a larger memory budget"));
      continue;
    }
    status = loom_serve_text_admit_request(service, flags);
  }
  return status;
}

void loom_serve_text_pending_push(
    loom_serve_text_service_t* service, loom_serve_text_submission_t submission,
    loom_serve_text_protocol_t protocol,
    loom_serve_text_checkpoint_entry_t* checkpoint,
    const loom_serve_text_sequence_t* sequence,
    loom_serve_text_shard_sequence_t ring_sequence,
    loom_serve_text_receipt_t receipt) {
  loom_serve_text_pending_queue_push(&service->pending, submission, protocol,
                                     checkpoint, sequence, ring_sequence,
                                     receipt);
  loom_serve_text_pending_observe(service);
}

iree_status_t loom_serve_text_shard_fan_out(
    loom_serve_text_service_t* service, iree_string_view_t body,
    iree_string_view_t name, iree_string_view_t checkpoint,
    loom_serve_text_shard_sequence_t* out_sequence) {
  *out_sequence = 0;
  if (!loom_serve_text_shard_is_ringed(&service->shard)) {
    return iree_ok_status();
  }
  iree_status_t own = loom_serve_text_checkpoint_entry_verify(
      loom_serve_text_checkpoint_registry_find(&service->checkpoints,
                                               checkpoint));
  iree_status_t peers = service->shard.vtable->check(
      service->shard.self, service->shard.index, name, checkpoint);
  if (!iree_status_is_ok(own) && !iree_status_is_deferred(own)) {
    iree_status_free(peers);
    return own;
  }
  if (!iree_status_is_ok(peers) && !iree_status_is_deferred(peers)) {
    iree_status_free(own);
    return peers;
  }
  if (!iree_status_is_ok(own) || !iree_status_is_ok(peers)) {
    iree_status_free(own);
    iree_status_free(peers);
    return iree_status_from_code(IREE_STATUS_DEFERRED);
  }
  const loom_serve_text_shard_sequence_t sequence =
      service->shard.vtable->mint(service->shard.self);
  IREE_RETURN_IF_ERROR(
      service->shard.vtable->mirror(service->shard.self, service->shard.index,
                                    sequence, body, name, checkpoint));
  *out_sequence = sequence;
  return iree_ok_status();
}

// Lookahead prepares only the already-observed queue window. It never changes
// the admission cursor or spends/replenishes overtaking credit.
iree_status_t loom_serve_text_media_lookahead(
    loom_serve_text_service_t* service, bool* out_progress) {
  if (!service->media_preparation_end || service->pending.prepared.session ||
      service->cpu_work != TEXT_CPU_WORK_NONE ||
      (service->completion.work != TEXT_WORK_NONE &&
       service->completion.work != TEXT_WORK_EPOCH &&
       service->completion.work != TEXT_WORK_EPOCH_ALLOCATIONS)) {
    return iree_ok_status();
  }
  iree_status_t status = iree_ok_status();
  bool preparing = false;
  for (iree_host_size_t i = 0;
       i < service->pending.count && iree_status_is_ok(status); ++i) {
    const loom_serve_text_pending_request_t* request =
        service->pending.values[i];
    if (request->receipt.serial > service->media_preparation_end) {
      break;
    }
    if (request->continuation.session) {
      if (service->projector) {
        uint64_t consumer_bytes = 0;
        status = loom_serve_text_reservation_memory_footprint(
            &request->continuation.reservation, &consumer_bytes);
        if (iree_status_is_ok(status)) {
          loom_serve_text_media_projector_offer(service->projector,
                                                request->media, consumer_bytes);
        }
      }
      continue;
    }
    preparing = (!request->input.token_storage || request->media) &&
                loom_serve_text_begin_preparation_at(service, i);
    *out_progress |= preparing;
    // An earlier text-only, unavailable-row, or capacity-blocked request is
    // a cohort boundary, not a gap for later consumers to reserve across.
    break;
  }
  if (iree_status_is_ok(status) && !preparing && service->projector) {
    service->media_preparation_end = 0;
    *out_progress |= loom_serve_text_media_projector_start(service->projector);
  }
  return status;
}
