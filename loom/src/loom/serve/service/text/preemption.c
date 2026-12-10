// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/preemption.h"

#include <string.h>

#include "loom/serve/service/text/eviction.h"
#include "loom/serve/service/text/request_admission.h"
#include "loom/serve/service/text/reservation.h"
#include "loom/service/telemetry/record.h"

// Submissions a request runs after admission or a resume before it can be
// suspended, so two requests cannot trade a row back and forth every packet.
#define LOOM_SERVE_TEXT_PREEMPTION_RUNS 8

bool loom_serve_text_preemption_is_parked(
    const loom_serve_text_session_t* session) {
  const loom_serve_text_suspension_phase_t phase =
      session->request.suspension.phase;
  return phase == LOOM_SERVE_TEXT_SUSPENSION_DRAINING ||
         phase == LOOM_SERVE_TEXT_SUSPENSION_SUSPENDED ||
         phase == LOOM_SERVE_TEXT_SUSPENSION_RESUMING;
}

bool loom_serve_text_preemption_is_unplaced(
    const loom_serve_text_session_t* session) {
  const loom_serve_text_suspension_phase_t phase =
      session->request.suspension.phase;
  return phase == LOOM_SERVE_TEXT_SUSPENSION_UNPLACED ||
         phase == LOOM_SERVE_TEXT_SUSPENSION_PLACING;
}

bool loom_serve_text_preemption_is_active(
    const loom_serve_text_session_t* session) {
  return session->request.consumer.self &&
         session->request.suspension.phase !=
             LOOM_SERVE_TEXT_SUSPENSION_SUSPENDED;
}

static bool loom_serve_text_preemption_enabled(
    const loom_serve_text_service_t* service) {
  loom_runtime_snapshot_store_stats_t stats;
  return loom_serve_text_model_spill_stats(service->model, &stats) &&
         loom_serve_text_model_pool_usage(service->model).block_size != 0;
}

static bool loom_serve_text_preemption_ringed(
    const loom_serve_text_service_t* service) {
  return loom_serve_text_shard_is_ringed(&service->shard) &&
         service->shard.vtable->suspend;
}

// Request order: ring sequence on a ring, receipt serial off one.
static uint64_t loom_serve_text_session_key(
    const loom_serve_text_service_t* service,
    const loom_serve_text_session_t* session) {
  return loom_serve_text_preemption_ringed(service)
             ? session->request.ring_sequence
             : session->lifetime.serial;
}

static uint64_t loom_serve_text_pending_key(
    const loom_serve_text_service_t* service,
    const loom_serve_text_pending_request_t* pending) {
  return loom_serve_text_preemption_ringed(service) ? pending->ring_sequence
                                                    : pending->receipt.serial;
}

// Ring key of the rounds that resume the request from suspension |cycle|.
// Ring sequences stay below 2^40.
static loom_serve_text_shard_sequence_t loom_serve_text_resume_key(
    const loom_serve_text_session_t* session, uint32_t cycle) {
  return (UINT64_C(1) << 63) | ((uint64_t)cycle << 40) |
         (session->request.ring_sequence & ((UINT64_C(1) << 40) - 1));
}

iree_host_size_t loom_serve_text_preemption_held(
    loom_serve_text_service_t* service) {
  const iree_host_size_t queued =
      loom_serve_text_pending_queue_held(&service->pending);
  memcpy(service->preemption.held, service->pending.held,
         queued * sizeof(*service->preemption.held));
  iree_host_size_t count = queued;
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    const loom_serve_text_session_t* session = service->sessions[i];
    if (!session->request.consumer.self || !session->request.ring_sequence) {
      continue;
    }
    const uint32_t cycle = session->request.suspension.cycle;
    service->preemption.held[count++] =
        loom_serve_text_resume_key(session, cycle + 1);
    if (cycle && (loom_serve_text_preemption_is_parked(session) ||
                  session->request.suspension.phase ==
                      LOOM_SERVE_TEXT_SUSPENSION_SCHEDULED)) {
      service->preemption.held[count++] =
          loom_serve_text_resume_key(session, cycle);
    }
  }
  return count;
}

static uint64_t loom_serve_text_positions_bytes(
    const loom_serve_text_pool_usage_t* pool, iree_host_size_t positions) {
  return pool->block_size
             ? (uint64_t)iree_host_size_ceil_div(positions, pool->block_size) *
                   pool->page_bytes
             : 0;
}

// Host room left for suspended K/V: the RAM budget, then the disk budget.
static uint64_t loom_serve_text_spill_headroom(
    const loom_serve_text_service_t* service) {
  loom_runtime_snapshot_store_stats_t stats;
  if (!loom_serve_text_model_spill_stats(service->model, &stats)) {
    return 0;
  }
  if (!stats.disk_budget_bytes) {
    return UINT64_MAX;
  }
  const uint64_t ram = stats.ram_budget_bytes > stats.ram_bytes
                           ? stats.ram_budget_bytes - stats.ram_bytes
                           : 0;
  const uint64_t disk = stats.disk_budget_bytes > stats.disk_bytes
                            ? stats.disk_budget_bytes - stats.disk_bytes
                            : 0;
  return ram > UINT64_MAX - disk ? UINT64_MAX : ram + disk;
}

static void loom_serve_text_record_suspension(
    loom_serve_text_service_t* service,
    const loom_serve_text_session_t* session,
    const loom_runtime_telemetry_event_t* event, uint64_t bytes) {
  if (event == &LOOM_SERVICE_TEXT_ROW_SUSPEND) {
    ++service->preemption.suspensions;
  } else {
    ++service->preemption.resumes;
  }
  loom_runtime_snapshot_store_stats_t stats;
  loom_serve_text_model_spill_stats(service->model, &stats);
  const loom_service_text_suspension_record_t record = {
      .row = loom_serve_text_row_index(session->row),
      .ring_sequence = session->request.ring_sequence,
      .submission = session->request.suspension.submission,
      .position = loom_serve_text_row_position(session->row),
      .bytes = bytes,
      .ram_bytes = stats.ram_bytes,
      .disk_bytes = stats.disk_bytes,
  };
  loom_service_text_record(service->telemetry.stream, event,
                           session->lifetime.serial, &record, sizeof(record));
}

bool loom_serve_text_preemption_holds(loom_serve_text_service_t* service,
                                      loom_serve_text_session_t* session,
                                      bool* out_progress) {
  loom_serve_text_suspension_phase_t* phase =
      &session->request.suspension.phase;
  if (*phase == LOOM_SERVE_TEXT_SUSPENSION_NONE) {
    uint64_t submission = 0;
    loom_serve_text_shard_sequence_t beneficiary = 0;
    if (!loom_serve_text_preemption_ringed(service) ||
        !session->request.ring_sequence ||
        !service->shard.vtable->suspended(
            service->shard.self, session->request.ring_sequence,
            service->shard.index, &submission, &beneficiary)) {
      return false;
    }
    *phase = LOOM_SERVE_TEXT_SUSPENSION_SCHEDULED;
    session->request.suspension.submission = submission;
    session->request.suspension.beneficiary = beneficiary;
    ++session->request.suspension.cycle;
    session->request.suspension.round = 0;
  }
  if (*phase == LOOM_SERVE_TEXT_SUSPENSION_SCHEDULED &&
      service->ring_submissions + 1 >= session->request.suspension.submission) {
    *phase = LOOM_SERVE_TEXT_SUSPENSION_DRAINING;
    *out_progress = true;
  }
  return loom_serve_text_preemption_is_parked(session);
}

void loom_serve_text_preemption_withhold(loom_serve_text_service_t* service,
                                         uint64_t placed,
                                         loom_serve_ready_span_t* ready) {
  service->preemption.placed = placed;
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    loom_serve_text_session_t* session = service->sessions[i];
    loom_serve_text_suspension_phase_t* phase =
        &session->request.suspension.phase;
    const bool shown = i < 64 && (placed & (UINT64_C(1) << i));
    if (*phase == LOOM_SERVE_TEXT_SUSPENSION_UNPLACED) {
      if (!shown) {
        *phase = LOOM_SERVE_TEXT_SUSPENSION_PLACING;
      }
      ready[i] = (loom_serve_ready_span_t){0};
    } else if (*phase == LOOM_SERVE_TEXT_SUSPENSION_PLACING) {
      if (shown) {
        *phase = LOOM_SERVE_TEXT_SUSPENSION_NONE;
      } else {
        ready[i] = (loom_serve_ready_span_t){0};
      }
    }
  }
}

iree_status_t loom_serve_text_preemption_apply(
    loom_serve_text_service_t* service, bool* out_progress) {
  if (loom_serve_text_has_work(service) || service->epoch.count ||
      loom_serve_text_model_is_reclaiming(service->model)) {
    return iree_ok_status();
  }
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    loom_serve_text_session_t* session = service->sessions[i];
    const loom_serve_text_consumer_t consumer = session->request.consumer;
    if (!consumer.self ||
        session->request.suspension.phase !=
            LOOM_SERVE_TEXT_SUSPENSION_DRAINING ||
        session->request.phase == LOOM_SERVE_TEXT_REQUEST_FINISHING ||
        !consumer.vtable->is_open(consumer.self)) {
      continue;
    }
    iree_status_t status = loom_serve_text_row_submit_suspend(
        session->row, &service->completion.frontier);
    if (iree_status_is_resource_exhausted(status)) {
      iree_status_free(status);
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(status);
    service->preemption.moving = session;
    *out_progress = true;
    return loom_serve_text_await_work(service, TEXT_WORK_SUSPEND);
  }
  return iree_ok_status();
}

void loom_serve_text_preemption_complete_suspend(
    loom_serve_text_service_t* service) {
  loom_serve_text_session_t* session = service->preemption.moving;
  service->preemption.moving = NULL;
  loom_serve_text_row_complete_suspend(session->row);
  session->request.suspension.phase = LOOM_SERVE_TEXT_SUSPENSION_SUSPENDED;
  service->pool.trim.pending = true;
  loom_serve_text_record_suspension(
      service, session, &LOOM_SERVICE_TEXT_ROW_SUSPEND,
      loom_serve_text_row_suspended_bytes(session->row));
}

void loom_serve_text_preemption_complete_restore(
    loom_serve_text_service_t* service) {
  loom_serve_text_session_t* session = service->preemption.moving;
  service->preemption.moving = NULL;
  loom_serve_text_row_complete_resume(session->row);
  session->request.suspension.phase = LOOM_SERVE_TEXT_SUSPENSION_RESUMING;
}

static iree_status_t loom_serve_text_preemption_reserve_entries(
    loom_serve_text_service_t* service) {
  if (service->preemption.capacity >= service->row_count) {
    return iree_ok_status();
  }
  iree_allocator_free(service->host_allocator, service->preemption.entries);
  iree_allocator_free(service->host_allocator, service->preemption.victims);
  service->preemption.entries = NULL;
  service->preemption.victims = NULL;
  service->preemption.capacity = 0;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc_array(service->host_allocator, service->row_count,
                                  sizeof(*service->preemption.entries),
                                  (void**)&service->preemption.entries));
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc_array(service->host_allocator, service->row_count,
                                  sizeof(*service->preemption.victims),
                                  (void**)&service->preemption.victims));
  service->preemption.capacity = service->row_count;
  return iree_ok_status();
}

// A running request may be suspended once it is in every card's packets,
// still producing, past its anti-thrash runs and younger than |younger_than|.
static bool loom_serve_text_preemption_eligible(
    loom_serve_text_service_t* service,
    const loom_serve_text_session_t* session,
    const loom_serve_text_session_t* exclude, uint64_t younger_than) {
  const loom_serve_text_consumer_t consumer = session->request.consumer;
  if (session == exclude || !consumer.self || session->preparing ||
      session == service->pending.prepared.retaining ||
      session->request.suspension.phase != LOOM_SERVE_TEXT_SUSPENSION_NONE ||
      session->request.phase == LOOM_SERVE_TEXT_REQUEST_FINISHING ||
      !loom_serve_text_row_position(session->row) ||
      service->ring_submissions - session->request.runs_from <
          LOOM_SERVE_TEXT_PREEMPTION_RUNS ||
      loom_serve_text_session_key(service, session) <= younger_than ||
      !consumer.vtable->is_open(consumer.self)) {
    return false;
  }
  if (!loom_serve_text_preemption_ringed(service)) {
    return true;
  }
  const iree_host_size_t row = loom_serve_text_row_index(session->row);
  return row < 64 && (service->preemption.placed & (UINT64_C(1) << row));
}

bool loom_serve_text_preemption_apply_decision(
    loom_serve_text_service_t* service,
    loom_serve_text_shard_sequence_t beneficiary,
    const loom_serve_text_shard_decision_t* decision) {
  if (!loom_serve_text_preemption_ringed(service)) {
    return false;
  }
  bool named = false;
  const uint32_t count =
      iree_min(decision->value, (uint32_t)IREE_ARRAYSIZE(decision->names));
  for (uint32_t i = 0; i < count; ++i) {
    const loom_serve_text_shard_sequence_t sequence =
        loom_serve_text_eviction_named_row(decision->names[i]);
    if (sequence) {
      service->shard.vtable->suspend(service->shard.self, sequence, beneficiary,
                                     service->shard.index);
      named = true;
    }
  }
  return named;
}

// Suspends the youngest eligible requests that cover |demand| for the request
// keyed |beneficiary|, other than |exclude| and no older than |younger_than|.
// On a ring the choice is round |*round| of |round_key|.
static iree_status_t loom_serve_text_preemption_suspend_for(
    loom_serve_text_service_t* service, uint64_t beneficiary,
    loom_serve_text_shard_sequence_t round_key, uint32_t* round,
    const loom_serve_text_session_t* exclude, uint64_t younger_than,
    loom_serve_text_eviction_demand_t demand, bool* out_suspending) {
  *out_suspending = false;
  if (!beneficiary || !loom_serve_text_preemption_enabled(service) ||
      service->completion.work != TEXT_WORK_NONE) {
    return iree_ok_status();
  }
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    const loom_serve_text_suspension_phase_t phase =
        service->sessions[i]->request.suspension.phase;
    if (service->sessions[i]->request.consumer.self &&
        (phase == LOOM_SERVE_TEXT_SUSPENSION_SCHEDULED ||
         phase == LOOM_SERVE_TEXT_SUSPENSION_DRAINING)) {
      return iree_ok_status();
    }
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_preemption_reserve_entries(service));
  const loom_serve_text_pool_usage_t pool =
      loom_serve_text_model_pool_usage(service->model);
  iree_host_size_t count = 0;
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    const loom_serve_text_session_t* session = service->sessions[i];
    if (!loom_serve_text_preemption_eligible(service, session, exclude,
                                             younger_than)) {
      continue;
    }
    const uint64_t bytes = loom_serve_text_positions_bytes(
        &pool, loom_serve_text_row_pool_reclaimable(session->row));
    if (!bytes) {
      continue;
    }
    service->preemption.entries[count++] = (loom_runtime_spill_entry_t){
        .id = i,
        .bytes = bytes,
        .tier = LOOM_RUNTIME_SPILL_TIER_DEVICE_IDLE,
        .last_active_ns =
            -(int64_t)loom_serve_text_session_key(service, session),
    };
  }
  if (!count) {
    return iree_ok_status();
  }
  // A denial the estimate cannot explain still suspends the youngest.
  if (demand.free_bytes >= demand.need_bytes && pool.page_bytes) {
    demand.need_bytes = iree_max(demand.need_bytes, pool.page_bytes);
    demand.free_bytes = demand.need_bytes - 1;
  }
  loom_runtime_spill_room_result_t room;
  loom_runtime_spill_select_device_victims(
      service->preemption.entries, count, demand.need_bytes, demand.free_bytes,
      demand.capacity_bytes, service->preemption.victims, &room);
  if (room.room != LOOM_RUNTIME_SPILL_ROOM_EVICT) {
    return iree_ok_status();
  }
  const iree_host_size_t victim_count =
      iree_min(room.victim_count,
               (iree_host_size_t)LOOM_SERVE_TEXT_SHARD_DECISION_NAMES);
  uint64_t snapshot_bytes = 0;
  for (iree_host_size_t i = 0; i < victim_count; ++i) {
    const loom_serve_text_session_t* session =
        service->sessions
            [service->preemption.entries[service->preemption.victims[i]].id];
    snapshot_bytes += loom_serve_text_positions_bytes(
        &pool, loom_serve_text_row_position(session->row));
  }
  if (snapshot_bytes > loom_serve_text_spill_headroom(service) ||
      loom_serve_text_model_spill_waits(service->model, snapshot_bytes)) {
    return iree_ok_status();
  }
  if (!loom_serve_text_preemption_ringed(service)) {
    for (iree_host_size_t i = 0; i < victim_count; ++i) {
      loom_serve_text_session_t* session =
          service->sessions
              [service->preemption.entries[service->preemption.victims[i]].id];
      session->request.suspension.phase = LOOM_SERVE_TEXT_SUSPENSION_DRAINING;
      session->request.suspension.beneficiary = beneficiary;
    }
    *out_suspending = true;
    return iree_ok_status();
  }
  loom_serve_text_shard_decision_t proposal = {0};
  for (iree_host_size_t i = 0; i < victim_count; ++i) {
    loom_serve_text_eviction_name_row(
        service
            ->sessions
                [service->preemption.entries[service->preemption.victims[i]].id]
            ->request.ring_sequence,
        &proposal);
  }
  loom_serve_text_shard_decision_t decision;
  IREE_RETURN_IF_ERROR(service->shard.vtable->decide(
      service->shard.self, round_key, (*round)++, service->shard.index,
      &proposal, &decision));
  *out_suspending = loom_serve_text_preemption_apply_decision(
      service, beneficiary, &decision);
  bool acted = false;
  return loom_serve_text_follow(service, NULL, &decision, &acted);
}

iree_status_t loom_serve_text_preemption_make_room(
    loom_serve_text_service_t* service,
    loom_serve_text_pending_request_t* pending,
    const loom_serve_text_session_t* selected,
    loom_serve_text_reserve_mode_t mode, iree_host_size_t extent,
    bool* out_suspending) {
  const loom_serve_text_pool_usage_t pool =
      loom_serve_text_model_pool_usage(service->model);
  return loom_serve_text_preemption_suspend_for(
      service, loom_serve_text_pending_key(service, pending),
      pending->ring_sequence, &pending->park_round, selected, 0,
      loom_serve_text_eviction_demand(
          &pool, mode, extent, loom_serve_text_row_pool_usage(selected->row),
          loom_serve_text_row_pool_reclaimable(selected->row)),
      out_suspending);
}

// A request whose suspended K/V cannot be read back ends with that error on
// every shard of its ring.
static void loom_serve_text_preemption_fail(loom_serve_text_service_t* service,
                                            loom_serve_text_session_t* session,
                                            iree_status_t status) {
  loom_serve_text_telemetry_diagnose(
      &service->telemetry, session->lifetime.serial, iree_status_clone(status));
  loom_service_telemetry_diagnostic_capture(status,
                                            &session->request.diagnostic);
  iree_status_ignore(status);
  if (loom_serve_text_shard_is_ringed(&service->shard) &&
      session->request.ring_sequence) {
    service->shard.vtable->cancel(service->shard.self,
                                  session->request.ring_sequence);
  }
  loom_serve_text_request_cancel(service, session);
  loom_serve_text_row_reset_retired(session->row);
}

static bool loom_serve_text_beneficiary_queued(
    const loom_serve_text_service_t* service, uint64_t beneficiary) {
  for (iree_host_size_t i = 0; i < service->pending.count; ++i) {
    if (loom_serve_text_pending_key(service, service->pending.values[i]) ==
        beneficiary) {
      return true;
    }
  }
  return false;
}

static void loom_serve_text_preemption_finish_resume(
    loom_serve_text_service_t* service, loom_serve_text_session_t* session) {
  loom_serve_text_row_complete_reserve(session->row);
  session->request.runs_from = service->ring_submissions;
  if (loom_serve_text_preemption_ringed(service)) {
    service->shard.vtable->resumed(service->shard.self,
                                   session->request.ring_sequence,
                                   service->shard.index);
    session->request.suspension.phase = LOOM_SERVE_TEXT_SUSPENSION_UNPLACED;
  } else {
    session->request.suspension.phase = LOOM_SERVE_TEXT_SUSPENSION_NONE;
  }
  loom_serve_text_record_suspension(service, session,
                                    &LOOM_SERVICE_TEXT_ROW_RESUME, 0);
}

void loom_serve_text_preemption_complete_resume(
    loom_serve_text_service_t* service) {
  loom_serve_text_session_t* session = service->preemption.reserving;
  service->preemption.reserving = NULL;
  loom_serve_text_preemption_finish_resume(service, session);
}

// Makes room for a blocked resume the way admission does for a queued
// request: idle histories leave device memory first, parked where the service
// parks and dropped where it does not; only then are younger requests
// suspended.
static iree_status_t loom_serve_text_preemption_make_resume_room(
    loom_serve_text_service_t* service, loom_serve_text_session_t* head,
    loom_serve_text_reserve_mode_t mode, uint64_t key) {
  IREE_RETURN_IF_ERROR(loom_serve_text_submit_trim(service));
  if (service->completion.work != TEXT_WORK_NONE) {
    return iree_ok_status();
  }
  const iree_host_size_t extent = head->request.reserved_tokens;
  if (service->eviction.capacity) {
    loom_serve_text_shard_decision_t decision;
    loom_serve_text_eviction_propose(&service->eviction, service->model,
                                     &service->cache, NULL, head->row, mode,
                                     extent, &decision);
    if (!decision.value && service->cache.count >= service->cache.capacity) {
      loom_serve_text_eviction_propose_oldest(&service->cache, NULL, &decision);
    }
    if (decision.value &&
        loom_serve_text_model_spill_waits(
            service->model,
            loom_serve_text_eviction_decision_bytes(
                &service->eviction, &service->cache, NULL, &decision))) {
      service->spill_paused = true;
      return iree_ok_status();
    }
    loom_serve_text_session_t* row =
        service->cache.count < service->cache.capacity
            ? loom_serve_text_session_cache_oldest_row(
                  &service->cache, service->row_count, service->sessions, NULL)
            : NULL;
    if (loom_serve_text_preemption_ringed(service)) {
      if (!decision.value && row && !service->pending.prepared.retaining) {
        loom_serve_text_propose_one(LOOM_SERVE_TEXT_EVICTION_RETAIN_NAME,
                                    row->lifetime.name, &decision);
      }
      if (decision.value &&
          head->request.suspension.round < LOOM_SERVE_TEXT_SHARD_ROUNDS) {
        const loom_serve_text_shard_decision_t proposal = decision;
        IREE_RETURN_IF_ERROR(service->shard.vtable->decide(
            service->shard.self,
            loom_serve_text_resume_key(head, head->request.suspension.cycle),
            head->request.suspension.round++, service->shard.index, &proposal,
            &decision));
        loom_serve_text_preemption_apply_decision(service, key, &decision);
        bool acted = false;
        IREE_RETURN_IF_ERROR(
            loom_serve_text_follow(service, NULL, &decision, &acted));
        if (acted || service->ring_owed.value) {
          return iree_ok_status();
        }
      }
    } else {
      bool parked = false;
      if (decision.value) {
        IREE_RETURN_IF_ERROR(loom_serve_text_eviction_park(
            &service->eviction, &service->cache, NULL, &decision,
            &service->completion.frontier, &parked));
      }
      if (parked) {
        loom_serve_text_observe(service, "park");
        return loom_serve_text_await_work(service, TEXT_WORK_PARK);
      }
      if (row && !service->pending.prepared.retaining) {
        loom_serve_text_observe(service, "retain");
        IREE_RETURN_IF_ERROR(loom_serve_text_session_cache_submit(
            &service->cache, row, &service->pending.prepared.detaching,
            &service->completion.frontier));
        service->pending.prepared.retaining = row;
        return loom_serve_text_await_work(service, TEXT_WORK_RETAIN);
      }
    }
  }
  if ((!(service->eviction.capacity &&
         loom_serve_text_shard_is_ringed(&service->shard)) &&
       loom_serve_text_prefix_cache_evict(&service->prefixes,
                                          service->pending.prepared.prefix)) ||
      (!service->eviction.capacity &&
       loom_serve_text_session_cache_evict(
           &service->cache, service->row_count, service->sessions,
           service->pending.prepared.session, service->pending.prepared.cached,
           &service->telemetry))) {
    service->pool.trim.pending = true;
    return iree_ok_status();
  }
  const loom_serve_text_pool_usage_t pool =
      loom_serve_text_model_pool_usage(service->model);
  bool suspending = false;
  return loom_serve_text_preemption_suspend_for(
      service, key,
      loom_serve_text_resume_key(head, head->request.suspension.cycle),
      &head->request.suspension.round, head, key,
      loom_serve_text_eviction_demand(
          &pool, mode, extent, loom_serve_text_row_pool_usage(head->row),
          loom_serve_text_row_pool_reclaimable(head->row)),
      &suspending);
}

// Whether anything but |head| can still free device memory: work in flight,
// maintenance, a ring decision owed or a request that runs.
static bool loom_serve_text_preemption_can_progress(
    const loom_serve_text_service_t* service,
    const loom_serve_text_session_t* head) {
  loom_runtime_snapshot_store_stats_t spill;
  if (loom_serve_text_has_work(service) || service->pool.trim.pending ||
      service->ring_owed.value ||
      loom_serve_text_model_is_reclaiming(service->model) ||
      (loom_serve_text_model_spill_stats(service->model, &spill) &&
       spill.write_bytes)) {
    return true;
  }
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    if (service->sessions[i] != head &&
        loom_serve_text_preemption_is_active(service->sessions[i])) {
      return true;
    }
  }
  return false;
}

// Makes room for a blocked resume, and ends the request when nothing can: it
// goes before every queued request, so waiting would hold them all forever.
static iree_status_t loom_serve_text_preemption_resume_room(
    loom_serve_text_service_t* service, loom_serve_text_session_t* head,
    loom_serve_text_reserve_mode_t mode, uint64_t key, bool* out_blocked) {
  const uint32_t round = head->request.suspension.round;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_preemption_make_resume_room(service, head, mode, key));
  if (head->request.suspension.round != round ||
      loom_serve_text_preemption_can_progress(service, head)) {
    return iree_ok_status();
  }
  loom_serve_text_preemption_fail(
      service, head,
      iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                       "suspended request cannot resume: nothing left running "
                       "or idle can free the device memory it needs"));
  *out_blocked = false;
  return iree_ok_status();
}

iree_status_t loom_serve_text_preemption_resume(
    loom_serve_text_service_t* service, bool* out_blocked) {
  *out_blocked = false;
  loom_serve_text_session_t* head = NULL;
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    loom_serve_text_session_t* session = service->sessions[i];
    const loom_serve_text_suspension_phase_t phase =
        session->request.suspension.phase;
    if (!session->request.consumer.self) {
      continue;
    }
    if (phase == LOOM_SERVE_TEXT_SUSPENSION_RESUMING) {
      head = session;
      break;
    }
    if (phase == LOOM_SERVE_TEXT_SUSPENSION_SUSPENDED &&
        !loom_serve_text_beneficiary_queued(
            service, session->request.suspension.beneficiary) &&
        (!head || loom_serve_text_session_key(service, session) <
                      loom_serve_text_session_key(service, head))) {
      head = session;
    }
  }
  if (!head) {
    return iree_ok_status();
  }
  const uint64_t key = loom_serve_text_session_key(service, head);
  if (head->request.suspension.phase == LOOM_SERVE_TEXT_SUSPENSION_SUSPENDED &&
      service->pending.count &&
      loom_serve_text_pending_key(service, service->pending.values[0]) < key) {
    return iree_ok_status();
  }
  *out_blocked = true;
  if (service->completion.work != TEXT_WORK_NONE ||
      loom_serve_text_model_is_reclaiming(service->model) ||
      !head->request.consumer.vtable->is_open(head->request.consumer.self)) {
    return iree_ok_status();
  }
  const loom_serve_text_pool_usage_t pool =
      loom_serve_text_model_pool_usage(service->model);
  const iree_host_size_t extent = head->request.reserved_tokens;
  if (head->request.suspension.phase == LOOM_SERVE_TEXT_SUSPENSION_SUSPENDED) {
    // Back into device memory only once its whole reservation can fit, so a
    // resume never holds pages it cannot run in.
    const loom_serve_text_eviction_demand_t demand =
        loom_serve_text_eviction_demand(&pool, LOOM_SERVE_TEXT_RESERVE_FRESH,
                                        extent, 0, 0);
    if (demand.need_bytes > demand.free_bytes) {
      return loom_serve_text_preemption_resume_room(
          service, head, LOOM_SERVE_TEXT_RESERVE_FRESH, key, out_blocked);
    }
    bool resident = true;
    iree_status_t status = loom_serve_text_row_prefetch(head->row, &resident);
    if (iree_status_is_ok(status) && !resident) {
      return iree_ok_status();
    }
    bool submitted = false;
    loom_runtime_execution_frontier_t frontier;
    if (iree_status_is_ok(status)) {
      status =
          loom_serve_text_row_submit_resume(head->row, &submitted, &frontier);
    }
    if (!iree_status_is_ok(status)) {
      loom_serve_text_preemption_fail(service, head, status);
      *out_blocked = false;
      return iree_ok_status();
    }
    if (!submitted) {
      return loom_serve_text_preemption_resume_room(
          service, head, LOOM_SERVE_TEXT_RESERVE_FRESH, key, out_blocked);
    }
    service->completion.frontier = frontier;
    service->preemption.moving = head;
    return loom_serve_text_await_work(service, TEXT_WORK_RESUME);
  }
  loom_serve_text_reserve_result_t result;
  loom_runtime_execution_frontier_t frontier;
  iree_status_t status = loom_serve_text_row_submit_reserve(
      head->row, LOOM_SERVE_TEXT_RESERVE_CONTINUE, NULL, extent, &result,
      &frontier);
  if (!iree_status_is_ok(status)) {
    loom_runtime_residency_cancel_admission(
        loom_serve_text_model_residency(service->model));
    loom_serve_text_preemption_fail(service, head, status);
    *out_blocked = false;
    return iree_ok_status();
  }
  if (result == LOOM_SERVE_TEXT_RESERVE_ACQUIRED) {
    const loom_runtime_execution_frontier_t previous =
        service->completion.frontier;
    const bool complete = previous.semaphores[0] == frontier.semaphores[0] &&
                          previous.semaphores[1] == frontier.semaphores[1] &&
                          previous.values[0] == frontier.values[0] &&
                          previous.values[1] == frontier.values[1];
    service->completion.frontier = frontier;
    if (complete) {
      loom_serve_text_preemption_finish_resume(service, head);
      *out_blocked = false;
      return iree_ok_status();
    }
    service->preemption.reserving = head;
    return loom_serve_text_await_work(service, TEXT_WORK_RESERVE);
  }
  loom_runtime_residency_cancel_admission(
      loom_serve_text_model_residency(service->model));
  if (result == LOOM_SERVE_TEXT_RESERVE_DEFERRED) {
    return loom_serve_text_submit_trim(service);
  }
  return loom_serve_text_preemption_resume_room(
      service, head, LOOM_SERVE_TEXT_RESERVE_CONTINUE, key, out_blocked);
}
