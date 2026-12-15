// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/service.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "iree/async/util/proactor_pool.h"
#include "iree/base/internal/arena.h"
#include "iree/base/threading/mutex.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/host/host.h"
#include "loom/runtime/host/readiness.h"
#include "loom/runtime/wake.h"
#include "loom/serve/media/image_codec.h"
#include "loom/serve/service/endpoint.h"
#include "loom/serve/service/text/admission.h"
#include "loom/serve/service/text/chat.h"
#include "loom/serve/service/text/checkpoint_http.h"
#include "loom/serve/service/text/checkpoint_registry.h"
#include "loom/serve/service/text/checkpoint_request.h"
#include "loom/serve/service/text/consumer.h"
#include "loom/serve/service/text/epoch.h"
#include "loom/serve/service/text/heartbeat.h"
#include "loom/serve/service/text/http.h"
#include "loom/serve/service/text/input.h"
#include "loom/serve/service/text/input_count.h"
#include "loom/serve/service/text/media_projector.h"
#include "loom/serve/service/text/mirror.h"
#include "loom/serve/service/text/packing.h"
#include "loom/serve/service/text/pending_continuation.h"
#include "loom/serve/service/text/pending_queue.h"
#include "loom/serve/service/text/pending_request.h"
#include "loom/serve/service/text/preemption.h"
#include "loom/serve/service/text/prefix_cache.h"
#include "loom/serve/service/text/reconfiguration.h"
#include "loom/serve/service/text/request_admission.h"
#include "loom/serve/service/text/reservation.h"
#include "loom/serve/service/text/service_owner.h"
#include "loom/serve/service/text/session.h"
#include "loom/serve/service/text/session_cache.h"
#include "loom/serve/service/text/telemetry.h"
#include "loom/service/execution_reconfiguration.h"
#include "loom/service/kind.h"
#include "loom/service/telemetry/record.h"
#include "loom/service/telemetry/tracing.h"

static iree_status_t loom_serve_text_count_input(void* user_data) {
  loom_serve_text_service_t* service = user_data;
  return loom_serve_text_input_count_run(
      &service->input_counts, loom_serve_text_model_chat_policy(service->model),
      service->name, service->default_max_tokens,
      service->scheduling.context_capacity, &service->cpu_rejection);
}

// Ready inference has first use of the owner turn; a query can borrow the
// source VM after submission or when no generation can currently progress.
static bool loom_serve_text_begin_input_count(
    loom_serve_text_service_t* service) {
  if (!service->input_counts.count || service->cpu_work != TEXT_CPU_WORK_NONE ||
      (service->completion.work != TEXT_WORK_NONE &&
       service->completion.work != TEXT_WORK_EPOCH &&
       service->completion.work != TEXT_WORK_EPOCH_ALLOCATIONS)) {
    return false;
  }
  loom_serve_text_schedule_cpu(service, TEXT_CPU_WORK_INPUT_COUNT,
                               loom_serve_text_count_input);
  return true;
}

static void loom_serve_text_request_release(
    loom_serve_text_service_t* service, loom_serve_text_session_t* session) {
  service->pool.trim.pending = true;
  // Hand the row back to the ring before this shard's own selection can reuse
  // it. The claim survives until every shard releases it, so a card that
  // finishes first cannot start another request in a position a peer is still
  // generating into.
  if (loom_serve_text_shard_is_ringed(&service->shard) &&
      session->request.ring_sequence) {
    if (!session->request.ring_start.settled) {
      loom_serve_text_ring_forget_start(service,
                                        session->request.ring_sequence);
    }
    service->shard.vtable->release_row(service->shard.self,
                                       session->request.ring_sequence,
                                       service->shard.index);
  }
  session->lifetime.last_active_time = iree_time_now();
  loom_serve_text_session_release_request(session);
}

void loom_serve_text_request_cancel(loom_serve_text_service_t* service,
                                    loom_serve_text_session_t* session) {
  const iree_status_code_t failure_code =
      iree_status_code(service->telemetry.failure);
  const iree_status_code_t request_code =
      session->request.publication.diagnostic.code
          ? session->request.publication.diagnostic.code
          : session->request.diagnostic.code;
  loom_serve_text_telemetry_request_end(&service->telemetry, session,
                                        failure_code || request_code
                                            ? LOOM_SERVICE_TELEMETRY_FAILED
                                            : LOOM_SERVICE_TELEMETRY_CANCELLED);
  const loom_serve_text_consumer_t consumer = session->request.consumer;
  loom_serve_text_chat_completion_deinitialize(&session->completion);
  if (session->mode == LOOM_SERVE_TEXT_MODE_ENCODE) {
    // A partially committed append cannot be retried under its old identity.
    loom_serve_text_telemetry_session_end(&service->telemetry,
                                          &session->lifetime);
  }
  loom_serve_text_request_release(service, session);
  consumer.vtable->end(
      consumer.self, false,
      failure_code ? service->telemetry.failure
                   : iree_status_from_code(
                         request_code ? request_code : IREE_STATUS_CANCELLED));
}

// Once the accumulate has poisoned a disagreeing step with a quiet NaN, these
// words are the only record of which card disagreed. A latched fault stops
// every later await from waiting, so each step after it runs on poisoned
// partials until the process restarts.
static bool loom_serve_text_check_shard_faults(
    loom_serve_text_service_t* service, uint64_t request,
    iree_status_t* out_status) {
  *out_status = iree_ok_status();
  loom_serve_text_shard_faults_t faults;
  iree_status_t status =
      loom_serve_text_model_read_shard_faults(service->model, &faults);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_telemetry_diagnose(&service->telemetry, request, status);
    return false;
  }
  bool faulted = false;
  iree_host_size_t latched = faults.count;
  for (iree_host_size_t i = 0; i < faults.count; ++i) {
    faulted |= faults.sticky[i] || faults.step[i];
    if (faults.sticky[i] && latched == faults.count) {
      latched = i;
    }
  }
  if (faulted) {
    loom_serve_text_telemetry_shard_fault(&service->telemetry, request,
                                          &faults);
  }
  if (latched == faults.count) {
    return false;
  }
  *out_status =
      iree_make_status(IREE_STATUS_DATA_LOSS,
                       "the ring exchange latched fault %u on shard %" PRIhsz
                       "; this shard's output is invalid and it stops serving",
                       faults.sticky[latched], latched);
  return true;
}

static void loom_serve_text_report_shard_faults(
    loom_serve_text_service_t* service, loom_serve_text_session_t* session) {
  iree_status_t status = iree_ok_status();
  if (!loom_serve_text_check_shard_faults(service, session->lifetime.serial,
                                          &status)) {
    return;
  }
  loom_service_telemetry_diagnostic_capture(status,
                                            &session->request.diagnostic);
  service->stopping = true;
  loom_serve_text_telemetry_fail(&service->telemetry, status);
  iree_status_ignore(status);
}

static void loom_serve_text_request_finish(loom_serve_text_service_t* service,
                                           loom_serve_text_session_t* session) {
  loom_serve_text_report_shard_faults(service, session);
  loom_serve_text_telemetry_request_end(&service->telemetry, session,
                                        session->request.diagnostic.code
                                            ? LOOM_SERVICE_TELEMETRY_FAILED
                                            : LOOM_SERVICE_TELEMETRY_COMPLETED);
  const loom_serve_text_consumer_t consumer = session->request.consumer;
  const iree_status_code_t code = session->request.diagnostic.code;
  loom_serve_text_request_release(service, session);
  consumer.vtable->end(consumer.self, true, iree_status_from_code(code));
}

// The admission owner resolves information the checkpoint handler cannot know:
// live rows, detached history and generation requests borrowing the same name.
static iree_status_t loom_serve_text_submit_checkpoint(
    loom_serve_text_service_t* service) {
  const iree_string_view_t session_name = service->control.request.session;
  loom_serve_text_checkpoint_source_t source = {0};
  if (service->control.request.action ==
      LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN) {
    source.session = loom_serve_text_session_select(
        service->row_count, service->sessions, session_name);
    if (source.session &&
        !iree_string_view_equal(
            session_name,
            iree_make_cstring_view(source.session->lifetime.name))) {
      source.session = NULL;
    }
    const loom_serve_text_session_cache_entry_t* cached =
        loom_serve_text_session_cache_find(&service->cache, session_name);
    source.cached = cached ? &cached->endpoint : NULL;
    source.busy = source.session && (source.session->request.consumer.self ||
                                     source.session->preparing);
    for (iree_host_size_t i = 0; i < service->pending.count; ++i) {
      source.busy |= iree_string_view_equal(session_name,
                                            service->pending.values[i]->name);
    }
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_checkpoint_request_submit(
      &service->control, &service->checkpoints, source,
      service->control.request.action ==
              LOOM_SERVE_TEXT_CHECKPOINT_ACTION_SUSPEND &&
          loom_serve_text_model_memory_statistics(service->model)
                  .reserved_bytes != 0,
      &service->telemetry, &service->scratch, &service->pool.trim.pending,
      &service->completion.frontier));
  if (!service->control.checkpoint) {
    return iree_ok_status();
  }
  if (service->control.request.action ==
      LOOM_SERVE_TEXT_CHECKPOINT_ACTION_SUSPEND) {
    loom_serve_text_observe(service, "checkpoint_suspend");
  }
  return loom_serve_text_await_work(service, TEXT_WORK_CHECKPOINT);
}

// Queue ownership changes independently of model phases and CPU/device loans.

iree_status_t loom_serve_text_service_try_open(
    loom_serve_text_service_t* service, loom_serve_text_request_t* request,
    loom_serve_text_stream_t** out_stream) {
  *out_stream = NULL;
  if (service->stopping) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "text service is stopping");
  }
  if (service->scheduling.model_mode == LOOM_SERVE_TEXT_MODE_ENCODE) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "known-input sequences do not accept chat requests");
  }
  loom_serve_text_checkpoint_entry_t* checkpoint = NULL;
  IREE_RETURN_IF_ERROR(loom_serve_text_pending_queue_select_request(
      &service->pending, request->session, request->checkpoint,
      service->row_count, service->sessions, &service->checkpoints,
      &checkpoint));
  if (service->pending.count == service->pending.capacity) {
    return iree_ok_status();
  }
  // Before this shard takes the request, every other shard of its ring has to
  // hold an equivalent one. Fanning out first means a failure costs nothing:
  // no consumer exists yet and the caller keeps its request.
  loom_serve_text_ring_origin_t* origin = NULL;
  if (loom_serve_text_shard_is_ringed(&service->shard)) {
    IREE_RETURN_IF_ERROR(
        loom_serve_text_ring_origin_allocate(service->host_allocator, &origin));
  }
  loom_serve_text_shard_sequence_t ring_sequence = 0;
  iree_status_t status = loom_serve_text_shard_fan_out(
      service, iree_string_builder_view(&request->body), request->session,
      request->checkpoint, &ring_sequence);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_ring_origin_free(origin);
  }
  if (iree_status_is_deferred(status)) {
    iree_status_ignore(status);
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(status);
  loom_serve_text_submission_t submission;
  status = loom_serve_text_stream_allocate(
      service->name, request, service->host_allocator, out_stream, &submission);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_ring_origin_free(origin);
    return status;
  }
  submission.consumer = loom_serve_text_ring_origin_attach(
      origin, submission.consumer, &service->shard, ring_sequence);
  const loom_serve_text_receipt_t receipt =
      loom_serve_text_telemetry_begin(&service->telemetry);
  loom_serve_text_pending_push(service, submission,
                               LOOM_SERVE_TEXT_PROTOCOL_CHAT, checkpoint, NULL,
                               ring_sequence, receipt);
  return iree_ok_status();
}

iree_status_t loom_serve_text_service_try_open_checkpoint(
    loom_serve_text_service_t* service,
    const loom_serve_text_checkpoint_request_t* request,
    loom_serve_text_checkpoint_control_t** out_control) {
  *out_control = NULL;
  if (service->stopping) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "text service is stopping");
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_checkpoint_request_validate(request));
  if (service->control.consumer.self) {
    return iree_ok_status();
  }
  loom_serve_text_checkpoint_consumer_t consumer;
  IREE_RETURN_IF_ERROR(loom_serve_text_checkpoint_control_allocate(
      request, service->host_allocator, out_control, &consumer));
  service->control = (loom_serve_text_checkpoint_operation_t){
      .consumer = consumer,
      .request = *loom_serve_text_checkpoint_control_request(*out_control),
      .receipt = loom_serve_text_telemetry_begin(&service->telemetry)};
  return iree_ok_status();
}

static iree_status_t loom_serve_text_select_mirror(
    loom_serve_text_service_t* service, iree_string_view_t name,
    iree_string_view_t checkpoint,
    loom_serve_text_checkpoint_entry_t** out_entry) {
  *out_entry = NULL;
  if (service->stopping) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "text service is stopping");
  }
  if (service->scheduling.model_mode == LOOM_SERVE_TEXT_MODE_ENCODE) {
    // A mirror delivers nothing and so has no sequence consumer. Rather than
    // admit a known-input deployment whose consumer cannot begin, say so: a
    // sharded encoding deployment needs its own design and does not get one by
    // accident here.
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "a known-input sequence deployment cannot be tensor-parallel");
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_pending_queue_select_request(
      &service->pending, name, checkpoint, service->row_count,
      service->sessions, &service->checkpoints, out_entry));
  if (service->pending.count == service->pending.capacity) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "shard %" PRIhsz
        "'s pending queue is full, so this request cannot be "
        "placed in the same row on every card of its ring",
        service->shard.index);
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_service_check_mirror(
    loom_serve_text_service_t* service, iree_string_view_t name,
    iree_string_view_t checkpoint) {
  loom_serve_text_checkpoint_entry_t* entry = NULL;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_select_mirror(service, name, checkpoint, &entry));
  iree_status_t status = loom_serve_text_checkpoint_entry_verify(entry);
  iree_status_t session = loom_serve_text_session_verify(service, name);
  if (iree_status_is_ok(status) || iree_status_is_deferred(status)) {
    if (!iree_status_is_ok(session)) {
      iree_status_free(status);
      return session;
    }
    return status;
  }
  iree_status_free(session);
  return status;
}

iree_status_t loom_serve_text_service_try_open_mirror(
    loom_serve_text_service_t* service,
    loom_serve_text_shard_sequence_t sequence, iree_string_view_t body,
    iree_string_view_t name, iree_string_view_t checkpoint) {
  loom_serve_text_checkpoint_entry_t* entry = NULL;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_select_mirror(service, name, checkpoint, &entry));
  loom_serve_text_submission_t submission;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_mirror_allocate(&service->shard, sequence, body, name,
                                      service->host_allocator, &submission));
  const loom_serve_text_receipt_t receipt =
      loom_serve_text_telemetry_begin(&service->telemetry);
  loom_serve_text_pending_push(service, submission,
                               LOOM_SERVE_TEXT_PROTOCOL_CHAT, entry, NULL,
                               sequence, receipt);
  return iree_ok_status();
}

static void loom_serve_text_enqueue(loom_serve_text_service_t* service,
                                    loom_serve_http_claim_t* claim,
                                    const loom_serve_http_request_t* request,
                                    loom_serve_text_receipt_t receipt) {
  if (iree_string_view_starts_with(request->path,
                                   IREE_SV("/v1/checkpoints/"))) {
    if (service->control.consumer.self || service->ring_control) {
      loom_serve_text_http_reject(
          &service->telemetry, claim, receipt,
          LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
          iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                           "model control queue is full"),
          service->host_allocator);
      return;
    }
    loom_serve_text_checkpoint_request_t input;
    iree_status_t status =
        loom_serve_text_checkpoint_http_parse(request, &input);
    if (!iree_status_is_ok(status)) {
      loom_serve_text_http_reject(&service->telemetry, claim, receipt,
                                  LOOM_SERVE_HTTP_STATUS_BAD_REQUEST, status,
                                  service->host_allocator);
      return;
    }
    if (loom_serve_text_shard_is_ringed(&service->shard)) {
      status = loom_serve_text_ring_control_open(
          &service->shard, &input,
          loom_serve_text_checkpoint_http_consumer(claim), receipt,
          service->host_allocator, &service->ring_control);
      if (iree_status_is_ok(status) && !service->ring_control) {
        status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                  "a control queue of this ring is full");
      }
      if (!iree_status_is_ok(status)) {
        loom_serve_text_http_reject(&service->telemetry, claim, receipt,
                                    LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
                                    status, service->host_allocator);
      }
      return;
    }
    service->control = (loom_serve_text_checkpoint_operation_t){
        .consumer = loom_serve_text_checkpoint_http_consumer(claim),
        .request = input,
        .receipt = receipt};
    return;
  }
  const bool encodes =
      service->scheduling.model_mode == LOOM_SERVE_TEXT_MODE_ENCODE;
  const bool completion =
      iree_string_view_equal(request->path, IREE_SV("/v1/completions"));
  const bool input_count = iree_string_view_equal(
      request->path, IREE_SV("/v1/chat/completions/input_tokens"));
  const loom_serve_text_protocol_t protocol =
      encodes      ? LOOM_SERVE_TEXT_PROTOCOL_SEQUENCE
      : completion ? LOOM_SERVE_TEXT_PROTOCOL_COMPLETION
                   : LOOM_SERVE_TEXT_PROTOCOL_CHAT;
  const bool sequence_endpoint =
      iree_string_view_equal(request->path, IREE_SV("/v1/sequences"));
  if (!iree_string_view_equal(request->method, IREE_SV("POST")) ||
      (encodes ? !sequence_endpoint
               : (!input_count && !completion &&
                  !iree_string_view_equal(request->path,
                                          IREE_SV("/v1/chat/completions"))))) {
    loom_serve_text_http_reject(
        &service->telemetry, claim, receipt, LOOM_SERVE_HTTP_STATUS_NOT_FOUND,
        iree_make_status(
            IREE_STATUS_NOT_FOUND,
            "use the model's declared endpoint or /v1/checkpoints/NAME; "
            "generative models also support /v1/completions and "
            "/v1/chat/completions/input_tokens"),
        service->host_allocator);
    return;
  }
  if (!iree_string_view_equal_case(loom_serve_http_request_media_type(request),
                                   IREE_SV("application/json"))) {
    loom_serve_text_http_reject(
        &service->telemetry, claim, receipt,
        LOOM_SERVE_HTTP_STATUS_UNSUPPORTED_MEDIA_TYPE,
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "Content-Type must be application/json"),
        service->host_allocator);
    return;
  }
  if (input_count) {
    loom_serve_text_input_count_enqueue(&service->input_counts, claim, receipt,
                                        &service->telemetry);
    loom_serve_text_pending_observe(service);
    return;
  }
  iree_string_view_t name;
  const bool named = loom_serve_http_request_lookup_header(
      request, IREE_SV("X-Loom-Session"), &name);
  loom_serve_text_sequence_t sequence = {0};
  if (encodes) {
    iree_status_t status =
        named ? iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                 "sequences use a body session handle, not "
                                 "X-Loom-Session")
              : loom_serve_text_sequence_parse(
                    loom_serve_http_request_body_text(request), &sequence);
    if (!iree_status_is_ok(status)) {
      loom_serve_text_http_reject(&service->telemetry, claim, receipt,
                                  LOOM_SERVE_HTTP_STATUS_BAD_REQUEST, status,
                                  service->host_allocator);
      return;
    }
    name = iree_make_cstring_view(sequence.handle);
  }
  iree_string_view_t checkpoint_name;
  const bool checkpointed = loom_serve_http_request_lookup_header(
      request, IREE_SV("X-Loom-Checkpoint"), &checkpoint_name);
  if (completion && (named || checkpointed)) {
    loom_serve_text_http_reject(
        &service->telemetry, claim, receipt, LOOM_SERVE_HTTP_STATUS_BAD_REQUEST,
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "raw completions are stateless; omit X-Loom-Session "
                         "and X-Loom-Checkpoint"),
        service->host_allocator);
    return;
  }
  if (completion && loom_serve_text_shard_is_ringed(&service->shard)) {
    loom_serve_text_http_reject(
        &service->telemetry, claim, receipt,
        LOOM_SERVE_HTTP_STATUS_NOT_IMPLEMENTED,
        iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                         "a tensor-parallel ring serves chat completions "
                         "only; use /v1/chat/completions"),
        service->host_allocator);
    return;
  }
  if (checkpointed && !checkpoint_name.size) {
    loom_serve_text_http_reject(
        &service->telemetry, claim, receipt, LOOM_SERVE_HTTP_STATUS_BAD_REQUEST,
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "X-Loom-Checkpoint requires a nonempty identifier"),
        service->host_allocator);
    return;
  }
  if (encodes && sequence.append && checkpoint_name.size) {
    loom_serve_text_http_reject(
        &service->telemetry, claim, receipt, LOOM_SERVE_HTTP_STATUS_BAD_REQUEST,
        iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "checkpoint forks create a new sequence; omit session"),
        service->host_allocator);
    return;
  }
  loom_serve_text_checkpoint_entry_t* checkpoint = NULL;
  iree_status_t status = loom_serve_text_pending_queue_select_request(
      &service->pending, name, checkpoint_name, service->row_count,
      service->sessions, &service->checkpoints, &checkpoint);
  if (!iree_status_is_ok(status)) {
    const bool missing = iree_status_is_not_found(status);
    const bool conflict = iree_status_is_already_exists(status);
    loom_serve_text_http_reject(&service->telemetry, claim, receipt,
                                missing    ? LOOM_SERVE_HTTP_STATUS_NOT_FOUND
                                : conflict ? LOOM_SERVE_HTTP_STATUS_CONFLICT
                                           : LOOM_SERVE_HTTP_STATUS_BAD_REQUEST,
                                status, service->host_allocator);
    return;
  }
  if (service->pending.count == service->pending.capacity) {
    loom_serve_text_http_reject(
        &service->telemetry, claim, receipt,
        LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
        iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                         "pending request queue is full"),
        service->host_allocator);
    return;
  }
  loom_serve_text_ring_origin_t* origin = NULL;
  if (loom_serve_text_shard_is_ringed(&service->shard)) {
    status =
        loom_serve_text_ring_origin_allocate(service->host_allocator, &origin);
    if (!iree_status_is_ok(status)) {
      loom_serve_text_http_reject(&service->telemetry, claim, receipt,
                                  LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
                                  status, service->host_allocator);
      return;
    }
  }
  loom_serve_text_shard_sequence_t ring_sequence = 0;
  status = loom_serve_text_shard_fan_out(
      service, loom_serve_http_request_body_text(request), name,
      checkpoint_name, &ring_sequence);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_ring_origin_free(origin);
  }
  if (iree_status_is_deferred(status)) {
    iree_status_ignore(status);
    if (service->held.count == service->held.capacity) {
      loom_serve_text_http_reject(
          &service->telemetry, claim, receipt,
          LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
          iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                           "too many requests are waiting for checkpoints to "
                           "be read back from disk"),
          service->host_allocator);
      return;
    }
    service->held.values[service->held.count++] =
        (loom_serve_text_held_t){claim, receipt};
    return;
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_text_http_reject(&service->telemetry, claim, receipt,
                                LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
                                status, service->host_allocator);
    return;
  }
  loom_serve_text_submission_t submission = {.name = name};
  status = loom_serve_text_http_consumer_allocate(
      claim, &service->telemetry, receipt, protocol, service->host_allocator,
      &submission.consumer);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_ring_origin_free(origin);
    loom_serve_text_http_reject(&service->telemetry, claim, receipt,
                                LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
                                status, service->host_allocator);
    return;
  }
  submission.consumer = loom_serve_text_ring_origin_attach(
      origin, submission.consumer, &service->shard, ring_sequence);
  submission.body = loom_serve_http_claim_take_body(claim);
  loom_serve_text_pending_push(service, submission, protocol, checkpoint,
                               encodes ? &sequence : NULL, ring_sequence,
                               receipt);
}

// A request whose checkpoint is still being read is held again; the held
// count never passes the entry being retried, so retrying is in place.
static void loom_serve_text_retry_held(loom_serve_text_service_t* service,
                                       bool stopping, bool* out_progress) {
  const iree_host_size_t count = service->held.count;
  service->held.count = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    const loom_serve_text_held_t held = service->held.values[i];
    if (stopping || service->stopping ||
        !loom_serve_http_claim_is_open(held.claim)) {
      loom_serve_text_telemetry_end(
          &service->telemetry, held.receipt,
          iree_status_is_ok(service->telemetry.failure)
              ? LOOM_SERVICE_TELEMETRY_CANCELLED
              : LOOM_SERVICE_TELEMETRY_FAILED,
          0, service->telemetry.failure);
      loom_serve_http_claim_abort(held.claim);
      *out_progress = true;
      continue;
    }
    const iree_host_size_t before = service->held.count;
    loom_serve_text_enqueue(service, held.claim,
                            loom_serve_http_claim_request(held.claim),
                            held.receipt);
    *out_progress |= service->held.count == before;
  }
}

// An admitted row of a cancelled ring request stays in this shard's packets
// until the submission at which every shard drops it.
static bool loom_serve_text_ring_keeps_row(
    const loom_serve_text_service_t* service,
    const loom_serve_text_session_t* session) {
  uint64_t submission = 0;
  return loom_serve_text_shard_is_ringed(&service->shard) &&
         session->request.ring_sequence &&
         service->shard.vtable->cancelled(service->shard.self,
                                          session->request.ring_sequence,
                                          &submission) &&
         service->ring_submissions + 1 < submission;
}

// Delivery owns a published slot and a staging slot. An empty stage permits
// another epoch even while the preceding output is unread. A full stage behind
// a stalled consumer pauses only that row; cancellation waits for retirement.
static iree_status_t loom_serve_text_prepare_ready(
    loom_serve_text_service_t* service, loom_serve_text_session_t* session,
    bool* out_progress, loom_serve_ready_span_t* out_ready) {
  *out_ready = (loom_serve_ready_span_t){0};
  const loom_serve_text_consumer_t consumer = session->request.consumer;
  if (!consumer.self) {
    return iree_ok_status();
  }
  if (session->request.publication.diagnostic.code) {
    loom_serve_text_request_cancel(service, session);
    *out_progress = true;
    loom_serve_text_row_reset_retired(session->row);
    return iree_ok_status();
  }
  // A suspended row is in no shard's packets, so it leaves at once.
  if (!consumer.vtable->is_open(consumer.self) &&
      (loom_serve_text_preemption_is_parked(session) ||
       session->request.suspension.phase ==
           LOOM_SERVE_TEXT_SUSPENSION_ABANDONED ||
       !loom_serve_text_ring_keeps_row(service, session))) {
    loom_serve_text_request_cancel(service, session);
    *out_progress = true;
    loom_serve_text_row_reset_retired(session->row);
    return iree_ok_status();
  }
  // An idle ring submits nothing, so a closed unplaced row cannot wait for the
  // submission at which every shard drops it.
  if (!consumer.vtable->is_open(consumer.self) &&
      loom_serve_text_preemption_is_unplaced(session)) {
    *out_progress = true;
  }
  const bool held =
      loom_serve_text_preemption_holds(service, session, out_progress);
  bool ready = false;
  bool progress = false;
  iree_status_t status =
      consumer.vtable->publish(consumer.self, &ready, &progress);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_telemetry_diagnose(&service->telemetry,
                                       session->lifetime.serial, status);
    loom_serve_text_request_cancel(service, session);
    *out_progress = true;
    loom_serve_text_row_reset_retired(session->row);
    return iree_ok_status();
  }
  *out_progress |= progress;
  if (!ready) {
    return iree_ok_status();
  }
  if (session->request.publication.pending &&
      !session->request.publication.recorded) {
    loom_service_telemetry_latency_publish_output(
        &service->telemetry.latency, service->telemetry.stream,
        session->lifetime.serial,
        session->request.start_time - session->request.queue_duration);
    session->request.publication.recorded = true;
  }
  session->request.publication.pending = false;
  if (session->request.phase == LOOM_SERVE_TEXT_REQUEST_FINISHING) {
    loom_serve_text_request_finish(service, session);
    *out_progress = true;
    return iree_ok_status();
  }
  if (held) {
    return iree_ok_status();
  }
  if (session->request.phase == LOOM_SERVE_TEXT_REQUEST_PREFILL &&
      !session->request.ring_start.settled) {
    bool settled = false;
    IREE_RETURN_IF_ERROR(
        loom_serve_text_ring_settle_start(service, session, &settled));
    if (!settled) {
      *out_progress |= !session->request.consumer.self;
      return iree_ok_status();
    }
  }
  if (session->request.phase == LOOM_SERVE_TEXT_REQUEST_PREFILL) {
    *out_ready = (loom_serve_ready_span_t){
        session->request.input.count - session->request.input.offset, 1};
  } else {
    // A final single output cannot amortize drafting. Near the context limit,
    // ordinary decode avoids writing speculative KV beyond allocated capacity.
    const iree_host_size_t width = service->scheduling.draft_depth + 1;
    const bool verify =
        service->scheduling.draft_depth &&
        session->request.chat.max_tokens - session->request.output_count > 1 &&
        service->scheduling.context_capacity -
                loom_serve_text_row_position(session->row) >=
            width;
    *out_ready = verify ? (loom_serve_ready_span_t){width, width}
                        : (loom_serve_ready_span_t){1, 1};
  }
  return iree_ok_status();
}

// The first credited row chooses the phase, including one-token prompt tails.
// Return the first excluded ready row in resident order, or row_count if
// none. Neither the packer nor the compact continuation sees that row.
static iree_host_size_t loom_serve_text_separate_ready(
    const loom_serve_text_service_t* service, loom_serve_ready_span_t* ready,
    iree_host_size_t cursor) {
  const loom_serve_text_session_t* first = NULL;
  iree_host_size_t excluded = service->row_count;
  iree_host_size_t row = cursor;
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    if (ready[row].token_count) {
      const loom_serve_text_session_t* session = service->sessions[row];
      if (!first) {
        first = session;
      } else if (session->request.phase != first->request.phase) {
        if (excluded == service->row_count) {
          excluded = row;
        }
        ready[row] = (loom_serve_ready_span_t){0};
      }
    }
    row = row + 1 == service->row_count ? 0 : row + 1;
  }
  return excluded;
}

// Respect deferred admission and expansion within the selected phase up to
// the first excluded resident. Returning to the first admitted row after two
// device epochs traverses the entire ring, including any gaps in the cohort.
static iree_host_size_t loom_serve_text_limit_rotation(
    iree_host_size_t first, iree_host_size_t next, iree_host_size_t excluded) {
  const bool crossed = first < next ? first < excluded && excluded < next
                                    : first < excluded || excluded < next;
  return crossed ? excluded : next;
}

// Whether to hold this turn's epoch so arrivals still queued can join it.
//
// Submitting as soon as one row is ready prefills co-arriving requests in
// separate packets and pays the per-pass cost once each; holding while the
// queue drains puts them in one packet. Four 30-token prompts in one prefill
// pass rather than four is the whole of the saving, and prefill is where the
// per-pass overhead lives.
//
// Every term is state a ring's shards share identically - fan-out admits a
// request on every card or none - so they decide alike without coordinating. A
// wall-clock window could not: each shard would cut its own window by its own
// clock and might plan a different row count, which is the disagreement the
// row-of-record exists to prevent. The caller holds only on a turn in which
// admission took a request: a queue that cannot be admitted until running rows
// finish and release their K/V must not stop the epochs that would finish them.
static bool loom_serve_text_holds_for_arrivals(
    const loom_serve_text_service_t* service,
    const loom_serve_ready_span_t* ready) {
  if (!service->pending.count) {
    return false;
  }
  iree_host_size_t ready_rows = 0;
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    ready_rows += ready[i].token_count ? 1 : 0;
  }
  if (!ready_rows || ready_rows >= service->scheduling.span_capacity) {
    return false;
  }
  // An idle row is required for a queued request to become ready at all.
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    if (!service->sessions[i]->request.consumer.self &&
        !service->sessions[i]->preparing) {
      return true;
    }
  }
  return false;
}

static uint64_t loom_serve_text_plan_mix(uint64_t hash, uint64_t value);

// Withholds a ready row the ring has not yet placed on every card.
//
// A shard publishes its own ready rows and gets back the rows that may enter
// its next submission; see the placed_rows contract in shard.h. Only those may
// enter a packet, so entry into a packet is simultaneous on every card.
//
// Only ENTRY is withheld. A row already generating is in step by construction
// and must never be held back: the shard that retires a request first stops
// publishing that row while the peer is still finishing the same one, and
// withholding there would stop the peer reaching the step that retires it.
static void loom_serve_text_withhold_unplaced(
    loom_serve_text_service_t* service, loom_serve_ready_span_t* ready) {
  if (!loom_serve_text_shard_is_ringed(&service->shard) ||
      !service->shard.vtable->placed_rows) {
    return;
  }
  uint64_t mine = 0;
  uint64_t closed = 0;
  uint64_t occupants[64] = {0};
  for (iree_host_size_t i = 0; i < service->row_count && i < 64; ++i) {
    const loom_serve_text_session_t* session = service->sessions[i];
    if (session->request.consumer.self) {
      occupants[i] = loom_serve_text_plan_mix(
          session->request.ring_sequence, session->request.suspension.cycle);
    }
    if (session->request.consumer.self &&
        loom_serve_text_preemption_is_unplaced(session) &&
        !session->request.consumer.vtable->is_open(
            session->request.consumer.self)) {
      closed |= UINT64_C(1) << i;
    } else if (ready[i].token_count) {
      mine |= UINT64_C(1) << i;
    }
  }
  const uint64_t placed = service->shard.vtable->placed_rows(
      service->shard.self, service->shard.index, service->ring_submissions + 1,
      mine, occupants);
  loom_serve_text_preemption_withhold(service, placed, ready);
  for (iree_host_size_t i = 0; i < service->row_count && i < 64; ++i) {
    if ((closed & ~placed & (UINT64_C(1) << i)) &&
        loom_serve_text_preemption_is_unplaced(service->sessions[i])) {
      service->sessions[i]->request.suspension.phase =
          LOOM_SERVE_TEXT_SUSPENSION_ABANDONED;
    }
    if (!ready[i].token_count || (placed & (UINT64_C(1) << i))) {
      continue;
    }
    if (service->sessions[i]->request.phase ==
            LOOM_SERVE_TEXT_REQUEST_PREFILL &&
        !service->sessions[i]->request.input.offset) {
      ready[i] = (loom_serve_ready_span_t){0};
    }
  }
}

static uint64_t loom_serve_text_plan_mix(uint64_t hash, uint64_t value) {
  hash ^= value + UINT64_C(0x9e3779b97f4a7c15) + (hash << 6) + (hash >> 2);
  hash *= UINT64_C(0xbf58476d1ce4e5b9);
  return hash ^ (hash >> 31);
}

// Everything a card is fed for one submission, in packet order: each span's
// row and request, position, length, flags, output credit and known inputs,
// and every continuation span.
static uint64_t loom_serve_text_plan_identity(
    const loom_serve_text_service_t* service,
    const loom_serve_text_continuation_t* continuation) {
  const loom_serve_text_epoch_t* epoch = &service->epoch;
  uint64_t hash = loom_serve_text_plan_mix(epoch->count, epoch->device_epochs);
  hash = loom_serve_text_plan_mix(hash, epoch->proposal_count);
  for (iree_host_size_t i = 0; i < epoch->count; ++i) {
    const loom_serve_text_span_t* span = &epoch->spans[i];
    hash = loom_serve_text_plan_mix(hash, span->row_index);
    hash = loom_serve_text_plan_mix(
        hash, service->sessions[span->row_index]->request.ring_sequence);
    hash = loom_serve_text_plan_mix(hash, epoch->positions[i]);
    hash = loom_serve_text_plan_mix(hash, span->token_count);
    hash = loom_serve_text_plan_mix(hash, span->flags);
    hash = loom_serve_text_plan_mix(hash, epoch->output_limits[i]);
    const iree_host_size_t known = !span->token_ids    ? 0
                                   : epoch->prefill[i] ? span->token_count
                                                       : 1;
    for (iree_host_size_t j = 0; j < known; ++j) {
      hash = loom_serve_text_plan_mix(hash, (uint32_t)span->token_ids[j]);
    }
  }
  hash = loom_serve_text_plan_mix(hash, continuation->span_count);
  for (iree_host_size_t i = 0; i < continuation->span_count; ++i) {
    const loom_serve_text_span_t* span = &continuation->spans[i];
    hash = loom_serve_text_plan_mix(hash, span->row_index);
    hash = loom_serve_text_plan_mix(hash, span->token_count);
    hash = loom_serve_text_plan_mix(hash, span->flags);
    hash = loom_serve_text_plan_mix(
        hash, continuation->output_limits ? continuation->output_limits[i] : 0);
  }
  return hash;
}

// Tries one already accepted model submission. Transient denial is scheduler
// state; terminal capacity means no installed wake can make this invocation
// fit and retains the ordinary execution-error contract.
static iree_status_t loom_serve_text_try_submit_epoch(
    loom_serve_text_service_t* service,
    const loom_serve_text_continuation_t* continuation,
    loom_serve_text_capture_t** out_capture, bool* out_submitted) {
  *out_submitted = false;
  loom_runtime_residency_admission_t admission;
  IREE_RETURN_IF_ERROR(loom_serve_text_epoch_try_submit(
      service->model, service->scheduling.schedule_mode, &service->epoch,
      continuation, &admission, out_capture, &service->completion.frontier));
  if (admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "model residency is waiting for capacity");
  }
  *out_submitted = admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED;
  return iree_ok_status();
}

static bool loom_serve_text_prepare_epoch_rows(
    const loom_serve_text_service_t* service, iree_host_size_t count,
    const loom_serve_packed_span_t* scheduled,
    loom_serve_text_epoch_row_t* rows) {
  bool has_prefill = false;
  for (iree_host_size_t i = 0; i < count; ++i) {
    const iree_host_size_t row = scheduled[i].row_index;
    const loom_serve_text_session_t* session = service->sessions[row];
    const bool prefill =
        session->request.phase == LOOM_SERVE_TEXT_REQUEST_PREFILL;
    has_prefill |= prefill;
    const int32_t* tokens =
        iree_vm_buffer_const_data(session->request.input.storage);
    rows[i] = (loom_serve_text_epoch_row_t){
        .input_tokens = prefill ? tokens + session->request.input.origin +
                                      session->request.input.offset
                                : NULL,
        .input_count = prefill ? session->request.input.count -
                                     session->request.input.offset
                               : 0,
        .input_offset =
            session->request.input.origin + session->request.input.offset,
        .media = prefill ? loom_serve_text_media_request_input(
                               session->request.media)
                         : NULL,
        .output_count =
            session->request.chat.max_tokens - session->request.output_count,
        .position = loom_serve_text_row_position(session->row),
        .token = prefill ? 0 : loom_serve_text_row_token(session->row),
    };
  }
  return has_prefill;
}

static iree_status_t loom_serve_text_submit_epoch(
    loom_serve_text_service_t* service,
    const loom_serve_text_publication_admission_t* admission,
    iree_host_size_t token_limit, iree_host_size_t excluded,
    bool* out_submitted) {
  *out_submitted = false;
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, service->name.data, service->name.size);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(
      z0, loom_runtime_telemetry_stream_identity(service->telemetry.stream)
              .ordinal);
  loom_serve_text_epoch_row_t* rows = service->epoch.planning.rows;
  const iree_host_size_t count = admission->first.span_count;
  loom_serve_text_continuation_t continuation;
  const iree_host_size_t cursor = service->cursor;
  service->cursor = loom_serve_text_epoch_prepare_publication(
      &service->scheduling, rows, service->row_count, admission, token_limit,
      &service->epoch, &continuation);
  if (excluded < service->row_count) {
    service->cursor = loom_serve_text_limit_rotation(
        service->epoch.spans[0].row_index, service->cursor, excluded);
  }
  if (loom_serve_text_shard_is_ringed(&service->shard)) {
    service->ring_plan = loom_serve_text_plan_identity(service, &continuation);
  }
  const iree_time_t start = iree_time_now();
  loom_serve_text_capture_t* capture = NULL;
  const bool encodes =
      service->scheduling.model_mode == LOOM_SERVE_TEXT_MODE_ENCODE;
  iree_status_t status = loom_serve_text_try_submit_epoch(
      service, &continuation, encodes ? &capture : NULL, out_submitted);
  if (iree_status_is_ok(status) && !*out_submitted) {
    service->cursor = cursor;
    service->epoch.count = 0;
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, status);
  loom_serve_text_observe(service, "execute");
  iree_slim_mutex_lock(&service->heartbeat.mutex);
  loom_service_text_statistics_t* state = &service->heartbeat.snapshot;
  service->epoch.start.serial = state->issued_epochs + 1;
  service->epoch.start.time = start;
  state->issued_epochs += service->epoch.device_epochs;
  state->phase_start = start;
  state->epoch_spans = count;
  state->epoch_tokens = service->epoch.input_count;
  iree_slim_mutex_unlock(&service->heartbeat.mutex);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, service->epoch.start.serial);
  if (capture) {
    status = loom_serve_text_capture_download(capture, &service->capture,
                                              &service->completion.frontier);
    loom_serve_text_capture_release(capture);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_await_work(
        service, service->pool.trim.pending &&
                         !loom_serve_text_model_is_reclaiming(service->model)
                     ? TEXT_WORK_EPOCH_ALLOCATIONS
                     : TEXT_WORK_EPOCH);
  }
  IREE_RETURN_AND_END_ZONE(z0, status);
}

static void loom_serve_text_publish_epoch(loom_serve_text_service_t* service,
                                          bool complete_group) {
  const iree_time_t completed = iree_time_now();
  const loom_serve_text_scheduling_quantum_publication_t* publication =
      &service->scheduling_quantum.publication;
  if (complete_group) {
    const loom_serve_text_scheduling_quantum_observation_t observation = {
        .contended = publication->demand.contended,
        .state = publication->selection.state,
        .minimum_token_count = publication->demand.minimum_token_count,
        .maximum_token_count = publication->demand.maximum_token_count,
        .requested_token_limit = publication->selection.requested_token_limit,
        .token_limit = publication->selection.token_limit,
        .scheduled_token_count = service->epoch.input_count +
                                 service->epoch.continuation_token_count,
        .prefill_token_count = service->epoch.prefill_token_count,
        .device_epoch_count = service->epoch.device_epochs,
        .growth_eligible = publication->selection.growth_eligible,
        .duration = completed - service->epoch.start.time,
    };
    loom_serve_text_scheduling_quantum_observe(
        &service->scheduling_quantum.policy, &observation);
  }
  loom_serve_text_telemetry_epoch(
      &service->telemetry, &service->heartbeat,
      service->scheduling.schedule_mode, service->scheduling.packing_mode,
      service->scheduling_quantum.policy.target, publication, &service->epoch,
      service->sessions, completed);
  loom_serve_text_observe(service, "output");
  for (iree_host_size_t i = 0; i < service->epoch.count; ++i) {
    loom_serve_text_session_t* session =
        service->sessions[service->epoch.spans[i].row_index];
    const bool prefill = service->epoch.prefill[i];
    if (prefill) {
      session->request.input.offset += service->epoch.results[i].known_count;
      loom_serve_text_media_request_consume(
          session->request.media,
          session->request.input.origin + session->request.input.offset);
      if (session->request.input.offset == session->request.input.count) {
        if (session->mode == LOOM_SERVE_TEXT_MODE_GENERATE) {
          session->request.phase = LOOM_SERVE_TEXT_REQUEST_DECODE;
        }
      }
    }
  }
}

static iree_status_t loom_serve_text_process_output(void* user_data) {
  loom_serve_text_service_t* service = user_data;
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, service->name.data, service->name.size);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(
      z0, loom_runtime_telemetry_stream_identity(service->telemetry.stream)
              .ordinal);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, service->epoch.start.serial);
  iree_arena_allocator_t arena;
  iree_arena_initialize(loom_runtime_host_block_pool(loom_runtime_device_host(
                            loom_serve_text_model_device(service->model))),
                        &arena);
  for (iree_host_size_t i = 0; i < service->epoch.count; ++i) {
    const loom_serve_text_result_t* output = &service->epoch.results[i];
    loom_serve_text_session_t* session =
        service->sessions[service->epoch.spans[i].row_index];
    if (session->mode == LOOM_SERVE_TEXT_MODE_ENCODE) {
      const bool final =
          session->request.input.offset == session->request.input.count;
      const loom_serve_text_consumer_t consumer = session->request.consumer;
      iree_status_t status = consumer.vtable->append_sequence(
          consumer.self, iree_make_cstring_view(session->lifetime.name),
          service->epoch.positions[i], output->known_count,
          service->epoch.spans[i].token_ids,
          loom_serve_text_capture_snapshot_span(service->capture, i), final);
      const bool delivered = iree_status_is_ok(status);
      if (!delivered) {
        loom_serve_text_session_fail_delivery(session, status);
      } else {
        session->request.publication.pending = true;
      }
      if (delivered && final) {
        session->request.phase = LOOM_SERVE_TEXT_REQUEST_FINISHING;
        session->request.finish_reason = "stop";
      }
    } else if (output->output_count) {
      loom_serve_text_session_append_tokens(
          session, service->name, output->output_count, output->tokens,
          &service->scratch, &service->tool_calls, &service->completion_scratch,
          iree_arena_allocator(&arena));
    }
  }
  iree_arena_deinitialize(&arena);
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void loom_serve_text_record_request_diagnostic(
    loom_serve_text_service_t* service, uint64_t request,
    const loom_service_telemetry_diagnostic_t* diagnostic) {
  if (!diagnostic->code) {
    return;
  }
  loom_runtime_telemetry_record_t record = {
      .time_ns = iree_time_now(),
      .request = request,
      .event = &LOOM_SERVICE_TELEMETRY_ERROR};
  memcpy(record.data.words, diagnostic, sizeof(*diagnostic));
  loom_runtime_telemetry_stream_append(service->telemetry.stream, &record);
}

static void loom_serve_text_complete_output(
    loom_serve_text_service_t* service) {
  loom_serve_text_capture_snapshot_release(service->capture);
  service->capture = NULL;
  for (iree_host_size_t i = 0; i < service->epoch.count; ++i) {
    loom_serve_text_session_t* session =
        service->sessions[service->epoch.spans[i].row_index];
    loom_serve_text_record_request_diagnostic(service, session->lifetime.serial,
                                              &session->request.diagnostic);
    loom_serve_text_record_request_diagnostic(
        service, session->lifetime.serial,
        &session->request.publication.diagnostic);
    if (session->request.phase == LOOM_SERVE_TEXT_REQUEST_FINISHING) {
      loom_serve_text_row_release_reservation(session->row);
      service->pool.trim.pending = true;
    }
  }
  service->epoch.count = 0;
}

// Output processing borrows the VM only after any captured prefix has retired.
static void loom_serve_text_begin_output(loom_serve_text_service_t* service) {
  bool has_output = service->capture != NULL;
  for (iree_host_size_t i = 0; i < service->epoch.count; ++i) {
    has_output |= service->epoch.results[i].output_count != 0;
  }
  if (has_output) {
    loom_serve_text_schedule_cpu(service, TEXT_CPU_WORK_OUTPUT,
                                 loom_serve_text_process_output);
  } else {
    service->epoch.count = 0;
  }
}

// Capture at most one new frontier per retired epoch. Decode rows perform no
// token lookup; capture adds no model traversal, prefill split or cohort hold.
static iree_status_t loom_serve_text_capture_prefix(
    loom_serve_text_service_t* service) {
  if (!service->prefixes.capacity ||
      service->scheduling.model_mode == LOOM_SERVE_TEXT_MODE_ENCODE) {
    return iree_ok_status();
  }
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < service->epoch.count && iree_status_is_ok(status); ++i) {
    loom_serve_text_session_t* session =
        service->sessions[service->epoch.spans[i].row_index];
    const iree_host_size_t count =
        session->request.input.origin + session->request.input.offset;
    // Share state built from cold prefill or a shared prefill checkpoint.
    // Even with all input IDs present, a completed row can carry decode state
    // that differs numerically from prefill of the same IDs.
    if (!service->epoch.prefill[i] ||
        session->request.phase != LOOM_SERVE_TEXT_REQUEST_PREFILL ||
        (session->request.retained_count &&
         !session->request.prefix.restored.entry) ||
        count < service->pool.geometry.block_size ||
        (!loom_serve_text_shard_is_ringed(&service->shard) &&
         !session->request.consumer.vtable->is_open(
             session->request.consumer.self))) {
      continue;
    }
    // Stable semantic thresholds choose naturally retired frontiers without
    // making cache policy depend on the physical scheduling cut.
    const iree_host_size_t window =
        loom_serve_text_prefill_window(&service->scheduling);
    const iree_host_size_t input_count =
        session->request.input.origin + session->request.input.count;
    const iree_host_size_t capture_start =
        session->request.input.origin +
        iree_min(session->request.input.count, window);
    const iree_host_size_t extension_start =
        input_count - iree_min(input_count, window);
    bool evicted = false;
    loom_runtime_execution_frontier_t frontier;
    status = loom_serve_text_prefix_cache_submit(
        &service->prefixes, &session->request.chat, session->row, count,
        iree_vm_buffer_const_data(session->request.input.storage),
        capture_start, extension_start, &session->request.prefix,
        service->pending.prepared.prefix, &evicted, &frontier);
    service->pool.trim.pending |= evicted;
    if (iree_status_is_ok(status) && frontier.semaphores[0]) {
      service->completion.frontier = frontier;
      loom_serve_text_observe(service, "prefix_capture");
      status = loom_serve_text_await_work(service, TEXT_WORK_PREFIX);
      break;
    }
  }
  return status;
}

static iree_status_t loom_serve_text_complete_epoch(
    loom_serve_text_service_t* service, loom_runtime_service_flags_t flags) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, service->name.data, service->name.size);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(
      z0, loom_runtime_telemetry_stream_identity(service->telemetry.stream)
              .ordinal);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, service->epoch.start.serial);
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      loom_serve_text_epoch_complete(
          service->model, service->scheduling.schedule_mode, &service->epoch));
  iree_status_t latched = iree_ok_status();
  if (loom_serve_text_shard_is_ringed(&service->shard) &&
      loom_serve_text_check_shard_faults(service, service->epoch.start.serial,
                                         &latched)) {
    service->epoch.count = 0;
    IREE_RETURN_AND_END_ZONE(z0, latched);
  }
  if (iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
    if (service->scheduling.schedule_mode !=
        LOOM_SERVICE_TEXT_SCHEDULE_PACKED) {
      // Only these isolated spans were submitted; the remainder never ran.
      service->epoch.count = service->epoch.cursor;
    }
    loom_serve_text_publish_epoch(service, /*complete_group=*/false);
    service->epoch.count = 0;
    IREE_RETURN_AND_END_ZONE(z0, iree_ok_status());
  }
  if (service->scheduling.schedule_mode != LOOM_SERVICE_TEXT_SCHEDULE_PACKED &&
      service->epoch.cursor < service->epoch.count) {
    // The first span established this cohort's complete logical reservation
    // and working set. Completion and the next isolated submission share one
    // serialized owner turn, so no capacity-changing actor can interleave.
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, loom_serve_text_epoch_submit(
                service->model, service->scheduling.schedule_mode,
                &service->epoch, NULL, NULL, &service->completion.frontier));
    const iree_status_t status =
        loom_serve_text_await_work(service, TEXT_WORK_EPOCH);
    IREE_RETURN_AND_END_ZONE(z0, status);
  }
  loom_serve_text_publish_epoch(service, /*complete_group=*/true);
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0,
                                    loom_serve_text_capture_prefix(service));
  if (service->completion.work == TEXT_WORK_NONE) {
    loom_serve_text_begin_output(service);
  }
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static iree_status_t loom_serve_text_service_initialize(
    loom_serve_text_service_t* service, iree_host_size_t initial_count,
    loom_runtime_telemetry_stream_t* stream) {
  IREE_RETURN_IF_ERROR(loom_serve_text_epoch_initialize(
      service->scheduling.span_capacity, service->host_allocator,
      &service->epoch));
  IREE_RETURN_IF_ERROR(loom_serve_text_telemetry_initialize(
      stream, service->host_allocator, &service->telemetry));
  IREE_RETURN_IF_ERROR(loom_serve_text_input_count_initialize(
      service->pending.capacity, service->host_allocator,
      &service->input_counts));
  service->held.capacity = service->pending.capacity;
  if (service->held.capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        service->host_allocator, service->held.capacity,
        sizeof(*service->held.values), (void**)&service->held.values));
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_checkpoint_registry_initialize(
      loom_serve_text_model_checkpoint_capacity(service->model) -
          (service->cache.capacity ? service->cache.capacity + 1 : 0) -
          service->prefixes.capacity,
      service->host_allocator, &service->checkpoints));
  IREE_RETURN_IF_ERROR(loom_serve_text_session_cache_initialize(
      service->cache.capacity, service->host_allocator, &service->cache));
  loom_serve_text_parked_list_initialize(service->host_allocator,
                                         &service->parked);
  IREE_RETURN_IF_ERROR(loom_serve_text_parked_recover(
      &service->parked, service->model,
      !loom_serve_text_shard_is_ringed(&service->shard)));
  IREE_RETURN_IF_ERROR(loom_serve_text_prefix_cache_initialize(
      service->prefixes.capacity, service->host_allocator, &service->prefixes));
  IREE_RETURN_IF_ERROR(loom_serve_text_pending_queue_initialize(
      service->model, &service->telemetry, service->pending.capacity,
      service->pending.admission.budget, service->host_allocator,
      &service->pending));
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < initial_count && iree_status_is_ok(status);
       ++i) {
    status = iree_arena_allocate(&service->session_records,
                                 sizeof(**service->sessions),
                                 (void**)&service->sessions[i]);
    if (iree_status_is_ok(status)) {
      ++service->row_count;
      status = loom_serve_text_session_initialize(
          service->scheduling.model_mode,
          loom_serve_text_model_tokenizer(service->model),
          service->host_allocator, service->sessions[i]);
      service->sessions[i]->row = loom_serve_text_model_row(service->model, i);
    }
  }
  return status;
}

// Resolves protocol and session lifetimes before the registry snapshots final
// counters. Accepted CPU/device work has relinquished its service payloads;
// failed device readiness leaves model storage pinned for actual retirement.
static void loom_serve_text_stop(loom_serve_text_service_t* service,
                                 iree_status_code_t terminal_code) {
  service->stopping = true;
  loom_runtime_residency_cancel_admission(
      loom_serve_text_model_residency(service->model));
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    loom_serve_text_session_t* session = service->sessions[i];
    if (session->request.consumer.self) {
      // Failed device readiness keeps pins and reserved views until model
      // destruction actually retires accepted work. Normal shutdown is at a
      // completed model boundary and can release unused completion capacity.
      if (terminal_code == IREE_STATUS_OK) {
        loom_serve_text_row_release_reservation(session->row);
      }
      loom_serve_text_request_cancel(service, session);
    }
    loom_serve_text_telemetry_session_end(&service->telemetry,
                                          &session->lifetime);
  }
  while (service->pending.count) {
    loom_serve_text_pending_cancel(service, 0);
  }
  loom_serve_text_input_count_cancel(&service->input_counts, false, true,
                                     &service->telemetry);
  bool held_progress = false;
  loom_serve_text_retry_held(service, /*stopping=*/true, &held_progress);
  loom_serve_text_ring_control_abort(&service->ring_control,
                                     &service->telemetry);
  loom_serve_text_checkpoint_request_abort(&service->control,
                                           &service->telemetry);
  loom_serve_text_checkpoint_registry_reset(&service->checkpoints,
                                            terminal_code);
  loom_serve_text_session_cache_reset(&service->cache, &service->telemetry,
                                      terminal_code);
  loom_serve_text_prefix_cache_reset(&service->prefixes, terminal_code);
  service->pool.trim.pending = false;
  loom_serve_text_observe(
      service, terminal_code == IREE_STATUS_OK ? "stopped" : "failed");
}

void loom_serve_text_service_release_projector(
    loom_serve_text_service_t* service) {
  loom_serve_text_media_projector_free(service->projector);
  service->projector = NULL;
  service->media_preparation_end = 0;
}

void loom_serve_text_service_free(loom_serve_text_service_t* service,
                                  iree_status_code_t terminal_code) {
  if (!service) {
    return;
  }
  loom_serve_text_warmup_set_observer(
      loom_serve_text_model_warmup(service->model), NULL, NULL);
  loom_runtime_residency_set_reclaimer(
      loom_serve_text_model_residency(service->model),
      (loom_runtime_residency_reclaimer_t){0});
  if (!iree_status_is_ok(service->telemetry.failure)) {
    terminal_code = iree_status_code(service->telemetry.failure);
  }
  loom_serve_text_stop(service, terminal_code);
  loom_serve_text_capture_snapshot_release(service->capture);
  loom_serve_text_media_projector_free(service->projector);
  const iree_allocator_t host_allocator = service->host_allocator;
  loom_service_execution_reconfiguration_free(service->reconfiguration);
  loom_serve_text_service_capacity_discard(service);
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    loom_serve_text_session_deinitialize(service->sessions[i]);
  }
  iree_arena_deinitialize(&service->session_records);
  iree_allocator_free(host_allocator, service->sessions);
  iree_allocator_free(host_allocator, service->ready);
  iree_allocator_free(host_allocator, service->preemption.entries);
  iree_allocator_free(host_allocator, service->preemption.victims);
  iree_allocator_free(host_allocator, service->preemption.held);
  loom_runtime_readiness_deinitialize(&service->readiness);
  iree_status_free(service->cpu_rejection);
  loom_serve_text_tool_calls_deinitialize(&service->tool_calls);
  loom_serve_text_chat_scratch_deinitialize(&service->completion_scratch);
  iree_string_builder_deinitialize(&service->scratch);
  loom_serve_text_pending_queue_deinitialize(&service->pending);
  loom_serve_text_input_count_deinitialize(&service->input_counts);
  iree_allocator_free(service->host_allocator, service->held.values);
  loom_serve_text_checkpoint_registry_deinitialize(&service->checkpoints);
  loom_serve_text_eviction_deinitialize(&service->eviction);
  loom_serve_text_parked_list_deinitialize(
      &service->parked, &service->telemetry,
      !loom_serve_text_shard_is_ringed(&service->shard));
  loom_serve_text_session_cache_deinitialize(&service->cache);
  loom_serve_text_prefix_cache_deinitialize(&service->prefixes);
  loom_serve_text_epoch_deinitialize(&service->epoch);
  loom_serve_text_heartbeat_deinitialize(&service->heartbeat);
  loom_serve_text_telemetry_deinitialize(&service->telemetry);
  iree_allocator_free_aligned(host_allocator, service);
}

// Parking needs a cache to park from, and a snapshot store and elastic backing
// to park into.
static bool loom_serve_text_service_parks(
    const loom_serve_text_service_t* service) {
  loom_runtime_snapshot_store_stats_t stats;
  return service->cache.capacity &&
         loom_serve_text_model_spill_stats(service->model, &stats) &&
         loom_serve_text_model_pool_usage(service->model).block_size != 0;
}

iree_status_t loom_serve_text_service_allocate(
    loom_serve_text_model_t* model,
    const loom_serve_text_service_options_t* options,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_text_service_t** out_service) {
  *out_service = NULL;
  if (options->row_count != loom_serve_text_model_row_count(model)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "initial service capacity must match its model");
  }
  if (options->max_sessions && options->row_count > options->max_sessions) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "initial service capacity exceeds max_sessions");
  }
  const iree_host_size_t draft_depth = loom_serve_text_model_draft_depth(model);
  const loom_serve_text_mode_t model_mode = loom_serve_text_model_mode(model);
  const iree_host_size_t span_capacity =
      loom_serve_text_model_span_capacity(model);
  if (options->scheduling_quantum < 0 ||
      options->scheduling_quantum >= IREE_TIME_INFINITE_FUTURE) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "scheduling quantum must be a finite nonnegative duration");
  }
  if (!span_capacity &&
      (options->schedule_mode == LOOM_SERVICE_TEXT_SCHEDULE_PACKED ||
       options->image)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "packed or image submissions require epoch storage");
  }
  if (model_mode == LOOM_SERVE_TEXT_MODE_ENCODE &&
      (options->schedule_mode != LOOM_SERVICE_TEXT_SCHEDULE_PACKED ||
       options->image || options->prefix_cache_capacity ||
       options->continuation_epochs != 1 || options->scheduling_quantum)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "known-input sequences require packed token-only scheduling with one "
        "epoch and no generative scheduling quantum; "
        "use session cache or explicit checkpoints, not chat prefix caching");
  }
  if ((draft_depth &&
       options->schedule_mode != LOOM_SERVICE_TEXT_SCHEDULE_PACKED) ||
      options->continuation_epochs < 1 || options->continuation_epochs > 2 ||
      (options->continuation_epochs == 2 && !draft_depth)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "drafting requires packed scheduling; two device "
                            "epochs require a nonzero draft depth");
  }
  if (options->session_cache_capacity &&
      options->session_cache_capacity >=
          loom_serve_text_model_checkpoint_capacity(model)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "session cache requires capacity plus one native exchange endpoint");
  }
  const iree_host_size_t session_endpoints =
      options->session_cache_capacity ? options->session_cache_capacity + 1 : 0;
  if (options->prefix_cache_capacity >
      loom_serve_text_model_checkpoint_capacity(model) - session_endpoints) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "prefix cache exceeds remaining native endpoints");
  }
  const iree_host_size_t token_capacity =
      loom_serve_text_model_token_capacity(model);
  iree_host_size_t chunk_size = iree_min(options->chunk_size, token_capacity);
  if (options->schedule_mode != LOOM_SERVICE_TEXT_SCHEDULE_PACKED) {
    chunk_size =
        iree_min(chunk_size, loom_serve_text_model_prefill_capacity(model));
  }
  loom_runtime_host_t* host =
      loom_runtime_device_host(loom_serve_text_model_device(model));
  iree_async_proactor_t* proactor = NULL;
  IREE_RETURN_IF_ERROR(iree_async_proactor_pool_get(
      loom_runtime_host_proactor_pool(host), 0, &proactor));
  loom_serve_text_service_t* service = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_aligned(
      host_allocator, sizeof(*service), iree_alignof(loom_serve_text_service_t),
      0, (void**)&service));
  *service = (loom_serve_text_service_t){
      .host_allocator = host_allocator,
      .model = model,
      .image = options->image,
      .name = options->name,
      .shard = options->shard,
      .max_sessions = options->max_sessions,
      .default_max_tokens = options->default_max_tokens,
      .pending = {.capacity = options->pending_capacity,
                  .admission = {.budget = options->admission_overtakes}},
      .cache = {.capacity = options->session_cache_capacity},
      .prefixes = {.capacity = options->prefix_cache_capacity},
      .pool = {.geometry = loom_serve_text_model_pool_usage(model)},
      .scheduling = {
          .model_mode = model_mode,
          .chunk_size = chunk_size,
          .context_capacity = loom_serve_text_model_context_capacity(model),
          .schedule_mode = options->schedule_mode,
          .packing_mode = options->packing_mode,
          .continuation_epochs = options->continuation_epochs,
          .draft_depth = draft_depth,
          .token_capacity = token_capacity,
          .span_capacity = span_capacity ? span_capacity : options->row_count,
          .shards = loom_serve_text_model_shards(model)}};
  loom_serve_text_heartbeat_initialize(&service->heartbeat);
  loom_runtime_readiness_initialize(loom_runtime_host_executor(host), proactor,
                                    &service->readiness);
  iree_string_builder_initialize(host_allocator, &service->scratch);
  loom_serve_text_tool_calls_initialize(host_allocator, &service->tool_calls);
  loom_serve_text_chat_scratch_initialize(host_allocator,
                                          &service->completion_scratch);
  iree_arena_initialize(loom_runtime_host_block_pool(host),
                        &service->session_records);
  iree_status_t status = iree_allocator_malloc_array(
      host_allocator, options->row_count, sizeof(*service->sessions),
      (void**)&service->sessions);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, options->row_count,
                                         sizeof(*service->ready),
                                         (void**)&service->ready);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(
        host_allocator, options->pending_capacity + 2 * options->row_count,
        sizeof(*service->preemption.held), (void**)&service->preemption.held);
  }
  if (iree_status_is_ok(status)) {
    status =
        loom_serve_text_service_initialize(service, options->row_count, stream);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_eviction_initialize(
        loom_serve_text_service_parks(service)
            ? service->cache.capacity + 1 + service->prefixes.capacity
            : 0,
        host_allocator, &service->eviction);
  }
  if (iree_status_is_ok(status) && service->eviction.capacity) {
    loom_serve_text_prefix_cache_enable_parking(&service->prefixes, model);
  }
  if (iree_status_is_ok(status) && service->eviction.capacity) {
    loom_serve_text_eviction_include_prefixes(
        &service->eviction, &service->prefixes,
        &service->pending.prepared.prefix);
  }
  if (iree_status_is_ok(status)) {
    status = loom_service_execution_reconfiguration_allocate(
        loom_serve_text_model_execution_update(model),
        options->variant_capacity, host_allocator, &service->reconfiguration);
  }
  if (iree_status_is_ok(status)) {
    loom_serve_text_scheduling_quantum_initialize(
        options->scheduling_quantum,
        loom_service_execution_reconfiguration_selected(
            service->reconfiguration),
        &service->scheduling_quantum.policy);
    loom_serve_text_heartbeat_configure(
        &service->heartbeat, proactor, service->telemetry.stream,
        &service->telemetry.counters, options->heartbeat_interval);
    *out_service = service;
  } else {
    loom_serve_text_service_free(service, iree_status_code(status));
  }
  return status;
}

static void loom_serve_text_set_observer(
    void* self, loom_runtime_wake_callback_t observer) {
  loom_serve_text_service_t* service = self;
  loom_serve_text_warmup_set_observer(
      loom_serve_text_model_warmup(service->model), observer.wake,
      observer.user_data);
  loom_runtime_readiness_set_observer(&service->readiness, observer);
  loom_serve_text_model_set_spill_observer(service->model, observer);
  loom_serve_text_media_projector_set_observer(service->projector, observer);
  loom_service_execution_reconfiguration_set_observer(service->reconfiguration,
                                                      observer);
  loom_runtime_residency_set_reclaimer(
      loom_serve_text_model_residency(service->model),
      observer.wake && loom_serve_text_model_state_shares_pool(service->model)
          ? (loom_runtime_residency_reclaimer_t){.self = service,
                                                 .request =
                                                     loom_serve_text_cache_reclaim_request,
                                                 .is_pending =
                                                     loom_serve_text_cache_reclaim_pending,
                                                 .forecast =
                                                     loom_serve_text_cache_forecast}
          : (loom_runtime_residency_reclaimer_t){0});
  loom_runtime_timer_set_observer(&service->heartbeat.timer, observer);
}

static bool loom_serve_text_has_requests(void* self) {
  loom_serve_text_service_t* service = self;
  return service->pending.count || service->input_counts.count ||
         service->held.count || service->control.consumer.self ||
         service->ring_control ||
         loom_serve_text_heartbeat_read(&service->heartbeat).active_rows;
}

static bool loom_serve_text_is_pending(void* self) {
  loom_serve_text_service_t* service = self;
  return loom_serve_text_has_work(service) || service->held.count ||
         loom_serve_text_model_is_reclaiming(service->model) ||
         loom_serve_text_warmup_is_pending(
             loom_serve_text_model_warmup(service->model)) ||
         loom_serve_text_media_projector_is_pending(service->projector) ||
         loom_service_finite_component_is_pending(service->image) ||
         loom_service_execution_reconfiguration_pending(
             service->reconfiguration) ||
         loom_serve_text_heartbeat_is_pending(&service->heartbeat);
}

static bool loom_serve_text_is_active(void* self) {
  const loom_serve_text_service_t* service = self;
  if (loom_serve_text_has_work(service) || service->pool.trim.pending ||
      loom_serve_text_model_is_reclaiming(service->model) ||
      loom_serve_text_warmup_is_pending(
          loom_serve_text_model_warmup(service->model)) ||
      loom_serve_text_media_projector_is_pending(service->projector) ||
      service->control.consumer.self || service->ring_control) {
    return true;
  }
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    if (service->sessions[i]->request.consumer.self) {
      return true;
    }
  }
  return false;
}

static iree_status_t loom_serve_text_advance_work(
    void* self, loom_runtime_service_flags_t flags, bool* out_progress) {
  loom_serve_text_service_t* service = self;
  *out_progress = false;
  loom_serve_text_pending_cancel_failed(service, out_progress);
  const bool cancelled_counts = loom_serve_text_input_count_cancel(
      &service->input_counts, service->cpu_work == TEXT_CPU_WORK_INPUT_COUNT,
      iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING),
      &service->telemetry);
  if (cancelled_counts) {
    *out_progress = true;
    loom_serve_text_pending_observe(service);
  }
  loom_serve_text_retry_held(
      service, iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING),
      out_progress);
  // Preparation borrows idle rows while an accepted epoch owns active rows.
  // Start that independent CPU loan before consuming epoch readiness, even if
  // the device has already signaled; collection waits for the shared source
  // invocation to return. Closed unborrowed requests were retired above.
  if ((service->completion.work == TEXT_WORK_EPOCH ||
       service->completion.work == TEXT_WORK_EPOCH_ALLOCATIONS) &&
      service->cpu_work == TEXT_CPU_WORK_NONE &&
      !iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
    *out_progress |= loom_serve_text_begin_preparation(service);
    *out_progress |= loom_serve_text_begin_input_count(service);
    if (service->cpu_work != TEXT_CPU_WORK_NONE) {
      return iree_ok_status();
    }
  }
  bool yield_preparation = false;
  if (service->cpu_work != TEXT_CPU_WORK_NONE) {
    iree_status_t status = iree_ok_status();
    if (!loom_runtime_readiness_take(&service->readiness,
                                     &service->cpu_task.result, &status)) {
      return iree_ok_status();
    }
    const loom_serve_text_cpu_work_t work = service->cpu_work;
    service->cpu_work = TEXT_CPU_WORK_NONE;
    iree_status_t rejection = service->cpu_rejection;
    service->cpu_rejection = iree_ok_status();
    *out_progress = true;
    if (work == TEXT_CPU_WORK_PREPARE) {
      status = loom_serve_text_complete_preparation(service, flags, status,
                                                    rejection);
      // Rejected/cancelled input leaves no prepared row. Offer already-ready
      // rows an epoch before another CPU borrower can delay their submission.
      yield_preparation = !service->pending.prepared.session;
    } else if (work == TEXT_CPU_WORK_INPUT_COUNT) {
      status = loom_serve_text_input_count_complete(
          &service->input_counts,
          iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING), status,
          rejection, &service->telemetry, &service->scratch);
      loom_serve_text_pending_observe(service);
      yield_preparation = true;
    } else {
      iree_status_free(rejection);
    }
    IREE_RETURN_IF_ERROR(status);
    if (work == TEXT_CPU_WORK_OUTPUT) {
      loom_serve_text_complete_output(service);
    } else if (work == TEXT_CPU_WORK_GROW) {
      if (iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
        loom_serve_text_service_capacity_discard(service);
      } else {
        IREE_RETURN_IF_ERROR(loom_serve_text_service_capacity_await(service));
      }
      yield_preparation = true;
    }
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_collect_reclaim(service, out_progress));
  if (service->completion.work != TEXT_WORK_NONE) {
    iree_status_t status = iree_ok_status();
    if (!loom_runtime_readiness_take(
            &service->readiness, &service->device_wait.wait.result, &status)) {
      return iree_ok_status();
    }
    const loom_serve_text_work_t work = service->completion.work;
    service->completion.work = TEXT_WORK_NONE;
    if (work != TEXT_WORK_EPOCH_ALLOCATIONS || !iree_status_is_ok(status)) {
      IREE_TRACE_SECTION_LEAVE(service->completion.section);
      IREE_TRACE(service->completion.section = 0);
    }
    *out_progress = true;
    IREE_RETURN_IF_ERROR(status);
    switch (work) {
      case TEXT_WORK_EPOCH_ALLOCATIONS:
        if (!iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
          status = loom_serve_text_submit_reclaim(service, out_progress);
        }
        if (iree_status_is_ok(status)) {
          status = loom_runtime_execution_await(&service->readiness,
                                                &service->completion.frontier,
                                                &service->device_wait);
        }
        if (iree_status_is_ok(status)) {
          service->completion.work = TEXT_WORK_EPOCH;
        } else {
          IREE_TRACE_SECTION_LEAVE(service->completion.section);
          IREE_TRACE(service->completion.section = 0);
        }
        break;
      case TEXT_WORK_EPOCH:
        status = loom_serve_text_complete_epoch(service, flags);
        break;
      case TEXT_WORK_PARK: {
        iree_host_size_t parked = 0;
        uint64_t bytes = 0;
        status = loom_serve_text_eviction_complete_park(
            &service->eviction, &service->parked, &service->cache, &bytes,
            &parked);
        loom_serve_text_record_spill(service, &LOOM_SERVICE_TEXT_PARK, parked,
                                     bytes);
        service->pool.trim.pending = true;
        break;
      }
      case TEXT_WORK_CHECKPOINT:
        loom_serve_text_checkpoint_request_complete(
            &service->control, &service->checkpoints,
            iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING),
            &service->telemetry, &service->scratch,
            &service->pool.trim.pending);
        break;
      case TEXT_WORK_TRIM:
        status = loom_serve_text_complete_trim(service);
        break;
      case TEXT_WORK_GROW:
        loom_serve_text_service_capacity_publish(service);
        break;
      case TEXT_WORK_RESERVE:
        status = loom_serve_text_complete_reservation(service, flags);
        break;
      case TEXT_WORK_RETAIN:
        loom_serve_text_complete_retention(service);
        break;
      case TEXT_WORK_SUSPEND:
        loom_serve_text_preemption_complete_suspend(service);
        break;
      case TEXT_WORK_RESUME:
        loom_serve_text_preemption_complete_restore(service);
        break;
      case TEXT_WORK_PREFIX: {
        const loom_service_text_prefix_record_t record = {
            .readiness_ns = iree_time_now() - service->completion.start_time,
            .capacity = service->prefixes.capacity,
            .endpoints = service->prefixes.count};
        loom_service_text_record(service->telemetry.stream,
                                 &LOOM_SERVICE_TEXT_PREFIX_CAPTURE, 0, &record,
                                 sizeof(record));
        if (iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
          service->epoch.count = 0;
        } else {
          loom_serve_text_begin_output(service);
        }
        break;
      }
      case TEXT_WORK_NONE:
        break;
    }
    IREE_RETURN_IF_ERROR(status);
    if (loom_serve_text_has_work(service)) {
      return iree_ok_status();
    }
  }
  if (iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
    if (loom_serve_text_media_projector_is_pending(service->projector)) {
      return iree_ok_status();
    }
    *out_progress |= service->pending.count || service->control.consumer.self;
    for (iree_host_size_t i = 0; i < service->row_count; ++i) {
      *out_progress |= service->sessions[i]->request.consumer.self != NULL;
    }
    bool parking = false;
    IREE_RETURN_IF_ERROR(loom_serve_text_park_for_stop(service, &parking));
    if (parking) {
      *out_progress = true;
      return iree_ok_status();
    }
    loom_serve_text_stop(service, iree_status_code(service->telemetry.failure));
    return iree_ok_status();
  }
  *out_progress |= loom_service_execution_reconfiguration_advance(
      service->reconfiguration, /*quiescent=*/true, /*stopping=*/false);
  loom_serve_text_scheduling_quantum_set_execution_variant(
      &service->scheduling_quantum.policy,
      loom_service_execution_reconfiguration_selected(
          service->reconfiguration));
  if (service->ring_control) {
    loom_serve_text_ring_control_advance(
        &service->ring_control, &service->telemetry, &service->scratch);
    *out_progress |= service->ring_control == NULL;
  }
  // Release/suspend controls can free capacity for a stalled generation queue.
  // They run only after the previous epoch relinquishes its retained views.
  if (service->control.consumer.self &&
      !loom_serve_text_model_is_reclaiming(service->model)) {
    *out_progress = true;
    if (!service->control.consumer.is_open(service->control.consumer.self)) {
      loom_serve_text_checkpoint_request_abort(&service->control,
                                               &service->telemetry);
    } else {
      IREE_RETURN_IF_ERROR(loom_serve_text_submit_checkpoint(service));
    }
    if (loom_serve_text_has_work(service)) {
      return iree_ok_status();
    }
  }
  // Collection may have returned the selected candidate's last loan. Retire it
  // before another reservation without rescanning the unborrowed tails.
  if (service->pending.prepared.session &&
      !service->pending.prepared.request->consumer.vtable->is_open(
          service->pending.prepared.request->consumer.self)) {
    loom_serve_text_pending_cancel(service, service->pending.prepared.index);
    *out_progress = true;
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_preemption_apply(service, out_progress));
  if (loom_serve_text_has_work(service)) {
    return iree_ok_status();
  }
  // Another model may have completed requests or maintenance since the last
  // turn. Retry admission even without a service-local capacity event.
  const iree_host_size_t pending_count = service->pending.count;
  loom_serve_text_observe(service, "admit");
  iree_status_t status =
      loom_serve_text_admit_pending(service, flags, !yield_preparation);
  *out_progress |= pending_count != service->pending.count;
  if (loom_serve_text_has_work(service)) {
    *out_progress = true;
    return status;
  }
  loom_serve_ready_span_t* ready = service->ready;
  memset(ready, 0, service->row_count * sizeof(*ready));
  bool ready_prefill = false;
  bool ready_generation = false;
  for (iree_host_size_t i = 0;
       i < service->row_count && iree_status_is_ok(status); ++i) {
    status = loom_serve_text_prepare_ready(service, service->sessions[i],
                                           out_progress, &ready[i]);
    if (iree_status_is_ok(status) && ready[i].token_count) {
      const bool prefill = service->sessions[i]->request.phase ==
                           LOOM_SERVE_TEXT_REQUEST_PREFILL;
      ready_prefill |= prefill;
      ready_generation |= !prefill;
    }
  }
  if (iree_status_is_ok(status) &&
      loom_serve_text_shard_is_ringed(&service->shard) &&
      service->shard.vtable->may_plan &&
      !service->shard.vtable->may_plan(service->shard.self,
                                       service->shard.index,
                                       service->ring_submissions + 1)) {
    return status;
  }
  if (iree_status_is_ok(status)) {
    loom_serve_text_withhold_unplaced(service, ready);
  }
  if (iree_status_is_ok(status) && service->pool.trim.pending &&
      !loom_serve_text_model_is_reclaiming(service->model)) {
    service->pool.trim.pending =
        loom_serve_text_model_prepare_reclaim(service->model);
  }
  if (iree_status_is_ok(status) && !loom_serve_text_has_work(service)) {
    // A sharded model's packet order must be identical on every card, for the
    // same reason loom_serve_text_epoch_prepare_continuation pins its own
    // cursor: the cross-card reduce pairs partials by packet POSITION, so a
    // cursor each shard advances over its own epochs can seat the same row at
    // different positions and sum one request's hidden state into another's.
    // The pin there covered continuations only. This is the entry plan, and
    // without the same pin one epoch in which the two cards see different
    // ready sets leaves their cursors permanently out of phase - after which
    // every later packet holds the same rows in a different rotation and every
    // row is reduced against the wrong request. Ascending row order is the one
    // order every shard derives identically without communicating, and the
    // rotation it replaces only exists for fairness between rows.
    const iree_host_size_t cursor =
        service->scheduling.shards > 1 ? 0 : service->cursor;
    iree_host_size_t excluded = service->row_count;
    if (service->scheduling.packing_mode ==
        LOOM_SERVICE_TEXT_PACKING_SEPARATE) {
      excluded = loom_serve_text_separate_ready(service, ready, cursor);
    }
    if (pending_count != service->pending.count &&
        loom_serve_text_holds_for_arrivals(service, ready)) {
      *out_progress = true;
      return status;
    }
    loom_serve_packed_span_t* spans = service->epoch.planning.first;
    const loom_serve_packing_admission_t first = loom_serve_admit_spans(
        service->row_count, ready, service->scheduling.token_capacity,
        service->scheduling.span_capacity, cursor, spans);
    if (first.span_count) {
      loom_serve_text_epoch_row_t* rows = service->epoch.planning.rows;
      const bool publication_prefill = loom_serve_text_prepare_epoch_rows(
          service, first.span_count, spans, rows);
      const loom_serve_text_publication_admission_t publication =
          loom_serve_text_epoch_admit(&service->scheduling, rows,
                                      service->row_count, &first, spans,
                                      &service->epoch);
      const loom_serve_text_scheduling_quantum_demand_t demand = {
          .contended = ready_prefill && ready_generation && publication_prefill,
          .minimum_token_count = publication.minimum_token_count,
          .maximum_token_count = publication.maximum_token_count,
          .device_epoch_count = publication.device_epoch_count,
      };
      const loom_serve_text_scheduling_quantum_selection_t selection =
          loom_serve_text_scheduling_quantum_select(
              &service->scheduling_quantum.policy, &demand);
      bool submitted = false;
      status = loom_serve_text_submit_epoch(
          service, &publication, selection.token_limit, excluded, &submitted);
      if (iree_status_is_ok(status) && submitted) {
        service->scheduling_quantum.publication =
            (loom_serve_text_scheduling_quantum_publication_t){demand,
                                                               selection};
      }
      *out_progress |= submitted;
      if (iree_status_is_ok(status) && submitted) {
        ++service->ring_submissions;
        if (loom_serve_text_shard_is_ringed(&service->shard) &&
            !service->shard.vtable->submitted(
                service->shard.self, service->shard.index,
                service->ring_submissions, service->ring_plan)) {
          status = iree_make_status(
              IREE_STATUS_DATA_LOSS,
              "submission %" PRIu64
              " holds a different packet on another "
              "shard of this ring; its reduce would sum partials of different "
              "requests, so the ring stops",
              service->ring_submissions);
        }
      }
    } else if (yield_preparation) {
      // With no ready device work, rejection never stalls the remaining FIFO.
      *out_progress |= loom_serve_text_begin_preparation(service);
    }
  }
  if (iree_status_is_ok(status) && !loom_serve_text_has_work(service)) {
    status = loom_serve_text_submit_reclaim(service, out_progress);
  }
  if (!loom_serve_text_has_work(service)) {
    loom_serve_text_observe(service,
                            iree_status_is_ok(status) ? "idle" : "failed");
  }
  if (iree_status_is_ok(status)) {
    *out_progress |= loom_serve_text_begin_input_count(service);
  }
  return status;
}

static void loom_serve_text_ring_owed_bound(
    loom_serve_text_service_t* service) {
  if (!service->ring_owed.value) {
    service->ring_owed_since.time = 0;
    return;
  }
  const iree_time_t now = iree_time_now();
  if (!service->ring_owed_since.time) {
    service->ring_owed_since.submission = service->ring_submissions;
    service->ring_owed_since.time = now;
    return;
  }
  const uint64_t submissions =
      service->ring_submissions - service->ring_owed_since.submission;
  const iree_duration_t waited = now - service->ring_owed_since.time;
  if (submissions < LOOM_SERVE_TEXT_SHARD_OWED_SUBMISSIONS &&
      waited < LOOM_SERVE_TEXT_SHARD_OWED_TIMEOUT_NS) {
    return;
  }
  const char* name = service->ring_owed.names[0];
  service->stopping = true;
  iree_status_t status = iree_make_status(
      IREE_STATUS_INTERNAL,
      "this shard still cannot follow its ring's decision on '%s' after "
      "%" PRIu64 " submissions and %" PRId64
      " ms; its cards no longer hold "
      "the same requests",
      name[0] > LOOM_SERVE_TEXT_EVICTION_RELEASE_NAME ? name : name + 1,
      submissions, waited / 1000000);
  loom_serve_text_telemetry_fail(&service->telemetry, status);
  iree_status_ignore(status);
}

// A ring stops together: a shard that failed takes the others down before any
// of them submits a forward pass that would wait for its partial.
static void loom_serve_text_ring_health(loom_serve_text_service_t* service) {
  if (!loom_serve_text_shard_is_ringed(&service->shard)) {
    return;
  }
  loom_serve_text_ring_owed_bound(service);
  if (!iree_status_is_ok(service->telemetry.failure)) {
    service->shard.vtable->fail(service->shard.self, service->shard.index,
                                iree_status_code(service->telemetry.failure));
    return;
  }
  iree_host_size_t failed = 0;
  iree_status_code_t code = IREE_STATUS_OK;
  if (service->shard.vtable->failed(service->shard.self, &failed, &code) &&
      failed != service->shard.index) {
    service->stopping = true;
    iree_status_t status =
        iree_make_status(IREE_STATUS_UNAVAILABLE,
                         "shard %" PRIhsz
                         " of this ring failed with %s; every shard stops "
                         "rather than wait for a partial that will not come",
                         failed, iree_status_code_string(code));
    loom_serve_text_telemetry_fail(&service->telemetry, status);
    iree_status_ignore(status);
  }
}

static iree_status_t loom_serve_text_advance(void* self,
                                             loom_runtime_service_flags_t flags,
                                             bool* out_progress) {
  loom_serve_text_service_t* service = self;
  loom_serve_text_ring_health(service);
  service->stopping |=
      iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING);
  if (service->stopping) {
    flags |= LOOM_RUNTIME_SERVICE_FLAG_STOPPING;
  }
  const bool image_progress = loom_service_finite_component_advance(
      service->image,
      iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING));
  const bool configuration_progress =
      loom_service_execution_reconfiguration_advance(
          service->reconfiguration, /*quiescent=*/false,
          iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING));
  iree_status_t status = loom_serve_text_heartbeat_advance(
      &service->heartbeat,
      iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING),
      out_progress);
  loom_serve_text_warmup_t* warmup =
      loom_serve_text_model_warmup(service->model);
  const bool was_loading = loom_serve_text_warmup_is_pending(warmup);
  loom_serve_text_warmup_poll(warmup);
  *out_progress |= was_loading && !loom_serve_text_warmup_is_pending(warmup);
  status = iree_status_join(status, loom_serve_text_warmup_status(warmup));
  if (!iree_status_is_ok(status)) {
    // Retain the cause before STOPPING can retire delivery receipts.
    flags |= LOOM_RUNTIME_SERVICE_FLAG_STOPPING;
    service->stopping = true;
    loom_serve_text_telemetry_fail(&service->telemetry, status);
  }
  bool projection_progress = false;
  iree_status_t projection_status = loom_serve_text_media_projector_advance(
      service->projector, flags, &projection_progress);
  if (!iree_status_is_ok(projection_status)) {
    flags |= LOOM_RUNTIME_SERVICE_FLAG_STOPPING;
    service->stopping = true;
    loom_serve_text_telemetry_fail(&service->telemetry, projection_status);
  }
  status = iree_status_join(status, projection_status);
  bool work_progress = false;
  iree_status_t work_status =
      loom_serve_text_advance_work(self, flags, &work_progress);
  if (iree_status_is_ok(work_status) &&
      !iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
    work_status = loom_serve_text_media_lookahead(service, &work_progress);
  }
  // A new model failure needs another owner turn to stop a pending timer.
  *out_progress |= image_progress || projection_progress ||
                   configuration_progress || work_progress ||
                   !iree_status_is_ok(status) ||
                   !iree_status_is_ok(work_status);
  if (!iree_status_is_ok(work_status)) {
    service->stopping = true;
    loom_serve_text_telemetry_fail(&service->telemetry, work_status);
  }
  loom_serve_text_ring_health(service);
  // Nothing wakes an idle shard that owes its ring a decision it cannot follow
  // yet, and the bound that fails the ring is only checked on a turn.
  *out_progress |= service->ring_owed.value && !service->stopping &&
                   !loom_serve_text_has_work(service);
  return iree_status_join(status, work_status);
}

static void loom_serve_text_accept(void* self, loom_serve_http_claim_t* claim,
                                   loom_runtime_service_flags_t flags) {
  loom_serve_text_service_t* service = self;
  const loom_serve_http_request_t* request =
      loom_serve_http_claim_request(claim);
  const loom_serve_text_receipt_t receipt =
      loom_serve_text_telemetry_begin(&service->telemetry);
  if (service->stopping ||
      iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
    service->stopping = true;
    loom_serve_text_http_reject(
        &service->telemetry, claim, receipt,
        LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
        iree_make_status(IREE_STATUS_UNAVAILABLE, "text service is stopping"),
        service->host_allocator);
    return;
  }
  loom_serve_text_enqueue(service, claim, request, receipt);
}

static iree_status_t loom_serve_text_open(
    void* self, loom_serve_text_request_t* request,
    loom_serve_text_stream_t** out_stream) {
  return loom_serve_text_service_try_open(self, request, out_stream);
}

static iree_status_t loom_serve_text_open_checkpoint(
    void* self, const loom_serve_text_checkpoint_request_t* request,
    loom_serve_text_checkpoint_control_t** out_control) {
  return loom_serve_text_service_try_open_checkpoint(self, request,
                                                     out_control);
}

static loom_service_snapshot_t loom_serve_text_snapshot(void* self) {
  loom_serve_text_service_t* service = self;
  const loom_service_text_statistics_t state =
      loom_serve_text_heartbeat_read(&service->heartbeat);
  const iree_time_t now = iree_time_now();
  const char* image_phase =
      loom_serve_text_media_projector_phase(service->projector);
  const bool active_control = service->control.consumer.self &&
                              service->completion.work == TEXT_WORK_CHECKPOINT;
  const bool active_count = service->cpu_work == TEXT_CPU_WORK_INPUT_COUNT;
  iree_time_t queued_arrival =
      service->pending.count ? service->pending.values[0]->receipt.arrival_time
                             : IREE_TIME_INFINITE_FUTURE;
  iree_time_t active_arrival = state.active_rows ? state.oldest_active_arrival
                                                 : IREE_TIME_INFINITE_FUTURE;
  if (service->control.consumer.self) {
    if (active_control) {
      active_arrival =
          iree_min(active_arrival, service->control.receipt.arrival_time);
    } else {
      queued_arrival =
          iree_min(queued_arrival, service->control.receipt.arrival_time);
    }
  }
  if (active_count) {
    active_arrival = iree_min(
        active_arrival, service->input_counts.requests[0].receipt.arrival_time);
  }
  if (service->input_counts.count > (iree_host_size_t)active_count) {
    queued_arrival = iree_min(
        queued_arrival,
        service->input_counts.requests[active_count].receipt.arrival_time);
  }
  return (loom_service_snapshot_t){
      .phase = image_phase && !strcmp(state.phase, "idle") ? image_phase
                                                           : state.phase,
      .queued_requests = service->pending.count +
                         (service->control.consumer.self && !active_control) +
                         service->input_counts.count - active_count,
      .active_requests = state.active_rows + active_control + active_count,
      .oldest_queued_age = queued_arrival == IREE_TIME_INFINITE_FUTURE
                               ? 0
                               : now - queued_arrival,
      .oldest_active_age = active_arrival == IREE_TIME_INFINITE_FUTURE
                               ? 0
                               : now - active_arrival};
}

static bool loom_serve_text_request_at(
    void* self, iree_host_size_t index,
    loom_service_request_snapshot_t* out_snapshot) {
  const loom_serve_text_service_t* service = self;
  if (index < service->pending.count) {
    const loom_serve_text_pending_request_t* pending =
        service->pending.values[index];
    *out_snapshot = (loom_service_request_snapshot_t){
        .id = pending->receipt.serial,
        .phase = "queued",
        .arrival_time = pending->receipt.arrival_time,
        .counters = {.requests = 1}};
  } else if (index - service->pending.count < service->row_count) {
    *out_snapshot = loom_serve_text_session_request_snapshot(
        service->sessions[index - service->pending.count]);
  } else if (index - service->pending.count == service->row_count) {
    *out_snapshot = (loom_service_request_snapshot_t){
        .id = service->control.consumer.self ? service->control.receipt.serial
                                             : 0,
        .phase = "control",
        .arrival_time = service->control.receipt.arrival_time,
        .counters = {.requests = 1}};
  } else if (index - service->pending.count - service->row_count - 1 <
             service->input_counts.count) {
    const iree_host_size_t query_index =
        index - service->pending.count - service->row_count - 1;
    const loom_serve_text_input_count_request_t* query =
        &service->input_counts.requests[query_index];
    *out_snapshot = (loom_service_request_snapshot_t){
        .id = query->receipt.serial,
        .phase =
            query_index == 0 && service->cpu_work == TEXT_CPU_WORK_INPUT_COUNT
                ? "count_input"
                : "queued",
        .arrival_time = query->receipt.arrival_time,
        .counters = {.requests = 1}};
  } else {
    return false;
  }
  return true;
}

static bool loom_serve_text_session_at(
    void* self, iree_host_size_t index,
    loom_service_session_snapshot_t* out_snapshot) {
  const loom_serve_text_service_t* service = self;
  return loom_serve_text_session_cache_inspect(
      &service->cache, service->row_count, service->sessions, index,
      out_snapshot);
}

loom_serve_service_t loom_serve_text_service_interface(
    loom_serve_text_service_t* service) {
  static const loom_runtime_service_vtable_t vtable = {
      .set_observer = loom_serve_text_set_observer,
      .has_requests = loom_serve_text_has_requests,
      .is_pending = loom_serve_text_is_pending,
      .is_active = loom_serve_text_is_active,
      .advance = loom_serve_text_advance,
  };
  static const iree_string_view_t modalities[] = {IREE_SVL("text")};
  static const iree_string_view_t image_modalities[] = {IREE_SVL("text"),
                                                        IREE_SVL("image")};
  static const iree_string_view_t token_modalities[] = {IREE_SVL("tokens")};
  static const iree_string_view_t activation_modalities[] = {
      IREE_SVL("activations")};
  const bool encodes =
      service->scheduling.model_mode == LOOM_SERVE_TEXT_MODE_ENCODE;
  const loom_serve_media_image_codec_t* const* codecs = NULL;
  const bool images =
      service->image &&
      loom_serve_text_model_chat_policy(service->model)->images.maximum_count &&
      loom_serve_media_image_codecs(&codecs);
  return (loom_serve_service_t){
      .name = service->name,
      .runtime = {.self = service, .vtable = &vtable},
      .http = {.self = service,
               .endpoint = loom_serve_service_endpoint(
                   encodes ? LOOM_SERVICE_KIND_SEQUENCE
                           : LOOM_SERVICE_KIND_TEXT),
               .accept = loom_serve_text_accept},
      .try_open_text = encodes ? NULL : loom_serve_text_open,
      .try_open_text_checkpoint = loom_serve_text_open_checkpoint,
      .tokenizer = loom_serve_text_model_tokenizer(service->model),
      .kind = encodes ? LOOM_SERVICE_KIND_SEQUENCE : LOOM_SERVICE_KIND_TEXT,
      .capabilities =
          {.input_modalities = {images ? IREE_ARRAYSIZE(image_modalities)
                                       : IREE_ARRAYSIZE(modalities),
                                images    ? image_modalities
                                : encodes ? token_modalities
                                          : modalities},
           .output_modalities = {IREE_ARRAYSIZE(modalities),
                                 encodes ? activation_modalities : modalities},
           .context_length = service->scheduling.context_capacity,
           .max_output_tokens =
               encodes ? 0 : service->scheduling.context_capacity,
           .default_output_tokens =
               encodes ? 0
                       : iree_min(service->default_max_tokens,
                                  service->scheduling.context_capacity),
           .input_token_count = !encodes,
           .reasoning = encodes
                            ? (loom_serve_reasoning_t){0}
                            : loom_serve_text_model_chat_policy(service->model)
                                  ->reasoning},
      .snapshot = loom_serve_text_snapshot,
      .inspection = {.request_at = loom_serve_text_request_at,
                     .session_at = loom_serve_text_session_at},
      .reconfiguration = loom_service_execution_reconfiguration_interface(
          service->reconfiguration),
      .telemetry = {.stream = service->telemetry.stream,
                    .counters = &service->telemetry.counters,
                    .latency = &service->telemetry.latency,
                    .sample = loom_serve_text_sample}};
}
