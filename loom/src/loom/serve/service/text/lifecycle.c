// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/lifecycle.h"

#include <stdio.h>
#include <string.h>

#include "loom/serve/service/text/chat.h"
#include "loom/service/outcome.h"
#include "loom/service/telemetry/lifecycle.h"
#include "loom/service/telemetry/record.h"
#include "loom/service/text/schedule.h"

void loom_serve_text_lifecycle_deinitialize(
    loom_serve_text_lifecycle_t* lifecycle) {
  iree_status_free(lifecycle->failure);
  loom_service_telemetry_deinitialize(&lifecycle->telemetry);
  *lifecycle = (loom_serve_text_lifecycle_t){0};
}

loom_serve_text_receipt_t loom_serve_text_lifecycle_begin(
    loom_serve_text_lifecycle_t* lifecycle) {
  const iree_time_t now = iree_time_now();
  return (loom_serve_text_receipt_t){
      .serial =
          loom_service_telemetry_request_begin(&lifecycle->telemetry, now),
      .arrival_time = now};
}

static void loom_serve_text_diagnostic_set_length(
    int length, loom_service_telemetry_diagnostic_t* out_diagnostic) {
  if (length < 0) {
    length = 0;
  }
  out_diagnostic->length =
      iree_min((iree_host_size_t)length, sizeof(out_diagnostic->message) - 1);
  out_diagnostic->truncated =
      (iree_host_size_t)length >= sizeof(out_diagnostic->message);
}

// Formats only producer-owned stage and coordinate metadata. Source status
// text and generated response bytes must never enter the shared telemetry
// record through this path.
static void loom_serve_text_completion_failure_capture(
    const loom_serve_text_chat_completion_failure_t* failure,
    loom_service_telemetry_diagnostic_t* out_diagnostic) {
  *out_diagnostic = (loom_service_telemetry_diagnostic_t){
      .code = failure->code,
  };
  int length = 0;
  switch (failure->stage) {
    case LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_OUTPUT_NEXT:
      length =
          snprintf(out_diagnostic->message, sizeof(out_diagnostic->message),
                   "source output_next failed during completion");
      break;
    case LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_PARSE_TOOLS:
      length = snprintf(
          out_diagnostic->message, sizeof(out_diagnostic->message),
          "parse_tools failed; response suffix begins at byte %" PRIhsz,
          failure->response_offset);
      break;
    case LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_TOOL_RECORDS:
      length =
          snprintf(out_diagnostic->message, sizeof(out_diagnostic->message),
                   "source parse_tools returned invalid tool-call records");
      break;
    case LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_TOOL_RECORD:
      length = snprintf(
          out_diagnostic->message, sizeof(out_diagnostic->message),
          "tool call record %" PRIhsz " failed", failure->call_ordinal);
      break;
    case LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_RENDER_TOOL:
      length =
          snprintf(out_diagnostic->message, sizeof(out_diagnostic->message),
                   "source render_tool failed for tool call %" PRIhsz,
                   failure->call_ordinal);
      break;
    case LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_COMPLETE_TEXT:
      length =
          snprintf(out_diagnostic->message, sizeof(out_diagnostic->message),
                   "source complete_text failed");
      break;
    case LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_MEDIA_IDENTITY:
      length =
          snprintf(out_diagnostic->message, sizeof(out_diagnostic->message),
                   "completed response media identity failed");
      break;
    case LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_NONE:
      length =
          snprintf(out_diagnostic->message, sizeof(out_diagnostic->message),
                   "generated response translation failed");
      break;
  }
  loom_serve_text_diagnostic_set_length(length, out_diagnostic);
}

void loom_serve_text_lifecycle_fail(loom_serve_text_lifecycle_t* lifecycle,
                                    const iree_status_t status) {
  if (iree_status_is_ok(lifecycle->failure)) {
    lifecycle->failure = iree_status_clone(status);
  }
  loom_service_telemetry_error(&lifecycle->telemetry, 0,
                               IREE_SV("text model failed"),
                               iree_status_code(status));
}

const loom_service_telemetry_diagnostic_t*
loom_serve_text_lifecycle_preparation_reason(
    const loom_serve_text_lifecycle_t* lifecycle,
    loom_serve_text_request_location_t location, iree_status_code_t code,
    loom_service_telemetry_diagnostic_t* storage) {
  if (code == IREE_STATUS_OK ||
      (!lifecycle->telemetry.stream && !lifecycle->diagnostic_sink.fn)) {
    return NULL;
  }
  static const char* const operations[] = {
      [LOOM_SERVE_TEXT_REQUEST_STAGE_DOCUMENT] = "request decoding",
      [LOOM_SERVE_TEXT_REQUEST_STAGE_CHAT] = "chat request",
      [LOOM_SERVE_TEXT_REQUEST_STAGE_CHAT_BEGIN] = "chat_begin",
      [LOOM_SERVE_TEXT_REQUEST_STAGE_MESSAGE] = "message decoding",
      [LOOM_SERVE_TEXT_REQUEST_STAGE_CONTENT_PART] = "content part",
      [LOOM_SERVE_TEXT_REQUEST_STAGE_TOOL_CALL] = "tool call decoding",
      [LOOM_SERVE_TEXT_REQUEST_STAGE_RENDER_TOOL] = "render_tool",
      [LOOM_SERVE_TEXT_REQUEST_STAGE_CHAT_MESSAGE] = "chat_message",
      [LOOM_SERVE_TEXT_REQUEST_STAGE_CHAT_END] = "chat_end",
      [LOOM_SERVE_TEXT_REQUEST_STAGE_REQUEST_OPTIONS] = "request_options",
      [LOOM_SERVE_TEXT_REQUEST_STAGE_COMPLETION] = "completion request",
      [LOOM_SERVE_TEXT_REQUEST_STAGE_INPUT] = "input preparation",
      [LOOM_SERVE_TEXT_REQUEST_STAGE_SEQUENCE] = "sequence preparation",
      [LOOM_SERVE_TEXT_REQUEST_STAGE_MEDIA] = "media preparation",
      [LOOM_SERVE_TEXT_REQUEST_STAGE_ADMISSION] = "request admission",
  };
  const char* operation = operations[location.stage];
  *storage = (loom_service_telemetry_diagnostic_t){.code = code};
  char buffer[LOOM_SERVE_TEXT_REQUEST_HISTORY_PATH_CAPACITY];
  const char* path = loom_serve_text_request_history_path(location, buffer);
  const int length = path ? snprintf(storage->message, sizeof(storage->message),
                                     "%s failed at %s", operation, path)
                          : snprintf(storage->message, sizeof(storage->message),
                                     "%s failed", operation);
  loom_serve_text_diagnostic_set_length(length, storage);
  return storage;
}

// Keep both projections off the normal retirement path. Shared history
// receives only producer-selected metadata. The host borrows the originals.
IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD static void
loom_serve_text_lifecycle_report(
    loom_serve_text_lifecycle_t* lifecycle,
    const loom_service_telemetry_completion_t* completion,
    loom_service_work_result_t work, const iree_status_t work_status,
    const loom_service_telemetry_diagnostic_t* reason,
    loom_service_delivery_result_t delivery,
    const iree_status_t delivery_status) {
  loom_service_telemetry_diagnostic_t work_reason;
  if (!reason && !iree_status_is_ok(work_status)) {
    loom_service_telemetry_diagnostic_capture(
        iree_string_view_empty(), iree_status_code(work_status), &work_reason);
    reason = &work_reason;
  }
  // A refusal survives as a separate reason when the peer leaves or sending
  // its reply fails. Failed work stays primary in either case.
  const loom_service_telemetry_diagnostic_t* primary = reason;
  loom_service_telemetry_diagnostic_t send_failure;
  if (lifecycle->telemetry.stream) {
    if (reason && delivery != LOOM_SERVICE_DELIVERY_ACCEPTED) {
      loom_service_telemetry_error_diagnostic(&lifecycle->telemetry,
                                              completion->request, reason);
    }
    if (delivery == LOOM_SERVICE_DELIVERY_FAILED) {
      loom_service_telemetry_diagnostic_capture(
          IREE_SV("response delivery failed"),
          iree_status_code(delivery_status), &send_failure);
      loom_service_telemetry_error_diagnostic(
          &lifecycle->telemetry, completion->request, &send_failure);
      if (loom_service_delivery_is_primary(work, delivery)) {
        primary = &send_failure;
      }
    } else if (work == LOOM_SERVICE_WORK_DECLINED &&
               delivery == LOOM_SERVICE_DELIVERY_WITHDRAWN) {
      primary = NULL;
    }
  }
  loom_service_telemetry_request_end_diagnostic(&lifecycle->telemetry,
                                                completion, primary);
  const iree_string_view_t summary =
      reason ? iree_make_string_view(reason->message, reason->length)
             : iree_string_view_empty();
  loom_service_request_report(lifecycle->diagnostic_sink, lifecycle->name,
                              lifecycle->telemetry.stream, completion->request,
                              work, summary, work_status, delivery,
                              delivery_status);
}

void loom_serve_text_lifecycle_reply(
    loom_serve_text_lifecycle_t* lifecycle, loom_serve_text_receipt_t receipt,
    loom_service_work_result_t work, const iree_status_t work_status,
    const loom_service_telemetry_diagnostic_t* reason, bool delivered,
    const iree_status_t delivery_status) {
  const loom_service_request_result_t result = loom_service_request_result(
      work, work_status, delivered, delivery_status);
  const loom_service_telemetry_completion_t completion = {
      .request = receipt.serial,
      .arrival_time = receipt.arrival_time,
      .outcome = result.outcome};
  if (loom_service_request_has_diagnostic(work, work_status, result.delivery) &&
      (lifecycle->telemetry.stream || lifecycle->diagnostic_sink.fn)) {
    loom_serve_text_lifecycle_report(lifecycle, &completion, work, work_status,
                                     reason, result.delivery, delivery_status);
  } else {
    loom_service_telemetry_request_end_diagnostic(&lifecycle->telemetry,
                                                  &completion, reason);
  }
}

void loom_serve_text_lifecycle_abort(
    loom_serve_text_lifecycle_t* lifecycle, loom_serve_text_receipt_t receipt,
    loom_service_preparation_result_t* preparation,
    const loom_service_telemetry_diagnostic_t* reason,
    const iree_status_t model_failure, bool delivered,
    const iree_status_t delivery_status) {
  const bool unavailable = !iree_status_is_ok(model_failure);
  if (unavailable && preparation->work == LOOM_SERVICE_WORK_DECLINED) {
    if (reason) {
      loom_service_telemetry_error_diagnostic(&lifecycle->telemetry,
                                              receipt.serial, reason);
    }
    // A late refusal belongs only to this request. Keep the shared failure
    // immutable for the remaining requests and the service owner.
    preparation->work = LOOM_SERVICE_WORK_FAILED;
    preparation->status =
        iree_status_join(iree_status_clone(model_failure), preparation->status);
    reason = NULL;
  }
  loom_serve_text_lifecycle_reply(
      lifecycle, receipt,
      unavailable ? LOOM_SERVICE_WORK_FAILED : preparation->work,
      iree_status_is_ok(preparation->status) ? model_failure
                                             : preparation->status,
      reason, delivered, delivery_status);
}

void loom_serve_text_lifecycle_request_end(
    loom_serve_text_lifecycle_t* lifecycle, loom_serve_text_session_t* session,
    loom_service_delivery_result_t delivery) {
  const bool local_failure = !iree_status_is_ok(session->request.failure);
  const iree_status_t work_status =
      local_failure ? session->request.failure : lifecycle->failure;
  const loom_service_work_result_t work =
      !iree_status_is_ok(work_status) ? LOOM_SERVICE_WORK_FAILED
      : session->request.phase == LOOM_SERVE_TEXT_REQUEST_COMPLETED
          ? LOOM_SERVICE_WORK_COMPLETED
          : LOOM_SERVICE_WORK_CANCELLED;
  const loom_service_telemetry_outcome_t outcome =
      loom_service_request_outcome(work, delivery);
  loom_service_telemetry_count_outcome(&session->request.counters, outcome);
  loom_service_telemetry_count_outcome(&session->lifetime.counters, outcome);
  const loom_service_telemetry_completion_t completion = {
      .request = session->lifetime.serial,
      .arrival_time =
          session->request.start_time - session->request.queue_duration,
      .input_tokens = session->request.counters.input_tokens,
      .outcome = outcome};
  if (lifecycle->telemetry.stream) {
    loom_service_text_request_record_t value = {
        .session = session->lifetime.id,
        .counters = session->request.counters,
        .retained_tokens = session->request.retained_count,
        .position = loom_serve_text_row_position(session->row),
        .queue_ns = session->request.queue_duration,
        .first_token_ns = session->request.first_token_time
                              ? session->request.first_token_time -
                                    session->request.start_time
                              : 0,
        .duration_ns = iree_time_now() - completion.arrival_time};
    if (session->request.finish_reason) {
      memcpy(value.finish_reason, session->request.finish_reason,
             strlen(session->request.finish_reason));
    }
    loom_service_text_record(lifecycle->telemetry.stream,
                             &LOOM_SERVICE_TEXT_REQUEST_STATS,
                             session->lifetime.serial, &value, sizeof(value));
  }
  if (outcome != LOOM_SERVICE_TELEMETRY_FAILED ||
      (!lifecycle->telemetry.stream && !lifecycle->diagnostic_sink.fn)) {
    loom_service_telemetry_request_end_diagnostic(&lifecycle->telemetry,
                                                  &completion, NULL);
    return;
  }
  loom_service_telemetry_diagnostic_t reason;
  if (local_failure) {
    loom_serve_text_chat_completion_failure_t failure =
        session->request.completion_failure;
    failure.code = iree_status_code(work_status);
    loom_serve_text_completion_failure_capture(&failure, &reason);
    if (delivery == LOOM_SERVICE_DELIVERY_ACCEPTED) {
      loom_service_telemetry_error_diagnostic(&lifecycle->telemetry,
                                              completion.request, &reason);
    }
  }
  loom_serve_text_lifecycle_report(lifecycle, &completion, work, work_status,
                                   local_failure ? &reason : NULL, delivery,
                                   session->request.publication.failure);
}

void loom_serve_text_lifecycle_session_end(
    loom_serve_text_lifecycle_t* lifecycle,
    loom_serve_text_session_lifetime_t* lifetime) {
  if (!lifetime->id) {
    return;
  }
  if (lifecycle->telemetry.stream) {
    const loom_service_text_session_end_record_t value = {
        .session = lifetime->id,
        .counters = lifetime->counters,
        .position = lifetime->position,
        .resident_tokens = lifetime->resident_tokens};
    loom_service_text_record(lifecycle->telemetry.stream,
                             &LOOM_SERVICE_TEXT_SESSION_END, 0, &value,
                             sizeof(value));
  }
  memset(lifetime, 0, sizeof(*lifetime));
}

void loom_serve_text_lifecycle_epoch(
    loom_serve_text_lifecycle_t* lifecycle,
    loom_serve_text_heartbeat_t* heartbeat,
    loom_service_text_schedule_mode_t schedule_mode,
    loom_service_text_packing_mode_t packing_mode,
    iree_duration_t scheduling_quantum_target,
    const loom_serve_text_scheduling_quantum_publication_t* publication,
    const loom_serve_text_epoch_t* cohort,
    loom_serve_text_session_t* const* sessions, iree_time_t completed) {
  const iree_host_size_t count = cohort->count;
  const loom_serve_text_span_t* spans = cohort->spans;
  const loom_serve_text_result_t* results = cohort->results;
  const iree_host_size_t* positions = cohort->positions;
  const uint32_t* output_limits = cohort->output_limits;
  const iree_time_t start = cohort->start.time;
  const uint64_t epoch = cohort->start.serial;
  const iree_host_size_t device_epochs = cohort->device_epochs;
  const iree_host_size_t continued_prefill_count =
      cohort->continued_prefill_count;
  const bool packed = schedule_mode == LOOM_SERVICE_TEXT_SCHEDULE_PACKED;
  iree_host_size_t prefill_count = 0, decode_count = 0, output_count = 0;
  iree_host_size_t verification_count = 0, accepted_drafts = 0;
  uint64_t proposed_tokens = 0;
  bool proposal_counts_known = true;
  uint64_t scheduled_tokens = cohort->continuation_token_count;
  loom_service_text_statistics_t* state = &heartbeat->snapshot;
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_serve_text_session_t* session = sessions[spans[i].row_index];
    const bool prefill = cohort->prefill[i];
    scheduled_tokens += spans[i].token_count;
    const bool select =
        iree_any_bit_set(spans[i].flags, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT);
    prefill_count += prefill ? results[i].known_count : 0;
    decode_count +=
        results[i].consumed_count - (prefill ? results[i].known_count : 0);
    output_count += results[i].output_count;
    verification_count += results[i].verification_count;
    proposal_counts_known &= results[i].proposal_count != UINT32_MAX;
    proposed_tokens += results[i].proposal_count;
    const iree_host_size_t accepted = results[i].consumed_count -
                                      results[i].known_count -
                                      results[i].verification_count;
    accepted_drafts += accepted;
    session->request.completed.processed_input_tokens +=
        prefill ? results[i].known_count : 0;
    if (results[i].output_count) {
      if (!session->request.completed.first_output_time) {
        session->request.completed.first_output_time = completed;
      } else if (completed != session->request.completed.first_output_time) {
        session->request.completed.timed_output_tokens +=
            results[i].output_count;
      }
      session->request.completed.last_output_time = completed;
    }
    if (results[i].proposal_count == UINT32_MAX) {
      session->request.completed.draft_counts_unknown = true;
    } else {
      session->request.completed.proposed_draft_tokens +=
          results[i].proposal_count;
    }
    session->request.completed.accepted_draft_tokens += accepted;
    session->request.counters.input_tokens += results[i].consumed_count;
    session->request.counters.output_tokens += results[i].output_count;
    ++session->request.counters.batches;
    session->lifetime.counters.input_tokens += results[i].consumed_count;
    session->lifetime.counters.output_tokens += results[i].output_count;
    ++session->lifetime.counters.batches;
    session->lifetime.position =
        (uint32_t)loom_serve_text_row_position(session->row);
    session->lifetime.resident_tokens =
        loom_serve_text_row_pool_usage(session->row);
    if (lifecycle->telemetry.stream) {
      const loom_service_text_span_record_t value = {
          .epoch = epoch,
          .session = session->lifetime.id,
          .row = spans[i].row_index,
          .position = positions[i],
          .tokens = spans[i].token_count,
          .consumed_tokens = results[i].consumed_count,
          .output_tokens = results[i].output_count,
          .output_limit = output_limits[i],
          .known_tokens = results[i].known_count,
          .verification_epochs = results[i].verification_count,
          .proposed_tokens = results[i].proposal_count == UINT32_MAX
                                 ? UINT64_MAX
                                 : results[i].proposal_count,
          .prefill = prefill,
          .select = select};
      loom_service_text_record(lifecycle->telemetry.stream,
                               &LOOM_SERVICE_TEXT_SPAN,
                               session->lifetime.serial, &value, sizeof(value));
    }
  }
  iree_slim_mutex_lock(&heartbeat->mutex);
  state->completed_epochs += device_epochs;
  state->traversals += packed ? device_epochs : count;
  state->prefill_tokens += prefill_count;
  state->decode_tokens += decode_count;
  state->model_duration += completed - start;
  if (!proposal_counts_known) {
    proposed_tokens = UINT64_MAX;
  }
  if (state->draft.proposed_tokens != UINT64_MAX) {
    state->draft.proposed_tokens =
        proposal_counts_known ? state->draft.proposed_tokens + proposed_tokens
                              : UINT64_MAX;
  }
  state->draft.accepted_inputs += accepted_drafts;
  state->last_completion = completed;
  iree_slim_mutex_unlock(&heartbeat->mutex);
  lifecycle->telemetry.counters.input_tokens += prefill_count + decode_count;
  lifecycle->telemetry.counters.output_tokens += output_count;
  ++lifecycle->telemetry.counters.batches;
  if (!lifecycle->telemetry.stream) {
    return;
  }
  const loom_service_text_epoch_record_t value = {
      .epoch = epoch,
      .spans = count,
      .schedule_mode = schedule_mode,
      .packing_mode = packing_mode,
      .scheduling_quantum_state = publication->selection.state,
      .scheduling_quantum_contended = publication->demand.contended,
      .minimum_scheduled_tokens =
          (uint32_t)publication->demand.minimum_token_count,
      .scheduled_tokens = scheduled_tokens,
      .prefill_tokens = prefill_count,
      .decode_tokens = decode_count,
      .output_tokens = output_count,
      .traversals = packed ? device_epochs : count,
      .duration_ns = completed - start,
      .device_epochs = device_epochs,
      .continued_prefill_tokens = continued_prefill_count,
      .verifications = verification_count,
      .accepted_draft_inputs = accepted_drafts,
      .proposed_tokens = proposed_tokens,
      .selected_token_limit = (uint32_t)publication->selection.token_limit,
      .scheduling_quantum_target_ns = (uint64_t)scheduling_quantum_target};
  loom_service_text_record(lifecycle->telemetry.stream,
                           &LOOM_SERVICE_TEXT_EPOCH, 0, &value, sizeof(value));
}
