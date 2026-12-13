// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/session.h"

#include <stdio.h>
#include <string.h>

#include "loom/runtime/host/clock.h"
#include "loom/service/telemetry/record.h"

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
  if (length < 0) {
    length = 0;
  }
  out_diagnostic->length =
      iree_min((iree_host_size_t)length, sizeof(out_diagnostic->message) - 1);
  out_diagnostic->truncated =
      (iree_host_size_t)length >= sizeof(out_diagnostic->message);
}

bool loom_serve_text_session_name_valid(iree_string_view_t name) {
  if (name.size > 64) {
    return false;
  }
  for (iree_host_size_t i = 0; i < name.size; ++i) {
    const char c = name.data[i];
    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
          (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.')) {
      return false;
    }
  }
  return true;
}

loom_serve_text_session_t* loom_serve_text_session_select(
    iree_host_size_t count, loom_serve_text_session_t* const* sessions,
    iree_string_view_t name, const loom_serve_text_chat_t* chat) {
  loom_serve_text_session_t* oldest = NULL;
  loom_serve_text_session_t* continuation = NULL;
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_serve_text_session_t* session = sessions[i];
    if (name.size &&
        iree_string_view_equal(
            name, iree_make_cstring_view(session->lifetime.name))) {
      return session;
    }
    if (session->request.consumer.self || session->preparing) {
      continue;
    }
    if (!oldest || session->lifetime.serial < oldest->lifetime.serial) {
      oldest = session;
    }
    if (!name.size && chat && !session->lifetime.name[0] &&
        session->completion.storage && session->completion.reusable &&
        (!continuation || session->completion.transcript.size >
                              continuation->completion.transcript.size) &&
        loom_serve_text_chat_completion_is_prefix(&session->completion, chat)) {
      continuation = session;
    }
  }
  return continuation ? continuation : oldest;
}

bool loom_serve_text_session_has_history(
    const loom_serve_text_session_t* session) {
  return session->mode == LOOM_SERVE_TEXT_MODE_ENCODE
             ? session->lifetime.id != 0 && session->lifetime.position != 0
             : session->completion.reusable;
}

iree_status_t loom_serve_text_session_initialize(
    loom_serve_text_mode_t mode, const iree_tokenizer_t* tokenizer,
    iree_allocator_t host_allocator, loom_serve_text_session_t* out_session) {
  *out_session = (loom_serve_text_session_t){
      .host_allocator = host_allocator,
      .mode = mode,
  };
  iree_string_builder_initialize(host_allocator, &out_session->response);
  loom_serve_text_tool_stream_initialize(host_allocator,
                                         &out_session->tool_stream);
  if (mode == LOOM_SERVE_TEXT_MODE_GENERATE) {
    iree_host_size_t decoder_size = 0;
    IREE_RETURN_IF_ERROR(
        iree_tokenizer_decode_state_calculate_size(tokenizer, &decoder_size));
    IREE_RETURN_IF_ERROR(
        iree_allocator_malloc(host_allocator, decoder_size,
                              (void**)&out_session->decoder_storage.data));
    out_session->decoder_storage.data_length = decoder_size;
    IREE_RETURN_IF_ERROR(
        iree_string_builder_reserve(&out_session->response, 65536));
  }
  return iree_ok_status();
}

void loom_serve_text_session_release_request(
    loom_serve_text_session_t* session) {
  loom_serve_text_tool_stream_reset(&session->tool_stream);
  loom_serve_text_media_request_free(session->request.media);
  loom_serve_text_chat_deinitialize(&session->request.chat);
  loom_serve_text_sequence_deinitialize(&session->request.sequence);
  iree_tokenizer_decode_state_deinitialize(session->decoder);
  session->decoder = NULL;
  iree_vm_buffer_release(session->request.input.storage);
  memset(&session->request, 0, sizeof(session->request));
}

void loom_serve_text_session_deinitialize(loom_serve_text_session_t* session) {
  loom_serve_text_session_release_request(session);
  iree_allocator_free(session->host_allocator, session->decoder_storage.data);
  iree_string_builder_deinitialize(&session->response);
  loom_serve_text_tool_stream_deinitialize(&session->tool_stream);
  loom_serve_text_chat_completion_deinitialize(&session->completion);
  memset(session, 0, sizeof(*session));
}

loom_service_request_snapshot_t loom_serve_text_session_request_snapshot(
    const loom_serve_text_session_t* session) {
  return (loom_service_request_snapshot_t){
      .id = session->request.consumer.self ? session->lifetime.serial : 0,
      .session = session->lifetime.id,
      .phase = "active",
      .arrival_time =
          session->request.start_time - session->request.queue_duration,
      .counters = session->request.counters,
      .prompt = {.total_tokens = session->request.retained_count +
                                 session->request.input.count,
                 .cached_tokens = session->request.retained_count,
                 .processed_tokens = session->request.input.offset}};
}

static loom_serve_text_response_t loom_serve_text_response_metadata(
    const loom_serve_text_session_t* session, iree_string_view_t model_name) {
  return (loom_serve_text_response_t){
      .model_name = model_name,
      .request_id = session->lifetime.serial,
      .created_unix_seconds = session->request.created_unix_seconds,
      .flags = session->request.chat.flags,
      .usage = {.input_tokens = session->request.retained_count +
                                session->request.input.count,
                .cached_tokens = session->request.retained_count,
                .output_tokens = session->request.output_count},
      .timings = {
          .queue_duration = session->request.queue_duration,
          .prompt_duration =
              session->request.completed.first_output_time
                  ? session->request.completed.first_output_time -
                        session->request.start_time
                  : 0,
          .decode_duration =
              session->request.completed.last_output_time
                  ? session->request.completed.last_output_time -
                        session->request.completed.first_output_time
                  : 0,
          .processed_input_tokens =
              session->request.completed.processed_input_tokens,
          .timed_output_tokens = session->request.completed.timed_output_tokens,
          .proposed_draft_tokens =
              session->request.completed.proposed_draft_tokens,
          .accepted_draft_tokens =
              session->request.completed.accepted_draft_tokens,
          .draft_counts_known =
              !session->request.completed.draft_counts_unknown,
      }};
}

iree_status_t loom_serve_text_session_begin(loom_serve_text_session_t* session,
                                            const iree_tokenizer_t* tokenizer,
                                            iree_string_view_t model_name) {
  session->request.created_unix_seconds = loom_runtime_clock_now_unix_seconds();
  iree_string_builder_reset(&session->response);
  loom_serve_text_tool_stream_reset(&session->tool_stream);
  loom_serve_text_chat_completion_deinitialize(&session->completion);
  if (session->mode == LOOM_SERVE_TEXT_MODE_ENCODE) {
    iree_status_t status = session->request.consumer.vtable->begin_sequence(
        session->request.consumer.self,
        iree_make_cstring_view(session->lifetime.name),
        session->request.retained_count);
    if (!iree_status_is_ok(status)) {
      loom_serve_text_session_fail_delivery(session, status);
    }
    return iree_ok_status();
  }
  const iree_tokenizer_decode_flags_t decode_flags =
      session->request.protocol == LOOM_SERVE_TEXT_PROTOCOL_COMPLETION
          ? IREE_TOKENIZER_DECODE_FLAG_NONE
          : IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS;
  IREE_RETURN_IF_ERROR(iree_tokenizer_decode_state_initialize(
      tokenizer, decode_flags, session->decoder_storage, &session->decoder));
  const loom_serve_text_response_t response =
      loom_serve_text_response_metadata(session, model_name);
  iree_status_t status = session->request.consumer.vtable->begin(
      session->request.consumer.self, &response);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_session_fail_delivery(session, status);
  }
  return iree_ok_status();
}

void loom_serve_text_session_fail_delivery(loom_serve_text_session_t* session,
                                           iree_status_t status) {
  loom_service_telemetry_diagnostic_capture(
      status, &session->request.publication.diagnostic);
  iree_status_free(status);
  session->request.publication.pending = false;
  session->request.finish_reason = "error";
  session->request.phase = LOOM_SERVE_TEXT_REQUEST_FINISHING;
}

static iree_status_t loom_serve_text_emit_output(
    loom_serve_text_session_t* session,
    const loom_serve_text_response_t* response,
    loom_serve_text_chat_output_phase_t phase, iree_string_builder_t* scratch,
    iree_allocator_t scratch_allocator) {
  iree_status_t status = iree_ok_status();
  loom_serve_text_chat_output_t output;
  do {
    status = loom_serve_text_chat_output_next(
        &session->request.chat, iree_string_builder_view(&session->response),
        phase, scratch_allocator, &output);
    if (iree_status_is_ok(status) && output.text.size) {
      status = session->request.consumer.vtable->append(
          session->request.consumer.self, response, &output, scratch);
      if (iree_status_is_ok(status)) {
        session->request.publication.pending = true;
      }
    }
  } while (iree_status_is_ok(status) && output.advanced);
  return status;
}

typedef struct loom_serve_text_tool_delta_context_t {
  loom_serve_text_session_t* session;
  const loom_serve_text_response_t* response;
  iree_string_builder_t* scratch;
} loom_serve_text_tool_delta_context_t;

static iree_status_t loom_serve_text_tool_delta_emit(
    void* user_data, iree_host_size_t index, iree_string_view_t id,
    iree_string_view_t name, iree_string_view_t arguments) {
  loom_serve_text_tool_delta_context_t* context = user_data;
  loom_serve_text_session_t* session = context->session;
  const loom_serve_text_tool_delta_t delta = {
      .index = index,
      .id = id,
      .name = name,
      .arguments = arguments,
  };
  IREE_RETURN_IF_ERROR(session->request.consumer.vtable->append_tool_delta(
      session->request.consumer.self, context->response, &delta,
      context->scratch));
  session->request.publication.pending = true;
  return iree_ok_status();
}

// Publishes XML tool-call text withheld from content as incremental deltas
// when the model program imports tools.parse_xml and the consumer supports it.
static iree_status_t loom_serve_text_emit_tool_deltas(
    loom_serve_text_session_t* session,
    const loom_serve_text_response_t* response,
    iree_string_builder_t* scratch) {
  if (!session->request.chat.policy->streams_xml_tools ||
      !session->request.consumer.vtable->append_tool_delta) {
    return iree_ok_status();
  }
  loom_serve_text_tool_delta_context_t context = {
      .session = session,
      .response = response,
      .scratch = scratch,
  };
  return loom_serve_text_tool_stream_update(
      &session->tool_stream, session->request.chat.tool_schemas,
      iree_string_builder_view(&session->response),
      session->request.chat.output.cursor, session->lifetime.serial,
      loom_serve_text_tool_delta_emit, &context);
}

// Every streamed call must be an exact prefix of the authoritative parse;
// clients cannot retract published deltas, so a divergence fails the request.
// At max_tokens truncation, parse_xml omits one unfinished trailing call while
// reporting finish_reason="length".
static iree_status_t loom_serve_text_verify_tool_stream(
    const loom_serve_text_tool_stream_t* stream, iree_host_size_t cursor,
    const loom_serve_text_tool_calls_t* tool_calls, bool truncated) {
  const iree_host_size_t streamed = loom_serve_text_tool_stream_count(stream);
  if (!streamed) {
    return iree_ok_status();
  }
  if (cursor != loom_serve_text_tool_stream_origin(stream)) {
    return iree_make_status(
        IREE_STATUS_INTERNAL,
        "streamed tool-call origin diverged from completion cursor");
  }
  if (!truncated && streamed > tool_calls->count) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "streamed %" PRIhsz
                            " tool calls but final parse returned %" PRIhsz,
                            streamed, tool_calls->count);
  }
  if (truncated && (streamed > tool_calls->count + 1 ||
                    (streamed == tool_calls->count + 1 &&
                     !loom_serve_text_tool_stream_has_open_call(stream)))) {
    return iree_make_status(
        IREE_STATUS_INTERNAL,
        "streamed %" PRIhsz
        " tool calls incompatible with truncated parse count %" PRIhsz,
        streamed, tool_calls->count);
  }
  const iree_host_size_t verified = iree_min(streamed, tool_calls->count);
  for (iree_host_size_t i = 0; i < verified; ++i) {
    const loom_serve_text_tool_call_t call =
        loom_serve_text_tool_calls_at(tool_calls, i);
    if (!iree_string_view_equal(call.name,
                                loom_serve_text_tool_stream_name(stream, i)) ||
        !iree_string_view_starts_with(
            call.arguments, loom_serve_text_tool_stream_arguments(stream, i))) {
      return iree_make_status(
          IREE_STATUS_INTERNAL,
          "streamed tool call %" PRIhsz " diverged from the final parse", i);
    }
  }
  return iree_ok_status();
}

// Flushes any remaining unstreamed argument bytes for calls already opened
// through append_tool_delta before complete() closes the response.
static iree_status_t loom_serve_text_flush_tool_stream_remainders(
    loom_serve_text_session_t* session,
    const loom_serve_text_response_t* response,
    const loom_serve_text_tool_calls_t* tool_calls,
    iree_string_builder_t* scratch) {
  const iree_host_size_t verified =
      iree_min(loom_serve_text_tool_stream_count(&session->tool_stream),
               tool_calls->count);
  for (iree_host_size_t i = 0; i < verified; ++i) {
    const loom_serve_text_tool_call_t call =
        loom_serve_text_tool_calls_at(tool_calls, i);
    const iree_string_view_t published =
        loom_serve_text_tool_stream_arguments(&session->tool_stream, i);
    const iree_string_view_t remainder = iree_string_view_substr(
        call.arguments, published.size, IREE_HOST_SIZE_MAX);
    if (!remainder.size) {
      continue;
    }
    const loom_serve_text_tool_delta_t delta = {
        .index = i,
        .arguments = remainder,
    };
    IREE_RETURN_IF_ERROR(session->request.consumer.vtable->append_tool_delta(
        session->request.consumer.self, response, &delta, scratch));
    session->request.publication.pending = true;
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_text_finalize_decoder(
    loom_serve_text_session_t* session, iree_string_builder_t* output) {
  iree_status_t status = iree_ok_status();
  iree_host_size_t minimum_capacity =
      IREE_TOKENIZER_DECODE_OUTPUT_RECOMMENDED_SIZE;
  bool complete = false;
  while (iree_status_is_ok(status) && !complete) {
    char* text = NULL;
    iree_host_size_t capacity = 0;
    status = iree_string_builder_reserve_for_append(output, minimum_capacity,
                                                    &text, &capacity);
    if (iree_status_is_ok(status)) {
      iree_host_size_t length = 0;
      status = iree_tokenizer_decode_state_finalize(
          session->decoder, iree_make_mutable_string_view(text, capacity),
          &length);
      // Finalize allocates nothing: exhausted output credit retains a tail
      // after this written prefix. Drain it before publishing completion.
      complete = !iree_status_is_resource_exhausted(status);
      if (!complete) {
        iree_status_free(status);
        status = iree_ok_status();
        if (!length) {
          minimum_capacity = capacity + 1;
        }
      }
      if (iree_status_is_ok(status)) {
        iree_string_builder_commit_append(output, length);
      }
    }
  }
  return status;
}

static iree_status_t loom_serve_text_complete_chat(
    loom_serve_text_session_t* session,
    const loom_serve_text_response_t* response, iree_string_builder_t* scratch,
    loom_serve_text_tool_calls_t* tool_calls,
    loom_serve_text_chat_scratch_t* completion_scratch,
    iree_allocator_t scratch_allocator) {
  IREE_RETURN_IF_ERROR(
      loom_serve_text_finalize_decoder(session, &session->response));
  if (iree_any_bit_set(response->flags, LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM)) {
    IREE_RETURN_IF_ERROR(loom_serve_text_emit_output(
        session, response, LOOM_SERVE_TEXT_CHAT_OUTPUT_COMPLETE, scratch,
        scratch_allocator));
  }
  const bool truncated = !loom_serve_text_row_is_eos(session->row);
  loom_serve_text_chat_completion_failure_t completion_failure;
  iree_status_t status = loom_serve_text_chat_complete(
      &session->request.chat, iree_string_builder_view(&session->response),
      truncated, session->lifetime.serial, tool_calls, completion_scratch,
      scratch_allocator, &session->completion, &completion_failure);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_completion_failure_capture(&completion_failure,
                                               &session->request.diagnostic);
    return status;
  }
  const iree_host_size_t tool_count = tool_calls->count;
  if (loom_serve_text_tool_stream_count(&session->tool_stream)) {
    IREE_RETURN_IF_ERROR(loom_serve_text_verify_tool_stream(
        &session->tool_stream, session->request.chat.output.cursor, tool_calls,
        truncated));
    IREE_RETURN_IF_ERROR(loom_serve_text_flush_tool_stream_remainders(
        session, response, tool_calls, scratch));
  }
  session->request.finish_reason = truncated    ? "length"
                                   : tool_count ? "tool_calls"
                                                : "stop";
  const iree_string_view_t finish_reason =
      iree_make_cstring_view(session->request.finish_reason);
  if (iree_any_bit_set(response->flags, LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM)) {
    session->request.publication.pending |= tool_count != 0;
  } else {
    session->request.publication.pending =
        iree_string_builder_size(&session->request.chat.output.content) ||
        iree_string_builder_size(&session->request.chat.output.reasoning) ||
        tool_count;
  }
  IREE_RETURN_IF_ERROR(session->request.consumer.vtable->complete(
      session->request.consumer.self, response,
      &session->request.chat.output.content,
      &session->request.chat.output.reasoning, tool_calls, finish_reason,
      scratch));
  session->request.phase = LOOM_SERVE_TEXT_REQUEST_FINISHING;
  return iree_ok_status();
}

static iree_status_t loom_serve_text_decode_token(
    loom_serve_text_session_t* session, int32_t token,
    iree_string_builder_t* output) {
  iree_host_size_t consumed = 0;
  iree_host_size_t minimum_capacity =
      IREE_TOKENIZER_DECODE_OUTPUT_RECOMMENDED_SIZE;
  iree_status_t status = iree_ok_status();
  while (!consumed && iree_status_is_ok(status)) {
    char* text = NULL;
    iree_host_size_t capacity = 0;
    status = iree_string_builder_reserve_for_append(output, minimum_capacity,
                                                    &text, &capacity);
    iree_host_size_t length = 0;
    if (iree_status_is_ok(status)) {
      status = iree_tokenizer_decode_state_feed(
          session->decoder, iree_tokenizer_make_token_id_list(&token, 1),
          iree_make_mutable_string_view(text, capacity), &consumed, &length);
    }
    if (iree_status_is_ok(status)) {
      iree_string_builder_commit_append(output, length);
      // A complete token spelling may require more than the usual chunk. Grow
      // only when fresh output credit could not make any progress.
      if (!consumed && !length) {
        minimum_capacity = capacity + 1;
      }
    }
  }
  return status;
}

static iree_status_t loom_serve_text_stage_completion_output(
    loom_serve_text_session_t* session,
    const loom_serve_text_response_t* response,
    iree_string_builder_t* scratch) {
  loom_serve_text_chat_t* request = &session->request.chat;
  const iree_string_view_t decoded =
      iree_string_builder_view(&session->response);
  const iree_string_view_t text = iree_string_view_substr(
      decoded, request->output.cursor, IREE_HOST_SIZE_MAX);
  if (!text.size) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_string(&request->output.content, text));
  request->output.cursor = decoded.size;
  if (!iree_any_bit_set(response->flags, LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM)) {
    return iree_ok_status();
  }
  const loom_serve_text_chat_output_t output = {
      .advanced = true,
      .kind = LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT,
      .text = text,
  };
  IREE_RETURN_IF_ERROR(session->request.consumer.vtable->append(
      session->request.consumer.self, response, &output, scratch));
  session->request.publication.pending = true;
  return iree_ok_status();
}

static iree_status_t loom_serve_text_complete_completion(
    loom_serve_text_session_t* session,
    const loom_serve_text_response_t* response, iree_string_builder_t* scratch,
    loom_serve_text_tool_calls_t* tool_calls) {
  IREE_RETURN_IF_ERROR(
      loom_serve_text_finalize_decoder(session, &session->response));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_stage_completion_output(session, response, scratch));
  const bool ignore_eos = iree_any_bit_set(
      response->flags, LOOM_SERVE_TEXT_REQUEST_FLAG_IGNORE_EOS);
  session->request.finish_reason =
      loom_serve_text_row_is_eos(session->row) && !ignore_eos ? "stop"
                                                              : "length";
  loom_serve_text_tool_calls_reset(tool_calls);
  IREE_RETURN_IF_ERROR(session->request.consumer.vtable->complete(
      session->request.consumer.self, response,
      &session->request.chat.output.content,
      &session->request.chat.output.reasoning, tool_calls,
      iree_make_cstring_view(session->request.finish_reason), scratch));
  session->request.publication.pending = true;
  session->request.phase = LOOM_SERVE_TEXT_REQUEST_FINISHING;
  return iree_ok_status();
}

static iree_status_t loom_serve_text_decode_completion_tokens(
    loom_serve_text_session_t* session, iree_string_view_t model_name,
    iree_host_size_t count, const int32_t* tokens,
    iree_string_builder_t* scratch, loom_serve_text_tool_calls_t* tool_calls) {
  const bool physical_eos = loom_serve_text_row_is_eos(session->row);
  const bool ignore_eos = iree_any_bit_set(
      session->request.chat.flags, LOOM_SERVE_TEXT_REQUEST_FLAG_IGNORE_EOS);
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    ++session->request.output_count;
    // The final selected token of an EOS epoch remains part of usage and model
    // history but never exposes its tokenizer spelling on the raw wire.
    if (!(physical_eos && i + 1 == count)) {
      status =
          loom_serve_text_decode_token(session, tokens[i], &session->response);
    }
  }
  if (!iree_status_is_ok(status)) {
    return status;
  }
  const bool complete =
      session->request.output_count == session->request.chat.max_tokens ||
      (physical_eos && !ignore_eos);
  const loom_serve_text_response_t response =
      loom_serve_text_response_metadata(session, model_name);
  if (complete) {
    return loom_serve_text_complete_completion(session, &response, scratch,
                                               tool_calls);
  }
  return loom_serve_text_stage_completion_output(session, &response, scratch);
}

static iree_status_t loom_serve_text_decode_chat_tokens(
    loom_serve_text_session_t* session, iree_string_view_t model_name,
    iree_host_size_t count, const int32_t* tokens,
    iree_string_builder_t* scratch, loom_serve_text_tool_calls_t* tool_calls,
    loom_serve_text_chat_scratch_t* completion_scratch,
    iree_allocator_t scratch_allocator) {
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    ++session->request.output_count;
    status =
        loom_serve_text_decode_token(session, tokens[i], &session->response);
  }
  if (iree_status_is_ok(status)) {
    const loom_serve_text_response_t response =
        loom_serve_text_response_metadata(session, model_name);
    const bool complete =
        loom_serve_text_row_is_eos(session->row) ||
        session->request.output_count == session->request.chat.max_tokens;
    if (complete) {
      status =
          loom_serve_text_complete_chat(session, &response, scratch, tool_calls,
                                        completion_scratch, scratch_allocator);
    } else if (iree_any_bit_set(response.flags,
                                LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM)) {
      status = loom_serve_text_emit_output(
          session, &response, LOOM_SERVE_TEXT_CHAT_OUTPUT_STREAMING, scratch,
          scratch_allocator);
      if (iree_status_is_ok(status)) {
        status = loom_serve_text_emit_tool_deltas(session, &response, scratch);
      }
    }
  }
  return status;
}

static iree_status_t loom_serve_text_session_decode_tokens(
    loom_serve_text_session_t* session, iree_string_view_t model_name,
    iree_host_size_t count, const int32_t* tokens,
    iree_string_builder_t* scratch, loom_serve_text_tool_calls_t* tool_calls,
    loom_serve_text_chat_scratch_t* completion_scratch,
    iree_allocator_t scratch_allocator) {
  if (!session->request.output_count) {
    session->request.first_token_time = iree_time_now();
  }
  return session->request.protocol == LOOM_SERVE_TEXT_PROTOCOL_COMPLETION
             ? loom_serve_text_decode_completion_tokens(
                   session, model_name, count, tokens, scratch, tool_calls)
             : loom_serve_text_decode_chat_tokens(
                   session, model_name, count, tokens, scratch, tool_calls,
                   completion_scratch, scratch_allocator);
}

void loom_serve_text_session_append_tokens(
    loom_serve_text_session_t* session, iree_string_view_t model_name,
    iree_host_size_t count, const int32_t* tokens,
    iree_string_builder_t* scratch, loom_serve_text_tool_calls_t* tool_calls,
    loom_serve_text_chat_scratch_t* completion_scratch,
    iree_allocator_t scratch_allocator) {
  iree_status_t status = loom_serve_text_session_decode_tokens(
      session, model_name, count, tokens, scratch, tool_calls,
      completion_scratch, scratch_allocator);
  if (!iree_status_is_ok(status)) {
    // Device work completed, but translation cannot establish client history.
    // The consumer discards the partial stage and preserves the terminal error.
    loom_serve_text_chat_completion_deinitialize(&session->completion);
    if (!session->request.diagnostic.code) {
      loom_service_telemetry_diagnostic_capture(status,
                                                &session->request.diagnostic);
    }
    session->request.publication.pending = false;
    status = session->request.consumer.vtable->fail(
        session->request.consumer.self, session->request.chat.flags, status);
    session->request.finish_reason = "error";
    session->request.phase = LOOM_SERVE_TEXT_REQUEST_FINISHING;
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_text_session_fail_delivery(session, status);
  }
}
