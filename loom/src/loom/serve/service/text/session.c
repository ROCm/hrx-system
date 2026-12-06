// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/session.h"

#include <string.h>

#include "loom/runtime/host/clock.h"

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
    iree_string_view_t name) {
  loom_serve_text_session_t* oldest = NULL;
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_serve_text_session_t* session = sessions[i];
    if (name.size &&
        iree_string_view_equal(
            name, iree_make_cstring_view(session->lifetime.name))) {
      return session;
    }
    if (session->request.sink || session->preparing) {
      continue;
    }
    if (!oldest || session->lifetime.serial < oldest->lifetime.serial) {
      oldest = session;
    }
  }
  return oldest;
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
  if (mode == LOOM_SERVE_TEXT_MODE_GENERATE) {
    IREE_RETURN_IF_ERROR(loom_serve_text_decoder_initialize(
        tokenizer, host_allocator, &out_session->decoder));
    IREE_RETURN_IF_ERROR(
        iree_string_builder_reserve(&out_session->response, 65536));
  }
  return iree_ok_status();
}

void loom_serve_text_session_release_request(
    loom_serve_text_session_t* session, bool published,
    const iree_status_t model_failure) {
  loom_serve_text_sink_t* sink = session->request.sink;
  iree_status_t work_status = session->request.failure;
  iree_status_t delivery_status = session->request.publication.failure;
  loom_serve_text_media_request_free(session->request.media);
  loom_serve_text_decoder_end(&session->decoder);
  loom_serve_text_chat_deinitialize(&session->request.chat);
  loom_serve_text_sequence_deinitialize(&session->request.sequence);
  iree_allocator_free(session->host_allocator, session->request.output_tokens);
  iree_vm_buffer_release(session->request.input.checkpoint_tokens);
  iree_vm_buffer_release(session->request.input.storage);
  memset(&session->request, 0, sizeof(session->request));
  loom_serve_text_sink_end(sink, published, work_status, delivery_status,
                           model_failure);
}

void loom_serve_text_session_deinitialize(loom_serve_text_session_t* session) {
  loom_serve_text_decoder_deinitialize(&session->decoder,
                                       session->host_allocator);
  iree_string_builder_deinitialize(&session->response);
  loom_serve_text_chat_completion_deinitialize(&session->completion);
  memset(session, 0, sizeof(*session));
}

loom_service_request_snapshot_t loom_serve_text_session_request_snapshot(
    const loom_serve_text_session_t* session) {
  return (loom_service_request_snapshot_t){
      .id = session->request.sink ? session->lifetime.serial : 0,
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
                                            iree_string_view_t model_name) {
  session->request.created_unix_seconds = loom_runtime_clock_now_unix_seconds();
  iree_string_builder_reset(&session->response);
  loom_serve_text_chat_completion_deinitialize(&session->completion);
  if (session->mode == LOOM_SERVE_TEXT_MODE_ENCODE) {
    iree_status_t status = loom_serve_text_sink_begin_sequence(
        session->request.sink, iree_make_cstring_view(session->lifetime.name),
        session->request.retained_count);
    if (!iree_status_is_ok(status)) {
      loom_serve_text_session_fail_delivery(session, status);
    }
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_decoder_begin(
      &session->decoder,
      session->request.protocol == LOOM_SERVE_TEXT_PROTOCOL_COMPLETION
          ? NULL
          : &session->request.chat));
  const loom_serve_text_response_t response =
      loom_serve_text_response_metadata(session, model_name);
  iree_status_t status =
      loom_serve_text_sink_begin(session->request.sink, &response);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_session_fail_delivery(session, status);
  }
  return iree_ok_status();
}

static void loom_serve_text_session_interrupt(
    loom_serve_text_session_t* session) {
  session->request.finish_reason = "error";
  if (session->request.phase != LOOM_SERVE_TEXT_REQUEST_COMPLETED) {
    session->request.phase = LOOM_SERVE_TEXT_REQUEST_INTERRUPTED;
  }
}

void loom_serve_text_session_fail_delivery(loom_serve_text_session_t* session,
                                           iree_status_t status) {
  session->request.publication.failure =
      iree_status_join(session->request.publication.failure, status);
  session->request.publication.stage = LOOM_SERVE_TEXT_OUTPUT_DISCARD;
  loom_serve_text_session_interrupt(session);
}

// The CPU loan can replace a partial stage before the owner publishes it.
// A failure of the replacement belongs to delivery in either case.
static void loom_serve_text_replace_output(loom_serve_text_session_t* session,
                                           iree_status_code_t code,
                                           iree_string_view_t explanation) {
  loom_serve_text_chat_completion_deinitialize(&session->completion);
  loom_serve_text_session_interrupt(session);
  session->request.publication.stage = LOOM_SERVE_TEXT_OUTPUT_CONTROL;
  iree_status_t status = loom_serve_text_sink_stage_error(session->request.sink,
                                                          code, explanation);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_session_fail_delivery(session, status);
  }
}

static void loom_serve_text_encoding_failed(loom_serve_text_session_t* session,
                                            iree_status_t status) {
  session->request.publication.failure = status;
  loom_serve_text_replace_output(
      session, iree_status_code(session->request.publication.failure),
      IREE_SV("response encoding failed"));
}

// Source errors propagate through translation. Consumer errors settle the
// stage here and interrupt translation of any remaining spans.
static bool loom_serve_text_stage_span(
    loom_serve_text_session_t* session,
    const loom_serve_text_response_t* response,
    const loom_serve_text_chat_output_t* output,
    iree_string_builder_t* scratch) {
  iree_status_t status = loom_serve_text_sink_append(session->request.sink,
                                                     response, output, scratch);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_encoding_failed(session, status);
    return false;
  }
  session->request.publication.stage = LOOM_SERVE_TEXT_OUTPUT_CONTENT;
  return true;
}

static iree_status_t loom_serve_text_emit_output(
    loom_serve_text_session_t* session,
    const loom_serve_text_response_t* response,
    loom_serve_text_chat_output_phase_t phase, bool publish,
    bool feed_transition_content, iree_string_builder_t* scratch,
    iree_allocator_t scratch_allocator) {
  iree_status_t status = iree_ok_status();
  loom_serve_text_chat_output_t output;
  do {
    const loom_serve_text_constrained_mode_t mode_before =
        session->request.chat.constrained.mode;
    status = loom_serve_text_chat_output_next(
        &session->request.chat, iree_string_builder_view(&session->response),
        phase, scratch_allocator, &output);
    if (iree_status_is_ok(status) && session->request.chat.grammar &&
        !loom_serve_text_grammar_entered_tool_call(
            session->request.chat.grammar)) {
      if (mode_before == LOOM_SERVE_TEXT_CONSTRAINED_CONTENT &&
          ((output.text.size &&
            output.kind != LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT) ||
           session->request.chat.constrained.mode !=
               LOOM_SERVE_TEXT_CONSTRAINED_CONTENT)) {
        return iree_make_status(
            IREE_STATUS_INTERNAL,
            "constrained output transitioned out of content channel");
      }
      if (feed_transition_content &&
          session->request.chat.constrained.mode ==
              LOOM_SERVE_TEXT_CONSTRAINED_CONTENT &&
          output.kind == LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT &&
          output.text.size > 0) {
        status = loom_serve_text_grammar_advance_bytes(
            session->request.chat.grammar, output.text, false);
        if (iree_status_is_ok(status) &&
            loom_serve_text_grammar_entered_tool_call(
                session->request.chat.grammar)) {
          session->request.chat.constrained.mode =
              LOOM_SERVE_TEXT_CONSTRAINED_UNMASKED;
        }
      }
    }
    if (iree_status_is_ok(status) && output.text.size && publish) {
      if (!loom_serve_text_stage_span(session, response, &output, scratch)) {
        break;
      }
    }
  } while (iree_status_is_ok(status) && output.advanced);
  return status;
}

// Freeze the IDs represented by the completed row. Automatic hits already
// have a full input buffer. Only an explicit fork has a separate prefix.
// The final prediction is still pending and belongs to the native endpoint.
static iree_status_t loom_serve_text_session_save_tokens(
    loom_serve_text_session_t* session) {
  const iree_vm_buffer_t* checkpoint = session->request.input.checkpoint_tokens;
  iree_vm_buffer_t* input = session->request.input.storage;
  const iree_host_size_t generated = session->request.output_count - 1;
  const iree_host_size_t position = session->request.retained_count +
                                    session->request.input.count + generated;
  IREE_ASSERT(position == loom_serve_text_row_position(session->row));
  if (!checkpoint && !generated) {
    iree_vm_buffer_retain(input);
    session->completion.consumed_tokens = input;
    return iree_ok_status();
  }
  iree_host_size_t length = 0;
  if (!iree_host_size_checked_mul(position, sizeof(int32_t), &length)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "consumed chat IDs exceed host address space");
  }
  IREE_RETURN_IF_ERROR(iree_vm_buffer_create(
      length, iree_alignof(int32_t), session->host_allocator,
      &session->completion.consumed_tokens));
  uint8_t* bytes = iree_vm_buffer_data(session->completion.consumed_tokens);
  if (checkpoint) {
    memcpy(bytes, iree_vm_buffer_const_data(checkpoint),
           iree_vm_buffer_length(checkpoint));
    bytes += iree_vm_buffer_length(checkpoint);
  }
  memcpy(bytes, iree_vm_buffer_const_data(input), iree_vm_buffer_length(input));
  if (generated) {
    memcpy(bytes + iree_vm_buffer_length(input), session->request.output_tokens,
           generated * sizeof(int32_t));
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_text_complete_chat(
    loom_serve_text_session_t* session,
    const loom_serve_text_response_t* response,
    loom_serve_text_tool_calls_t* tool_calls,
    loom_serve_text_chat_scratch_t* completion_scratch,
    iree_allocator_t scratch_allocator) {
  const bool truncated = !loom_serve_text_row_is_eos(session->row);
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_complete(
      &session->request.chat, iree_string_builder_view(&session->response),
      truncated, session->lifetime.serial, tool_calls, completion_scratch,
      scratch_allocator, &session->completion,
      &session->request.completion_failure));
  if (session->completion.reusable) {
    IREE_RETURN_IF_ERROR(loom_serve_text_session_save_tokens(session));
  }
  if (!truncated && session->request.chat.grammar) {
    const bool entered_tool = loom_serve_text_grammar_entered_tool_call(
        session->request.chat.grammar);
    if (entered_tool) {
      if (tool_calls->count == 0) {
        return iree_make_status(
            IREE_STATUS_INTERNAL,
            "constrained tool-call output produced zero parsed tool calls");
      }
    } else if (tool_calls->count != 0 ||
               (!session->request.chat.policy->has_constrained_state &&
                iree_string_builder_size(
                    &session->request.chat.output.reasoning) != 0) ||
               !loom_serve_text_grammar_allows_eos(
                   session->request.chat.grammar) ||
               !loom_serve_text_grammar_matches_content(
                   session->request.chat.grammar,
                   iree_string_builder_view(
                       &session->request.chat.output.content))) {
      return iree_make_status(
          IREE_STATUS_INTERNAL,
          "constrained output diverged from grammar-accepted content stream");
    }
  }
  const iree_host_size_t tool_count = tool_calls->count;
  session->request.finish_reason = truncated    ? "length"
                                   : tool_count ? "tool_calls"
                                                : "stop";
  if (tool_count ||
      (!iree_any_bit_set(response->flags,
                         LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM) &&
       (iree_string_builder_size(&session->request.chat.output.content) ||
        iree_string_builder_size(&session->request.chat.output.reasoning)))) {
    session->request.publication.stage = LOOM_SERVE_TEXT_OUTPUT_CONTENT;
  }
  return iree_ok_status();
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
  loom_serve_text_stage_span(session, response, &output, scratch);
  return iree_ok_status();
}

// Preserve the original input IDs independently of filtering and framing.
static iree_status_t loom_serve_text_session_record_tokens(
    loom_serve_text_session_t* session, iree_host_size_t count,
    const int32_t* tokens, bool complete) {
  // A verifier can publish several accepted predictions together. Every
  // selected ID except the last one at completion becomes a model input.
  const iree_host_size_t start = session->request.output_count - count;
  const iree_host_size_t end =
      session->request.output_count - (complete ? 1 : 0);
  if (end > session->request.output_capacity) {
    IREE_RETURN_IF_ERROR(
        iree_allocator_grow_array(session->host_allocator, end, sizeof(*tokens),
                                  &session->request.output_capacity,
                                  (void**)&session->request.output_tokens));
  }
  if (end > start) {
    memcpy(session->request.output_tokens + start, tokens,
           (end - start) * sizeof(*tokens));
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_text_session_decode_tokens(
    loom_serve_text_session_t* session, iree_string_view_t model_name,
    iree_host_size_t count, const int32_t* tokens,
    iree_string_builder_t* scratch, loom_serve_text_tool_calls_t* tool_calls,
    loom_serve_text_chat_scratch_t* completion_scratch,
    iree_allocator_t scratch_allocator) {
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (tokens[i] < 0) {
      if (session->request.chat.grammar) {
        char state_buf[128] = {0};
        loom_serve_text_grammar_format_state(session->request.chat.grammar,
                                             state_buf, sizeof(state_buf));
        return iree_make_status(
            IREE_STATUS_INTERNAL,
            "row published negative token id %d (empty constrained mask%s%s)",
            tokens[i], state_buf[0] ? ": " : "", state_buf);
      }
      return iree_make_status(IREE_STATUS_INTERNAL,
                              "row published negative token id %d", tokens[i]);
    }
  }
  if (!session->request.output_count) {
    session->request.first_token_time = iree_time_now();
  }
  const bool raw =
      session->request.protocol == LOOM_SERVE_TEXT_PROTOCOL_COMPLETION;
  loom_serve_text_chat_t* chat = &session->request.chat;
  const bool physical_eos = loom_serve_text_row_is_eos(session->row);
  // The model declares its stop token independently of the tokenizer's
  // special bit. Count the terminal prediction, but never decode it. A
  // length-limited final prediction still contributes its text or control.
  session->request.output_count += count;
  const iree_host_size_t body_count = physical_eos ? count - 1 : count;
  IREE_RETURN_IF_ERROR(loom_serve_text_decoder_append(
      &session->decoder, body_count, tokens, &session->response));
  bool did_advance_grammar = false;
  if (!raw && chat->grammar) {
    if (chat->constrained.mode == LOOM_SERVE_TEXT_CONSTRAINED_CONTENT) {
      for (iree_host_size_t i = 0; i < count; ++i) {
        IREE_RETURN_IF_ERROR(
            loom_serve_text_grammar_advance_token(chat->grammar, tokens[i]));
        did_advance_grammar = true;
        if (loom_serve_text_grammar_entered_tool_call(chat->grammar)) {
          chat->constrained.mode = LOOM_SERVE_TEXT_CONSTRAINED_UNMASKED;
          break;
        }
      }
    } else if (physical_eos && chat->constrained.mode ==
                                   LOOM_SERVE_TEXT_CONSTRAINED_REASONING) {
      return iree_make_status(
          IREE_STATUS_INTERNAL,
          "constrained reasoning output emitted EOS before closing delimiter");
    }
    for (iree_host_size_t i = 0; i < count; ++i) {
      loom_serve_text_grammar_note_emitted_token(chat->grammar);
    }
  }

  const bool ignore_eos =
      raw &&
      iree_any_bit_set(chat->flags, LOOM_SERVE_TEXT_REQUEST_FLAG_IGNORE_EOS);
  const bool complete = (physical_eos && !ignore_eos) ||
                        session->request.output_count == chat->max_tokens;
  const loom_serve_text_response_t response =
      loom_serve_text_response_metadata(session, model_name);
  if (!raw) {
    IREE_RETURN_IF_ERROR(loom_serve_text_session_record_tokens(
        session, count, tokens, complete));
  }
  if (complete) {
    IREE_RETURN_IF_ERROR(loom_serve_text_decoder_finalize(&session->decoder,
                                                          &session->response));
  }
  if (raw) {
    IREE_RETURN_IF_ERROR(
        loom_serve_text_stage_completion_output(session, &response, scratch));
  } else {
    const bool streaming =
        iree_any_bit_set(response.flags, LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM);
    if (complete) {
      if (streaming) {
        IREE_RETURN_IF_ERROR(loom_serve_text_emit_output(
            session, &response, LOOM_SERVE_TEXT_CHAT_OUTPUT_COMPLETE,
            /*publish=*/true, /*feed_transition_content=*/false, scratch,
            scratch_allocator));
      }
    } else if (streaming || chat->grammar != NULL) {
      IREE_RETURN_IF_ERROR(loom_serve_text_emit_output(
          session, &response, LOOM_SERVE_TEXT_CHAT_OUTPUT_STREAMING,
          /*publish=*/streaming,
          /*feed_transition_content=*/!did_advance_grammar, scratch,
          scratch_allocator));
    }
  }
  if (!complete ||
      session->request.phase == LOOM_SERVE_TEXT_REQUEST_INTERRUPTED) {
    return iree_ok_status();
  }

  if (raw) {
    session->request.finish_reason =
        physical_eos && !ignore_eos ? "stop" : "length";
    session->request.publication.stage = LOOM_SERVE_TEXT_OUTPUT_CONTENT;
    loom_serve_text_tool_calls_reset(tool_calls);
  } else {
    IREE_RETURN_IF_ERROR(loom_serve_text_complete_chat(
        session, &response, tool_calls, completion_scratch, scratch_allocator));
  }
  session->request.phase = LOOM_SERVE_TEXT_REQUEST_COMPLETED;
  iree_status_t status = loom_serve_text_sink_complete(
      session->request.sink, &response, &chat->output.content,
      &chat->output.reasoning, tool_calls,
      iree_make_cstring_view(session->request.finish_reason), scratch);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_encoding_failed(session, status);
  }
  return iree_ok_status();
}

void loom_serve_text_session_fail(loom_serve_text_session_t* session,
                                  iree_status_t status) {
  session->request.failure = iree_status_join(session->request.failure, status);
  const iree_string_view_t explanation =
      session->request.completion_failure.has_explanation
          ? iree_status_message(session->request.failure)
          : IREE_SV("response translation failed");
  loom_serve_text_replace_output(
      session, iree_status_code(session->request.failure), explanation);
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
    loom_serve_text_session_fail(session, status);
  }
}
