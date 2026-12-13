// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/input.h"

#include <string.h>

static iree_vm_buffer_t* loom_serve_text_input_history(
    const loom_serve_text_chat_t* chat, loom_serve_text_input_prefix_t prefix) {
  return prefix.completion && prefix.completion->reusable &&
                 loom_serve_text_chat_completion_is_prefix(prefix.completion,
                                                           chat)
             ? prefix.completion->storage
             : NULL;
}

void loom_serve_text_input_deinitialize(loom_serve_text_input_t* input,
                                        iree_allocator_t host_allocator) {
  iree_allocator_free(host_allocator, input->media_spans);
  iree_vm_buffer_release(input->token_storage);
  iree_vm_buffer_release(input->history);
  memset(input, 0, sizeof(*input));
}

bool loom_serve_text_input_is_current(const loom_serve_text_input_t* input,
                                      const loom_serve_text_chat_t* chat,
                                      loom_serve_text_input_prefix_t prefix) {
  return input->token_storage &&
         input->history == loom_serve_text_input_history(chat, prefix);
}

iree_status_t loom_serve_text_input_prepare(
    const loom_serve_text_chat_t* chat, loom_serve_text_input_prefix_t prefix,
    bool require_prefix, iree_host_size_t context_capacity,
    loom_serve_text_input_t* input, iree_allocator_t host_allocator) {
  iree_vm_buffer_t* history = loom_serve_text_input_history(chat, prefix);
  const bool retained = history != NULL;
  if (require_prefix && !retained) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "request history does not extend the named checkpoint");
  }
  if (input->token_storage && input->history == history) {
    return iree_ok_status();
  }
  const iree_host_size_t retained_count = retained ? prefix.position : 0;
  const iree_host_size_t prefix_count = retained ? 1 : 0;
  iree_host_size_t count = 0;
  iree_vm_buffer_t* tokens = NULL;
  loom_serve_text_media_span_t* media_spans = NULL;
  iree_host_size_t media_span_count = 0;
  const iree_host_size_t prompt_offset =
      retained ? prefix.completion->transcript.size : 0;
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_prepare_input(
      chat, prompt_offset, LOOM_SERVE_TEXT_CHAT_INPUT_RENDERED,
      retained ? prefix.boundary : LOOM_SERVE_TEXT_CHAT_BOUNDARY_FRESH,
      context_capacity - prefix_count, prefix_count, host_allocator, &tokens,
      &count, &media_spans, &media_span_count));
  count += prefix_count;
  const iree_host_size_t prompt_count = retained_count + count;
  // The final selected output token does not need a stored KV position.
  const iree_host_size_t available =
      prompt_count > context_capacity
          ? 0
          : context_capacity - iree_max(prompt_count, 1) + 1;
  const iree_host_size_t max_tokens =
      iree_any_bit_set(chat->flags,
                       LOOM_SERVE_TEXT_REQUEST_FLAG_EXPLICIT_MAX_TOKENS)
          ? chat->max_tokens
          : iree_min(chat->max_tokens, available);
  if (!available || max_tokens > available) {
    iree_vm_buffer_release(tokens);
    iree_allocator_free(host_allocator, media_spans);
    if (!available) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "%zu input tokens exceed the available context "
                              "size of %zu tokens; compact history or shorten "
                              "the prompt",
                              prompt_count, context_capacity);
    }
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "request exceeds the available context size of %zu tokens: %zu input "
        "tokens and max_tokens=%zu require %" PRIu64
        " stored tokens; compact history "
        "or lower max_tokens",
        context_capacity, prompt_count, max_tokens,
        (uint64_t)prompt_count + max_tokens - 1);
  }
  if (retained) {
    ((int32_t*)iree_vm_buffer_data(tokens))[0] = prefix.token;
  }
  iree_host_size_t history_count = 0;
  if (!retained && chat->history_end &&
      chat->history_end < iree_string_builder_size(&chat->prompt)) {
    iree_vm_buffer_t* tail_tokens = NULL;
    iree_host_size_t tail_count = 0;
    loom_serve_text_media_span_t* tail_media_spans = NULL;
    iree_host_size_t tail_media_span_count = 0;
    iree_status_t tail_status = loom_serve_text_chat_prepare_input(
        chat, chat->history_end, LOOM_SERVE_TEXT_CHAT_INPUT_RENDERED,
        LOOM_SERVE_TEXT_CHAT_BOUNDARY_FRESH, count, 0, host_allocator,
        &tail_tokens, &tail_count, &tail_media_spans, &tail_media_span_count);
    if (iree_status_is_ok(tail_status) && tail_tokens &&
        !tail_media_span_count && tail_count && tail_count < count) {
      const iree_host_size_t candidate = count - tail_count;
      const int32_t* all = iree_vm_buffer_const_data(tokens);
      const int32_t* tail = iree_vm_buffer_const_data(tail_tokens);
      bool spans_precede = true;
      for (iree_host_size_t i = 0; i < media_span_count; ++i) {
        if ((iree_host_size_t)media_spans[i].input_offset +
                media_spans[i].input_count >
            candidate) {
          spans_precede = false;
          break;
        }
      }
      if (spans_precede &&
          !memcmp(all + candidate, tail, tail_count * sizeof(*tail))) {
        history_count = candidate;
      }
    } else {
      iree_status_ignore(tail_status);
    }
    iree_allocator_free(host_allocator, tail_media_spans);
    iree_vm_buffer_release(tail_tokens);
  }
  iree_vm_buffer_retain(history);
  loom_serve_text_input_deinitialize(input, host_allocator);
  *input =
      (loom_serve_text_input_t){.token_storage = tokens,
                                .tokens = iree_vm_buffer_const_data(tokens),
                                .count = count,
                                .history_count = history_count,
                                .media_spans = media_spans,
                                .media_span_count = media_span_count,
                                .history = history,
                                .retained_count = retained_count,
                                .max_tokens = max_tokens};
  return iree_ok_status();
}
