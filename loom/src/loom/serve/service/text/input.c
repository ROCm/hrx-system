// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/input.h"

#include <string.h>

void loom_serve_text_input_deinitialize(loom_serve_text_input_t* input,
                                        iree_allocator_t host_allocator) {
  iree_allocator_free(host_allocator, input->media_spans);
  iree_vm_buffer_release(input->token_storage);
  memset(input, 0, sizeof(*input));
}

iree_host_size_t loom_serve_text_input_match(
    const loom_serve_text_input_t* input, const loom_serve_text_chat_t* chat,
    const loom_serve_text_chat_completion_t* completion) {
  if (!completion || !completion->consumed_tokens) {
    return 0;
  }
  const iree_host_size_t length =
      iree_vm_buffer_length(completion->consumed_tokens);
  const iree_host_size_t position = length / sizeof(*input->tokens);
  if (position >= input->count ||
      !loom_serve_text_chat_media_identity_matches_input(&completion->media,
                                                         chat, position) ||
      memcmp(iree_vm_buffer_const_data(completion->consumed_tokens),
             input->tokens, length)) {
    return 0;
  }
  return position;
}

iree_status_t loom_serve_text_input_prepare(
    loom_serve_text_chat_t* chat,
    const loom_serve_text_input_prefix_t* checkpoint,
    iree_host_size_t context_capacity, loom_serve_text_input_t* input,
    iree_allocator_t host_allocator, bool* out_explained) {
  if (checkpoint && (!checkpoint->completion->reusable ||
                     !loom_serve_text_chat_completion_is_prefix(
                         checkpoint->completion, chat))) {
    *out_explained = true;
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "request history does not extend the named checkpoint");
  }
  const iree_host_size_t retained_count = checkpoint ? checkpoint->position : 0;
  const iree_host_size_t prefix_count = checkpoint ? 1 : 0;
  iree_host_size_t count = 0;
  iree_vm_buffer_t* tokens = NULL;
  loom_serve_text_media_span_t* media_spans = NULL;
  iree_host_size_t media_span_count = 0;
  const iree_host_size_t prompt_offset =
      checkpoint ? checkpoint->completion->transcript.size : 0;
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_prepare_input(
      chat, prompt_offset, LOOM_SERVE_TEXT_CHAT_INPUT_RENDERED,
      checkpoint ? checkpoint->boundary : LOOM_SERVE_TEXT_CHAT_BOUNDARY_FRESH,
      context_capacity - prefix_count, prefix_count, host_allocator, &tokens,
      &count, &media_spans, &media_span_count, out_explained));
  count += prefix_count;
  const iree_host_size_t prompt_count = retained_count + count;
  // The first prediction needs an input to run. The final prediction does
  // not need a stored KV position.
  const iree_host_size_t available =
      prompt_count && prompt_count <= context_capacity
          ? context_capacity - prompt_count + 1
          : 0;
  const iree_host_size_t max_tokens =
      iree_any_bit_set(chat->flags,
                       LOOM_SERVE_TEXT_REQUEST_FLAG_EXPLICIT_MAX_TOKENS)
          ? chat->max_tokens
          : iree_min(chat->max_tokens, available);
  if (!available || max_tokens > available) {
    *out_explained = true;
    iree_vm_buffer_release(tokens);
    iree_allocator_free(host_allocator, media_spans);
    if (!prompt_count) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "generation requires at least one input token "
                              "after model input preparation");
    }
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
  if (checkpoint) {
    ((int32_t*)iree_vm_buffer_data(tokens))[0] = checkpoint->token;
    // Only the suffix went through prepare_input. Inherit the positions of
    // projected features already present in the pinned model state.
    const loom_serve_text_chat_media_identity_t* media =
        &checkpoint->completion->media;
    if (media->count) {
      const loom_serve_text_media_projection_identity_t* saved =
          iree_vm_buffer_const_data(media->storage);
      for (iree_host_size_t i = 0; i < media->count; ++i) {
        chat->projections.values[i].identity.position = saved[i].position;
      }
    }
  }
  for (iree_host_size_t i = 0; i < media_span_count; ++i) {
    const loom_serve_text_media_span_t* span = &media_spans[i];
    chat->projections.values[span->projection_index].identity.position =
        (uint32_t)(retained_count + span->input_offset);
  }
  loom_serve_text_input_deinitialize(input, host_allocator);
  *input =
      (loom_serve_text_input_t){.token_storage = tokens,
                                .tokens = iree_vm_buffer_const_data(tokens),
                                .count = count,
                                .media_spans = media_spans,
                                .media_span_count = media_span_count,
                                .retained_count = retained_count,
                                .max_tokens = max_tokens};
  return iree_ok_status();
}
