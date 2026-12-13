// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_INPUT_H_
#define LOOM_SERVE_SERVICE_TEXT_INPUT_H_

#include "loom/serve/service/text/chat.h"

#ifdef __cplusplus
extern "C" {
#endif

// Borrowed completed frontier, stable during one exclusive preparation call.
// Its immutable transcript and media identity describe the exact completed
// history independently of the row or cache entry holding native state.
typedef struct loom_serve_text_input_prefix_t {
  // Canonical transcript; null means no retained continuation is available.
  const loom_serve_text_chat_completion_t* completion;
  // Consumed native positions preceding the selected but unconsumed token.
  iree_host_size_t position;
  // Exact selected token, never reconstructed from rendered text.
  int32_t token;
  // Source framing for the text appended after this completed history.
  loom_serve_text_chat_boundary_t boundary;
} loom_serve_text_input_prefix_t;

// Compact host input owned independently of device rows or reservations.
// A parked input retains host history identity, not native cache ownership.
typedef struct loom_serve_text_input_t {
  // Owned immutable token storage, null until successfully prepared.
  iree_vm_buffer_t* token_storage;
  // Borrowed aligned IDs in token_storage, valid until its final release.
  const int32_t* tokens;
  // Number of token IDs in tokens.
  iree_host_size_t count;
  // Exact full-prompt token prefix preceding chat_end for full replay, or zero.
  iree_host_size_t history_count;
  // Owned checked media spans in source token order.
  loom_serve_text_media_span_t* media_spans;
  // Number of populated media spans.
  iree_host_size_t media_span_count;
  // Owned immutable history identity; null for full replay.
  iree_vm_buffer_t* history;
  // Consumed native positions preceding tokens.
  iree_host_size_t retained_count;
  // Output budget for this exact history, shared by reservation and decoding.
  iree_host_size_t max_tokens;
} loom_serve_text_input_t;

// Releases compact tokens, media spans and the host history reference; accepts
// zero state.
void loom_serve_text_input_deinitialize(loom_serve_text_input_t* input,
                                        iree_allocator_t host_allocator);

// Tests whether preparation still names the available immutable frontier.
// The chat and optional required-prefix check were validated by prepare.
bool loom_serve_text_input_is_current(const loom_serve_text_input_t* input,
                                      const loom_serve_text_chat_t* chat,
                                      loom_serve_text_input_prefix_t prefix);

// Prepares once per actual history identity. Capacity retries with the same
// history reuse tokens; eviction prepares full replay instead of using stale
// suffix tokens. Required prefixes reject mismatching canonical histories or
// ordered media semantics.
// Input remains unchanged on failure; new storage uses host_allocator.
iree_status_t loom_serve_text_input_prepare(
    const loom_serve_text_chat_t* chat, loom_serve_text_input_prefix_t prefix,
    bool require_prefix, iree_host_size_t context_capacity,
    loom_serve_text_input_t* input, iree_allocator_t host_allocator);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_INPUT_H_
