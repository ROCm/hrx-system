// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_COMPLETION_H_
#define LOOM_SERVE_SERVICE_TEXT_COMPLETION_H_

#include "loom/serve/service/text/chat.h"
#include "loom/serve/service/text/response.h"

#ifdef __cplusplus
extern "C" {
#endif

// Validates a raw Completions request and prepares its exact decoded prompt.
// The source still receives the complete body for model-specific execution
// options. Only string prompts are accepted; no chat or generation template is
// added. The caller may release its read-only body after this call. On error
// |out_explained| indicates whether the primary message describes the input.
iree_status_t loom_serve_text_completion_initialize(
    const loom_serve_text_chat_policy_t* policy, iree_string_view_t model_name,
    loom_serve_text_request_document_t document, uint64_t request_id,
    iree_host_size_t default_max_tokens, iree_allocator_t host_allocator,
    loom_serve_text_chat_t* out_request, bool* out_explained);

// Appends one SSE text-completion event. Text is a decoded transport delta and
// may span any number of selected tokens. An empty finish_reason produces a
// nonterminal event.
iree_status_t loom_serve_text_completion_event(
    const loom_serve_text_response_t* response, iree_string_view_t text,
    iree_string_view_t finish_reason, iree_string_builder_t* output);

// Appends the final usage-only text-completion SSE event.
iree_status_t loom_serve_text_completion_usage(
    const loom_serve_text_response_t* response, iree_string_builder_t* output);

// Appends a complete nonstreamed text-completion JSON response.
iree_status_t loom_serve_text_completion_response(
    const loom_serve_text_response_t* response, iree_string_view_t text,
    iree_string_view_t finish_reason, iree_string_builder_t* output);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_COMPLETION_H_
