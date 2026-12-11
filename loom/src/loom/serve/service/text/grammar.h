// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_GRAMMAR_H_
#define LOOM_SERVE_SERVICE_TEXT_GRAMMAR_H_

#include "iree/base/api.h"
#include "loom/runtime/program/vocab_mask_cache.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_serve_text_grammar_t loom_serve_text_grammar_t;

// Allocates a request-scoped grammar enforcing RFC 8259 JSON objects (`{...}`)
// with bounded whitespace/numbers, depth <= 64, RFC 3629 UTF-8 validation, and
// EOS-only after root close. vocab_cache must outlive the returned grammar.
iree_status_t loom_serve_text_grammar_create_json_object(
    const loom_runtime_vocab_mask_cache_t* vocab_cache,
    int32_t model_vocab_size, int32_t eos_token,
    iree_allocator_t host_allocator, loom_serve_text_grammar_t** out_grammar);

// Allocates a request-scoped grammar enforcing a compiled JSON Schema subset
// (`strict: false` default or `strict: true`). Compile resource cap overflows
// set |out_compile_cap_exceeded| (when non-NULL) and return
// IREE_STATUS_RESOURCE_EXHAUSTED so HTTP callers can map them to 400 Bad
// Request while preserving the resource status for direct callers.
iree_status_t loom_serve_text_grammar_create_json_schema(
    const loom_runtime_vocab_mask_cache_t* vocab_cache,
    int32_t model_vocab_size, int32_t eos_token, iree_string_view_t schema_json,
    bool strict, iree_allocator_t host_allocator,
    bool* out_compile_cap_exceeded, loom_serve_text_grammar_t** out_grammar);

// Releases all request-owned grammar and memoization storage. NULL is accepted.
void loom_serve_text_grammar_free(loom_serve_text_grammar_t* grammar);

// Computes the permitted token bitmask (mask_words LE u32 words) for the
// current grammar state. The returned pointer belongs to |grammar| and remains
// valid until the next compute_mask or free call.
const uint32_t* loom_serve_text_grammar_compute_mask(
    loom_serve_text_grammar_t* grammar);

// Advances the grammar state using the exact decoded/raw bytes of |token_id|
// (matching compute_mask's position-0 vs ordinary table lookup). Calling with
// |eos_token| validates EOS eligibility.
iree_status_t loom_serve_text_grammar_advance_token(
    loom_serve_text_grammar_t* grammar, int32_t token_id);

// Returns whether EOS is legal from the current grammar state.
bool loom_serve_text_grammar_allows_eos(
    const loom_serve_text_grammar_t* grammar);

// Returns whether |content| matches the exact byte stream accepted into this
// grammar's constrained content channel.
bool loom_serve_text_grammar_matches_content(
    const loom_serve_text_grammar_t* grammar, iree_string_view_t content);

// Formats a concise human-readable snapshot of active PDA state for
// diagnostics.
void loom_serve_text_grammar_format_state(
    const loom_serve_text_grammar_t* grammar, char* buffer,
    iree_host_size_t capacity);

// Evaluates whether a raw byte slice would be accepted from the current state
// (used for exhaustive prefix unit tests and diagnostics).
bool loom_serve_text_grammar_accepts_bytes(
    const loom_serve_text_grammar_t* grammar, iree_string_view_t bytes,
    bool is_byte_token);

// Advances the grammar directly over raw UTF-8/byte sequences (unit tests).
iree_status_t loom_serve_text_grammar_advance_bytes(
    loom_serve_text_grammar_t* grammar, iree_string_view_t bytes,
    bool is_byte_token);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_GRAMMAR_H_
