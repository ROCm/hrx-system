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

// Records that one token has been emitted (updating position-0 token-table
// state even when grammar constraints are not yet armed inside reasoning).
void loom_serve_text_grammar_note_emitted_token(
    loom_serve_text_grammar_t* grammar);

// Returns whether no token has been emitted yet on this request.
bool loom_serve_text_grammar_is_first_token(
    const loom_serve_text_grammar_t* grammar);

// Enables optional_space + |tool_prefix| alternate root. When |allow_json| is
// true (`tool_choice = "auto"`), both JSON and |tool_prefix| are permitted;
// when |allow_json| is false (`tool_choice = "required"` or named function),
// only |tool_prefix| is permitted until matched. Completing |tool_prefix|
// disarms masking so tool-call syntax proceeds unconstrained.
iree_status_t loom_serve_text_grammar_set_tool_prefix(
    loom_serve_text_grammar_t* grammar, iree_string_view_t tool_prefix,
    bool allow_json);

// Returns whether generation committed to the alternate tool_prefix root.
bool loom_serve_text_grammar_entered_tool_call(
    const loom_serve_text_grammar_t* grammar);

// Precomputes the position-0 bitmask for optional_space + |tool_prefix|
// (using |is_first_token| when |vocab_cache->position_sensitive| holds).
// Clears |eos_token| and trailing out-of-range bits.
iree_status_t loom_serve_text_grammar_build_tool_prefix_pos0_mask(
    const loom_runtime_vocab_mask_cache_t* vocab_cache,
    int32_t model_vocab_size, int32_t eos_token, iree_string_view_t tool_prefix,
    bool is_first_token, iree_allocator_t host_allocator, uint32_t** out_mask);

// Binds policy-cached position-0 |tool_prefix| bitmasks (|normal_mask| for
// ordinary tokens, |first_token_mask| for position-0 tokens on
// position-sensitive tokenizers). Borrowed pointers must outlive |grammar|.
void loom_serve_text_grammar_bind_tool_prefix_pos0_masks(
    loom_serve_text_grammar_t* grammar, const uint32_t* normal_mask,
    const uint32_t* first_token_mask);

// Precomputes the static bitmask for reasoning mode: allows every non-special,
// non-EOS token except those containing |delim| followed by non-boundary bytes
// (anything outside "", " ", "\n", "\n\n").
iree_status_t loom_serve_text_grammar_build_delimiter_mask(
    const loom_runtime_vocab_mask_cache_t* vocab_cache,
    int32_t model_vocab_size, int32_t eos_token, iree_string_view_t delim,
    iree_allocator_t host_allocator, uint32_t** out_mask);

// Patches |out_mask| (sized for |model_vocab_size| words) for the position-0
// token table (when |is_first_token|) and any suffix of |response| that forms a
// partial prefix of |delim|.
void loom_serve_text_grammar_patch_delimiter_mask(
    const loom_runtime_vocab_mask_cache_t* vocab_cache,
    int32_t model_vocab_size, int32_t eos_token, iree_string_view_t delim,
    iree_string_view_t response, bool is_first_token, uint32_t* out_mask);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_GRAMMAR_H_
