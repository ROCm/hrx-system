// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_GRAMMAR_INTERNAL_H_
#define LOOM_SERVE_SERVICE_TEXT_GRAMMAR_INTERNAL_H_

#include "loom/runtime/program/json_string_dfa.h"
#include "loom/serve/service/text/grammar.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LOOM_SERVE_TEXT_GRAMMAR_MAX_DEPTH 64u
// 16 memoized structural bitmasks hold ~0.5 MiB per active constrained request
// at a 248k vocabulary (outside active string-body fast paths).
#define LOOM_SERVE_TEXT_GRAMMAR_MASK_CACHE_SLOTS 16u

#define LOOM_GRAMMAR_FNV1A_OFFSET 14695981039346656037ull
#define LOOM_GRAMMAR_FNV1A_PRIME 1099511628211ull

static inline uint64_t loom_grammar_fnv1a_append(uint64_t h, const void* data,
                                                 iree_host_size_t size) {
  const uint8_t* bytes = (const uint8_t*)data;
  for (iree_host_size_t i = 0; i < size; ++i) {
    h ^= bytes[i];
    h *= LOOM_GRAMMAR_FNV1A_PRIME;
  }
  return h;
}

static inline void loom_grammar_set_bit(uint32_t* bitmap,
                                        iree_host_size_t bit) {
  bitmap[bit >> 5] |= (1u << (bit & 31u));
}

static inline void loom_grammar_clear_bit(uint32_t* bitmap,
                                          iree_host_size_t bit) {
  bitmap[bit >> 5] &= ~(1u << (bit & 31u));
}

typedef enum loom_grammar_ws_phase_e {
  LOOM_GRAMMAR_WS_NONE = LOOM_JSON_WS_NONE,
  LOOM_GRAMMAR_WS_DONE = LOOM_JSON_WS_DONE,
  LOOM_GRAMMAR_WS_NL1 = LOOM_JSON_WS_NL1,
  LOOM_GRAMMAR_WS_INDENT = LOOM_JSON_WS_INDENT,
} loom_grammar_ws_phase_t;

// Returns whether a SPACE_RULE vocab ws_kind matches (|ws_phase|, |ws_count|).
static inline bool loom_grammar_ws_kind_matches(uint8_t kind, uint8_t ws_phase,
                                                uint8_t ws_count) {
  switch (ws_phase) {
    case LOOM_GRAMMAR_WS_NONE:
      return (kind & LOOM_VOCAB_WS_FROM_NONE) != 0;
    case LOOM_GRAMMAR_WS_NL1:
      return (kind & LOOM_VOCAB_WS_FROM_NL1) != 0;
    case LOOM_GRAMMAR_WS_INDENT: {
      const uint8_t indent = loom_runtime_vocab_ws_indent_len(kind);
      return indent != LOOM_VOCAB_WS_INDENT_INVALID &&
             (uint32_t)ws_count + indent <= LOOM_JSON_MAX_WS_INDENT;
    }
    default:
      return false;
  }
}

static inline bool loom_grammar_step_ws_fields(uint8_t* ws_phase,
                                               uint8_t* ws_count, uint8_t b) {
  return loom_json_step_ws_fields(ws_phase, ws_count, b);
}

static inline uint64_t loom_grammar_fnv1a(const void* data,
                                          iree_host_size_t size) {
  return loom_grammar_fnv1a_append(LOOM_GRAMMAR_FNV1A_OFFSET, data, size);
}

typedef bool (*loom_grammar_token_accept_fn_t)(const void* state,
                                               const uint8_t* bytes,
                                               iree_host_size_t length,
                                               bool is_byte_token);

// Patches |out_mask| for position-0 diff tokens when |base->is_first_token|
// and |base->vocab_cache->position_sensitive| hold.
void loom_grammar_patch_first_tokens(const loom_serve_text_grammar_t* base,
                                     loom_grammar_token_accept_fn_t accepts,
                                     const void* state, uint32_t* out_mask);

typedef struct loom_serve_text_grammar_vtable_t {
  void (*destroy)(loom_serve_text_grammar_t* grammar);
  void (*fill_mask)(loom_serve_text_grammar_t* grammar, uint32_t* out_mask);
  iree_status_t (*step_bytes)(loom_serve_text_grammar_t* grammar,
                              iree_string_view_t bytes, bool is_byte_token);
  bool (*accepts_bytes)(const loom_serve_text_grammar_t* grammar,
                        iree_string_view_t bytes, bool is_byte_token);
  bool (*allows_eos)(const loom_serve_text_grammar_t* grammar);
  void (*format_state)(const loom_serve_text_grammar_t* grammar, char* buffer,
                       iree_host_size_t capacity);
} loom_serve_text_grammar_vtable_t;

struct loom_serve_text_grammar_t {
  const loom_serve_text_grammar_vtable_t* vtable;
  iree_allocator_t host_allocator;
  const loom_runtime_vocab_mask_cache_t* vocab_cache;
  int32_t model_vocab_size;
  int32_t eos_token;
  iree_host_size_t mask_words;
  bool is_first_token;
  bool json_branch_dead;
  bool tool_branch_alive;
  bool tool_branch_matched;
  uint8_t tool_ws_phase;
  uint8_t tool_ws_count;
  uint8_t tool_prefix_pos;
  uint8_t tool_prefix_len;
  char tool_prefix[64];
  const uint32_t* tool_prefix_pos0_normal_mask;
  const uint32_t* tool_prefix_pos0_first_mask;
  uint32_t* active_mask;
  // Exact byte count and FNV-1a checksum of non-EOS bytes from the first
  // non-whitespace root byte into assistant JSON content (verifies final
  // content at stop completion even when inter-channel spacing is trimmed).
  bool accepted_started;
  iree_host_size_t accepted_byte_count;
  uint64_t accepted_hash;
};

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_GRAMMAR_INTERNAL_H_
