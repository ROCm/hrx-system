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
  uint32_t* active_mask;
  // Exact byte count and FNV-1a checksum of all non-EOS bytes accepted into
  // assistant JSON content (verifies final content at stop completion).
  iree_host_size_t accepted_byte_count;
  uint64_t accepted_hash;
};

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_GRAMMAR_INTERNAL_H_
