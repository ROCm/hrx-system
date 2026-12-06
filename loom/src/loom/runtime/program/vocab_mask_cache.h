// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_PROGRAM_VOCAB_MASK_CACHE_H_
#define LOOM_RUNTIME_PROGRAM_VOCAB_MASK_CACHE_H_

#include "iree/base/api.h"
#include "iree/tokenizer/tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

// Suffix-classified boundary token starting inside STRING_BODY at ACCEPT.
typedef struct loom_runtime_vocab_boundary_token_t {
  uint32_t token_id;
  // Byte offset immediately after the first unescaped '"', or 0 if none.
  uint32_t post_quote_offset;
} loom_runtime_vocab_boundary_token_t;

// Packed SPACE_RULE prefix eligibility flags in ws_pure_kinds / ws_lead_kinds.
enum {
  LOOM_VOCAB_WS_FROM_NONE = 1u << 0,
  LOOM_VOCAB_WS_FROM_NL1 = 1u << 1,
  LOOM_VOCAB_WS_INDENT_INVALID = 0x3Fu,
};

// Extracts the SPACE_RULE indent run length [1..20], or
// LOOM_VOCAB_WS_INDENT_INVALID when invalid from LOOM_JSON_WS_INDENT.
static inline uint8_t loom_runtime_vocab_ws_indent_len(uint8_t kind) {
  return (uint8_t)(kind >> 2);
}

// Per-tokenizer vocabulary index built lazily on first constrained request.
// Allocates < 2.5 MiB for 250k vocabularies by combining compact bitmasks, a
// flat CSR first-byte bucket index, and SPACE_RULE second-byte whitespace
// sub-buckets.
typedef struct loom_runtime_vocab_mask_cache_t {
  // Allocator owning this cache and its single flat slab.
  iree_allocator_t host_allocator;
  // False when the tokenizer lacks an exact pre-decoded table (e.g., active
  // decode_transform post-normalizer or non-predecodable decoder).
  bool supports_constrained_output;
  // True when position-0 decoding uses distinct first-token spans.
  bool position_sensitive;
  // Total tokenizer vocabulary slots and ceiling word count.
  iree_host_size_t vocab_capacity;
  iree_host_size_t vocab_words;
  // Maximum total [ \t\n] bytes, ASCII digits, or JSON string codepoints
  // across any eligible token.
  uint32_t max_ws_bytes_in_token;
  uint32_t max_ascii_digits_in_token;
  uint32_t max_token_codepoints;
  // Number of tokens whose position-0 form differs from their ordinary form.
  iree_host_size_t first_token_diff_count;
  // Number of ordinary non-special tokens in CSR first_byte_buckets.
  iree_host_size_t bucket_token_count;
  // Number of eligible pure-whitespace tokens and ws-prefixed tokens indexed
  // by first non-whitespace follow byte.
  iree_host_size_t ws_pure_count;
  iree_host_size_t ws_lead_token_count;
  // Partitioned non-excluded string boundary counts (disjoint from safe_utf8):
  // - stay: tokens with no unescaped '"' (escapes or partial UTF-8 leads)
  // - close_colon: tokens with unescaped '"' followed immediately by ':'
  // - close_ws: tokens with unescaped '"' followed solely by whitespace
  // - close_other: tokens with unescaped '"' followed by non-':' trailing bytes
  // (Tokens ending immediately on '"' are precomputed in
  // mask_string_close_exact.)
  iree_host_size_t string_stay_count;
  iree_host_size_t string_close_colon_count;
  iree_host_size_t string_close_ws_count;
  iree_host_size_t string_close_other_count;
  // Single allocation backing all arrays below.
  void* slab;
  // Borrowed ordinary offsets/data from the owning tokenizer's pre_decoded.
  const uint32_t* offsets;
  const uint8_t* data;
  // Owning tokenizer pointer for position-0 first_token_text queries.
  const iree_tokenizer_t* tokenizer;
  // Precomputed bitmasks of length vocab_words:
  // Non-empty tokens of complete valid UTF-8 >= 0x20 excluding '"' and '\\'.
  uint32_t* mask_string_safe_utf8;
  // Non-empty tokens whose valid string prefix ends cleanly on '"' with 0
  // trailing bytes (e.g., "\"" or "foo\"").
  uint32_t* mask_string_close_exact;
  // Decoded JSON content codepoint length (0..254, or 255 if >= 255) for
  // tokens in mask_string_safe_utf8 and mask_string_close_exact.
  uint8_t* string_cp_len;
  // Tokens excluded from all normal steps (SPECIAL | UNUSED).
  uint32_t* excluded_bitmap;
  // Tokens routed through the UTF-8 byte accumulator (ByteFallback/ByteLevel).
  uint32_t* byte_token_bitmap;
  // CSR index of ordinary eligible (non-excluded, non-empty) tokens by byte 0.
  uint32_t bucket_offsets[257];
  uint32_t* bucket_token_ids;
  // Whitespace-leading sub-buckets (tokens starting with ' ', '\t', or '\n'):
  // pure-whitespace tokens and tokens grouped by first non-whitespace byte.
  uint32_t* ws_pure_token_ids;
  uint8_t* ws_pure_kinds;
  uint32_t ws_lead_offsets[257];
  uint32_t* ws_lead_token_ids;
  uint8_t* ws_lead_kinds;
  // Partitioned string boundary tokens for O(1) prefix-skip evaluation.
  uint32_t* string_stay_ids;
  loom_runtime_vocab_boundary_token_t* string_close_colon;
  loom_runtime_vocab_boundary_token_t* string_close_ws;
  loom_runtime_vocab_boundary_token_t* string_close_other;
  // Token IDs whose position-0 decoded form differs from their ordinary form.
  uint32_t* first_token_diff_ids;
} loom_runtime_vocab_mask_cache_t;

// Allocates and populates the cache for |tokenizer|. Always succeeds for
// unsupported tokenizers by setting supports_constrained_output = false and
// retaining no slab.
iree_status_t loom_runtime_vocab_mask_cache_create(
    const iree_tokenizer_t* tokenizer, iree_allocator_t host_allocator,
    loom_runtime_vocab_mask_cache_t** out_cache);

// Frees |cache| and its backing slab. NULL is accepted.
// Borrowed pointers (`offsets`, `data`, `tokenizer`) reference the owning
// iree_tokenizer_t, so |cache| must be freed before releasing that tokenizer.
void loom_runtime_vocab_mask_cache_free(loom_runtime_vocab_mask_cache_t* cache);

// Returns whether |cache| supports bitmask-constrained generation.
static inline bool loom_runtime_vocab_mask_cache_supports_constrained(
    const loom_runtime_vocab_mask_cache_t* cache) {
  return cache && cache->supports_constrained_output;
}

// Returns whether |token_id| uses the byte accumulator (ByteFallback or
// ByteLevel partial UTF-8).
static inline bool loom_runtime_vocab_mask_cache_is_byte_token(
    const loom_runtime_vocab_mask_cache_t* cache, uint32_t token_id) {
  return (cache->byte_token_bitmap[token_id >> 5] & (1u << (token_id & 31u))) !=
         0;
}

// Returns total host heap bytes retained by |cache| (struct + slab).
iree_host_size_t loom_runtime_vocab_mask_cache_memory_bytes(
    const loom_runtime_vocab_mask_cache_t* cache);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_PROGRAM_VOCAB_MASK_CACHE_H_
