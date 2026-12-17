// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Special token matching for pre-normalization literal token recognition.
//
// Special tokens (like <|endoftext|>, [CLS], <bos>) must be matched in raw
// input BEFORE normalization runs, otherwise pre-tokenizers like ByteLevel
// would split them (e.g., treating | as a word boundary).
//
// This component provides:
// - Two-level prefix index for O(1) rejection of non-matching bytes
// - B-string layout for cache-efficient token storage
// - Longest-match semantics with streaming support
//
// Design principles:
// - Hot path (99.9%): 1 cache line, 1 dependent fetch (first byte not in any
//   bucket)
// - Warm path (0.09%): 2 cache lines (first byte matches but prefix doesn't,
//   e.g., `<` in code/XML)
// - Cold path (0.01%): linear scan of bucket (actual special token match)
//
// Real-world data (from HuggingFace tokenizers):
// - DeepSeek-V3: 804 special tokens, all start with `<｜` (fullwidth pipe)
// - Llama-3.1: 256 special tokens, all start with `<|`
// - BERT: 5 special tokens, all start with `[`
//
// The two-level prefix index means:
// - For code/XML with many `<`: second byte check rejects immediately
// - DeepSeek's 804 tokens only scan when input has `<｜` (never in normal text)

#ifndef IREE_TOKENIZER_SPECIAL_TOKENS_H_
#define IREE_TOKENIZER_SPECIAL_TOKENS_H_

#include <string.h>

#include "iree/base/api.h"
#include "iree/tokenizer/types.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// Special Token Flags
//===----------------------------------------------------------------------===//

// Flags controlling special token matching behavior.
enum iree_tokenizer_special_token_flag_bits_e {
  IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE = 0u,
  // Absorb whitespace preceding a matched token.
  IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_LSTRIP = 1u << 0,
  // Strip trailing whitespace after the matched token (post-processing).
  // This is NOT a match condition — the token always matches regardless of
  // what follows. Matches HuggingFace AddedToken.rstrip semantics.
  IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_RSTRIP = 1u << 1,
  // Require a word boundary on both sides of the spelling.
  IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_SINGLE_WORD = 1u << 2,
};
typedef uint8_t iree_tokenizer_special_token_flags_t;

//===----------------------------------------------------------------------===//
// Special Tokens Type
//===----------------------------------------------------------------------===//

// Maximum number of distinct prefix buckets. Real-world tokenizers have at
// most 2-3 distinct first bytes for special tokens.
#define IREE_TOKENIZER_SPECIAL_TOKENS_MAX_BUCKETS 16

// Sentinel value indicating no bucket exists for a first byte.
#define IREE_TOKENIZER_SPECIAL_TOKENS_NO_BUCKET 0xFF

// A bucket groups tokens sharing a common prefix for efficient matching.
// Tokens within a bucket are sorted by length (descending) so the first match
// found is the longest match.
typedef struct iree_tokenizer_special_tokens_bucket_t {
  // Common prefix bytes (up to 4).
  uint8_t prefix[4];
  // Number of prefix bytes to check (1-4).
  uint8_t prefix_length;
  // First token index in this bucket.
  uint16_t start;
  // One past last token index.
  uint16_t end;
} iree_tokenizer_special_tokens_bucket_t;

// Special tokens collection with two-level prefix index.
//
// Token strings are stored in B-string layout: [length:uint8][content:bytes].
// No NUL terminators, enabling direct memcmp. Tokens are sorted by prefix
// bucket, then by length (descending) within each bucket.
//
// The two-level index provides O(1) rejection:
//   Level 1: first_byte_to_bucket[byte] -> bucket index (0xFF = none)
//   Level 2: bucket.prefix -> multi-byte prefix check before scanning
typedef struct iree_tokenizer_special_tokens_t {
  iree_host_size_t count;       // Total number of special tokens.
  iree_host_size_t max_length;  // Longest token (for buffer sizing).
  iree_host_size_t min_length;  // Shortest token (for early rejection).

  // Level 1 index: first byte -> bucket index (0xFF = no bucket).
  uint8_t first_byte_to_bucket[256];

  // Level 2 index: bucket prefix and token range.
  iree_tokenizer_special_tokens_bucket_t
      buckets[IREE_TOKENIZER_SPECIAL_TOKENS_MAX_BUCKETS];
  // Number of populated first-byte buckets.
  uint8_t bucket_count;
  // Whether a match can affect text before the start of its spelling.
  bool has_lstrip;

  // Single slab allocation containing
  // [ids][bstring_offsets][flags][bstring_data]. NULL if empty (no allocation
  // made).
  void* slab;

  // Pointers into slab (do not free separately).
  // ids[i] = token ID for i-th B-string.
  iree_tokenizer_token_id_t* ids;
  iree_tokenizer_special_token_flags_t* flags;  // flags[i] = matching flags.
  // bstring_offsets[i] = byte offset of token i in data.
  uint32_t* bstring_offsets;
  iree_byte_span_t data;  // B-strings: [len0][str0...][len1][str1...]

  // Allocator used for slab allocation.
  iree_allocator_t allocator;
} iree_tokenizer_special_tokens_t;

// Returns true if the special tokens collection is empty.
static inline bool iree_tokenizer_special_tokens_is_empty(
    const iree_tokenizer_special_tokens_t* special_tokens) {
  return special_tokens->count == 0;
}

// Initializes an empty special tokens collection.
// No allocations are made; the collection can be used immediately but will
// match nothing.
void iree_tokenizer_special_tokens_initialize(
    iree_tokenizer_special_tokens_t* out_special_tokens);

// Deinitializes a special tokens collection, freeing any allocated memory.
void iree_tokenizer_special_tokens_deinitialize(
    iree_tokenizer_special_tokens_t* special_tokens);

//===----------------------------------------------------------------------===//
// Builder
//===----------------------------------------------------------------------===//

// Entry for a token being built. References into the shared string table.
typedef struct iree_tokenizer_special_tokens_builder_entry_t {
  iree_tokenizer_token_id_t id;
  uint32_t string_offset;                      // Offset into string_data.
  uint16_t string_length;                      // Length of token content.
  iree_tokenizer_special_token_flags_t flags;  // Matching behavior flags.
} iree_tokenizer_special_tokens_builder_entry_t;

// Builder for constructing a special tokens collection.
// Can be embedded in other structures or stack-allocated.
//
// Usage:
//   1. Initialize builder with _builder_initialize()
//   2. Add tokens with _builder_add()
//   3. Build final collection with _builder_build()
//   4. Deinitialize builder with _builder_deinitialize()
typedef struct iree_tokenizer_special_tokens_builder_t {
  iree_allocator_t allocator;

  // Token entries (offset/length pairs into string_data).
  iree_tokenizer_special_tokens_builder_entry_t* entries;
  iree_host_size_t entry_count;
  iree_host_size_t entry_capacity;

  // Shared string table for all token contents.
  uint8_t* string_data;
  iree_host_size_t string_size;
  iree_host_size_t string_capacity;
} iree_tokenizer_special_tokens_builder_t;

// Initializes a special tokens builder.
// The builder must be deinitialized with _builder_deinitialize() after use.
void iree_tokenizer_special_tokens_builder_initialize(
    iree_allocator_t allocator,
    iree_tokenizer_special_tokens_builder_t* out_builder);

// Adds a special token to the builder.
// |content| is the literal token string (not NUL-terminated).
// |token_id| is the vocabulary ID for this token.
// |flags| controls matching behavior (lstrip/rstrip/single_word).
// Tokens can be added in any order; they will be sorted during build.
iree_status_t iree_tokenizer_special_tokens_builder_add(
    iree_tokenizer_special_tokens_builder_t* builder,
    iree_string_view_t content, iree_tokenizer_token_id_t token_id,
    iree_tokenizer_special_token_flags_t flags);

// Builds the final special tokens collection from all added tokens.
// |allocator| is used for the output collection's internal allocations.
// After this call, the builder can be deinitialized or reset for another build.
// The output collection must be deinitialized with
// _special_tokens_deinitialize().
iree_status_t iree_tokenizer_special_tokens_builder_build(
    iree_tokenizer_special_tokens_builder_t* builder,
    iree_allocator_t allocator,
    iree_tokenizer_special_tokens_t* out_special_tokens);

// Deinitializes the builder, freeing all internal resources.
// The builder struct itself is not freed (caller owns the storage).
void iree_tokenizer_special_tokens_builder_deinitialize(
    iree_tokenizer_special_tokens_builder_t* builder);

//===----------------------------------------------------------------------===//
// Matching
//===----------------------------------------------------------------------===//

// First literal match in a view, before consuming surrounding whitespace.
// Both matching stages use the same decision.
typedef struct iree_tokenizer_special_token_match_t {
  // Bytes ruled out as match starts. Equal to the input size if none remain.
  iree_host_size_t offset;
  // Table entry for a match or a viable continuation. Valid if offset < size.
  uint16_t index;
  // Whether the longest spelling at offset is fully determined.
  bool complete;
} iree_tokenizer_special_token_match_t;

// Borrows one spelling for the lifetime of the immutable collection.
static inline iree_string_view_t iree_tokenizer_special_tokens_content(
    const iree_tokenizer_special_tokens_t* tokens, uint16_t index) {
  const uint8_t* bstring = tokens->data.data + tokens->bstring_offsets[index];
  return iree_make_string_view((const char*)bstring + 1, bstring[0]);
}

// Finds the leftmost, longest literal in |input|. An open span may end with
// a viable prefix, even if a shorter spelling already matches. In that case
// input[offset:] is an exact prefix of the returned entry. Present that suffix
// again with more input, or with |span_complete| set at a logical boundary.
// A completed span can only return a complete match or exhaust the input.
iree_tokenizer_special_token_match_t iree_tokenizer_special_tokens_find(
    const iree_tokenizer_special_tokens_t* tokens, iree_string_view_t input,
    bool span_complete);

// Returns the number of bytes at the start of |input| that cannot begin any
// special token. These bytes can be safely passed to the normalizer without
// checking for special tokens at each position.
//
// This enables efficient batching: instead of checking each byte, scan ahead
// to find the first byte that could start a special token, process all bytes
// before it in one batch.
//
// Returns input.size if no byte could start a special token.
//
// Performance: When bucket_count == 1 (common case: all special tokens share
// the same first byte like '<' for GPT/Llama or '[' for BERT), uses memchr()
// which is SIMD-optimized. For multiple first bytes, falls back to a lookup
// table scan.
static inline iree_host_size_t iree_tokenizer_special_tokens_safe_prefix_length(
    const iree_tokenizer_special_tokens_t* special_tokens,
    iree_string_view_t input) {
  if (input.size == 0 || special_tokens->count == 0) {
    return input.size;
  }

  // Fast path: single bucket means all special tokens share the same first
  // byte. Use memchr which is SIMD-optimized (16-32 bytes per instruction).
  if (IREE_LIKELY(special_tokens->bucket_count == 1)) {
    uint8_t first_byte = special_tokens->buckets[0].prefix[0];
    if ((uint8_t)input.data[0] == first_byte) {
      return 0;
    }
    const void* found = memchr(input.data, first_byte, input.size);
    return found ? (iree_host_size_t)((const char*)found - input.data)
                 : input.size;
  }

  // General path: multiple possible first bytes. Scan using lookup table.
  // The fixed 256-byte index stays hot while scanning the input.
  for (iree_host_size_t i = 0; i < input.size; ++i) {
    if (special_tokens->first_byte_to_bucket[(uint8_t)input.data[i]] !=
        IREE_TOKENIZER_SPECIAL_TOKENS_NO_BUCKET) {
      return i;
    }
  }
  return input.size;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_SPECIAL_TOKENS_H_
