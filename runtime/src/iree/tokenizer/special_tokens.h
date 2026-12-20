// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Literal recognition for both raw and normalized added tokens. The same
// immutable index supports streaming, longest matches, and speculative
// prefixes without retaining caller storage.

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

// How a word constraint affects overlapping spellings.
typedef uint8_t iree_tokenizer_special_token_policy_t;
enum iree_tokenizer_special_token_policy_e {
  // Select the longest eligible spelling, resolving ties in insertion order.
  IREE_TOKENIZER_SPECIAL_TOKEN_POLICY_NATIVE = 0,
  // Match non-overlapping literals before applying their word constraints.
  IREE_TOKENIZER_SPECIAL_TOKEN_POLICY_HUGGINGFACE_V1,
  // On rejection, resume the longest-literal search one byte after its start.
  IREE_TOKENIZER_SPECIAL_TOKEN_POLICY_HUGGINGFACE_V2,
};

//===----------------------------------------------------------------------===//
// Special Tokens Type
//===----------------------------------------------------------------------===//

// Immutable radix tree. There is one root for each distinct leading byte
// and one node where spellings branch or end. A node's shared bytes are
// borrowed from a spelling; single-child paths need no per-byte storage.
typedef struct iree_tokenizer_special_tokens_t {
  // Number of literal entries, including any with identical spellings.
  iree_host_size_t count;
  // Longest spelling in bytes.
  iree_host_size_t max_length;
  // Shortest spelling in bytes.
  iree_host_size_t min_length;
  // Root index for each byte. An index >= bucket_count means absent.
  uint8_t first_byte_to_bucket[256];
  // Number of distinct leading bytes, including 256 for a full alphabet.
  uint16_t bucket_count;
  // Byte to search for with memchr in a single-root table.
  uint8_t first_byte;
  // Union of the matching policies in this table.
  iree_tokenizer_special_token_flags_t combined_flags;
  // Word class and collision/overlap semantics of the source vocabulary.
  iree_tokenizer_special_token_policy_t policy;

  // Single allocation for the tree and token data. NULL for an empty table.
  void* slab;
  // Internal radix nodes, beginning with the populated roots.
  union iree_tokenizer_special_tokens_node_t* nodes;
  // First byte of each edge. Siblings form a contiguous, unique byte set.
  uint8_t* edge_bytes;
  // Vocabulary ID of each spelling.
  iree_tokenizer_token_id_t* ids;
  // Matching policy of each spelling.
  iree_tokenizer_special_token_flags_t* flags;
  // Offsets of length-prefixed spellings in data.
  uint32_t* bstring_offsets;
  // Packed [length:uint8][content:bytes] strings.
  iree_byte_span_t data;
  // Allocator owning the slab.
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
  // Vocabulary ID emitted on a match.
  iree_tokenizer_token_id_t id;
  // Byte offset in string_data, also ordering identical spellings.
  uint32_t string_offset;
  // Byte length of the spelling.
  uint16_t string_length;
  // Matching policy for this entry.
  iree_tokenizer_special_token_flags_t flags;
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
  // Allocator owning both growable arrays.
  iree_allocator_t allocator;

  // Token entries (offset/length pairs into string_data).
  iree_tokenizer_special_tokens_builder_entry_t* entries;
  // Number of initialized token entries.
  iree_host_size_t entry_count;
  // Allocated capacity of entries.
  iree_host_size_t entry_capacity;

  // Shared string table for all token contents.
  uint8_t* string_data;
  // Number of spelling bytes in use.
  iree_host_size_t string_size;
  // Allocated capacity of string_data in bytes.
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
// Spellings contain 1 to 255 bytes. For identical spellings the first
// eligible entry in insertion order wins.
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
  uint32_t index;
  // Whether the longest spelling at offset is fully determined.
  bool complete;
  // True if another exact copy of this spelling always consumes its own
  // bytes and selects this same entry, regardless of surrounding text.
  bool repeatable;
} iree_tokenizer_special_token_match_t;

// Borrows one spelling for the lifetime of the immutable collection.
static inline iree_string_view_t iree_tokenizer_special_tokens_content(
    const iree_tokenizer_special_tokens_t* tokens, uint32_t index) {
  const uint8_t* bstring = tokens->data.data + tokens->bstring_offsets[index];
  return iree_make_string_view((const char*)bstring + 1, bstring[0]);
}

// Finds the leftmost match after |previous|, the preceding Unicode scalar
// or zero at the start of a logical span. End of an open view can leave a
// longer spelling or a right word boundary undecided. Present the returned
// prefix again with more input or close the span. Bytes of an unfinished
// right neighbor, if present, extend beyond the returned spelling.
iree_tokenizer_special_token_match_t iree_tokenizer_special_tokens_scan(
    const iree_tokenizer_special_tokens_t* tokens, iree_string_view_t input,
    uint32_t previous, bool span_complete);

// Searches from the beginning of a logical span.
static inline iree_tokenizer_special_token_match_t
iree_tokenizer_special_tokens_find(
    const iree_tokenizer_special_tokens_t* tokens, iree_string_view_t input,
    bool span_complete) {
  return iree_tokenizer_special_tokens_scan(tokens, input, 0, span_complete);
}

// Returns the offset of the first byte that could start a special token,
// or input.size if none could. The matcher can skip the entire prefix
// without traversing the radix tree, even at the end of an open span.
static inline iree_host_size_t iree_tokenizer_special_tokens_safe_prefix_length(
    const iree_tokenizer_special_tokens_t* special_tokens,
    iree_string_view_t input) {
  if (input.size == 0 || special_tokens->count == 0) {
    return input.size;
  }

  // Spellings often share one leading byte, such as '<' or '['. Let
  // memchr scan for it when the current position doesn't match.
  if (IREE_LIKELY(special_tokens->bucket_count == 1)) {
    uint8_t first_byte = special_tokens->first_byte;
    if ((uint8_t)input.data[0] == first_byte) {
      return 0;
    }
    const void* found = memchr(input.data, first_byte, input.size);
    return found ? (iree_host_size_t)((const char*)found - input.data)
                 : input.size;
  }

  // Share one end check across four independent probes of the 256-byte
  // index. Stop at the first candidate even when every byte is a root.
  const uint8_t* bytes = (const uint8_t*)input.data;
  const uint8_t* buckets = special_tokens->first_byte_to_bucket;
  const uint16_t count = special_tokens->bucket_count;
  iree_host_size_t i = 0;
  for (; input.size - i >= 4; i += 4) {
    for (iree_host_size_t j = 0; j < 4; ++j) {
      if (buckets[bytes[i + j]] < count) {
        return i + j;
      }
    }
  }
  while (i < input.size && buckets[bytes[i]] >= count) {
    ++i;
  }
  return i;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_SPECIAL_TOKENS_H_
