// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/normalizer/precompiled.h"

#include <string.h>

#include "iree/base/internal/unicode.h"
#include "iree/base/internal/unicode_grapheme.h"

// Hugging Face Precompiled tries a whole extended grapheme only when it is
// shorter than six UTF-8 bytes. Longer graphemes use one lookup per scalar.
// This bounds every trie search even if the charsmap contains longer keys.
#define IREE_TOKENIZER_PRECOMPILED_MAX_KEY 5

typedef struct iree_tokenizer_precompiled_normalizer_t {
  // Normalizer interface.
  iree_tokenizer_normalizer_t base;
  // Owns this structure and its trailing trie and replacement pool.
  iree_allocator_t allocator;
  // Native-endian Darts double-array units.
  uint32_t* trie;
  // Number of units, including unoccupied slots.
  uint32_t trie_count;
  // True if printable ASCII scalars have no individual replacements.
  bool ascii_passthrough;
  // NUL-terminated UTF-8 replacements indexed by leaf value.
  char* pool;
} iree_tokenizer_precompiled_normalizer_t;

typedef struct iree_tokenizer_precompiled_state_t {
  // Back-pointer to the immutable charsmap.
  iree_tokenizer_normalizer_state_t base;
  // Unwritten bytes of a replacement in the pool or a scalar in key.
  iree_string_view_t pending;
  // The short grapheme so far or one scalar of a longer grapheme.
  char key[IREE_TOKENIZER_PRECOMPILED_MAX_KEY];
  // Number of accepted bytes in key.
  uint8_t key_length;
  // First byte still to transform. Nonzero while draining a resolved key.
  uint8_t key_offset;
  // Once a grapheme reaches six bytes, all of its scalars map independently.
  bool scalar_only;
  // Boundary context survives draining any number of individual scalars.
  iree_unicode_grapheme_state_t grapheme;
} iree_tokenizer_precompiled_state_t;

static const iree_tokenizer_normalizer_vtable_t
    iree_tokenizer_precompiled_normalizer_vtable;

//===----------------------------------------------------------------------===//
// Double-Array Trie
//===----------------------------------------------------------------------===//

// A non-leaf holds a byte label, a has-leaf bit, and a 21-bit XOR offset.
// Bit 9 selects offsets in units of 256 slots. A leaf sets bit 31 and uses
// the remaining bits as its pool offset. It can never match an edge label.
#define IREE_TOKENIZER_PRECOMPILED_LEAF 0x80000000u
#define IREE_TOKENIZER_PRECOMPILED_HAS_LEAF 0x100u

static inline uint32_t iree_tokenizer_precompiled_unit_offset(uint32_t unit) {
  return (unit >> 10) << ((unit & 0x200u) >> 6);
}

// spm_precompiled takes the first result of common_prefix_search. A prefix
// thus replaces the entire lookup key, even if a longer match also exists.
// NULL means no match. A pointer to an empty replacement means deletion.
static const char* iree_tokenizer_precompiled_lookup(
    const iree_tokenizer_precompiled_normalizer_t* normalizer, const char* key,
    uint8_t length) {
  uint32_t position =
      iree_tokenizer_precompiled_unit_offset(normalizer->trie[0]);
  for (uint8_t i = 0; i < length; ++i) {
    uint8_t label = (uint8_t)key[i];
    position ^= label;
    if (!label || position >= normalizer->trie_count) {
      break;
    }
    uint32_t unit = normalizer->trie[position];
    if ((unit & (IREE_TOKENIZER_PRECOMPILED_LEAF | 0xFFu)) != label) {
      break;
    }
    position ^= iree_tokenizer_precompiled_unit_offset(unit);
    if (unit & IREE_TOKENIZER_PRECOMPILED_HAS_LEAF) {
      uint32_t offset =
          normalizer->trie[position] & ~IREE_TOKENIZER_PRECOMPILED_LEAF;
      return normalizer->pool + offset;
    }
  }
  return NULL;
}

static uint32_t iree_tokenizer_precompiled_load_trie_unit(
    const uint8_t* trie_data, iree_host_size_t index) {
  return iree_unaligned_load_le_u32(trie_data + index * sizeof(uint32_t));
}

// Validate the pool once and check each slot independently. Even shared or
// cyclic subtrees cannot amplify import work: lookup consumes a key byte on
// every edge. A missing edge is an ordinary miss, but a declared leaf must
// point to a real replacement.
static iree_status_t iree_tokenizer_precompiled_trie_validate(
    const uint8_t* trie_data, uint32_t trie_count, const uint8_t* pool,
    iree_host_size_t pool_length) {
  if (pool_length && pool[pool_length - 1] != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unterminated precompiled replacement pool");
  }
  if (!iree_unicode_utf8_validate(
          iree_make_string_view((const char*)pool, pool_length))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid UTF-8 in precompiled replacement pool");
  }
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0; i < trie_count && iree_status_is_ok(status); ++i) {
    uint32_t unit = iree_tokenizer_precompiled_load_trie_unit(trie_data, i);
    if (unit & IREE_TOKENIZER_PRECOMPILED_LEAF) {
      uint32_t offset = unit & ~IREE_TOKENIZER_PRECOMPILED_LEAF;
      if (i == 0 || offset >= pool_length ||
          (offset && pool[offset - 1] != 0)) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "invalid precompiled leaf %u at pool offset %u", i, offset);
      }
    } else if (unit & IREE_TOKENIZER_PRECOMPILED_HAS_LEAF) {
      uint32_t leaf = i ^ iree_tokenizer_precompiled_unit_offset(unit);
      if (leaf >= trie_count ||
          !(iree_tokenizer_precompiled_load_trie_unit(trie_data, leaf) &
            IREE_TOKENIZER_PRECOMPILED_LEAF)) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "precompiled trie unit %u references missing leaf %u", i, leaf);
      }
    }
  }
  return status;
}

//===----------------------------------------------------------------------===//
// Allocation
//===----------------------------------------------------------------------===//

iree_status_t iree_tokenizer_precompiled_normalizer_allocate(
    iree_const_byte_span_t data, iree_allocator_t allocator,
    iree_tokenizer_normalizer_t** out_normalizer) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_ASSERT_ARGUMENT(out_normalizer);
  *out_normalizer = NULL;

  // Parse the precompiled_charsmap format.
  if (data.data_length < 4) {
    IREE_RETURN_AND_END_ZONE(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "precompiled data too short: %" PRIhsz " bytes",
                             data.data_length));
  }

  uint32_t trie_size_bytes = iree_unaligned_load_le_u32(data.data);
  if (trie_size_bytes % sizeof(uint32_t) != 0) {
    IREE_RETURN_AND_END_ZONE(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "precompiled trie size not aligned: %u bytes",
                             trie_size_bytes));
  }
  if (trie_size_bytes > data.data_length - 4) {
    IREE_RETURN_AND_END_ZONE(
        z0, iree_make_status(
                IREE_STATUS_INVALID_ARGUMENT,
                "precompiled trie size invalid: %u bytes (have %" PRIhsz ")",
                trie_size_bytes, data.data_length));
  }
  uint32_t trie_count = trie_size_bytes / sizeof(uint32_t);
  iree_host_size_t pool_length = data.data_length - 4 - trie_size_bytes;

  // Calculate single allocation size.
  iree_host_size_t struct_size =
      iree_sizeof_struct(iree_tokenizer_precompiled_normalizer_t);
  iree_host_size_t data_size = trie_size_bytes + pool_length;
  if (data_size > IREE_HOST_SIZE_MAX - struct_size) {
    IREE_RETURN_AND_END_ZONE(
        z0,
        iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                         "precompiled normalizer allocation size overflow"));
  }
  iree_host_size_t total_size = struct_size + data_size;

  // Validate the external charsmap before allocating.
  const uint8_t* input_trie_data = data.data + 4;
  const uint8_t* input_pool = data.data + 4 + trie_size_bytes;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_tokenizer_precompiled_trie_validate(input_trie_data, trie_count,
                                                   input_pool, pool_length));

  // Single allocation for normalizer + trie + pool.
  iree_tokenizer_precompiled_normalizer_t* normalizer = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc_uninitialized(allocator, total_size,
                                              (void**)&normalizer));

  memset(normalizer, 0, sizeof(*normalizer));

  iree_tokenizer_normalizer_initialize(
      &normalizer->base, &iree_tokenizer_precompiled_normalizer_vtable,
      sizeof(iree_tokenizer_precompiled_state_t));
  normalizer->allocator = allocator;

  normalizer->trie_count = trie_count;
  normalizer->trie = (uint32_t*)((uint8_t*)normalizer + struct_size);
  for (uint32_t i = 0; i < trie_count; ++i) {
    normalizer->trie[i] =
        iree_tokenizer_precompiled_load_trie_unit(input_trie_data, i);
  }
  normalizer->pool = (char*)(normalizer->trie + trie_count);
  memcpy(normalizer->pool, input_pool, pool_length);

  // Many charsmaps have longer keys starting with printable ASCII but
  // leave individual printable scalars unchanged. Establish that once.
  normalizer->ascii_passthrough = true;
  for (char c = ' '; trie_count && c < 0x7F; ++c) {
    if (iree_tokenizer_precompiled_lookup(normalizer, &c, 1)) {
      normalizer->ascii_passthrough = false;
      break;
    }
  }

  *out_normalizer = &normalizer->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_precompiled_normalizer_destroy(
    iree_tokenizer_normalizer_t* base_normalizer) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_precompiled_normalizer_t* normalizer =
      (iree_tokenizer_precompiled_normalizer_t*)base_normalizer;
  iree_allocator_t allocator = normalizer->allocator;
  iree_allocator_free(allocator, normalizer);
  IREE_TRACE_ZONE_END(z0);
}

//===----------------------------------------------------------------------===//
// State Management
//===----------------------------------------------------------------------===//

static iree_status_t iree_tokenizer_precompiled_state_initialize(
    const iree_tokenizer_normalizer_t* base_normalizer, void* storage,
    iree_tokenizer_normalizer_state_t** out_state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_precompiled_state_t* state =
      (iree_tokenizer_precompiled_state_t*)storage;

  memset(state, 0, sizeof(*state));
  state->base.normalizer = base_normalizer;

  *out_state = &state->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_precompiled_state_deinitialize(
    iree_tokenizer_normalizer_state_t* base_state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  // No resources to release.
  (void)base_state;
  IREE_TRACE_ZONE_END(z0);
}

//===----------------------------------------------------------------------===//
// Streaming Normalization
//===----------------------------------------------------------------------===//

// Transforms a resolved key and drains it into the available output credit.
// On a short write, both the cursor into the key and the exact output suffix
// survive. The key cannot be overwritten until all borrowed bytes drain.
static bool iree_tokenizer_precompiled_flush(
    iree_tokenizer_precompiled_state_t* state,
    iree_mutable_string_view_t output, iree_host_size_t* written) {
  const iree_tokenizer_precompiled_normalizer_t* normalizer =
      (const iree_tokenizer_precompiled_normalizer_t*)state->base.normalizer;
  while (state->pending.size || state->key_offset < state->key_length) {
    if (!state->pending.size) {
      const char* key = state->key + state->key_offset;
      uint8_t scalar_length =
          (uint8_t)iree_unicode_utf8_sequence_length((uint8_t)*key);
      uint8_t length = state->scalar_only || state->key_offset
                           ? scalar_length
                           : state->key_length;
      const char* replacement =
          iree_tokenizer_precompiled_lookup(normalizer, key, length);
      if (replacement) {
        state->pending = iree_make_cstring_view(replacement);
      } else {
        // A whole-key miss rules out every prefix, including the first
        // scalar. Emit that scalar and look up the rest independently.
        length = scalar_length;
        state->pending = iree_make_string_view(key, length);
      }
      state->key_offset += length;
    }

    iree_host_size_t count =
        iree_min(state->pending.size, output.size - *written);
    if (count) {
      memcpy(output.data + *written, state->pending.data, count);
      *written += count;
      state->pending.data += count;
      state->pending.size -= count;
    }
    if (state->pending.size) {
      break;
    }
  }
  if (state->pending.size) {
    return false;
  }
  state->key_length = 0;
  state->key_offset = 0;
  return true;
}

static iree_status_t iree_tokenizer_precompiled_state_process(
    iree_tokenizer_normalizer_state_t* base_state, iree_string_view_t input,
    iree_mutable_string_view_t output, iree_tokenizer_normalizer_flags_t flags,
    iree_host_size_t* IREE_RESTRICT out_consumed,
    iree_host_size_t* IREE_RESTRICT out_written) {
  (void)flags;
  iree_tokenizer_precompiled_state_t* state =
      (iree_tokenizer_precompiled_state_t*)base_state;
  const iree_tokenizer_precompiled_normalizer_t* normalizer =
      (const iree_tokenizer_precompiled_normalizer_t*)base_state->normalizer;
  *out_consumed = 0;
  *out_written = 0;
  if (normalizer->trie_count == 0) {
    iree_host_size_t length = iree_min(input.size, output.size);
    if (length) {
      memcpy(output.data, input.data, length);
    }
    *out_consumed = length;
    *out_written = length;
    return iree_ok_status();
  }

  // An empty feed may drain a resolved replacement, but only finalize or
  // another scalar can decide the fate of an open short grapheme.
  if (state->key_offset &&
      !iree_tokenizer_precompiled_flush(state, output, out_written)) {
    return iree_ok_status();
  }

  iree_host_size_t position = 0;
  while (position < input.size && *out_written < output.size) {
    iree_host_size_t next_position = position;
    uint32_t codepoint = iree_unicode_utf8_decode(input, &next_position);
    const char* scalar = input.data + position;
    uint8_t length = (uint8_t)(next_position - position);
    if (codepoint == IREE_UNICODE_REPLACEMENT_CHAR && length == 1) {
      scalar = "\xEF\xBF\xBD";
      length = 3;
    }

    // Inspect the boundary before consuming the scalar. A short write
    // leaves it with the caller and keeps the previous boundary context.
    iree_unicode_grapheme_state_t next = state->grapheme;
    bool boundary = iree_unicode_grapheme_advance(&next, codepoint);
    if (!boundary &&
        state->key_length + length > IREE_TOKENIZER_PRECOMPILED_MAX_KEY) {
      state->scalar_only = true;
    }
    if (boundary || state->scalar_only) {
      if (!iree_tokenizer_precompiled_flush(state, output, out_written)) {
        break;
      }
      state->scalar_only = !boundary;
    }
    state->grapheme = next;

    // Consecutive printable ASCII scalars always break apart. Once the
    // first boundary is known, copy the run and retain its last byte in
    // case a combining mark follows in this feed or the next.
    if (boundary && normalizer->ascii_passthrough && codepoint >= 0x20 &&
        codepoint < 0x7F) {
      iree_host_size_t count = iree_unicode_ascii_range_prefix_length(
          input.data + next_position,
          iree_min(input.size - next_position, output.size - *out_written),
          0x20, 0x7E);
      if (count) {
        memcpy(output.data + *out_written, scalar, count);
        *out_written += count;
        scalar += count;
        next_position += count;
      }
    }
    memcpy(state->key + state->key_length, scalar, length);
    state->key_length += length;
    position = next_position;
  }
  *out_consumed = position;
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_precompiled_state_finalize(
    iree_tokenizer_normalizer_state_t* base_state,
    iree_mutable_string_view_t output,
    iree_host_size_t* IREE_RESTRICT out_written) {
  iree_tokenizer_precompiled_state_t* state =
      (iree_tokenizer_precompiled_state_t*)base_state;
  *out_written = 0;
  if (iree_tokenizer_precompiled_flush(state, output, out_written)) {
    state->grapheme = (iree_unicode_grapheme_state_t){0};
    state->scalar_only = false;
  }
  return iree_ok_status();
}

static bool iree_tokenizer_precompiled_state_has_pending(
    const iree_tokenizer_normalizer_state_t* base_state) {
  const iree_tokenizer_precompiled_state_t* state =
      (const iree_tokenizer_precompiled_state_t*)base_state;
  // An unresolved key must also flush before an extracted token can pass.
  return state->key_length != 0;
}

static const iree_tokenizer_normalizer_vtable_t
    iree_tokenizer_precompiled_normalizer_vtable = {
        .destroy = iree_tokenizer_precompiled_normalizer_destroy,
        .state_initialize = iree_tokenizer_precompiled_state_initialize,
        .state_deinitialize = iree_tokenizer_precompiled_state_deinitialize,
        .state_process = iree_tokenizer_precompiled_state_process,
        .state_finalize = iree_tokenizer_precompiled_state_finalize,
        .state_has_pending = iree_tokenizer_precompiled_state_has_pending,
};
