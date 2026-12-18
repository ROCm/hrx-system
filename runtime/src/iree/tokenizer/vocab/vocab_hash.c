// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/vocab/vocab_hash.h"

#include "iree/base/api.h"
#include "iree/base/internal/math.h"

// Include intrinsics headers for hardware-accelerated CRC32C.
#if defined(IREE_ARCH_X86_32) || defined(IREE_ARCH_X86_64)
#if defined(IREE_COMPILER_MSVC)
#include <intrin.h>
#else
#include <nmmintrin.h>  // SSE4.2 CRC32 intrinsics.
#endif                  // IREE_COMPILER_MSVC
#define IREE_TOKENIZER_HAS_CRC32C 1
#endif  // IREE_ARCH_X86_*

//===----------------------------------------------------------------------===//
// Hash Function
//===----------------------------------------------------------------------===//

#if defined(IREE_TOKENIZER_HAS_CRC32C)

// CRC32C hash using SSE4.2 hardware instructions.
// Processes 8 bytes at a time for maximum throughput.
#if defined(IREE_COMPILER_MSVC)
static inline uint32_t iree_tokenizer_hash(iree_string_view_t text) {
#else
__attribute__((target("sse4.2"))) static inline uint32_t iree_tokenizer_hash(
    iree_string_view_t text) {
#endif
  uint32_t crc = 0xFFFFFFFFu;
  const uint8_t* p = (const uint8_t*)text.data;
  iree_host_size_t length = text.size;

#if defined(IREE_ARCH_X86_64)
  // Process 8 bytes at a time on 64-bit.
  // Use memcpy for potentially unaligned access (compiler optimizes to single
  // load on x86 where unaligned access is supported).
  while (length >= 8) {
    uint64_t value = 0;
    memcpy(&value, p, sizeof(value));
    crc = (uint32_t)_mm_crc32_u64(crc, value);
    p += 8;
    length -= 8;
  }
#endif  // IREE_ARCH_X86_64

  // Process 4 bytes at a time.
  while (length >= 4) {
    uint32_t value = 0;
    memcpy(&value, p, sizeof(value));
    crc = _mm_crc32_u32(crc, value);
    p += 4;
    length -= 4;
  }

  // Process remaining bytes.
  while (length > 0) {
    crc = _mm_crc32_u8(crc, *p++);
    length--;
  }

  return crc;
}

#else  // !IREE_TOKENIZER_HAS_CRC32C

// FNV-1a fallback hash function for platforms without CRC32C.
static inline uint32_t iree_tokenizer_hash(iree_string_view_t text) {
  uint32_t hash = 2166136261u;  // FNV offset basis.
  for (iree_host_size_t i = 0; i < text.size; ++i) {
    hash ^= (uint8_t)text.data[i];
    hash *= 16777619u;  // FNV prime.
  }
  return hash;
}

#endif  // IREE_TOKENIZER_HAS_CRC32C

//===----------------------------------------------------------------------===//
// Internal Types
//===----------------------------------------------------------------------===//

struct iree_tokenizer_vocab_hash_t {
  // Owns standalone tables. Embedded indices borrow their storage.
  iree_allocator_t allocator;
  // Borrowed ID-indexed token records.
  const iree_tokenizer_token_t* tokens;
  // Borrowed spelling bytes referenced by the records.
  const char* string_data;
  // Power-of-two slot count minus one, sized by the number of occupied IDs.
  iree_host_size_t slot_mask;
  // Low bits sufficient for every ID and one reserved value, including gaps.
  uint32_t id_mask;
  // High hash bits and low ID bits. UINT32_MAX is always an empty slot.
  uint32_t slots[];
};

static inline iree_string_view_t iree_tokenizer_token_string(
    const iree_tokenizer_vocab_hash_t* hash, iree_host_size_t id) {
  const iree_tokenizer_token_t* token = &hash->tokens[id];
  return iree_make_string_view(hash->string_data + token->string_offset,
                               token->string_length);
}

//===----------------------------------------------------------------------===//
// Embedded Storage
//===----------------------------------------------------------------------===//

iree_status_t iree_tokenizer_vocab_hash_storage_size(
    iree_host_size_t token_count, uint8_t load_percent,
    iree_host_size_t* out_size) {
  IREE_ASSERT_ARGUMENT(out_size);
  *out_size = 0;
  if (token_count > (uint32_t)INT32_MAX + 1u) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "token count exceeds the ID range");
  }
  // Leave at least 10% of the slots empty to terminate every probe chain.
  load_percent = iree_min(90, iree_max(1, load_percent));
  uint64_t min_slots =
      ((uint64_t)token_count * 100 + load_percent - 1) / load_percent;
  uint64_t slot_count = iree_math_round_up_to_pow2_u64(iree_max(4u, min_slots));
  if (slot_count > IREE_HOST_SIZE_MAX / sizeof(uint32_t) ||
      !iree_host_size_checked_mul_add(sizeof(iree_tokenizer_vocab_hash_t),
                                      (iree_host_size_t)slot_count,
                                      sizeof(uint32_t), out_size)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "hash table storage size overflow");
  }
  return iree_ok_status();
}

iree_tokenizer_vocab_hash_t* iree_tokenizer_vocab_hash_initialize(
    const iree_tokenizer_token_t* tokens, iree_host_size_t id_count,
    iree_const_byte_span_t string_table, iree_byte_span_t storage) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_vocab_hash_t* hash =
      (iree_tokenizer_vocab_hash_t*)storage.data;
  hash->allocator = iree_allocator_null();
  hash->tokens = tokens;
  hash->string_data = string_table.data ? (const char*)string_table.data : "";
  iree_host_size_t slot_bytes = storage.data_length - sizeof(*hash);
  hash->slot_mask = slot_bytes / sizeof(uint32_t) - 1;
  // Include id_count itself so that all-ones low bits can never name a
  // token, even when a dense vocabulary has exactly a power of two IDs.
  hash->id_mask =
      (uint32_t)(iree_math_round_up_to_pow2_u64((uint64_t)id_count + 1) - 1);
  memset(hash->slots, 0xFF, slot_bytes);

  // Keep early IDs near their home slots. These tend to be the most
  // frequently queried atoms in a ranked vocabulary.
  for (iree_host_size_t i = 0; i < id_count; ++i) {
    if (iree_any_bit_set(tokens[i].attributes,
                         IREE_TOKENIZER_TOKEN_ATTR_UNUSED)) {
      continue;
    }
    uint32_t h = iree_tokenizer_hash(iree_tokenizer_token_string(hash, i));
    iree_host_size_t slot_index = h & hash->slot_mask;

    // A repeated spelling must find its highest eligible ID first, as in
    // the prefix trie. Place the new ID ahead of matching fingerprints and
    // shift those entries forward in their original order. Even distinct
    // keys remain reachable as no entry moves past an empty slot. Lookup
    // still compares the full spelling and can skip excluded IDs.
    uint32_t slot = (h & ~hash->id_mask) | (uint32_t)i;
    uint32_t previous;
    while ((previous = hash->slots[slot_index]) != UINT32_MAX) {
      if (((previous ^ slot) & ~hash->id_mask) == 0) {
        hash->slots[slot_index] = slot;
        slot = previous;
      }
      slot_index = (slot_index + 1) & hash->slot_mask;
    }
    hash->slots[slot_index] = slot;
  }
  IREE_TRACE_ZONE_END(z0);
  return hash;
}

//===----------------------------------------------------------------------===//
// Build / Free
//===----------------------------------------------------------------------===//

iree_status_t iree_tokenizer_vocab_hash_build(
    const iree_tokenizer_token_t* tokens, iree_host_size_t id_count,
    iree_const_byte_span_t string_table, uint8_t load_percent,
    iree_allocator_t allocator, iree_tokenizer_vocab_hash_t** out_hash) {
  IREE_ASSERT_ARGUMENT(out_hash);
  *out_hash = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  if (id_count > (uint32_t)INT32_MAX + 1u) {
    IREE_RETURN_AND_END_ZONE(
        z0, iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                             "token count exceeds the ID range"));
  }

  // Standalone tables borrow caller-supplied records. Check their spelling
  // ranges once and count only occupied slots, as the vocabulary builder does.
  iree_host_size_t token_count = 0;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < id_count; ++i) {
    const iree_tokenizer_token_t* token = &tokens[i];
    if (iree_any_bit_set(token->attributes, IREE_TOKENIZER_TOKEN_ATTR_UNUSED)) {
      continue;
    }
    if (token->string_offset > string_table.data_length ||
        token->string_length >
            string_table.data_length - token->string_offset) {
      status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                           "token %" PRIhsz " exceeds the string table", i);
      break;
    }
    ++token_count;
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, status);

  iree_host_size_t storage_size = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_tokenizer_vocab_hash_storage_size(token_count, load_percent,
                                                 &storage_size));

  void* storage = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, iree_allocator_malloc_uninitialized(
                                            allocator, storage_size, &storage));
  iree_tokenizer_vocab_hash_t* hash = iree_tokenizer_vocab_hash_initialize(
      tokens, id_count, string_table,
      iree_make_byte_span(storage, storage_size));
  hash->allocator = allocator;

  *out_hash = hash;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

void iree_tokenizer_vocab_hash_free(iree_tokenizer_vocab_hash_t* hash) {
  if (!hash) {
    return;
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_allocator_free(hash->allocator, hash);
  IREE_TRACE_ZONE_END(z0);
}

//===----------------------------------------------------------------------===//
// Lookup
//===----------------------------------------------------------------------===//

int32_t iree_tokenizer_vocab_hash_lookup_excluding(
    const iree_tokenizer_vocab_hash_t* hash, iree_string_view_t text,
    iree_tokenizer_token_attr_t excluded_attrs) {
  if (!hash) {
    return -1;
  }

  uint32_t h = iree_tokenizer_hash(text);
  iree_host_size_t slot_index = h & hash->slot_mask;

  // Reject hash mismatches without fetching a token. The full spelling
  // decides equality, even when the ID range leaves very few hash bits.
  uint32_t slot;
  while ((slot = hash->slots[slot_index]) != UINT32_MAX) {
    if (((slot ^ h) & ~hash->id_mask) == 0) {
      uint32_t id = slot & hash->id_mask;
      if (!iree_any_bit_set(hash->tokens[id].attributes, excluded_attrs) &&
          iree_string_view_equal(iree_tokenizer_token_string(hash, id), text)) {
        return (int32_t)id;
      }
    }
    slot_index = (slot_index + 1) & hash->slot_mask;
  }

  return -1;  // Not found.
}
