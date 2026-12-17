// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/special_tokens.h"

#include <string.h>

//===----------------------------------------------------------------------===//
// Special Tokens Lifecycle
//===----------------------------------------------------------------------===//

void iree_tokenizer_special_tokens_initialize(
    iree_tokenizer_special_tokens_t* out_special_tokens) {
  IREE_TRACE_ZONE_BEGIN(z0);
  memset(out_special_tokens, 0, sizeof(*out_special_tokens));
  memset(out_special_tokens->first_byte_to_bucket,
         IREE_TOKENIZER_SPECIAL_TOKENS_NO_BUCKET,
         sizeof(out_special_tokens->first_byte_to_bucket));
  IREE_TRACE_ZONE_END(z0);
}

void iree_tokenizer_special_tokens_deinitialize(
    iree_tokenizer_special_tokens_t* special_tokens) {
  if (!special_tokens) {
    return;
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_allocator_free(special_tokens->allocator, special_tokens->slab);
  memset(special_tokens, 0, sizeof(*special_tokens));
  IREE_TRACE_ZONE_END(z0);
}

//===----------------------------------------------------------------------===//
// Builder
//===----------------------------------------------------------------------===//

// Ensures entry array has capacity for at least |min_capacity| entries.
static iree_status_t iree_tokenizer_special_tokens_builder_reserve_entries(
    iree_tokenizer_special_tokens_builder_t* builder,
    iree_host_size_t min_capacity) {
  if (builder->entry_capacity >= min_capacity) {
    return iree_ok_status();
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_grow_array(
              builder->allocator, iree_max(16, min_capacity),
              sizeof(iree_tokenizer_special_tokens_builder_entry_t),
              &builder->entry_capacity, (void**)&builder->entries));
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

// Ensures string table has capacity for at least |min_capacity| bytes.
static iree_status_t iree_tokenizer_special_tokens_builder_reserve_strings(
    iree_tokenizer_special_tokens_builder_t* builder,
    iree_host_size_t min_capacity) {
  if (builder->string_capacity >= min_capacity) {
    return iree_ok_status();
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_allocator_grow_array(builder->allocator, iree_max(256, min_capacity),
                                /*element_size=*/1, &builder->string_capacity,
                                (void**)&builder->string_data));
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

void iree_tokenizer_special_tokens_builder_initialize(
    iree_allocator_t allocator,
    iree_tokenizer_special_tokens_builder_t* out_builder) {
  IREE_ASSERT_ARGUMENT(out_builder);
  IREE_TRACE_ZONE_BEGIN(z0);
  memset(out_builder, 0, sizeof(*out_builder));
  out_builder->allocator = allocator;
  IREE_TRACE_ZONE_END(z0);
}

iree_status_t iree_tokenizer_special_tokens_builder_add(
    iree_tokenizer_special_tokens_builder_t* builder,
    iree_string_view_t content, iree_tokenizer_token_id_t token_id,
    iree_tokenizer_special_token_flags_t flags) {
  IREE_ASSERT_ARGUMENT(builder);

  // Validate content.
  if (content.size == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "special token content cannot be empty");
  }
  if (content.size > 255) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "special token content exceeds maximum length of 255 bytes");
  }

  // Check for string_size overflow before addition.
  if (builder->string_size > UINT32_MAX - content.size) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "string table overflow");
  }

  // Ensure capacity for one more entry.
  IREE_RETURN_IF_ERROR(iree_tokenizer_special_tokens_builder_reserve_entries(
      builder, builder->entry_count + 1));

  // Ensure capacity for the string content.
  iree_host_size_t min_string_capacity = builder->string_size + content.size;
  IREE_RETURN_IF_ERROR(iree_tokenizer_special_tokens_builder_reserve_strings(
      builder, min_string_capacity));

  // Append string to string table.
  memcpy(builder->string_data + builder->string_size, content.data,
         content.size);

  // Add entry.
  iree_tokenizer_special_tokens_builder_entry_t* entry =
      &builder->entries[builder->entry_count];
  entry->id = token_id;
  entry->string_offset = (uint32_t)builder->string_size;
  entry->string_length = (uint16_t)content.size;
  entry->flags = flags;

  builder->string_size += content.size;
  builder->entry_count++;

  return iree_ok_status();
}

void iree_tokenizer_special_tokens_builder_deinitialize(
    iree_tokenizer_special_tokens_builder_t* builder) {
  if (!builder) {
    return;
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_allocator_free(builder->allocator, builder->entries);
  iree_allocator_free(builder->allocator, builder->string_data);
  memset(builder, 0, sizeof(*builder));
  IREE_TRACE_ZONE_END(z0);
}

// Compares two entries for sorting: first byte ascending, then length
// descending (for longest-match), then lexicographic for determinism.
// |string_data| is passed explicitly for thread safety.
static int iree_tokenizer_special_tokens_compare_entries(
    const iree_tokenizer_special_tokens_builder_entry_t* ea,
    const iree_tokenizer_special_tokens_builder_entry_t* eb,
    const uint8_t* string_data) {
  // Primary: first byte ascending.
  uint8_t first_a = string_data[ea->string_offset];
  uint8_t first_b = string_data[eb->string_offset];
  if (first_a != first_b) {
    return (int)first_a - (int)first_b;
  }

  // Secondary: length descending (longer first for longest-match).
  if (ea->string_length != eb->string_length) {
    return (int)eb->string_length - (int)ea->string_length;
  }

  // Tertiary: lexicographic for determinism.
  return memcmp(string_data + ea->string_offset,
                string_data + eb->string_offset, ea->string_length);
}

// Thread-safe insertion sort with explicit context. Uses O(n²) insertion sort
// which is fast for small arrays (special tokens are typically <1000 entries).
// Avoids qsort global variable thread safety issues.
static void iree_tokenizer_special_tokens_sort_entries(
    iree_tokenizer_special_tokens_builder_entry_t* entries,
    iree_host_size_t entry_count, const uint8_t* string_data) {
  for (iree_host_size_t i = 1; i < entry_count; ++i) {
    iree_tokenizer_special_tokens_builder_entry_t key = entries[i];
    iree_host_size_t j = i;
    while (j > 0 && iree_tokenizer_special_tokens_compare_entries(
                        &key, &entries[j - 1], string_data) < 0) {
      entries[j] = entries[j - 1];
      --j;
    }
    entries[j] = key;
  }
}

// Computes longest common prefix between two strings, capped at 4 bytes.
static iree_host_size_t iree_tokenizer_compute_common_prefix(
    const uint8_t* a, iree_host_size_t a_length, const uint8_t* b,
    iree_host_size_t b_length) {
  iree_host_size_t max_length = iree_min(iree_min(a_length, b_length), 4);
  for (iree_host_size_t i = 0; i < max_length; ++i) {
    if (a[i] != b[i]) {
      return i;
    }
  }
  return max_length;
}

// Counts distinct first bytes in sorted entries to validate bucket limit.
static iree_host_size_t iree_tokenizer_special_tokens_count_buckets(
    const iree_tokenizer_special_tokens_builder_entry_t* entries,
    iree_host_size_t entry_count, const uint8_t* string_data) {
  if (entry_count == 0) {
    return 0;
  }
  iree_host_size_t bucket_count = 1;
  uint8_t prev_first = string_data[entries[0].string_offset];
  for (iree_host_size_t i = 1; i < entry_count; ++i) {
    uint8_t curr_first = string_data[entries[i].string_offset];
    if (curr_first != prev_first) {
      ++bucket_count;
      prev_first = curr_first;
    }
  }
  return bucket_count;
}

iree_status_t iree_tokenizer_special_tokens_builder_build(
    iree_tokenizer_special_tokens_builder_t* builder,
    iree_allocator_t allocator,
    iree_tokenizer_special_tokens_t* out_special_tokens) {
  IREE_ASSERT_ARGUMENT(builder);
  IREE_ASSERT_ARGUMENT(out_special_tokens);

  // Always initialize output so callers get a valid zeroed struct even when
  // building from an empty builder.
  iree_tokenizer_special_tokens_initialize(out_special_tokens);

  // Empty case: nothing to allocate.
  if (builder->entry_count == 0) {
    return iree_ok_status();
  }

  // Validate entry count fits in uint16_t (bucket start/end indices).
  if (builder->entry_count > UINT16_MAX) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "too many special tokens: %" PRIhsz " > %u",
                            builder->entry_count, (unsigned)UINT16_MAX);
  }

  IREE_TRACE_ZONE_BEGIN(z0);

  // Sort entries by first byte, then by length descending.
  // Uses thread-safe insertion sort with explicit context (no global variable).
  iree_tokenizer_special_tokens_sort_entries(
      builder->entries, builder->entry_count, builder->string_data);

  // Validate bucket count before allocating.
  iree_host_size_t bucket_count = 0;
  bucket_count = iree_tokenizer_special_tokens_count_buckets(
      builder->entries, builder->entry_count, builder->string_data);
  if (bucket_count > IREE_TOKENIZER_SPECIAL_TOKENS_MAX_BUCKETS) {
    IREE_RETURN_AND_END_ZONE(
        z0, iree_make_status(
                IREE_STATUS_RESOURCE_EXHAUSTED,
                "too many distinct special token prefixes: %" PRIhsz " > %d",
                bucket_count, IREE_TOKENIZER_SPECIAL_TOKENS_MAX_BUCKETS));
  }

  // Compute B-string data size and min/max lengths.
  iree_host_size_t bstring_data_size = 0;
  iree_host_size_t min_length = IREE_HOST_SIZE_MAX;
  iree_host_size_t max_length = 0;
  for (iree_host_size_t i = 0; i < builder->entry_count; ++i) {
    iree_host_size_t length = builder->entries[i].string_length;
    iree_host_size_t entry_size = 0;
    if (!iree_host_size_checked_add(1, length, &entry_size) ||
        !iree_host_size_checked_add(bstring_data_size, entry_size,
                                    &bstring_data_size)) {
      IREE_RETURN_AND_END_ZONE(z0,
                               iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                                "B-string data size overflow"));
    }
    if (length < min_length) {
      min_length = length;
    }
    if (length > max_length) {
      max_length = length;
    }
  }

  // Keep typed arrays before byte arrays so every token count preserves
  // natural alignment without padding the slab.
  iree_host_size_t slab_size = 0;
  iree_host_size_t ids_offset = 0;
  iree_host_size_t flags_offset = 0;
  iree_host_size_t offsets_offset = 0;
  iree_host_size_t data_offset = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      IREE_STRUCT_LAYOUT(
          /*base_size=*/0, &slab_size,
          IREE_STRUCT_FIELD(builder->entry_count, iree_tokenizer_token_id_t,
                            &ids_offset),
          IREE_STRUCT_FIELD(builder->entry_count, uint32_t, &offsets_offset),
          IREE_STRUCT_FIELD(builder->entry_count,
                            iree_tokenizer_special_token_flags_t,
                            &flags_offset),
          IREE_STRUCT_FIELD(bstring_data_size, uint8_t, &data_offset)));

  // Allocate slab.
  void* slab = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(allocator, slab_size, &slab));

  // Set up pointers into slab.
  uint8_t* base = (uint8_t*)slab;
  iree_tokenizer_token_id_t* ids =
      (iree_tokenizer_token_id_t*)(base + ids_offset);
  iree_tokenizer_special_token_flags_t* flags =
      (iree_tokenizer_special_token_flags_t*)(base + flags_offset);
  uint32_t* bstring_offsets = (uint32_t*)(base + offsets_offset);
  uint8_t* bstring_data = base + data_offset;

  // Build buckets and populate slab data.
  uint8_t built_bucket_count = 0;
  iree_host_size_t data_write_pos = 0;
  iree_host_size_t token_index = 0;

  while (token_index < builder->entry_count) {
    // Start new bucket for this first byte.
    iree_tokenizer_special_tokens_bucket_t* bucket =
        &out_special_tokens->buckets[built_bucket_count];
    iree_host_size_t bucket_start = token_index;
    uint8_t first_byte =
        builder->string_data[builder->entries[token_index].string_offset];

    // Find all entries with same first byte.
    iree_host_size_t bucket_end = token_index;
    while (bucket_end < builder->entry_count) {
      uint8_t entry_first =
          builder->string_data[builder->entries[bucket_end].string_offset];
      if (entry_first != first_byte) {
        break;
      }
      ++bucket_end;
    }

    // Compute common prefix for bucket (up to 4 bytes).
    const uint8_t* first_content =
        builder->string_data + builder->entries[bucket_start].string_offset;
    iree_host_size_t first_len = builder->entries[bucket_start].string_length;
    iree_host_size_t prefix_length = iree_min(first_len, 4);

    for (iree_host_size_t i = bucket_start + 1; i < bucket_end; ++i) {
      const uint8_t* content =
          builder->string_data + builder->entries[i].string_offset;
      iree_host_size_t length = builder->entries[i].string_length;
      iree_host_size_t common = iree_tokenizer_compute_common_prefix(
          first_content, prefix_length, content, length);
      if (common < prefix_length) {
        prefix_length = common;
      }
    }
    if (prefix_length == 0) {
      prefix_length = 1;
    }

    // Populate bucket metadata.
    memcpy(bucket->prefix, first_content, prefix_length);
    bucket->prefix_length = (uint8_t)prefix_length;
    bucket->start = (uint16_t)bucket_start;
    bucket->end = (uint16_t)bucket_end;

    // Set first-byte index.
    out_special_tokens->first_byte_to_bucket[first_byte] = built_bucket_count;

    // Copy tokens to slab as B-strings, recording offsets for O(1) lookup.
    for (iree_host_size_t i = bucket_start; i < bucket_end; ++i) {
      iree_tokenizer_special_tokens_builder_entry_t* entry =
          &builder->entries[i];
      ids[i] = entry->id;
      flags[i] = entry->flags;
      out_special_tokens->has_lstrip |= iree_any_bit_set(
          entry->flags, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_LSTRIP);
      bstring_offsets[i] = (uint32_t)data_write_pos;  // O(1) lookup index.
      bstring_data[data_write_pos] = (uint8_t)entry->string_length;
      memcpy(&bstring_data[data_write_pos + 1],
             builder->string_data + entry->string_offset, entry->string_length);
      data_write_pos += 1 + entry->string_length;
    }

    ++built_bucket_count;
    token_index = bucket_end;
  }

  // Commit to output.
  out_special_tokens->count = builder->entry_count;
  out_special_tokens->max_length = max_length;
  out_special_tokens->min_length = min_length;
  out_special_tokens->bucket_count = built_bucket_count;
  out_special_tokens->slab = slab;
  out_special_tokens->ids = ids;
  out_special_tokens->flags = flags;
  out_special_tokens->bstring_offsets = bstring_offsets;
  out_special_tokens->data =
      iree_make_byte_span(bstring_data, bstring_data_size);
  out_special_tokens->allocator = allocator;

  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Matching
//===----------------------------------------------------------------------===//

// SINGLE_WORD checks ASCII boundaries in the available view.
static bool iree_tokenizer_is_word_boundary_byte(uint8_t byte) {
  return byte <= 0x2F || (byte >= 0x3A && byte <= 0x40) ||
         (byte >= 0x5B && byte <= 0x60) || (byte >= 0x7B && byte <= 0x7E);
}

static bool iree_tokenizer_special_tokens_flags_allow_match(
    iree_tokenizer_special_token_flags_t flags, iree_string_view_t input,
    iree_host_size_t start, iree_host_size_t end) {
  if (!iree_any_bit_set(flags, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_SINGLE_WORD)) {
    return true;
  }
  if (start > 0) {
    // A trailing UTF-8 continuation byte does not identify the character.
    uint8_t previous = (uint8_t)input.data[start - 1];
    if (previous < 0x80 && !iree_tokenizer_is_word_boundary_byte(previous)) {
      return false;
    }
  }
  return end == input.size ||
         iree_tokenizer_is_word_boundary_byte((uint8_t)input.data[end]);
}

iree_tokenizer_special_token_match_t iree_tokenizer_special_tokens_find(
    const iree_tokenizer_special_tokens_t* tokens, iree_string_view_t input,
    bool span_complete) {
  iree_host_size_t position = 0;
  while (position < input.size) {
    position += iree_tokenizer_special_tokens_safe_prefix_length(
        tokens, iree_string_view_substr(input, position, IREE_HOST_SIZE_MAX));
    if (position == input.size) {
      break;
    }
    const uint8_t* bytes = (const uint8_t*)input.data + position;
    iree_host_size_t remaining = input.size - position;
    const iree_tokenizer_special_tokens_bucket_t* bucket =
        &tokens->buckets[tokens->first_byte_to_bucket[bytes[0]]];
    // The first byte is known. Comparing a common prefix only pays off
    // when it can reject multiple entries.
    if (bucket->prefix_length == 1 || bucket->end - bucket->start == 1 ||
        memcmp(bytes, bucket->prefix,
               iree_min(remaining, bucket->prefix_length)) == 0) {
      // Entries are ordered longest first. A viable longer spelling takes
      // precedence over an exact shorter one until the span ends.
      for (uint16_t i = bucket->start; i < bucket->end; ++i) {
        iree_string_view_t content =
            iree_tokenizer_special_tokens_content(tokens, i);
        if (span_complete && content.size > remaining) {
          continue;
        }
        if (memcmp(bytes, content.data, iree_min(remaining, content.size)) ==
            0) {
          if (content.size <= remaining &&
              !iree_tokenizer_special_tokens_flags_allow_match(
                  tokens->flags[i], input, position, position + content.size)) {
            continue;
          }
          return (iree_tokenizer_special_token_match_t){
              .offset = position,
              .index = i,
              .complete = content.size <= remaining,
          };
        }
      }
    }
    // A later match can start anywhere in the rejected prefix.
    ++position;
  }
  return (iree_tokenizer_special_token_match_t){.offset = input.size};
}
