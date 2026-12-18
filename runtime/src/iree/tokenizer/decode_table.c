// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/decode_table.h"

#include <string.h>

// Maps one form starting at the vocabulary spelling. Intermediate slices
// may borrow scratch. A terminal byte stage classifies the transformed
// spelling, which can differ between first and ordinary positions.
static iree_tokenizer_decoder_form_t iree_tokenizer_decode_table_form(
    const iree_tokenizer_decoder_t* decoder, iree_string_view_t spelling,
    iree_tokenizer_token_attr_t attributes, bool first,
    iree_mutable_string_view_t scratch) {
  iree_tokenizer_decoder_form_t form = {.bytes = spelling};
  if (!iree_any_bit_set(attributes, IREE_TOKENIZER_TOKEN_ATTR_PREDECODED)) {
    decoder->vtable->predecode(decoder, first, scratch, &form);
  }
  return form;
}

// First forms often omit a separator and can share the ordinary suffix.
// The comparison is over bytes (including NUL), independent of whether
// either form will be interpreted as raw bytes.
static bool iree_tokenizer_decode_table_shares_bytes(
    iree_string_view_t ordinary, iree_string_view_t first) {
  return first.size <= ordinary.size &&
         memcmp(ordinary.data + ordinary.size - first.size, first.data,
                first.size) == 0;
}

iree_status_t iree_tokenizer_decode_table_initialize(
    const iree_tokenizer_decoder_t* decoder,
    const iree_tokenizer_vocab_t* vocab, iree_allocator_t allocator,
    iree_tokenizer_pre_decoded_t* out_table) {
  *out_table = (iree_tokenizer_pre_decoded_t){0};
  if (!decoder || !vocab || !decoder->vtable->predecode ||
      !decoder->capabilities) {
    return iree_ok_status();
  }
  const iree_host_size_t capacity = iree_tokenizer_vocab_capacity(vocab);
  if (!capacity) {
    return iree_ok_status();
  }
  const bool positional =
      iree_any_bit_set(decoder->capabilities,
                       IREE_TOKENIZER_DECODER_CAPABILITY_POSITION_SENSITIVE);
  const bool byte_level = iree_any_bit_set(
      decoder->capabilities,
      IREE_TOKENIZER_DECODER_CAPABILITY_STATELESS_EXCEPT_PARTIAL_UTF8);

  // Vocabulary spellings have 16-bit lengths. Independent prefixes shrink
  // in place. WordPiece and spaced Join can add a separator. ByteLevel
  // needs a disjoint destination for UTF-8 repair (at most 3x).
  const iree_host_size_t form_size =
      (byte_level ? 4 : 1) * iree_tokenizer_vocab_max_token_length(vocab) + 1;
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, (int64_t)capacity);
  char* scratch = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc_uninitialized(
              allocator, form_size * (positional ? 2 : 1), (void**)&scratch));
  const iree_mutable_string_view_t ordinary_storage =
      iree_make_mutable_string_view(scratch, form_size);
  const iree_mutable_string_view_t first_storage =
      iree_make_mutable_string_view(scratch + form_size,
                                    positional ? form_size : 0);

  // Measure the two byte ranges and the ID interval covered by the
  // ordinary raw bitmap. A first-only raw form needs no bitmap entry.
  uint64_t ordinary_size = 0;
  uint64_t distinct_size = 0;
  iree_tokenizer_pre_decoded_t table = {0};
  table.is_byte_level = byte_level;
  const iree_tokenizer_token_t* tokens = iree_tokenizer_vocab_tokens(vocab);
  for (iree_host_size_t id = 0; id < capacity; ++id) {
    iree_string_view_t spelling =
        iree_tokenizer_vocab_token_text(vocab, (int32_t)id);
    if (!spelling.data) {
      continue;
    }
    iree_tokenizer_decoder_form_t ordinary = iree_tokenizer_decode_table_form(
        decoder, spelling, tokens[id].attributes, false, ordinary_storage);
    ordinary_size += ordinary.bytes.size;
    if (ordinary.is_raw) {
      table.has_raw = true;
      if (!table.raw_id_span) {
        table.raw_first_id = (uint32_t)id;
      }
      table.raw_id_span = (uint32_t)id - table.raw_first_id + 1;
    } else {
      table.maximum_token_length =
          iree_max(table.maximum_token_length, ordinary.bytes.size);
    }
    if (positional) {
      iree_tokenizer_decoder_form_t first = iree_tokenizer_decode_table_form(
          decoder, spelling, tokens[id].attributes, true, first_storage);
      if (first.is_raw) {
        table.has_raw = true;
      } else {
        table.maximum_token_length =
            iree_max(table.maximum_token_length, first.bytes.size);
      }
      if (!iree_tokenizer_decode_table_shares_bytes(ordinary.bytes,
                                                    first.bytes)) {
        distinct_size += first.bytes.size;
      }
    }
  }

  // Offsets cover both data ranges. All per-ID lengths fit in 31 bits.
  const iree_host_size_t bitmap_size = (table.raw_id_span + 7u) / 8u;
  iree_host_size_t slab_size = 0;
  iree_host_size_t first_offset = 0;
  iree_host_size_t data_offset = 0;
  iree_host_size_t bitmap_offset = 0;
  iree_status_t status = iree_ok_status();
  if (ordinary_size + distinct_size > UINT32_MAX) {
    status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "decoded vocabulary exceeds table capacity");
  } else {
    status = IREE_STRUCT_LAYOUT(
        0, &slab_size, IREE_STRUCT_FIELD_FAM(capacity + 1, uint32_t),
        IREE_STRUCT_FIELD(positional ? capacity : 0,
                          iree_tokenizer_decoded_span_t, &first_offset),
        IREE_STRUCT_FIELD((iree_host_size_t)(ordinary_size + distinct_size),
                          uint8_t, &data_offset),
        IREE_STRUCT_FIELD(bitmap_size, uint8_t, &bitmap_offset));
  }
  if (iree_status_is_ok(status)) {
    status =
        iree_allocator_malloc_uninitialized(allocator, slab_size, &table.slab);
  }
  if (iree_status_is_ok(status)) {
    uint8_t* slab = (uint8_t*)table.slab;
    table.offsets = (uint32_t*)slab;
    if (positional) {
      table.first_tokens =
          (iree_tokenizer_decoded_span_t*)(slab + first_offset);
    }
    uint8_t* data = slab + data_offset;
    table.data = data;
    uint8_t* bitmap = slab + bitmap_offset;
    if (bitmap_size) {
      memset(bitmap, 0, bitmap_size);
      table.raw_bitmap = bitmap;
    }

    // Populate both forms. Each ID contributes an offset, even a hole.
    uint32_t position = 0;
    uint32_t distinct_position = (uint32_t)ordinary_size;
    for (iree_host_size_t id = 0; id < capacity; ++id) {
      table.offsets[id] = position;
      iree_string_view_t spelling =
          iree_tokenizer_vocab_token_text(vocab, (int32_t)id);
      if (!spelling.data) {
        if (positional) {
          table.first_tokens[id] = (iree_tokenizer_decoded_span_t){0};
        }
        continue;
      }
      iree_tokenizer_decoder_form_t ordinary = iree_tokenizer_decode_table_form(
          decoder, spelling, tokens[id].attributes, false, ordinary_storage);
      memcpy(data + position, ordinary.bytes.data, ordinary.bytes.size);
      position += (uint32_t)ordinary.bytes.size;
      if (ordinary.is_raw) {
        const uint32_t bit = (uint32_t)id - table.raw_first_id;
        bitmap[bit / 8] |= 1u << (bit % 8);
      }
      if (positional) {
        iree_tokenizer_decoder_form_t first = iree_tokenizer_decode_table_form(
            decoder, spelling, tokens[id].attributes, true, first_storage);
        const uint32_t length = (uint32_t)first.bytes.size;
        uint32_t offset;
        if (iree_tokenizer_decode_table_shares_bytes(ordinary.bytes,
                                                     first.bytes)) {
          offset = position - length;
        } else {
          offset = distinct_position;
          memcpy(data + offset, first.bytes.data, length);
          distinct_position += length;
        }
        table.first_tokens[id] = (iree_tokenizer_decoded_span_t){
            .offset = offset, .length = length, .is_raw = first.is_raw};
      }
    }
    table.offsets[capacity] = position;
    *out_table = table;
  }
  iree_allocator_free(allocator, scratch);
  IREE_TRACE_ZONE_END(z0);
  return status;
}
