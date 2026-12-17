// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_DECODE_TABLE_H_
#define IREE_TOKENIZER_DECODE_TABLE_H_

#include "iree/base/api.h"
#include "iree/tokenizer/decoder.h"
#include "iree/tokenizer/vocab/vocab.h"

#ifdef __cplusplus
extern "C" {
#endif

// One token form within the immutable decoded data slab.
typedef struct iree_tokenizer_decoded_span_t {
  // Byte origin relative to the table's data base.
  uint32_t offset;
  // Exact byte count, including empty forms. A 16-bit vocabulary spelling
  // expands by at most 3x during UTF-8 repair.
  uint32_t length : 31;
  // The first spelling can be raw even when the ordinary spelling is text.
  uint32_t is_raw : 1;
} iree_tokenizer_decoded_span_t;

// Immutable pre-decoded token table for independent vocabulary spellings
// optionally followed by a byte decoder.
//
// Single slab: [offsets][first spans][ordinary bytes][distinct first bytes]
//              [raw token bitmap]
// Token id occupies data[offsets[id] .. offsets[id+1]). A set bit means
// the span contains raw bytes that can form UTF-8 characters across IDs.
// Unmarked spans are complete text. Offsets have no reserved flag bits.
typedef struct iree_tokenizer_pre_decoded_t {
  // Combined allocation (NULL if not pre-decodable).
  void* slab;
  // Ordinary token boundaries, indexed by token ID and its successor.
  uint32_t* offsets;
  // Ordinary bytes followed by first forms that cannot alias an ordinary
  // suffix.
  const uint8_t* data;
  // Exact first-position forms, or NULL for position-independent decoding.
  iree_tokenizer_decoded_span_t* first_tokens;
  // Largest complete token form (ordinary or first-position), in bytes.
  iree_host_size_t maximum_token_length;
  // At least one first or ordinary form needs the UTF-8 accumulator.
  bool has_raw;
  // Raw ByteLevel spans may contain several bytes. ByteFallback spans
  // contain exactly one byte recognized from a <0xHH> spelling.
  bool is_byte_level;
  // First vocabulary ID covered by the bitmap.
  uint32_t raw_first_id;
  // Number of slots covered, including gaps and aliases of the same byte.
  // Gemma, for example, has a literal tab inside its byte-token interval.
  uint32_t raw_id_span;
  // Bit N selects ID raw_first_id + N. NULL if all ordinary forms are text.
  const uint8_t* raw_bitmap;
} iree_tokenizer_pre_decoded_t;

// Builds immutable token forms from the configured decoder and vocabulary.
// A non-predecodable chain succeeds with an empty table. Failure retains no
// allocation. The tokenizer owns the returned slab and frees it with allocator.
iree_status_t iree_tokenizer_decode_table_initialize(
    const iree_tokenizer_decoder_t* decoder,
    const iree_tokenizer_vocab_t* vocab, iree_allocator_t allocator,
    iree_tokenizer_pre_decoded_t* out_table);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_DECODE_TABLE_H_
