// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Fuzz target for Unigram (SentencePiece) model encoding.
//
// Tests the Viterbi dynamic programming against:
// - Score-based token selection (varied float scores)
// - Varied vocabulary sizes (from minimal to large)
// - Edge cases in Viterbi path finding (unreachable segments, ties)
// - UNK handling and fusion
// - Byte fallback (<0xXX> tokens)
// - Different flag combinations
// - Ambiguous paths longer than the longest vocabulary spelling
//
// Compare IDs and offsets from a complete encode with a one-ID stream that
// reclaims each input fragment. Malformed input and missing unknown tokens
// must fail in both encodes.
//
// See https://iree.dev/developers/debugging/fuzzing/ for build and run info.

#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <cstring>

#include "iree/base/api.h"
#include "iree/tokenizer/model/unigram.h"
#include "iree/tokenizer/vocab/vocab.h"
#include "iree/tokenizer/vocab/vocab_builder.h"

// Maximum limits to prevent OOM during fuzzing.
static constexpr iree_host_size_t kMaxTokens = 128;
static constexpr iree_host_size_t kMaxTokenLength = 32;
static constexpr iree_host_size_t kMaxInputLength = UINT8_MAX;

// Parses a single byte as token length, reading up to |max_length| bytes.
// Returns bytes consumed (1 + actual_length).
static iree_host_size_t parse_token(const uint8_t* data, iree_host_size_t size,
                                    iree_host_size_t max_length,
                                    iree_string_view_t* out_token) {
  if (size == 0) {
    *out_token = iree_string_view_empty();
    return 0;
  }
  iree_host_size_t length = data[0];
  if (length > max_length) {
    length = max_length;
  }
  if (length > size - 1) {
    length = size - 1;
  }
  *out_token =
      iree_make_string_view(reinterpret_cast<const char*>(data + 1), length);
  return 1 + length;
}

// Parses a 32-bit float from 4 bytes. Sanitizes NaN/Inf to finite values.
static float parse_score(const uint8_t* data, iree_host_size_t size) {
  if (size < 4) {
    return -1.0f;
  }
  uint32_t bits = (uint32_t)data[0] | ((uint32_t)data[1] << 8) |
                  ((uint32_t)data[2] << 16) | ((uint32_t)data[3] << 24);
  float value;
  memcpy(&value, &bits, sizeof(value));
  // Sanitize: NaN/Inf -> finite negative value.
  if (!std::isfinite(value)) {
    value = -10.0f;
  }
  // Clamp to reasonable range for scores.
  if (value > 0.0f) {
    value = 0.0f;
  }
  if (value < -100.0f) {
    value = -100.0f;
  }
  return value;
}

// Invalid UTF-8 and a missing unknown token are expected input errors.
static iree_status_code_t ConsumeEncodeStatus(iree_status_t status) {
  if (!iree_status_is_ok(status) && !iree_status_is_invalid_argument(status)) {
    iree_status_abort(status);
  }
  return iree_status_consume_code(status);
}

static void CheckEncoding(iree_tokenizer_model_state_t* state,
                          iree_const_byte_span_t input,
                          iree_tokenizer_segment_list_t segments,
                          size_t chunk_size) {
  // Even full byte fallback produces at most one ID per input byte.
  iree_tokenizer_token_id_t ids[kMaxInputLength];
  iree_tokenizer_offset_t offsets[kMaxInputLength];
  iree_tokenizer_model_state_reset(state);
  size_t consumed = 0, expected = 0;
  auto result = ConsumeEncodeStatus(iree_tokenizer_model_state_encode(
      state, input, segments,
      iree_tokenizer_make_token_output(ids, offsets, nullptr,
                                       input.data_length),
      &consumed, &expected));
  if (result == IREE_STATUS_OK &&
      (consumed != segments.count || expected > input.data_length ||
       iree_tokenizer_model_state_has_pending(state))) {
    iree_abort();
  }

  iree_tokenizer_model_state_reset(state);
  iree_tokenizer_token_id_t id;
  iree_tokenizer_offset_t offset;
  auto output = iree_tokenizer_make_token_output(&id, &offset, nullptr, 1);
  size_t written = 0;
  iree_status_t status = iree_ok_status();
  for (size_t i = 0; i < segments.count && iree_status_is_ok(status); ++i) {
    size_t start = segments.values[i].start;
    size_t end = segments.values[i].end;
    while (iree_status_is_ok(status) &&
           (start < end || iree_tokenizer_model_state_has_pending(state))) {
      size_t count = 0;
      if (start < end) {
        size_t length = iree_min(chunk_size, end - start);
        iree_tokenizer_segment_t segment = {start, start + length};
        auto part = iree_tokenizer_make_segment_list(&segment, 1);
        part.buffer_offset = start;
        part.last_is_partial = true;
        status = iree_tokenizer_model_state_encode(
            state, iree_make_const_byte_span(input.data + start, length), part,
            output, &consumed, &count);
        if (iree_status_is_ok(status)) {
          size_t reclaimed = iree_tokenizer_model_state_reclaim(state);
          if (consumed || reclaimed > length || (!reclaimed && !count)) {
            iree_abort();
          }
          start += reclaimed;
        }
      } else {
        status = iree_tokenizer_model_state_finalize(state, output, &count);
        if (iree_status_is_ok(status) && !count &&
            iree_tokenizer_model_state_has_pending(state)) {
          iree_abort();
        }
      }
      if (count && iree_status_is_ok(status)) {
        if (count != 1 || written >= input.data_length ||
            (result == IREE_STATUS_OK &&
             (written >= expected || ids[written] != id ||
              offsets[written].start != offset.start ||
              offsets[written].end != offset.end))) {
          iree_abort();
        }
        ++written;
      }
    }
  }
  if (ConsumeEncodeStatus(status) != result ||
      (result == IREE_STATUS_OK && written != expected)) {
    iree_abort();
  }
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  // Need at least: flags (1) + token_count (1) + unk_id (1) + input_len (1)
  if (size < 4) {
    return 0;
  }

  iree_host_size_t pos = 0;

  //===--------------------------------------------------------------------===//
  // Phase 1: Parse fuzz input structure
  //===--------------------------------------------------------------------===//

  // Byte 0: Unigram flags and arrival size in bytes.
  const size_t chunk_size = 1 + (data[pos] >> 2);
  iree_tokenizer_unigram_flags_t flags = data[pos++] & 0x03;

  // Byte 1: Token count.
  iree_host_size_t token_count = data[pos++];
  if (token_count > kMaxTokens) {
    token_count = kMaxTokens;
  }
  if (token_count == 0) {
    return 0;  // Need at least one token.
  }

  // Byte 2: UNK token ID (0xFF = no UNK).
  uint8_t unk_id_byte = data[pos++];
  iree_tokenizer_token_id_t unk_token_id =
      (unk_id_byte == 0xFF) ? IREE_TOKENIZER_TOKEN_ID_INVALID
                            : (int32_t)(unk_id_byte % token_count);

  // Byte 3: Input text length.
  iree_host_size_t input_length = data[pos++];

  //===--------------------------------------------------------------------===//
  // Phase 2: Build vocabulary from fuzzed tokens with scores
  //===--------------------------------------------------------------------===//

  iree_tokenizer_vocab_builder_t* builder = NULL;
  iree_status_t status = iree_tokenizer_vocab_builder_allocate(
      token_count, iree_allocator_system(), &builder);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return 0;
  }

  // Parse and add tokens with scores.
  iree_host_size_t tokens_added = 0;
  float unk_score = -10.0f;

  for (iree_host_size_t i = 0; i < token_count && pos < size; ++i) {
    iree_string_view_t token_text;
    iree_host_size_t consumed =
        parse_token(data + pos, size - pos, kMaxTokenLength, &token_text);
    if (consumed == 0) {
      break;
    }
    pos += consumed;

    // Parse score (4 bytes).
    float score = parse_score(data + pos, size - pos);
    if (pos + 4 <= size) {
      pos += 4;
    }

    // Empty tokens are invalid, skip them.
    if (token_text.size == 0) {
      continue;
    }

    status = iree_tokenizer_vocab_builder_add_token(
        builder, token_text, score, IREE_TOKENIZER_TOKEN_ATTR_NONE);
    if (iree_status_is_ok(status)) {
      // Track UNK score if this is the UNK token.
      if ((int32_t)tokens_added == unk_token_id) {
        unk_score = score;
      }
      ++tokens_added;
    } else {
      // Duplicate token or other error - continue.
      iree_status_ignore(status);
    }
  }

  if (tokens_added == 0) {
    iree_tokenizer_vocab_builder_free(builder);
    return 0;
  }

  // Adjust unk_token_id if tokens were skipped.
  if (unk_token_id != IREE_TOKENIZER_TOKEN_ID_INVALID &&
      unk_token_id >= (int32_t)tokens_added) {
    unk_token_id = IREE_TOKENIZER_TOKEN_ID_INVALID;
  }

  // Set UNK special token if valid.
  if (unk_token_id != IREE_TOKENIZER_TOKEN_ID_INVALID) {
    IREE_CHECK_OK(iree_tokenizer_vocab_builder_set_special_token(
        builder, IREE_TOKENIZER_SPECIAL_TOKEN_UNK, unk_token_id));
  }

  // Build the vocabulary.
  iree_tokenizer_vocab_t* vocab = NULL;
  status = iree_tokenizer_vocab_builder_build(builder, &vocab);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    iree_tokenizer_vocab_builder_free(builder);
    return 0;
  }

  //===--------------------------------------------------------------------===//
  // Phase 3: Create Unigram model
  //===--------------------------------------------------------------------===//

  iree_tokenizer_model_t* model = NULL;
  status = iree_tokenizer_unigram_model_allocate(
      vocab, unk_token_id, unk_score, flags, iree_allocator_system(), &model);
  if (!iree_status_is_ok(status)) {
    iree_tokenizer_vocab_free(vocab);
    iree_status_ignore(status);
    return 0;
  }

  //===--------------------------------------------------------------------===//
  // Phase 4: Encode fuzzed input text
  //===--------------------------------------------------------------------===//

  // Get remaining bytes as input text (up to input_length).
  iree_host_size_t available_input = size - pos;
  if (available_input > input_length) {
    available_input = input_length;
  }
  const char* input_data = reinterpret_cast<const char*>(data + pos);

  // Allocate state storage.
  iree_host_size_t state_size = iree_tokenizer_model_state_size(model);
  void* state_storage = NULL;
  status = iree_allocator_malloc(iree_allocator_system(), state_size,
                                 &state_storage);
  if (!iree_status_is_ok(status)) {
    iree_tokenizer_model_free(model);
    iree_tokenizer_vocab_free(vocab);
    iree_status_ignore(status);
    return 0;
  }

  iree_tokenizer_model_state_t* state = NULL;
  iree_tokenizer_model_state_initialize(model, state_storage,
                                        iree_allocator_system(), &state);

  if (available_input) {
    auto input = iree_make_const_byte_span(input_data, available_input);
    iree_tokenizer_segment_t word = {0, available_input};
    CheckEncoding(state, input, iree_tokenizer_make_segment_list(&word, 1),
                  chunk_size);

    // Artificial word boundaries can split a multibyte sequence. They also
    // vary output credit as the complete encoder advances through the batch.
    iree_tokenizer_segment_t parts[32];
    size_t count = 0, start = 0;
    while (start < available_input && count < IREE_ARRAYSIZE(parts)) {
      size_t end = iree_min(start + 1 + count % 4, available_input);
      parts[count++] = {start, end};
      start = end;
    }
    CheckEncoding(state, input, iree_tokenizer_make_segment_list(parts, count),
                  chunk_size);
  }

  //===--------------------------------------------------------------------===//
  // Cleanup
  //===--------------------------------------------------------------------===//

  iree_tokenizer_model_state_deinitialize(state);
  iree_allocator_free(iree_allocator_system(), state_storage);
  iree_tokenizer_model_free(model);
  iree_tokenizer_vocab_free(vocab);

  return 0;
}
