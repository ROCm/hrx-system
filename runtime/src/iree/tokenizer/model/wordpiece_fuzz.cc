// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Fuzz target for whole-word selection in WordPiece and WordLevel.
//
// Exercises:
// - Continuation prefix handling (varied prefixes, including empty)
// - max_input_chars_per_word limits (words exceeding limit -> [UNK])
// - Unknown token fallback paths (unmatchable substrings)
// - Whole-word rejection, including ByteLevel expansion in WordLevel
// - Varied vocabulary sizes with mixed prefixed/unprefixed tokens
// - Limited output capacity with pending token resume
//
// Compare IDs and logical spans from a complete batch and a bounded stream.
// Input may stop inside a character, and reclaimed bytes are no longer
// accessible in the next view.
//
// See https://iree.dev/developers/debugging/fuzzing/ for build and run info.

#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <vector>

#include "iree/base/api.h"
#include "iree/tokenizer/model/word_level.h"
#include "iree/tokenizer/model/wordpiece.h"
#include "iree/tokenizer/vocab/vocab.h"
#include "iree/tokenizer/vocab/vocab_builder.h"

// Maximum limits to prevent OOM during fuzzing.
static constexpr iree_host_size_t kMaxTokens = 128;
static constexpr iree_host_size_t kMaxTokenLength = 32;
static constexpr iree_host_size_t kMaxPrefixLength = 16;

static void CheckEncoding(iree_tokenizer_model_state_t* state,
                          iree_const_byte_span_t input, uint8_t schedule) {
  // Either the whole input or two disjoint words. Leave credit to consume
  // empty segments even when every input byte maps to a separate ID.
  const size_t split = (schedule & 1) ? input.data_length / 3 : 0;
  iree_tokenizer_segment_t words[] = {{0, split}, {split, input.data_length}};
  std::vector<int32_t> ids(input.data_length + 1);
  std::vector<iree_tokenizer_offset_t> offsets(ids.size());
  auto expected = iree_tokenizer_make_token_output(ids.data(), offsets.data(),
                                                   nullptr, ids.size());
  size_t consumed = 0, expected_count = 0;
  IREE_CHECK_OK(iree_tokenizer_model_state_encode(
      state, input, iree_tokenizer_make_segment_list(words, 2), expected,
      &consumed, &expected_count));
  if (consumed != 2 || expected_count > input.data_length) {
    iree_abort();
  }

  iree_tokenizer_model_state_reset(state);
  int32_t streamed_ids[2];
  iree_tokenizer_offset_t streamed_offsets[2];
  auto output = iree_tokenizer_make_token_output(
      streamed_ids, streamed_offsets, nullptr, (schedule & 4) ? 2 : 1);
  const size_t step = 1 + (schedule >> 3);
  size_t first = 0, emitted = 0;
  for (size_t end = step; first < 2; end += step) {
    // Crossing the split closes one word and opens the next in the same
    // batch. A word ending exactly at the window edge is still open.
    const size_t last = end <= split ? 0 : 1;
    words[0].end = std::min(end, split);
    words[1].end = std::min(end, input.data_length);
    auto list =
        iree_tokenizer_make_segment_list(words + first, last - first + 1);
    list.last_is_partial = end <= input.data_length;
    list.buffer_offset = words[first].start;
    auto buffer = iree_make_const_byte_span(
        input.data + list.buffer_offset, words[last].end - list.buffer_offset);
    size_t count = 0;
    IREE_CHECK_OK(iree_tokenizer_model_state_encode(state, buffer, list, output,
                                                    &consumed, &count));
    const size_t complete = list.count - list.last_is_partial;
    if (consumed > complete || count > output.capacity ||
        (!complete && count) ||
        (count < output.capacity && consumed != complete)) {
      iree_abort();
    }
    first += consumed;
    if (list.last_is_partial && count < output.capacity) {
      if (state->input_position < words[last].start ||
          state->input_position > words[last].end) {
        iree_abort();
      }
      if (schedule & 2) {
        words[last].start = state->input_position;
      }
    }
    for (size_t i = 0; i < count; ++i, ++emitted) {
      if (emitted >= expected_count || streamed_ids[i] != ids[emitted] ||
          streamed_offsets[i].start != offsets[emitted].start ||
          streamed_offsets[i].end != offsets[emitted].end) {
        iree_abort();
      }
    }
  }
  if (emitted != expected_count ||
      iree_tokenizer_model_state_has_pending(state)) {
    iree_abort();
  }
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  // Five control bytes, a continuation prefix, length-prefixed token
  // spellings, then the text to encode.
  if (size < 5) {
    return 0;
  }

  const bool word_level = (data[0] & 0x80) != 0;
  const bool byte_level = (data[0] & 0x40) != 0;
  // Include both zero (no nonempty word) and the unlimited case.
  const size_t max_input_chars_per_word =
      data[1] == UINT8_MAX ? IREE_HOST_SIZE_MAX : data[1];
  const size_t token_count = std::min<size_t>(data[2], kMaxTokens);
  if (token_count == 0) {
    return 0;
  }
  const uint8_t schedule = data[3];
  const size_t input_length = data[4];

  size_t position = 5;
  const size_t prefix_length =
      std::min<size_t>(data[0] % (kMaxPrefixLength + 1), size - position);
  auto prefix = iree_make_string_view(
      reinterpret_cast<const char*>(data + position), prefix_length);
  position += prefix_length;

  // Spellings can include or omit the prefix ("##word" vs "word").
  iree_tokenizer_vocab_builder_t* builder = nullptr;
  IREE_CHECK_OK(iree_tokenizer_vocab_builder_allocate(
      token_count, iree_allocator_system(), &builder));
  size_t tokens_added = 0;
  for (size_t i = 0; i < token_count && position < size; ++i) {
    size_t length = data[position++];
    length =
        std::min(length, std::min<size_t>(kMaxTokenLength, size - position));
    if (!length) {
      continue;
    }
    auto token = iree_make_string_view(
        reinterpret_cast<const char*>(data + position), length);
    position += length;
    IREE_CHECK_OK(iree_tokenizer_vocab_builder_add_token(
        builder, token, 0.0f, IREE_TOKENIZER_TOKEN_ATTR_NONE));
    ++tokens_added;
  }
  if (tokens_added == 0) {
    iree_tokenizer_vocab_builder_free(builder);
    return 0;
  }

  // The unknown ID can also be a successful match for a spelling.
  IREE_CHECK_OK(iree_tokenizer_vocab_builder_set_special_token(
      builder, IREE_TOKENIZER_SPECIAL_TOKEN_UNK,
      static_cast<int32_t>(schedule % tokens_added)));
  iree_tokenizer_vocab_t* vocab = nullptr;
  IREE_CHECK_OK(iree_tokenizer_vocab_builder_build(builder, &vocab));

  // Either model can use any vocabulary with a configured unknown ID.
  iree_tokenizer_model_t* model = nullptr;
  if (word_level) {
    IREE_CHECK_OK(iree_tokenizer_word_level_model_allocate(
        vocab, byte_level, iree_allocator_system(), &model));
  } else {
    IREE_CHECK_OK(iree_tokenizer_wordpiece_model_allocate(
        vocab, prefix, max_input_chars_per_word,
        IREE_TOKENIZER_WORDPIECE_FLAG_NONE, iree_allocator_system(), &model));
  }

  void* storage = nullptr;
  IREE_CHECK_OK(iree_allocator_malloc(iree_allocator_system(),
                                      iree_tokenizer_model_state_size(model),
                                      &storage));
  iree_tokenizer_model_state_t* state = nullptr;
  iree_tokenizer_model_state_initialize(model, storage, iree_allocator_null(),
                                        &state);
  CheckEncoding(state,
                iree_make_const_byte_span(
                    data + position, std::min(input_length, size - position)),
                schedule);
  iree_tokenizer_model_state_deinitialize(state);
  iree_allocator_free(iree_allocator_system(), storage);
  iree_tokenizer_model_free(model);
  iree_tokenizer_vocab_free(vocab);
  return 0;
}
