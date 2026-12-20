// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Fuzz target for BPE model encoding with adversarial inputs.
//
// Builds dense and sparse vocabularies with overlapping merges, including
// explicit rank ties. Compares token IDs across cache reuse, partial words,
// and interrupted output for both whole and segmented input. Checks
// backtracking against one rank-ordered merge of the unsplit input.
//
// See https://iree.dev/developers/debugging/fuzzing/ for build and run info.

#include <stddef.h>
#include <stdint.h>

#include <vector>

#include "iree/base/api.h"
#include "iree/tokenizer/model/bpe.h"
#include "iree/tokenizer/model/bpe_state.h"
#include "iree/tokenizer/vocab/vocab.h"
#include "iree/tokenizer/vocab/vocab_builder.h"

// Bound the vocabulary spelling and input workspace per trial.
static constexpr iree_host_size_t kMaxTokenLength = 64;
static constexpr iree_host_size_t kMaxInputLength = 4096;
static constexpr char kSuffix[] = "</w>";

// Compare a complete encode and its replay with a one-ID stream. Offsets
// require the underlying merge results, so the stream bypasses the word cache.
static void CheckEncoding(iree_tokenizer_model_state_t* state,
                          iree_const_byte_span_t input,
                          iree_tokenizer_segment_list_t segments) {
  // ByteLevel fallback may emit two IDs per byte plus the suffix of each
  // word. Keep one extra slot to consume any trailing omitted unknowns.
  const size_t capacity =
      input.data_length * 2 + segments.count * (sizeof(kSuffix) - 1) + 1;
  std::vector<int32_t> ids(capacity);
  std::vector<int32_t> replay(capacity);
  const auto* model =
      reinterpret_cast<const iree_tokenizer_bpe_model_t*>(state->model);
  size_t split = 0;
  if (segments.count == 1) {
    // Withhold the rest of the word until after the boundary is chosen.
    auto prefix = iree_make_string_view(
        reinterpret_cast<const char*>(input.data), (input.data_length + 1) / 2);
    split = iree_tokenizer_bpe_find_split(model, prefix);
    if (split && split >= prefix.size) {
      iree_abort();
    }
  }
  // Compare even short runs against global merge ordering unless a
  // whole-word override could bypass it.
  const bool check_merges =
      segments.count == 1 &&
      (!iree_any_bit_set(model->flags, IREE_TOKENIZER_BPE_FLAG_IGNORE_MERGES) ||
       input.data_length > iree_tokenizer_vocab_max_token_length(model->vocab));
  const bool check_offsets = split || check_merges;
  std::vector<iree_tokenizer_offset_t> offsets(check_offsets ? capacity : 0);
  size_t consumed = 0, count = 0;
  auto encode = [&](std::vector<int32_t>& result,
                    iree_tokenizer_offset_t* result_offsets) {
    iree_tokenizer_model_state_reset(state);
    IREE_CHECK_OK(iree_tokenizer_model_state_encode(
        state, input, segments,
        iree_tokenizer_make_token_output(result.data(), result_offsets, nullptr,
                                         capacity),
        &consumed, &count));
    if (consumed != segments.count || count > capacity ||
        iree_tokenizer_model_state_has_pending(state)) {
      iree_abort();
    }
    result.resize(count);
  };
  encode(ids, nullptr);
  encode(replay, check_offsets ? offsets.data() : nullptr);
  if (ids != replay) {
    iree_abort();
  }
  if (check_merges) {
    auto* bpe = reinterpret_cast<iree_tokenizer_bpe_state_t*>(state);
    IREE_CHECK_OK(iree_tokenizer_bpe_encode_symbols(
        model, bpe,
        iree_make_string_view(reinterpret_cast<const char*>(input.data),
                              input.data_length)));
    size_t index = 0;
    for (uint32_t i = 0; i < bpe->emit_end; ++index) {
      const auto& symbol = bpe->symbols[i];
      if (index >= ids.size() || ids[index] != symbol.token_id ||
          offsets[index].start != symbol.start_byte ||
          offsets[index].end != symbol.end_byte) {
        iree_abort();
      }
      i += symbol.run_length;
    }
    if (index != ids.size()) {
      iree_abort();
    }
  }

  iree_tokenizer_segment_t parts[] = {{0, split}, {split, input.data_length}};
  if (split) {
    segments = iree_tokenizer_make_segment_list(parts, 2);
  }

  // Withhold the end of the first word. Exercise both reclaiming each
  // proved prefix and resubmitting the entire word after the first ID.
  iree_tokenizer_model_state_reset(state);
  auto partial = segments.values[0];
  partial.end -= (partial.end - partial.start) / 2;
  auto first = iree_tokenizer_make_segment_list(&partial, 1);
  first.last_is_partial = true;
  const bool reclaim = segments.count == 1 && (input.data_length & 1);
  int32_t id;
  iree_tokenizer_offset_t offset;
  auto output = iree_tokenizer_make_token_output(&id, &offset, nullptr, 1);
  size_t written = 0;
  while (segments.count) {
    if (first.last_is_partial) {
      IREE_CHECK_OK(iree_tokenizer_model_state_encode(
          state, input, first, output, &consumed, &count));
      if (consumed) {
        iree_abort();
      }
      if (reclaim) {
        if (state->input_position < partial.start ||
            state->input_position > partial.end) {
          iree_abort();
        }
        partial.start = state->input_position;
      }
      if (!reclaim || !count) {
        first.last_is_partial = false;
        if (reclaim) {
          partial.end = segments.values[0].end;
          segments = first;
        }
        if (!count) {
          continue;
        }
      }
    } else if (segments.count == 1 &&
               iree_tokenizer_model_state_has_pending(state)) {
      // Finish a final interrupted result without resupplying its input.
      IREE_CHECK_OK(iree_tokenizer_model_state_finalize(state, output, &count));
      consumed = !iree_tokenizer_model_state_has_pending(state);
    } else {
      IREE_CHECK_OK(iree_tokenizer_model_state_encode(
          state, input, segments, output, &consumed, &count));
    }
    if ((!consumed && !count) || consumed > segments.count || count > 1) {
      iree_abort();
    }
    if (count) {
      if (written >= ids.size() || id != ids[written] ||
          offset.start > offset.end || offset.end > input.data_length ||
          (check_offsets && (offset.start != offsets[written].start ||
                             offset.end != offsets[written].end))) {
        iree_abort();
      }
      ++written;
    }
    segments.values += consumed;
    segments.count -= consumed;
  }
  if (written != ids.size() || iree_tokenizer_model_state_has_pending(state)) {
    iree_abort();
  }
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  // Need at least: flags (1) + token_count (1) + merge_count (1) + input_len
  // (2)
  if (size < 5) {
    return 0;
  }

  iree_host_size_t pos = 0;

  //===--------------------------------------------------------------------===//
  // Phase 1: Parse fuzz input structure
  //===--------------------------------------------------------------------===//

  // A one-byte count cannot enable the word cache with dense IDs. Author
  // sparse IDs for the cached variant without requiring hundreds of spellings.
  bool explicit_ranks = (data[pos] & 0x20) != 0;
  bool omit_unknown = (data[pos] & 0x40) != 0;
  bool has_suffix = (data[pos] & 0x80) != 0;
  iree_tokenizer_bpe_flags_t flags = data[pos++] & 0x1F;
  const int32_t first_id =
      (flags & IREE_TOKENIZER_BPE_FLAG_ENABLE_WORD_CACHE) ? 255 : 0;
  iree_host_size_t token_count = data[pos++];
  iree_host_size_t merge_count = data[pos++];
  if (!token_count) {
    return 0;
  }
  iree_host_size_t input_length = iree_unaligned_load_le_u16(data + pos);
  pos += 2;
  input_length = iree_min(input_length, kMaxInputLength);

  //===--------------------------------------------------------------------===//
  // Phase 2: Build vocabulary from fuzzed tokens
  //===--------------------------------------------------------------------===//

  iree_tokenizer_vocab_builder_t* builder = NULL;
  iree_status_t status = iree_tokenizer_vocab_builder_allocate(
      token_count, iree_allocator_system(), &builder);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return 0;
  }

  // Parse and add tokens.
  iree_host_size_t tokens_added = 0;
  for (iree_host_size_t i = 0; i < token_count && pos < size; ++i) {
    iree_host_size_t length = data[pos++];
    length = iree_min(length, iree_min(kMaxTokenLength, size - pos));
    if (!length) {
      continue;
    }
    auto token_text = iree_make_string_view(
        reinterpret_cast<const char*>(data + pos), length);
    pos += length;

    status = iree_tokenizer_vocab_builder_add_token_with_id(
        builder, first_id + static_cast<int32_t>(tokens_added), token_text,
        0.0f, IREE_TOKENIZER_TOKEN_ATTR_NONE);
    if (iree_status_is_ok(status)) {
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

  // Parse and add merge rules.
  // Each merge is 4 bytes: left_id (2) + right_id (2).
  for (iree_host_size_t i = 0; i < merge_count && pos + 4 <= size; ++i) {
    uint32_t left_id = iree_unaligned_load_le_u16(data + pos);
    uint32_t right_id = iree_unaligned_load_le_u16(data + pos + 2);
    pos += 4;

    // In the ranked variant, use the high bits for frequent score ties.
    uint32_t rank = left_id >> 14;
    if (explicit_ranks) {
      left_id &= 0x3FFF;
    }
    left_id = first_id + left_id % tokens_added;
    right_id = first_id + right_id % tokens_added;

    status = explicit_ranks ? iree_tokenizer_vocab_builder_add_merge_with_rank(
                                  builder, left_id, right_id, rank)
                            : iree_tokenizer_vocab_builder_add_merge(
                                  builder, left_id, right_id);
    iree_status_ignore(status);
  }

  if (!omit_unknown) {
    IREE_CHECK_OK(iree_tokenizer_vocab_builder_set_special_token(
        builder, IREE_TOKENIZER_SPECIAL_TOKEN_UNK, first_id));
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
  // Phase 3: Create BPE model
  //===--------------------------------------------------------------------===//

  iree_tokenizer_model_t* model = NULL;
  status = iree_tokenizer_bpe_model_allocate(vocab, flags,
                                             iree_allocator_system(), &model);
  if (!iree_status_is_ok(status)) {
    iree_tokenizer_vocab_free(vocab);
    iree_status_ignore(status);
    return 0;
  }
  if (has_suffix) {
    IREE_CHECK_OK(iree_tokenizer_bpe_model_set_end_of_word_suffix(
        model, iree_make_cstring_view(kSuffix)));
  }

  //===--------------------------------------------------------------------===//
  // Phase 4: Encode fuzzed input text
  //===--------------------------------------------------------------------===//

  iree_const_byte_span_t input =
      iree_make_const_byte_span(data + pos, iree_min(size - pos, input_length));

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

  if (input.data_length) {
    iree_tokenizer_segment_t whole = {0, input.data_length};
    CheckEncoding(state, input, iree_tokenizer_make_segment_list(&whole, 1));

    // Exercise densely packed words, including short reads at the end of
    // the transform span. Use the same model state for both segmentations.
    iree_tokenizer_segment_t words[64];
    size_t start = 0, count = 0;
    while (start < input.data_length && count < IREE_ARRAYSIZE(words)) {
      size_t end =
          iree_min(input.data_length, start + 1 + (input.data[start] % 16));
      words[count++] = {start, end};
      start = end;
    }
    CheckEncoding(state, iree_make_const_byte_span(input.data, start),
                  iree_tokenizer_make_segment_list(words, count));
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
