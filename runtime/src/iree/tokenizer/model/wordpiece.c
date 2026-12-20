// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// WordPiece tokenization using greedy longest-match with continuation prefix.
//
// ALGORITHM:
// For each segment (word):
//   1. Count Unicode characters; if > max_input_chars_per_word, emit [UNK]
//   2. Starting at byte 0, try the longest substring in vocab (full → shorter)
//   3. For positions > 0, prepend continuing_subword_prefix before lookup
//   4. If any position has no match, the ENTIRE word becomes [UNK]
//   5. Otherwise, emit all matched sub-tokens
//
// Output is provisional until the whole word matches. If the caller runs
// out of room, verify the remaining suffix and commit the prefix. The next
// call resumes at the first unwritten subword of that same segment. Only
// that suffix needs a second lookup, even with one output slot per call.
// Workspace is bounded by the longest vocabulary spelling.

#include "iree/tokenizer/model/wordpiece.h"

#include <string.h>

#include "iree/base/internal/unicode.h"

//===----------------------------------------------------------------------===//
// WordPiece Model and State
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_wordpiece_model_t {
  // Model interface and stream storage size.
  iree_tokenizer_model_t base;
  // Owns the model and its continuation prefix.
  iree_allocator_t allocator;
  // Borrowed for the lifetime of the model.
  const iree_tokenizer_vocab_t* vocab;
  // The single ID emitted for an unmatched or overlong word.
  iree_tokenizer_token_id_t unk_token_id;
  // Character limit, or IREE_HOST_SIZE_MAX for unlimited words.
  iree_host_size_t max_input_chars_per_word;
  // Longest candidate spelling in bytes, including any prefix.
  iree_host_size_t max_token_length;
  // Number of prefix bytes prepended to a continuation.
  iree_host_size_t prefix_length;
  // Owned spelling copied into each state's lookup buffer at initialization.
  char prefix[];
} iree_tokenizer_wordpiece_model_t;

typedef struct iree_tokenizer_wordpiece_state_t {
  // Borrows the immutable model.
  iree_tokenizer_model_state_t base;
  // Logical start of an overlong open word, or IREE_HOST_SIZE_MAX.
  iree_host_size_t unknown_start;
  // First unwritten byte relative to a fully verified, unconsumed word.
  // Zero starts a new word.
  iree_host_size_t next_byte;
  // Continuation prefix followed by the candidate substring.
  char lookup[];
} iree_tokenizer_wordpiece_state_t;

//===----------------------------------------------------------------------===//
// Word Matching
//===----------------------------------------------------------------------===//

// The scalar count is between ceil(length / 4) and length. Only decode
// near the limit. A truncated scalar in open input may still become one
// character even when decoding those bytes alone yields several U+FFFDs.
static bool iree_tokenizer_wordpiece_exceeds_limit(const uint8_t* data,
                                                   iree_host_size_t length,
                                                   iree_host_size_t limit,
                                                   bool partial) {
  if (length <= limit) {
    return false;
  }
  if ((length - 1) / IREE_UNICODE_UTF8_MAX_BYTE_LENGTH >= limit) {
    return true;
  }
  if (partial) {
    iree_host_size_t tail =
        iree_unicode_utf8_incomplete_tail_length((const char*)data, length);
    if (tail) {
      length -= tail - 1;
    }
  }
  return iree_unicode_utf8_codepoint_count(
             iree_make_string_view((const char*)data, length)) > limit;
}

// Backs up one UTF-8 character from |position| in |data|.
// Returns the byte offset of the previous character's start.
// Precondition: position > 0.
static iree_host_size_t iree_tokenizer_wordpiece_prev_char(
    const uint8_t* data, iree_host_size_t position) {
  // Walk backwards past continuation bytes (10xxxxxx).
  iree_host_size_t p = position - 1;
  while (p > 0 && (data[p] & 0xC0) == 0x80) {
    --p;
  }
  return p;
}

// Attempts to find the longest vocabulary match starting at |start_byte|
// within the segment |data[0..segment_length)|. For non-initial positions
// (start_byte > 0), the continuing_subword_prefix is prepended before lookup.
//
// Returns the token ID and sets |out_end_byte| to the end of the match.
// Returns IREE_TOKENIZER_TOKEN_ID_INVALID if no match found.
static iree_tokenizer_token_id_t iree_tokenizer_wordpiece_find_longest_match(
    const iree_tokenizer_wordpiece_model_t* model, char* lookup,
    const uint8_t* data, iree_host_size_t segment_length,
    iree_host_size_t start_byte, iree_host_size_t* out_end_byte) {
  const iree_host_size_t prefix_length = start_byte ? model->prefix_length : 0;
  if (prefix_length >= model->max_token_length) {
    return IREE_TOKENIZER_TOKEN_ID_INVALID;
  }

  // Bound the search even for an arbitrarily long word. If the bound falls
  // inside a UTF-8 scalar, start at the preceding character boundary.
  iree_host_size_t end =
      start_byte + iree_min(segment_length - start_byte,
                            model->max_token_length - prefix_length);
  if (end < segment_length && (data[end] & 0xC0) == 0x80) {
    end = iree_tokenizer_wordpiece_prev_char(data, end);
  }
  const char* candidate = (const char*)data + start_byte;
  if (prefix_length && end > start_byte) {
    memcpy(lookup + prefix_length, candidate, end - start_byte);
    candidate = lookup;
  }

  iree_tokenizer_token_id_t id = IREE_TOKENIZER_TOKEN_ID_INVALID;
  while (end > start_byte) {
    id = iree_tokenizer_vocab_lookup_model_token(
        model->vocab,
        iree_make_string_view(candidate, prefix_length + (end - start_byte)));
    if (id >= 0) {
      *out_end_byte = end;
      break;
    }
    end = iree_tokenizer_wordpiece_prev_char(data, end);
  }
  return id;
}

//===----------------------------------------------------------------------===//
// WordPiece Model Allocation
//===----------------------------------------------------------------------===//

static const iree_tokenizer_model_vtable_t
    iree_tokenizer_wordpiece_model_vtable;
static void iree_tokenizer_wordpiece_model_destroy(
    iree_tokenizer_model_t* base_model);

iree_status_t iree_tokenizer_wordpiece_model_allocate(
    const iree_tokenizer_vocab_t* vocab,
    iree_string_view_t continuing_subword_prefix,
    iree_host_size_t max_input_chars_per_word,
    iree_tokenizer_wordpiece_flags_t flags, iree_allocator_t allocator,
    iree_tokenizer_model_t** out_model) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_ASSERT_ARGUMENT(vocab);
  IREE_ASSERT_ARGUMENT(out_model);
  *out_model = NULL;

  if (continuing_subword_prefix.size > 0 && !continuing_subword_prefix.data) {
    IREE_RETURN_AND_END_ZONE(
        z0,
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "non-empty continuing_subword_prefix requires data"));
  }
  // Resolve UNK token from vocabulary.
  iree_tokenizer_token_id_t unk_token_id =
      iree_tokenizer_vocab_model_unknown_id(vocab);
  if (unk_token_id == IREE_TOKENIZER_TOKEN_ID_INVALID) {
    IREE_RETURN_AND_END_ZONE(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "WordPiece model requires [UNK] token in "
                             "model vocabulary"));
  }

  iree_host_size_t max_token_length =
      iree_tokenizer_vocab_max_token_length(vocab);
  // An empty prefix needs no copy. A prefix at least as long as every
  // spelling rules out all continuations and needs no copy either.
  iree_host_size_t prefix_storage =
      continuing_subword_prefix.size < max_token_length
          ? continuing_subword_prefix.size
          : 0;
  iree_host_size_t model_size = 0, state_size = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      IREE_STRUCT_LAYOUT(sizeof(iree_tokenizer_wordpiece_model_t), &model_size,
                         IREE_STRUCT_FIELD_FAM(prefix_storage, char)));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      IREE_STRUCT_LAYOUT(
          sizeof(iree_tokenizer_wordpiece_state_t), &state_size,
          IREE_STRUCT_FIELD_FAM(prefix_storage ? max_token_length : 0, char)));

  iree_tokenizer_wordpiece_model_t* model = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(allocator, model_size, (void**)&model));
  model->allocator = allocator;
  model->vocab = vocab;
  model->unk_token_id = unk_token_id;
  model->max_input_chars_per_word = max_input_chars_per_word;
  model->max_token_length = max_token_length;
  model->prefix_length = continuing_subword_prefix.size;
  if (prefix_storage) {
    memcpy(model->prefix, continuing_subword_prefix.data, prefix_storage);
  }
  iree_tokenizer_model_initialize(&model->base,
                                  &iree_tokenizer_wordpiece_model_vtable,
                                  state_size, IREE_SV("WordPiece"));
  *out_model = &model->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_wordpiece_model_destroy(
    iree_tokenizer_model_t* base_model) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_wordpiece_model_t* model =
      (iree_tokenizer_wordpiece_model_t*)base_model;
  iree_allocator_t allocator = model->allocator;
  iree_allocator_free(allocator, model);
  IREE_TRACE_ZONE_END(z0);
}

//===----------------------------------------------------------------------===//
// WordPiece State Operations
//===----------------------------------------------------------------------===//

static void iree_tokenizer_wordpiece_state_reset(
    iree_tokenizer_model_state_t* base_state) {
  iree_tokenizer_wordpiece_state_t* state =
      (iree_tokenizer_wordpiece_state_t*)base_state;
  state->unknown_start = IREE_HOST_SIZE_MAX;
  state->next_byte = 0;
}

static void iree_tokenizer_wordpiece_state_initialize(
    const iree_tokenizer_model_t* base_model, void* storage,
    iree_allocator_t workspace_allocator,
    iree_tokenizer_model_state_t** out_state) {
  const iree_tokenizer_wordpiece_model_t* model =
      (const iree_tokenizer_wordpiece_model_t*)base_model;
  iree_tokenizer_wordpiece_state_t* state = storage;
  state->base.model = base_model;
  iree_tokenizer_wordpiece_state_reset(&state->base);
  if (model->prefix_length && model->prefix_length < model->max_token_length) {
    memcpy(state->lookup, model->prefix, model->prefix_length);
  }
  *out_state = &state->base;
}

static void iree_tokenizer_wordpiece_state_deinitialize(
    iree_tokenizer_model_state_t* state) {}

static iree_status_t iree_tokenizer_wordpiece_state_encode(
    iree_tokenizer_model_state_t* base_state,
    iree_const_byte_span_t transform_buffer,
    iree_tokenizer_segment_list_t segments,
    iree_tokenizer_token_output_t output,
    iree_host_size_t* out_segments_consumed,
    iree_host_size_t* out_token_count) {
  iree_tokenizer_wordpiece_state_t* state =
      (iree_tokenizer_wordpiece_state_t*)base_state;
  const iree_tokenizer_wordpiece_model_t* model =
      (const iree_tokenizer_wordpiece_model_t*)base_state->model;

  // Only the first word can continue an earlier rejection, and only the
  // last can still be open. Ordinary complete words need neither check.
  const iree_host_size_t complete_count =
      segments.count - (segments.last_is_partial && segments.count != 0);
  iree_host_size_t next_open =
      state->unknown_start == IREE_HOST_SIZE_MAX ? complete_count : 0;
  iree_host_size_t index = 0, count = 0;
  iree_status_t status = iree_ok_status();
  while (index < segments.count && count < output.capacity) {
    const iree_tokenizer_segment_t* segment = &segments.values[index];
    if (segment->start < segments.buffer_offset ||
        segment->start > segment->end ||
        segment->end - segments.buffer_offset > transform_buffer.data_length) {
      status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                           "segment bounds out of range: [%" PRIhsz ", %" PRIhsz
                           ") in buffer at %" PRIhsz " of %" PRIhsz " bytes",
                           segment->start, segment->end, segments.buffer_offset,
                           transform_buffer.data_length);
      break;
    }
    iree_host_size_t length = segment->end - segment->start;
    if (IREE_UNLIKELY(index == next_open)) {
      if (index == complete_count) {
        if (state->unknown_start == IREE_HOST_SIZE_MAX && length &&
            iree_tokenizer_wordpiece_exceeds_limit(
                transform_buffer.data +
                    (segment->start - segments.buffer_offset),
                length, model->max_input_chars_per_word, true)) {
          state->unknown_start = segment->start;
        }
        base_state->input_position = state->unknown_start == IREE_HOST_SIZE_MAX
                                         ? segment->start
                                         : segment->end;
        break;
      }
      output.token_ids[count] = model->unk_token_id;
      if (output.token_offsets) {
        output.token_offsets[count] =
            (iree_tokenizer_offset_t){state->unknown_start, segment->end};
      }
      state->unknown_start = IREE_HOST_SIZE_MAX;
      next_open = complete_count;
      ++count;
      ++index;
      continue;
    }
    if (!length) {
      ++index;
      continue;
    }
    const uint8_t* data =
        transform_buffer.data + (segment->start - segments.buffer_offset);
    iree_host_size_t position = state->next_byte;
    bool verified = position != 0;
    bool matched =
        verified || !iree_tokenizer_wordpiece_exceeds_limit(
                        data, length, model->max_input_chars_per_word, false);

    // Verify past the end of the caller's buffer on the first pass only.
    // A late miss replaces all provisional IDs with one unknown token.
    iree_host_size_t word_start = count;
    iree_host_size_t written_end = position;
    while (matched && position < length &&
           (!verified || count < output.capacity)) {
      iree_host_size_t end = 0;
      iree_tokenizer_token_id_t id =
          iree_tokenizer_wordpiece_find_longest_match(
              model, state->lookup, data, length, position, &end);
      if (id == IREE_TOKENIZER_TOKEN_ID_INVALID) {
        matched = false;
        break;
      }
      if (count < output.capacity) {
        output.token_ids[count++] = id;
        written_end = end;
      }
      position = end;
    }

    if (!matched) {
      output.token_ids[word_start] = model->unk_token_id;
      count = word_start + 1;
      written_end = length;
    }

    // Publish only committed spans. A later raw added token may use the
    // caller's original offset slot even when a provisional ID occupied it.
    // Every ID after the first matched its exact spelling with the prefix
    // prepended. Work back from the last written byte so the first span also
    // handles a resumed word or a whole-word [UNK].
    if (output.token_offsets) {
      const iree_tokenizer_token_t* tokens =
          iree_tokenizer_vocab_tokens(model->vocab);
      iree_host_size_t end = segment->start + written_end;
      for (iree_host_size_t i = count; i > word_start + 1; --i) {
        iree_host_size_t width = tokens[output.token_ids[i - 1]].string_length -
                                 model->prefix_length;
        output.token_offsets[i - 1] =
            (iree_tokenizer_offset_t){end - width, end};
        end -= width;
      }
      output.token_offsets[word_start] =
          (iree_tokenizer_offset_t){segment->start + state->next_byte, end};
    }
    if (written_end < length) {
      state->next_byte = written_end;
      break;  // The caller retains and resubmits the same complete segment.
    }
    state->next_byte = 0;
    ++index;
  }

  *out_segments_consumed = index;
  *out_token_count = count;
  return status;
}

static iree_status_t iree_tokenizer_wordpiece_state_finalize(
    iree_tokenizer_model_state_t* state, iree_tokenizer_token_output_t output,
    iree_host_size_t* out_token_count) {
  *out_token_count = 0;
  return iree_ok_status();
}

static bool iree_tokenizer_wordpiece_state_has_pending(
    const iree_tokenizer_model_state_t* state) {
  // All output is committed before its segment is consumed.
  return false;
}

static iree_status_t iree_tokenizer_wordpiece_get_token_string(
    const iree_tokenizer_model_t* base_model,
    iree_tokenizer_token_id_t token_id, iree_string_view_t* out_string) {
  const iree_tokenizer_wordpiece_model_t* model =
      (const iree_tokenizer_wordpiece_model_t*)base_model;
  *out_string = iree_tokenizer_vocab_token_text(model->vocab, token_id);
  if (out_string->size == 0 && token_id >= 0) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "token ID %" PRId32 " not in vocabulary", token_id);
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// WordPiece VTable
//===----------------------------------------------------------------------===//

static const iree_tokenizer_model_vtable_t
    iree_tokenizer_wordpiece_model_vtable = {
        .destroy = iree_tokenizer_wordpiece_model_destroy,
        .state_initialize = iree_tokenizer_wordpiece_state_initialize,
        .state_reset = iree_tokenizer_wordpiece_state_reset,
        .state_deinitialize = iree_tokenizer_wordpiece_state_deinitialize,
        .state_encode = iree_tokenizer_wordpiece_state_encode,
        .state_finalize = iree_tokenizer_wordpiece_state_finalize,
        .state_has_pending = iree_tokenizer_wordpiece_state_has_pending,
        .get_token_string = iree_tokenizer_wordpiece_get_token_string,
};
