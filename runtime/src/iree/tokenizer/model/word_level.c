// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/model/word_level.h"

#include "iree/tokenizer/byte_level_tables.h"

// WordLevel has no subword search. Incomplete segments remain with the caller,
// and the model needs no selection state or output queue.
typedef struct iree_tokenizer_word_level_model_t {
  // Common model interface.
  iree_tokenizer_model_t base;
  // Allocator owning this model.
  iree_allocator_t allocator;
  // Borrowed vocabulary, including supplemental spellings for decoding.
  const iree_tokenizer_vocab_t* vocab;
  // Maximum byte length of any spelling that can match.
  iree_host_size_t max_length;
  // Model token emitted for an unmatched segment.
  iree_tokenizer_token_id_t unknown;
  // Whether to transform segment bytes to the ByteLevel alphabet.
  bool byte_level_input;
} iree_tokenizer_word_level_model_t;

static void iree_tokenizer_word_level_destroy(iree_tokenizer_model_t* base) {
  iree_tokenizer_word_level_model_t* model =
      (iree_tokenizer_word_level_model_t*)base;
  iree_allocator_free(model->allocator, model);
}

static void iree_tokenizer_word_level_state_initialize(
    const iree_tokenizer_model_t* model, void* storage,
    iree_allocator_t workspace_allocator,
    iree_tokenizer_model_state_t** out_state) {
  iree_tokenizer_model_state_t* state = (iree_tokenizer_model_state_t*)storage;
  state->model = model;
  *out_state = state;
}

static void iree_tokenizer_word_level_state_reset(
    iree_tokenizer_model_state_t* state) {}

static iree_tokenizer_token_id_t iree_tokenizer_word_level_lookup(
    const iree_tokenizer_word_level_model_t* model,
    iree_tokenizer_model_state_t* state, iree_string_view_t spelling) {
  if (spelling.size > model->max_length) {
    return model->unknown;
  }
  if (model->byte_level_input) {
    // Each byte maps to one or two UTF-8 bytes. Once the mapped spelling
    // exceeds the longest vocabulary entry the whole segment is unknown.
    char* mapped = (char*)(state + 1);
    iree_host_size_t length = 0;
    for (iree_host_size_t i = 0; i < spelling.size; ++i) {
      const iree_tokenizer_byte_level_utf8_t byte =
          iree_tokenizer_byte_level_utf8[(uint8_t)spelling.data[i]];
      if (byte.length > model->max_length - length) {
        return model->unknown;
      }
      mapped[length++] = (char)byte.bytes[0];
      if (byte.length == 2) {
        mapped[length++] = (char)byte.bytes[1];
      }
    }
    spelling = iree_make_string_view(mapped, length);
  }
  int32_t id = iree_tokenizer_vocab_lookup(model->vocab, spelling);
  if (id < 0 ||
      iree_any_bit_set(iree_tokenizer_vocab_token_attrs(model->vocab, id),
                       IREE_TOKENIZER_TOKEN_ATTR_ADDED_ONLY)) {
    return model->unknown;
  }
  return id;
}

static iree_status_t iree_tokenizer_word_level_state_encode(
    iree_tokenizer_model_state_t* state,
    iree_const_byte_span_t transform_buffer,
    iree_tokenizer_segment_list_t segments,
    iree_tokenizer_token_output_t output,
    iree_host_size_t* out_segments_consumed,
    iree_host_size_t* out_token_count) {
  const iree_tokenizer_word_level_model_t* model =
      (const iree_tokenizer_word_level_model_t*)state->model;
  iree_host_size_t complete_count = segments.count;
  if (segments.last_is_partial && complete_count > 0) {
    --complete_count;
  }
  iree_status_t status = iree_ok_status();
  iree_host_size_t consumed = 0;
  iree_host_size_t written = 0;
  while (consumed < complete_count && written < output.capacity) {
    const iree_tokenizer_segment_t segment = segments.values[consumed];
    if (segment.start < segments.buffer_offset || segment.end < segment.start ||
        segment.end - segments.buffer_offset > transform_buffer.data_length) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "WordLevel segment outside transform buffer");
      break;
    }
    ++consumed;
    if (segment.start == segment.end) {
      continue;
    }
    iree_string_view_t text =
        iree_make_string_view((const char*)transform_buffer.data +
                                  (segment.start - segments.buffer_offset),
                              segment.end - segment.start);
    output.token_ids[written] =
        iree_tokenizer_word_level_lookup(model, state, text);
    if (output.token_offsets) {
      output.token_offsets[written].start = segment.start;
      output.token_offsets[written].end = segment.end;
    }
    ++written;
  }
  *out_segments_consumed = consumed;
  *out_token_count = written;
  return status;
}

static iree_status_t iree_tokenizer_word_level_state_finalize(
    iree_tokenizer_model_state_t* state, iree_tokenizer_token_output_t output,
    iree_host_size_t* out_token_count) {
  *out_token_count = 0;
  return iree_ok_status();
}

static bool iree_tokenizer_word_level_state_has_pending(
    const iree_tokenizer_model_state_t* state) {
  return false;
}

static iree_host_size_t iree_tokenizer_word_level_state_reclaim(
    iree_tokenizer_model_state_t* state) {
  return 0;
}

static iree_status_t iree_tokenizer_word_level_get_token_string(
    const iree_tokenizer_model_t* base, iree_tokenizer_token_id_t token_id,
    iree_string_view_t* out_string) {
  const iree_tokenizer_word_level_model_t* model =
      (const iree_tokenizer_word_level_model_t*)base;
  *out_string = iree_tokenizer_vocab_token_text(model->vocab, token_id);
  if (!out_string->data) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "token ID %" PRId32 " not in vocabulary", token_id);
  }
  return iree_ok_status();
}

static const iree_tokenizer_model_vtable_t
    iree_tokenizer_word_level_model_vtable = {
        .destroy = iree_tokenizer_word_level_destroy,
        .state_initialize = iree_tokenizer_word_level_state_initialize,
        .state_reset = iree_tokenizer_word_level_state_reset,
        .state_deinitialize = iree_tokenizer_word_level_state_reset,
        .state_encode = iree_tokenizer_word_level_state_encode,
        .state_finalize = iree_tokenizer_word_level_state_finalize,
        .state_has_pending = iree_tokenizer_word_level_state_has_pending,
        .state_reclaim = iree_tokenizer_word_level_state_reclaim,
        .get_token_string = iree_tokenizer_word_level_get_token_string,
};

iree_status_t iree_tokenizer_word_level_model_allocate(
    const iree_tokenizer_vocab_t* vocab, bool byte_level_input,
    iree_allocator_t allocator, iree_tokenizer_model_t** out_model) {
  IREE_ASSERT_ARGUMENT(vocab);
  IREE_ASSERT_ARGUMENT(out_model);
  *out_model = NULL;
  int32_t unknown = iree_tokenizer_vocab_model_unknown_id(vocab);
  if (unknown < 0 ||
      iree_any_bit_set(iree_tokenizer_vocab_token_attrs(vocab, unknown),
                       IREE_TOKENIZER_TOKEN_ATTR_ADDED_ONLY |
                           IREE_TOKENIZER_TOKEN_ATTR_UNUSED)) {
    return iree_make_status(
        IREE_STATUS_NOT_FOUND,
        "WordLevel unk_token must be in the model vocabulary");
  }
  iree_tokenizer_word_level_model_t* model = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(allocator, sizeof(*model), (void**)&model));
  model->allocator = allocator;
  model->vocab = vocab;
  model->max_length = iree_tokenizer_vocab_max_token_length(vocab);
  model->unknown = unknown;
  model->byte_level_input = byte_level_input;
  // Vocabulary spelling lengths are uint16_t. Only ByteLevel needs scratch
  // following the state header, and it never retains a segment between calls.
  iree_host_size_t state_size = sizeof(iree_tokenizer_model_state_t) +
                                (byte_level_input ? model->max_length : 0);
  iree_tokenizer_model_initialize(&model->base,
                                  &iree_tokenizer_word_level_model_vtable,
                                  state_size, IREE_SV("WordLevel"));
  *out_model = &model->base;
  return iree_ok_status();
}
