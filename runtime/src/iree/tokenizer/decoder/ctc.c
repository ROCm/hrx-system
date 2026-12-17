// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/decoder/ctc.h"

#include <stdbool.h>
#include <string.h>

#include "iree/tokenizer/decoder/wordpiece_cleanup.h"

//===----------------------------------------------------------------------===//
// CTC Decoder Implementation
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_decoder_ctc_t {
  iree_tokenizer_decoder_t base;
  iree_allocator_t allocator;
  uint8_t pad_token[IREE_TOKENIZER_DECODER_CTC_MAX_TOKEN_SIZE];
  iree_host_size_t pad_token_length;
  uint8_t word_delimiter[IREE_TOKENIZER_DECODER_CTC_MAX_TOKEN_SIZE];
  iree_host_size_t word_delimiter_length;
  bool cleanup;
} iree_tokenizer_decoder_ctc_t;

typedef struct iree_tokenizer_decoder_ctc_state_t {
  iree_tokenizer_decoder_state_t base;

  // Previous token for deduplication (raw, before filter_map).
  uint8_t prev_token[IREE_TOKENIZER_DECODER_CTC_MAX_TOKEN_SIZE];
  // 0 = none (start or after pad).
  iree_host_size_t prev_token_length;

  // Pending output (transformed token waiting to be written).
  uint8_t pending_output[IREE_TOKENIZER_DECODER_CTC_MAX_TOKEN_SIZE];
  iree_host_size_t pending_length;
  iree_host_size_t pending_written;

  // Cached config for hot-path (avoid pointer chase to decoder).
  uint8_t pad_token[IREE_TOKENIZER_DECODER_CTC_MAX_TOKEN_SIZE];
  iree_host_size_t pad_token_length;
  uint8_t word_delimiter[IREE_TOKENIZER_DECODER_CTC_MAX_TOKEN_SIZE];
  iree_host_size_t word_delimiter_length;
  bool cleanup;
} iree_tokenizer_decoder_ctc_state_t;

static const iree_tokenizer_decoder_vtable_t iree_tokenizer_decoder_ctc_vtable;

//===----------------------------------------------------------------------===//
// Internal Helpers
//===----------------------------------------------------------------------===//

// Applies a single pattern replacement in-place.
// Returns the new length after replacement.
static iree_host_size_t iree_tokenizer_decoder_ctc_replace_one(
    uint8_t* data, iree_host_size_t length, const char* pattern,
    iree_host_size_t pattern_length, const char* replacement,
    iree_host_size_t replacement_length) {
  if (pattern_length > length) {
    return length;
  }

  iree_host_size_t read_pos = 0;
  iree_host_size_t write_pos = 0;

  while (read_pos <= length - pattern_length) {
    if (memcmp(data + read_pos, pattern, pattern_length) == 0) {
      // Always copy replacement - content may differ even if length matches.
      memcpy(data + write_pos, replacement, replacement_length);
      write_pos += replacement_length;
      read_pos += pattern_length;
    } else {
      if (write_pos != read_pos) {
        data[write_pos] = data[read_pos];
      }
      write_pos++;
      read_pos++;
    }
  }

  while (read_pos < length) {
    if (write_pos != read_pos) {
      data[write_pos] = data[read_pos];
    }
    write_pos++;
    read_pos++;
  }

  return write_pos;
}

// Removes all occurrences of |substr| from |data|.
static iree_host_size_t iree_tokenizer_decoder_ctc_remove_substr(
    uint8_t* data, iree_host_size_t length, const uint8_t* substr,
    iree_host_size_t substr_length) {
  if (substr_length == 0 || substr_length > length) {
    return length;
  }

  iree_host_size_t read_pos = 0;
  iree_host_size_t write_pos = 0;

  while (read_pos <= length - substr_length) {
    if (memcmp(data + read_pos, substr, substr_length) == 0) {
      read_pos += substr_length;
    } else {
      if (write_pos != read_pos) {
        data[write_pos] = data[read_pos];
      }
      write_pos++;
      read_pos++;
    }
  }

  while (read_pos < length) {
    if (write_pos != read_pos) {
      data[write_pos] = data[read_pos];
    }
    write_pos++;
    read_pos++;
  }

  return write_pos;
}

// Applies the non-expanding CTC substitutions to the completed run in place.
static iree_host_size_t iree_tokenizer_decoder_ctc_filter_map(
    iree_tokenizer_decoder_ctc_state_t* state) {
  uint8_t* output = state->prev_token;
  iree_host_size_t length = state->prev_token_length;

  // Step 1: Remove pad_token substring.
  length = iree_tokenizer_decoder_ctc_remove_substr(
      output, length, state->pad_token, state->pad_token_length);

  if (length == 0) {
    return 0;
  }
  if (!state->cleanup) {
    return length;
  }

  // Step 2a: Apply wordpiece cleanup rules.
  for (iree_host_size_t i = 0; i < IREE_TOKENIZER_WORDPIECE_CLEANUP_RULE_COUNT;
       ++i) {
    const iree_tokenizer_wordpiece_cleanup_rule_t* rule =
        &iree_tokenizer_wordpiece_cleanup_rules[i];
    length = iree_tokenizer_decoder_ctc_replace_one(
        output, length, rule->pattern.data, rule->pattern.size,
        rule->replacement.data, rule->replacement.size);
  }

  // Step 2b: Replace word delimiter with space.
  length = iree_tokenizer_decoder_ctc_replace_one(
      output, length, (const char*)state->word_delimiter,
      state->word_delimiter_length, " ", 1);

  return length;
}

// Tries to write |data| to |output|. Updates output in-place.
// Returns bytes written.
static iree_host_size_t iree_tokenizer_decoder_ctc_try_write(
    const uint8_t* data, iree_host_size_t length,
    iree_mutable_string_view_t* output) {
  iree_host_size_t to_write = length < output->size ? length : output->size;
  if (to_write > 0) {
    memmove(output->data, data, to_write);
    output->data += to_write;
    output->size -= to_write;
  }
  return to_write;
}

// Drains pending output. Returns bytes written.
static iree_host_size_t iree_tokenizer_decoder_ctc_drain_pending(
    iree_tokenizer_decoder_ctc_state_t* state,
    iree_mutable_string_view_t* output) {
  iree_host_size_t remaining = state->pending_length - state->pending_written;
  iree_host_size_t written = iree_tokenizer_decoder_ctc_try_write(
      state->pending_output + state->pending_written, remaining, output);
  state->pending_written += written;
  if (state->pending_written >= state->pending_length) {
    state->pending_length = 0;
    state->pending_written = 0;
  }
  return written;
}

// The raw token is needed only until its run ends. Emit its transformed form
// and save any unwritten suffix before reusing prev_token for the next run.
static iree_host_size_t iree_tokenizer_decoder_ctc_emit_prev_token(
    iree_tokenizer_decoder_ctc_state_t* state,
    iree_mutable_string_view_t* output) {
  if (state->prev_token_length == 0) {
    return 0;
  }

  const iree_host_size_t length = iree_tokenizer_decoder_ctc_filter_map(state);
  const iree_host_size_t written =
      iree_tokenizer_decoder_ctc_try_write(state->prev_token, length, output);
  if (written < length) {
    const iree_host_size_t remainder = length - written;
    memcpy(state->pending_output, state->prev_token + written, remainder);
    state->pending_length = remainder;
    state->pending_written = 0;
  }
  state->prev_token_length = 0;
  return written;
}

//===----------------------------------------------------------------------===//
// Lifecycle
//===----------------------------------------------------------------------===//

iree_status_t iree_tokenizer_decoder_ctc_allocate(
    iree_string_view_t pad_token, iree_string_view_t word_delimiter_token,
    bool cleanup, iree_allocator_t allocator,
    iree_tokenizer_decoder_t** out_decoder) {
  IREE_ASSERT_ARGUMENT(out_decoder);
  *out_decoder = NULL;

  if (pad_token.size == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "pad_token cannot be empty");
  }
  if (pad_token.size > IREE_TOKENIZER_DECODER_CTC_MAX_TOKEN_SIZE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "pad_token exceeds max size %" PRIhsz,
                            (iree_host_size_t)pad_token.size);
  }
  if (word_delimiter_token.size == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "word_delimiter_token cannot be empty");
  }
  if (word_delimiter_token.size > IREE_TOKENIZER_DECODER_CTC_MAX_TOKEN_SIZE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "word_delimiter_token exceeds max size %" PRIhsz,
                            (iree_host_size_t)word_delimiter_token.size);
  }

  IREE_TRACE_ZONE_BEGIN(z0);

  iree_tokenizer_decoder_ctc_t* decoder = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(allocator, sizeof(*decoder), (void**)&decoder));

  iree_tokenizer_decoder_initialize(&decoder->base,
                                    &iree_tokenizer_decoder_ctc_vtable,
                                    sizeof(iree_tokenizer_decoder_ctc_state_t),
                                    IREE_TOKENIZER_DECODER_CAPABILITY_NONE);
  decoder->base.input_capacity = IREE_TOKENIZER_DECODER_CTC_MAX_TOKEN_SIZE +
                                 IREE_TOKENIZER_DECODER_MIN_BUFFER_SIZE;
  decoder->allocator = allocator;

  memcpy(decoder->pad_token, pad_token.data, pad_token.size);
  decoder->pad_token_length = pad_token.size;
  memcpy(decoder->word_delimiter, word_delimiter_token.data,
         word_delimiter_token.size);
  decoder->word_delimiter_length = word_delimiter_token.size;
  decoder->cleanup = cleanup;

  *out_decoder = &decoder->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_decoder_ctc_destroy(
    iree_tokenizer_decoder_t* decoder) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_decoder_ctc_t* self = (iree_tokenizer_decoder_ctc_t*)decoder;
  iree_allocator_t allocator = self->allocator;
  iree_allocator_free(allocator, self);
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_tokenizer_decoder_ctc_state_initialize(
    const iree_tokenizer_decoder_t* decoder, void* storage,
    iree_tokenizer_decoder_state_t** out_state) {
  const iree_tokenizer_decoder_ctc_t* self =
      (const iree_tokenizer_decoder_ctc_t*)decoder;

  iree_tokenizer_decoder_ctc_state_t* state =
      (iree_tokenizer_decoder_ctc_state_t*)storage;
  memset(state, 0, sizeof(*state));
  state->base.decoder = decoder;

  // Cache config for hot-path.
  memcpy(state->pad_token, self->pad_token, self->pad_token_length);
  state->pad_token_length = self->pad_token_length;
  memcpy(state->word_delimiter, self->word_delimiter,
         self->word_delimiter_length);
  state->word_delimiter_length = self->word_delimiter_length;
  state->cleanup = self->cleanup;

  *out_state = &state->base;
  return iree_ok_status();
}

static void iree_tokenizer_decoder_ctc_state_deinitialize(
    iree_tokenizer_decoder_state_t* state) {}

//===----------------------------------------------------------------------===//
// Processing
//===----------------------------------------------------------------------===//

static bool iree_tokenizer_decoder_ctc_state_has_pending(
    const iree_tokenizer_decoder_state_t* base_state) {
  const iree_tokenizer_decoder_ctc_state_t* state =
      (const iree_tokenizer_decoder_ctc_state_t*)base_state;
  return (state->pending_length > state->pending_written) ||
         (state->prev_token_length > 0);
}

// Deduplication compares complete input strings. A filtered or duplicate
// input contributes no downstream boundary. A short write of the previous
// token retains its end until the final byte is drained.
static iree_status_t iree_tokenizer_decoder_ctc_step(
    iree_tokenizer_decoder_state_t* base_state, iree_string_view_t input,
    iree_tokenizer_decoder_boundary_t boundary,
    iree_mutable_string_view_t output, iree_tokenizer_decoder_step_t* step) {
  iree_tokenizer_decoder_ctc_state_t* state =
      (iree_tokenizer_decoder_ctc_state_t*)base_state;
  if (state->pending_length) {
    step->written = iree_tokenizer_decoder_ctc_drain_pending(state, &output);
  } else if (boundary == IREE_TOKENIZER_DECODER_END_STREAM) {
    step->written = iree_tokenizer_decoder_ctc_emit_prev_token(state, &output);
    step->consumed_end = !state->pending_length;
  } else if (input.size > IREE_TOKENIZER_DECODER_CTC_MAX_TOKEN_SIZE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "CTC token exceeds %d bytes",
                            IREE_TOKENIZER_DECODER_CTC_MAX_TOKEN_SIZE);
  } else if (boundary == IREE_TOKENIZER_DECODER_END_STRING) {
    step->consumed = input.size;
    step->consumed_end = true;
    if (input.size && input.size == state->prev_token_length &&
        memcmp(input.data, state->prev_token, input.size) == 0) {
      return iree_ok_status();
    }
    step->written = iree_tokenizer_decoder_ctc_emit_prev_token(state, &output);
    // Empty and pad strings end a run without starting another.
    if (input.size && (input.size != state->pad_token_length ||
                       memcmp(input.data, state->pad_token, input.size) != 0)) {
      memcpy(state->prev_token, input.data, input.size);
      state->prev_token_length = input.size;
    }
  }
  step->emitted_end = step->written && !state->pending_length;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// VTable
//===----------------------------------------------------------------------===//

static const iree_tokenizer_decoder_vtable_t iree_tokenizer_decoder_ctc_vtable =
    {
        .destroy = iree_tokenizer_decoder_ctc_destroy,
        .state_initialize = iree_tokenizer_decoder_ctc_state_initialize,
        .state_deinitialize = iree_tokenizer_decoder_ctc_state_deinitialize,
        .state_process = iree_tokenizer_decoder_process_strings,
        .state_finalize = iree_tokenizer_decoder_finalize_strings,
        .state_has_pending = iree_tokenizer_decoder_ctc_state_has_pending,
        .state_step = iree_tokenizer_decoder_ctc_step,
};
