// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/decoder/byte_level.h"

#include <string.h>

#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/byte_level_tables.h"
#include "iree/tokenizer/decoder/utf8.h"

//===----------------------------------------------------------------------===//
// ByteLevel Decoder Implementation
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_decoder_byte_level_t {
  // Immutable token decoder interface.
  iree_tokenizer_decoder_t base;
  // Allocator owning this decoder.
  iree_allocator_t allocator;
} iree_tokenizer_decoder_byte_level_t;

typedef enum iree_tokenizer_byte_level_mode_e {
  IREE_TOKENIZER_BYTE_LEVEL_UNDECIDED,
  IREE_TOKENIZER_BYTE_LEVEL_MAPPED,
  IREE_TOKENIZER_BYTE_LEVEL_LITERAL,
} iree_tokenizer_byte_level_mode_t;

typedef struct iree_tokenizer_decoder_byte_level_state_t {
  // Token decoder interface and immutable configuration back-pointer.
  iree_tokenizer_decoder_state_t base;
  // Byte accumulation across all input strings.
  iree_tokenizer_utf8_state_t stream;
  // Nonidentity prefix already checked on the retained input edge.
  uint16_t examined;
  // Whole-string alphabet decision, retained until the string ends.
  iree_tokenizer_byte_level_mode_t mode;
} iree_tokenizer_decoder_byte_level_state_t;

static const iree_tokenizer_decoder_vtable_t
    iree_tokenizer_decoder_byte_level_vtable;

iree_status_t iree_tokenizer_decoder_byte_level_allocate(
    iree_allocator_t allocator, iree_tokenizer_decoder_t** out_decoder) {
  IREE_ASSERT_ARGUMENT(out_decoder);
  *out_decoder = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_tokenizer_decoder_byte_level_t* decoder = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(allocator, sizeof(*decoder), (void**)&decoder));

  // ByteLevel produces partial UTF-8 sequences from some tokens. For example,
  // "Ñ" (U+00D1, UTF-8: C3 91) encodes as two GPT-2 tokens:
  //   "Ã" (U+00C3 -> byte 0xC3) and "ĳ" (U+0133 -> byte 0x91).
  // The pending bytes [0xC3] from token "Ã" must carry over to token "ĳ" to
  // form the valid UTF-8 sequence [0xC3, 0x91]. PARTIAL_UTF8 lets the decode
  // table flag tokens with a leading continuation or an unfinished prefix
  // and retain their bytes. Other tokens decode to complete spans.
  iree_tokenizer_decoder_initialize(
      &decoder->base, &iree_tokenizer_decoder_byte_level_vtable,
      sizeof(iree_tokenizer_decoder_byte_level_state_t),
      IREE_TOKENIZER_DECODER_CAPABILITY_STATELESS_EXCEPT_PARTIAL_UTF8);
  decoder->base.input_capacity = IREE_TOKENIZER_BYTE_LEVEL_LOOKAHEAD +
                                 IREE_TOKENIZER_DECODER_MIN_BUFFER_SIZE;
  decoder->allocator = allocator;

  *out_decoder = &decoder->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_decoder_byte_level_destroy(
    iree_tokenizer_decoder_t* base_decoder) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_decoder_byte_level_t* decoder =
      (iree_tokenizer_decoder_byte_level_t*)base_decoder;
  iree_allocator_t allocator = decoder->allocator;
  iree_allocator_free(allocator, decoder);
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_tokenizer_decoder_byte_level_state_initialize(
    const iree_tokenizer_decoder_t* base_decoder, void* storage,
    iree_tokenizer_decoder_state_t** out_state) {
  iree_tokenizer_decoder_byte_level_state_t* state =
      (iree_tokenizer_decoder_byte_level_state_t*)storage;

  memset(state, 0, sizeof(*state));
  state->base.decoder = base_decoder;

  *out_state = &state->base;
  return iree_ok_status();
}

static void iree_tokenizer_decoder_byte_level_state_deinitialize(
    iree_tokenizer_decoder_state_t* state) {}

//===----------------------------------------------------------------------===//
// Mapping GPT-2 characters to UTF-8
//===----------------------------------------------------------------------===//

// These scalars contribute the same single byte in both interpretations.
static inline bool iree_tokenizer_byte_level_is_ascii_identity(uint8_t byte) {
  return byte >= 0x21 && byte <= 0x7E;
}

// Classify the as-yet unexamined bytes. A non-alphabet scalar resolves
// the spelling immediately, even when the undecided suffix is exactly
// full. The input bound is distinct from retryable output exhaustion.
static iree_status_t iree_tokenizer_byte_level_check_alphabet(
    iree_string_view_t input, iree_host_size_t position, iree_host_size_t limit,
    bool* out_literal) {
  *out_literal = false;
  while (position < input.size && position <= limit) {
    uint32_t codepoint = iree_unicode_utf8_decode(input, &position);
    if (iree_tokenizer_byte_level_decode_byte(codepoint) < 0) {
      *out_literal = true;
      break;
    }
  }
  if (!*out_literal && position > limit) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "ByteLevel undecided suffix of one logical string exceeds %d bytes",
        IREE_TOKENIZER_BYTE_LEVEL_LOOKAHEAD);
  }
  return iree_ok_status();
}

// Processes a run of ASCII identity bytes (0x21-0x7E) with bulk copy.
// Returns true if processing can continue, false if buffer is completely full.
// Advances |*read_position| and |*write_position| by the number of bytes
// copied. If buffer can only fit part of the run, copies what fits and returns
// true.
static bool iree_tokenizer_byte_level_process_ascii_run(
    iree_string_view_t token, iree_host_size_t* read_position,
    iree_mutable_string_view_t output, iree_host_size_t* write_position) {
  // Check if buffer has any space.
  iree_host_size_t available = output.size - *write_position;
  if (available == 0) {
    return false;  // Buffer completely full.
  }

  // Scan for consecutive ASCII identity bytes.
  iree_host_size_t run_length = 1;
  while (*read_position + run_length < token.size && run_length < available) {
    uint8_t byte = (uint8_t)token.data[*read_position + run_length];
    if (!iree_tokenizer_byte_level_is_ascii_identity(byte)) {
      break;
    }
    ++run_length;
  }

  memcpy(output.data + *write_position, token.data + *read_position,
         run_length);
  *write_position += run_length;
  *read_position += run_length;
  return true;
}

// Processes a spelling or a chunk of an already joined stream.
// Returns true if token was fully consumed, false if buffer full mid-token.
// On false return, |*read_position| contains the resume position.
static bool iree_tokenizer_byte_level_process_token(
    iree_tokenizer_utf8_state_t* state, iree_string_view_t token, bool literal,
    iree_host_size_t* read_position, iree_mutable_string_view_t output,
    iree_host_size_t* write_position) {
  while (*read_position < token.size) {
    uint8_t first_byte = (uint8_t)token.data[*read_position];

    // ASCII identity fast-path: no pending state and printable ASCII range.
    // This bypasses UTF-8 decode, pending buffer, and validation for the
    // common case of English text (0x21-0x7E maps to itself).
    if (IREE_LIKELY(state->pending_count == 0 &&
                    iree_tokenizer_byte_level_is_ascii_identity(first_byte))) {
      if (!iree_tokenizer_byte_level_process_ascii_run(
              token, read_position, output, write_position)) {
        return false;  // Buffer full.
      }
      continue;
    }

    // Slow path: decode input codepoint.
    iree_string_view_t remaining = iree_make_string_view(
        token.data + *read_position, token.size - *read_position);
    iree_host_size_t local_position = 0;
    uint32_t codepoint = iree_unicode_utf8_decode(remaining, &local_position);
    iree_host_size_t codepoint_bytes = local_position;

    const int32_t byte =
        literal ? -1 : iree_tokenizer_byte_level_decode_byte(codepoint);
    if (byte >= 0) {
      if (!iree_tokenizer_utf8_feed(state, (uint8_t)byte, output,
                                    write_position)) {
        return false;
      }
    } else {
      // PASSTHROUGH: flush pending, then handle the codepoint.
      if (!iree_tokenizer_utf8_flush(state, output, write_position)) {
        return false;  // Buffer full.
      }
      if (codepoint == IREE_UNICODE_REPLACEMENT_CHAR) {
        // Invalid input byte - emit replacement char instead of copying
        // garbage.
        static const uint8_t kUtf8ReplacementChar[3] = {0xEF, 0xBF, 0xBD};
        if (*write_position + 3 > output.size) {
          return false;  // Buffer full.
        }
        memcpy(output.data + *write_position, kUtf8ReplacementChar, 3);
        *write_position += 3;
      } else {
        // Valid literal character. Preserve the original UTF-8 bytes.
        if (*write_position + codepoint_bytes > output.size) {
          return false;  // Buffer full.
        }
        memcpy(output.data + *write_position, token.data + *read_position,
               codepoint_bytes);
        *write_position += codepoint_bytes;
      }
    }
    *read_position += codepoint_bytes;
  }
  return true;  // Token fully consumed.
}

//===----------------------------------------------------------------------===//
// Process Implementation
//===----------------------------------------------------------------------===//

// A late out-of-alphabet scalar makes the whole string literal. Printable
// ASCII is identical either way and can always stream. Retain the undecided
// suffix on the input edge and examine each new scalar just once.
static iree_status_t iree_tokenizer_decoder_byte_level_step(
    iree_tokenizer_decoder_state_t* base_state, iree_string_view_t input,
    iree_tokenizer_decoder_boundary_t boundary,
    iree_mutable_string_view_t output, iree_tokenizer_decoder_step_t* step) {
  iree_tokenizer_decoder_byte_level_state_t* state =
      (iree_tokenizer_decoder_byte_level_state_t*)base_state;
  if (boundary == IREE_TOKENIZER_DECODER_END_STREAM) {
    step->consumed_end =
        iree_tokenizer_utf8_flush(&state->stream, output, &step->written);
    // ByteLevel produces one joined string, including for an empty stream.
    step->emitted_end = step->consumed_end;
    return iree_ok_status();
  }
  bool complete = boundary == IREE_TOKENIZER_DECODER_END_STRING;
  if (!complete) {
    input.size -=
        iree_unicode_utf8_incomplete_tail_length(input.data, input.size);
  }
  if (state->mode == IREE_TOKENIZER_BYTE_LEVEL_UNDECIDED) {
    if (!complete && !state->examined && input.size &&
        iree_tokenizer_byte_level_is_ascii_identity((uint8_t)input.data[0])) {
      // ASCII cannot complete a pending scalar from the previous string.
      if (!state->stream.pending_count ||
          iree_tokenizer_utf8_flush(&state->stream, output, &step->written)) {
        iree_tokenizer_byte_level_process_ascii_run(input, &step->consumed,
                                                    output, &step->written);
      }
      return iree_ok_status();
    }
    bool literal;
    IREE_RETURN_IF_ERROR(iree_tokenizer_byte_level_check_alphabet(
        input, state->examined,
        complete ? IREE_HOST_SIZE_MAX : IREE_TOKENIZER_BYTE_LEVEL_LOOKAHEAD,
        &literal));
    if (!literal && !complete) {
      state->examined = (uint16_t)input.size;
      return iree_ok_status();
    }
    state->mode = literal ? IREE_TOKENIZER_BYTE_LEVEL_LITERAL
                          : IREE_TOKENIZER_BYTE_LEVEL_MAPPED;
  }
  bool consumed = iree_tokenizer_byte_level_process_token(
      &state->stream, input, state->mode == IREE_TOKENIZER_BYTE_LEVEL_LITERAL,
      &step->consumed, output, &step->written);
  if (consumed && complete) {
    step->consumed_end = true;
    state->mode = IREE_TOKENIZER_BYTE_LEVEL_UNDECIDED;
    state->examined = 0;
  }
  return iree_ok_status();
}

static bool iree_tokenizer_decoder_byte_level_state_has_pending(
    const iree_tokenizer_decoder_state_t* base_state) {
  const iree_tokenizer_decoder_byte_level_state_t* state =
      (const iree_tokenizer_decoder_byte_level_state_t*)base_state;
  return state->stream.pending_count > 0;
}

static void iree_tokenizer_decoder_byte_level_predecode(
    const iree_tokenizer_decoder_t* base_decoder, bool first,
    iree_mutable_string_view_t scratch, iree_tokenizer_decoder_form_t* form) {
  const iree_string_view_t input = form->bytes;
  // Even the last character can make the whole spelling literal. Map into
  // disjoint storage so a preceding substitution remains intact.
  const iree_host_size_t capacity = 3 * input.size;
  char* mapped = scratch.data + scratch.size - capacity;
  iree_host_size_t position = 0;
  iree_host_size_t length = 0;
  uint8_t bits = 0;
  while (position < input.size) {
    uint32_t codepoint = iree_unicode_utf8_decode(input, &position);
    int32_t byte = iree_tokenizer_byte_level_decode_byte(codepoint);
    if (byte < 0) {
      // A valid literal can be borrowed. Native vocabularies may also
      // contain malformed UTF-8. Use the streaming decoder's repair.
      if (!iree_unicode_utf8_validate(input)) {
        iree_tokenizer_utf8_state_t stream = {0};
        position = length = 0;
        iree_tokenizer_byte_level_process_token(
            &stream, input, true, &position,
            iree_make_mutable_string_view(mapped, capacity), &length);
        form->bytes = iree_make_string_view(mapped, length);
      }
      return;
    }
    mapped[length++] = (char)byte;
    bits |= (uint8_t)byte;
  }
  form->bytes = iree_make_string_view(mapped, length);
  // Complete UTF-8 always starts and ends at character boundaries. Any
  // other spelling enters the accumulator with its exact mapped bytes.
  form->is_raw = (bits & 0x80) && !iree_unicode_utf8_validate(form->bytes);
}

static const iree_tokenizer_decoder_vtable_t
    iree_tokenizer_decoder_byte_level_vtable = {
        .destroy = iree_tokenizer_decoder_byte_level_destroy,
        .state_initialize = iree_tokenizer_decoder_byte_level_state_initialize,
        .state_deinitialize =
            iree_tokenizer_decoder_byte_level_state_deinitialize,
        .state_process = iree_tokenizer_decoder_process_strings,
        .state_finalize = iree_tokenizer_decoder_finalize_strings,
        .state_has_pending =
            iree_tokenizer_decoder_byte_level_state_has_pending,
        .predecode = iree_tokenizer_decoder_byte_level_predecode,
        .state_step = iree_tokenizer_decoder_byte_level_step,
};

//===----------------------------------------------------------------------===//
// Joined Text Interface
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_byte_level_text_t {
  // Continuing-text interface.
  iree_tokenizer_normalizer_t base;
  // Allocator owning this immutable object.
  iree_allocator_t allocator;
} iree_tokenizer_byte_level_text_t;

typedef struct iree_tokenizer_byte_level_text_state_t {
  // Interface and immutable configuration back-pointer.
  iree_tokenizer_normalizer_state_t base;
  // Shared byte mapping and UTF-8 accumulation state.
  iree_tokenizer_utf8_state_t stream;
  // Set once a scalar outside the alphabet resolves the whole string.
  bool literal;
  // Next retained byte to publish after resolution.
  uint16_t position;
  // Retained bytes starting at the first nonidentity alphabet scalar.
  uint16_t length;
  // Undecided source spelling. Only the initialized prefix is read.
  char undecided[IREE_TOKENIZER_BYTE_LEVEL_LOOKAHEAD];
} iree_tokenizer_byte_level_text_state_t;

static const iree_tokenizer_normalizer_vtable_t
    iree_tokenizer_byte_level_text_vtable;

iree_status_t iree_tokenizer_decoder_byte_level_allocate_text_transform(
    iree_allocator_t allocator, iree_tokenizer_normalizer_t** out_transform) {
  *out_transform = NULL;
  iree_tokenizer_byte_level_text_t* transform = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(allocator, sizeof(*transform), (void**)&transform));
  iree_tokenizer_normalizer_initialize(
      &transform->base, &iree_tokenizer_byte_level_text_vtable,
      sizeof(iree_tokenizer_byte_level_text_state_t));
  transform->allocator = allocator;
  *out_transform = &transform->base;
  return iree_ok_status();
}

static void iree_tokenizer_byte_level_text_destroy(
    iree_tokenizer_normalizer_t* base_transform) {
  iree_tokenizer_byte_level_text_t* transform =
      (iree_tokenizer_byte_level_text_t*)base_transform;
  iree_allocator_free(transform->allocator, transform);
}

static iree_status_t iree_tokenizer_byte_level_text_initialize(
    const iree_tokenizer_normalizer_t* transform, void* storage,
    iree_tokenizer_normalizer_state_t** out_state) {
  iree_tokenizer_byte_level_text_state_t* state =
      (iree_tokenizer_byte_level_text_state_t*)storage;
  memset(state, 0, offsetof(iree_tokenizer_byte_level_text_state_t, undecided));
  state->base.normalizer = transform;
  *out_state = &state->base;
  return iree_ok_status();
}

static void iree_tokenizer_byte_level_text_deinitialize(
    iree_tokenizer_normalizer_state_t* state) {}

// A character outside the alphabet makes the retained suffix literal.
// Otherwise EOF resolves it to mapped bytes. In either case short writes
// resume at the next retained character.
static bool iree_tokenizer_byte_level_text_drain(
    iree_tokenizer_byte_level_text_state_t* state,
    iree_mutable_string_view_t output, iree_host_size_t* out_written) {
  iree_host_size_t position = state->position;
  bool done = iree_tokenizer_byte_level_process_token(
      &state->stream, iree_make_string_view(state->undecided, state->length),
      state->literal, &position, output, out_written);
  state->position = (uint16_t)position;
  return done;
}

static iree_status_t iree_tokenizer_byte_level_text_process(
    iree_tokenizer_normalizer_state_t* base_state, iree_string_view_t input,
    iree_mutable_string_view_t output, iree_tokenizer_normalizer_flags_t flags,
    iree_host_size_t* IREE_RESTRICT out_consumed,
    iree_host_size_t* IREE_RESTRICT out_written) {
  iree_tokenizer_byte_level_text_state_t* state =
      (iree_tokenizer_byte_level_text_state_t*)base_state;
  *out_consumed = 0;
  *out_written = 0;
  if (!state->literal) {
    if (!state->length && input.size &&
        iree_tokenizer_byte_level_is_ascii_identity((uint8_t)input.data[0])) {
      iree_tokenizer_byte_level_process_ascii_run(input, out_consumed, output,
                                                  out_written);
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(iree_tokenizer_byte_level_check_alphabet(
        input, 0, sizeof(state->undecided) - state->length, &state->literal));
    if (!state->literal) {
      if (input.size) {
        memcpy(state->undecided + state->length, input.data, input.size);
        state->length += (uint16_t)input.size;
        *out_consumed = input.size;
      }
      return iree_ok_status();
    }
  }
  if (iree_tokenizer_byte_level_text_drain(state, output, out_written)) {
    iree_tokenizer_byte_level_process_token(&state->stream, input, true,
                                            out_consumed, output, out_written);
  }
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_byte_level_text_finalize(
    iree_tokenizer_normalizer_state_t* base_state,
    iree_mutable_string_view_t output,
    iree_host_size_t* IREE_RESTRICT out_written) {
  iree_tokenizer_byte_level_text_state_t* state =
      (iree_tokenizer_byte_level_text_state_t*)base_state;
  *out_written = 0;
  if (iree_tokenizer_byte_level_text_drain(state, output, out_written)) {
    iree_tokenizer_utf8_flush(&state->stream, output, out_written);
  }
  return iree_ok_status();
}

static bool iree_tokenizer_byte_level_text_has_pending(
    const iree_tokenizer_normalizer_state_t* base_state) {
  const iree_tokenizer_byte_level_text_state_t* state =
      (const iree_tokenizer_byte_level_text_state_t*)base_state;
  return state->position < state->length || state->stream.pending_count;
}

static const iree_tokenizer_normalizer_vtable_t
    iree_tokenizer_byte_level_text_vtable = {
        .destroy = iree_tokenizer_byte_level_text_destroy,
        .state_initialize = iree_tokenizer_byte_level_text_initialize,
        .state_deinitialize = iree_tokenizer_byte_level_text_deinitialize,
        .state_process = iree_tokenizer_byte_level_text_process,
        .state_finalize = iree_tokenizer_byte_level_text_finalize,
        .state_has_pending = iree_tokenizer_byte_level_text_has_pending,
};
