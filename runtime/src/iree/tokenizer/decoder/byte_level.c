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

typedef struct iree_tokenizer_decoder_byte_level_state_t {
  // Token decoder interface and immutable configuration back-pointer.
  iree_tokenizer_decoder_state_t base;
  // Resume point within the first unconsumed token.
  iree_host_size_t resume_position;
  // Byte accumulation independent of vocabulary token boundaries.
  iree_tokenizer_utf8_state_t stream;
  // Whole-token mapping decision, retained when resuming a short write.
  bool literal;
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
  // form the valid UTF-8 sequence [0xC3, 0x91]. The PARTIAL_UTF8 capability
  // enables a hybrid pre-decode path: tokens are trial-decoded at build time
  // and those producing partial UTF-8 are flagged in a slab-embedded bitmap.
  iree_tokenizer_decoder_initialize(
      &decoder->base, &iree_tokenizer_decoder_byte_level_vtable,
      sizeof(iree_tokenizer_decoder_byte_level_state_t),
      IREE_TOKENIZER_DECODER_CAPABILITY_STATELESS_EXCEPT_PARTIAL_UTF8);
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
    if (byte < 0x21 || byte > 0x7E) {
      break;
    }
    ++run_length;
  }

  // Sequence decoders can compact a spelling in place. After a two-byte
  // character maps to one byte, the following ASCII run overlaps itself.
  memmove(output.data + *write_position, token.data + *read_position,
          run_length);
  *write_position += run_length;
  *read_position += run_length;
  return true;
}

// A single out-of-alphabet character makes the complete token literal,
// including any preceding characters that look like mapped bytes.
static bool iree_tokenizer_byte_level_is_literal(iree_string_view_t token) {
  iree_host_size_t position = 0;
  bool literal = false;
  while (position < token.size && !literal) {
    uint32_t codepoint = iree_unicode_utf8_decode(token, &position);
    literal = iree_tokenizer_byte_level_decode_byte(codepoint) < 0;
  }
  return literal;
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
    if (IREE_LIKELY(state->pending_count == 0 && first_byte >= 0x21 &&
                    first_byte <= 0x7E)) {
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
        // Valid passthrough codepoint - copy original UTF-8 bytes.
        // Use memmove - source and destination may overlap when used in
        // sequence decoder (same buffer for input and output).
        if (*write_position + codepoint_bytes > output.size) {
          return false;  // Buffer full.
        }
        memmove(output.data + *write_position, token.data + *read_position,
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

static iree_status_t iree_tokenizer_decoder_byte_level_state_process(
    iree_tokenizer_decoder_state_t* base_state,
    iree_tokenizer_string_list_t token_strings,
    iree_mutable_string_view_t output, iree_host_size_t* out_strings_consumed,
    iree_host_size_t* out_bytes_written) {
  iree_tokenizer_decoder_byte_level_state_t* state =
      (iree_tokenizer_decoder_byte_level_state_t*)base_state;

  iree_host_size_t strings_consumed = 0;
  iree_host_size_t write_position = 0;

  for (iree_host_size_t i = 0; i < token_strings.count; ++i) {
    iree_string_view_t token = token_strings.values[i];
    iree_host_size_t read_position = (i == 0) ? state->resume_position : 0;

    if (!read_position) {
      state->literal = iree_tokenizer_byte_level_is_literal(token);
    }
    bool token_consumed = iree_tokenizer_byte_level_process_token(
        &state->stream, token, state->literal, &read_position, output,
        &write_position);

    if (!token_consumed) {
      // Buffer full mid-token - save position for resume.
      state->resume_position = read_position;
      break;
    }
    state->resume_position = 0;
    strings_consumed++;
  }

  *out_strings_consumed = strings_consumed;
  *out_bytes_written = write_position;
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_byte_level_stream_finalize(
    iree_tokenizer_utf8_state_t* state, iree_mutable_string_view_t output,
    iree_host_size_t* out_written) {
  *out_written = 0;
  iree_tokenizer_utf8_flush(state, output, out_written);
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_decoder_byte_level_state_finalize(
    iree_tokenizer_decoder_state_t* base_state,
    iree_mutable_string_view_t output, iree_host_size_t* out_written) {
  iree_tokenizer_decoder_byte_level_state_t* state =
      (iree_tokenizer_decoder_byte_level_state_t*)base_state;
  return iree_tokenizer_byte_level_stream_finalize(&state->stream, output,
                                                   out_written);
}

static bool iree_tokenizer_decoder_byte_level_state_has_pending(
    const iree_tokenizer_decoder_state_t* base_state) {
  const iree_tokenizer_decoder_byte_level_state_t* state =
      (const iree_tokenizer_decoder_byte_level_state_t*)base_state;
  return state->stream.pending_count > 0;
}

static const iree_tokenizer_decoder_vtable_t
    iree_tokenizer_decoder_byte_level_vtable = {
        .destroy = iree_tokenizer_decoder_byte_level_destroy,
        .state_initialize = iree_tokenizer_decoder_byte_level_state_initialize,
        .state_deinitialize =
            iree_tokenizer_decoder_byte_level_state_deinitialize,
        .state_process = iree_tokenizer_decoder_byte_level_state_process,
        .state_finalize = iree_tokenizer_decoder_byte_level_state_finalize,
        .state_has_pending =
            iree_tokenizer_decoder_byte_level_state_has_pending,
        .flags = IREE_TOKENIZER_DECODER_FLAG_SHRINKING,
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
  memset(state, 0, sizeof(*state));
  state->base.normalizer = transform;
  *out_state = &state->base;
  return iree_ok_status();
}

static void iree_tokenizer_byte_level_text_deinitialize(
    iree_tokenizer_normalizer_state_t* state) {}

static iree_status_t iree_tokenizer_byte_level_text_process(
    iree_tokenizer_normalizer_state_t* base_state, iree_string_view_t input,
    iree_mutable_string_view_t output, iree_tokenizer_normalizer_flags_t flags,
    iree_host_size_t* IREE_RESTRICT out_consumed,
    iree_host_size_t* IREE_RESTRICT out_written) {
  iree_tokenizer_byte_level_text_state_t* state =
      (iree_tokenizer_byte_level_text_state_t*)base_state;
  *out_consumed = 0;
  *out_written = 0;
  // A transport chunk has no token boundary. Keep applying the stream
  // mapping across chunks, regardless of where a short write split them.
  iree_tokenizer_byte_level_process_token(&state->stream, input, false,
                                          out_consumed, output, out_written);
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_byte_level_text_finalize(
    iree_tokenizer_normalizer_state_t* base_state,
    iree_mutable_string_view_t output,
    iree_host_size_t* IREE_RESTRICT out_written) {
  iree_tokenizer_byte_level_text_state_t* state =
      (iree_tokenizer_byte_level_text_state_t*)base_state;
  return iree_tokenizer_byte_level_stream_finalize(&state->stream, output,
                                                   out_written);
}

static bool iree_tokenizer_byte_level_text_has_pending(
    const iree_tokenizer_normalizer_state_t* base_state) {
  const iree_tokenizer_byte_level_text_state_t* state =
      (const iree_tokenizer_byte_level_text_state_t*)base_state;
  return state->stream.pending_count > 0;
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
