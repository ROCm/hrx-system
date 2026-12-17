// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Decoder interface for token-to-text conversion.
//
// Decoders transform token strings (from vocab lookup) back to text.
// Examples: ByteFallback (byte tokens), Metaspace (▁→space), WordPiece (##).
//
// The decode pipeline is:
//   Token IDs → Vocab Lookup → Token Strings → Decoder → Final Text
//
// Design principles:
// - Pull-based: caller controls flow via output buffer size
// - Batched: processes array of token strings, not one at a time
// - Zero allocation: state lives in caller-provided storage
// - Composable: Sequence decoder chains multiple decoders

#ifndef IREE_TOKENIZER_DECODER_H_
#define IREE_TOKENIZER_DECODER_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct iree_tokenizer_decoder_t iree_tokenizer_decoder_t;
typedef struct iree_tokenizer_decoder_state_t iree_tokenizer_decoder_state_t;
typedef struct iree_tokenizer_decoder_vtable_t iree_tokenizer_decoder_vtable_t;

//===----------------------------------------------------------------------===//
// Token String List (for batched input)
//===----------------------------------------------------------------------===//

// List of token strings for batched decoder input.
// Each string is a token's text representation from vocab lookup.
typedef struct iree_tokenizer_string_list_t {
  iree_host_size_t count;
  const iree_string_view_t* values;
} iree_tokenizer_string_list_t;

// Creates a string list from an array and count.
static inline iree_tokenizer_string_list_t iree_tokenizer_make_string_list(
    const iree_string_view_t* values, iree_host_size_t count) {
  iree_tokenizer_string_list_t list = {count, values};
  return list;
}

// Returns an empty string list.
static inline iree_tokenizer_string_list_t iree_tokenizer_string_list_empty(
    void) {
  iree_tokenizer_string_list_t list = {0, NULL};
  return list;
}

//===----------------------------------------------------------------------===//
// String boundaries inside a sequence
//===----------------------------------------------------------------------===//

// Follows the offered bytes. An empty fragment can still end a string.
// Stream end is offered separately, after the last string is accepted.
typedef enum iree_tokenizer_decoder_boundary_e {
  IREE_TOKENIZER_DECODER_CONTINUE,
  IREE_TOKENIZER_DECODER_END_STRING,
  IREE_TOKENIZER_DECODER_END_STREAM,
} iree_tokenizer_decoder_boundary_t;

// One step can consume an input string without emitting one (CTC), join
// strings (byte runs), or end a run before accepting the next string.
typedef struct iree_tokenizer_decoder_step_t {
  // Bytes accepted from the offered fragment.
  iree_host_size_t consumed;
  // Bytes appended to the current output string.
  iree_host_size_t written;
  // Accepted the boundary following all input bytes.
  bool consumed_end;
  // The last output byte, if any, ends one logical string.
  bool emitted_end;
} iree_tokenizer_decoder_step_t;

//===----------------------------------------------------------------------===//
// Decoder Capabilities (for pre-decode optimization)
//===----------------------------------------------------------------------===//

// Capabilities declaring decoder context-dependency.
// Used by tokenizer to determine if decoded token strings can be pre-computed
// at build time, eliminating runtime decoder work during decode.
typedef uint32_t iree_tokenizer_decoder_capability_t;
enum iree_tokenizer_decoder_capability_e {
  IREE_TOKENIZER_DECODER_CAPABILITY_NONE = 0,
  // Output for each token depends only on that token's text, not on adjacent
  // tokens or stream position. Enables full pre-decode at build time.
  // Examples: Replace, Strip, concatenating Join.
  IREE_TOKENIZER_DECODER_CAPABILITY_STATELESS = 1u << 0,
  // Output for the first token in a stream differs from subsequent tokens.
  // Both forms are computed by the decoder; one cannot in general be inferred
  // by stripping a separator from the other. Requires a pre-decodable
  // capability. Examples: Metaspace (add_prefix_space), WordPiece.
  IREE_TOKENIZER_DECODER_CAPABILITY_POSITION_SENSITIVE = 1u << 1,
  // Stateless for all tokens EXCEPT byte tokens (<0xHH> pattern).
  // Byte tokens require cross-token UTF-8 accumulation (stateful), but
  // non-byte tokens are pure passthrough. Enables a hybrid pre-decode path:
  // non-byte tokens are pre-decoded at build time, byte tokens are handled
  // with an inline accumulator at decode time.
  // Examples: ByteFallback.
  IREE_TOKENIZER_DECODER_CAPABILITY_STATELESS_EXCEPT_BYTE_TOKENS = 1u << 2,
  // Stateless for most tokens (99.3% of GPT-2 vocab), but some produce
  // partial UTF-8 bytes that must accumulate across token boundaries.
  // Unlike BYTE_TOKENS where byte tokens are identifiable by <0xHH> syntax,
  // partial UTF-8 tokens look like normal tokens (e.g., GPT-2's "Ã" maps to
  // byte 0xC3 which is a UTF-8 lead byte). The byte decoder marks those
  // forms when the tokenizer builds its vocabulary table.
  // Examples: ByteLevel (GPT-2 family).
  IREE_TOKENIZER_DECODER_CAPABILITY_STATELESS_EXCEPT_PARTIAL_UTF8 = 1u << 3,
};

// One vocabulary spelling after the independent stages of the decoder.
typedef struct iree_tokenizer_decoder_form_t {
  // Borrows the original spelling or the scratch storage for this form.
  iree_string_view_t bytes;
  // A terminal byte stage produced bytes that must enter the UTF-8 stream.
  bool is_raw;
} iree_tokenizer_decoder_form_t;

//===----------------------------------------------------------------------===//
// Decoder Base Type
//===----------------------------------------------------------------------===//

// Base decoder structure. All concrete decoder types embed this at
// offset 0. The vtable provides type-specific operations; state_size is
// cached at creation time for efficient state allocation.
struct iree_tokenizer_decoder_t {
  const iree_tokenizer_decoder_vtable_t* vtable;  // Must be at offset 0.
  // Size of state struct, cached at creation.
  iree_host_size_t state_size;
  // Which transformations commute with per-vocabulary-ID lookup.
  iree_tokenizer_decoder_capability_t capabilities;
  // Incoming fragment buffer size in bytes, including room for lookahead
  // and one complete scalar. Only used by a preceding sequence stage.
  uint16_t input_capacity;
};

// Base streaming state structure. All concrete state types embed this at
// offset 0. The decoder back-pointer enables vtable dispatch from state.
struct iree_tokenizer_decoder_state_t {
  // Immutable decoder implementing this stream.
  const iree_tokenizer_decoder_t* decoder;
  // First unaccepted byte of the token resubmitted to the batch interface.
  iree_host_size_t token_offset;
};

//===----------------------------------------------------------------------===//
// Decoder VTable
//===----------------------------------------------------------------------===//

// VTable for decoder implementations.
//
// Pull-based processing model:
// - state_process() consumes token strings and writes text output
// - Caller controls batch size via input string count and output buffer
// - Incomplete sequences (e.g., partial byte fallback) buffered in state
// - state_finalize() flushes remaining buffered data
struct iree_tokenizer_decoder_vtable_t {
  void (*destroy)(iree_tokenizer_decoder_t* decoder);
  iree_status_t (*state_initialize)(const iree_tokenizer_decoder_t* decoder,
                                    void* storage,
                                    iree_tokenizer_decoder_state_t** out_state);
  void (*state_deinitialize)(iree_tokenizer_decoder_state_t* state);
  iree_status_t (*state_process)(iree_tokenizer_decoder_state_t* state,
                                 iree_tokenizer_string_list_t token_strings,
                                 iree_mutable_string_view_t output,
                                 iree_host_size_t* out_strings_consumed,
                                 iree_host_size_t* out_bytes_written);
  iree_status_t (*state_finalize)(iree_tokenizer_decoder_state_t* state,
                                  iree_mutable_string_view_t output,
                                  iree_host_size_t* out_written);
  bool (*state_has_pending)(const iree_tokenizer_decoder_state_t* state);
  // Maps one complete spelling at tokenizer construction. Required for
  // pre-decodable stages. Prefix stages can share the start of scratch:
  // they never expand. Scratch fits the longest spelling and a separator;
  // ByteLevel also reserves three disjoint output bytes per source byte.
  // Only a terminal byte stage sets is_raw. No stream is created.
  void (*predecode)(const iree_tokenizer_decoder_t* decoder, bool first,
                    iree_mutable_string_view_t scratch,
                    iree_tokenizer_decoder_form_t* form);
  // Optional composition interface. The caller initializes *step to zero
  // and retains unaccepted bytes and boundaries until the next step. Output
  // never aliases input. A short fragment can be extended for lookahead.
  iree_status_t (*state_step)(iree_tokenizer_decoder_state_t* state,
                              iree_string_view_t input,
                              iree_tokenizer_decoder_boundary_t boundary,
                              iree_mutable_string_view_t output,
                              iree_tokenizer_decoder_step_t* step);
};

// Copies the remaining bytes of a fragment. Propagates a string boundary
// even if a prefix transform consumed all of the input.
iree_status_t iree_tokenizer_decoder_copy_fragment(
    iree_tokenizer_decoder_state_t* state, iree_string_view_t input,
    iree_tokenizer_decoder_boundary_t boundary,
    iree_mutable_string_view_t output, iree_tokenizer_decoder_step_t* step);

// Batch adapter for decoders implemented in terms of string fragments.
iree_status_t iree_tokenizer_decoder_process_strings(
    iree_tokenizer_decoder_state_t* state,
    iree_tokenizer_string_list_t token_strings,
    iree_mutable_string_view_t output, iree_host_size_t* out_strings_consumed,
    iree_host_size_t* out_bytes_written);

// Finishes the stream, including remaining output strings of a sequence.
iree_status_t iree_tokenizer_decoder_finalize_strings(
    iree_tokenizer_decoder_state_t* state, iree_mutable_string_view_t output,
    iree_host_size_t* out_written);

//===----------------------------------------------------------------------===//
// Decoder Public API
//===----------------------------------------------------------------------===//

// Initializes base decoder fields. Called by concrete implementations
// after allocating the decoder struct.
void iree_tokenizer_decoder_initialize(
    iree_tokenizer_decoder_t* decoder,
    const iree_tokenizer_decoder_vtable_t* vtable, iree_host_size_t state_size,
    iree_tokenizer_decoder_capability_t capabilities);

// Frees a decoder. Safe to call with NULL.
void iree_tokenizer_decoder_free(iree_tokenizer_decoder_t* decoder);

// Returns the size of state storage required for this decoder.
static inline iree_host_size_t iree_tokenizer_decoder_state_size(
    const iree_tokenizer_decoder_t* decoder) {
  return decoder->state_size;
}

// Returns the capability flags for this decoder.
static inline iree_tokenizer_decoder_capability_t
iree_tokenizer_decoder_capabilities(const iree_tokenizer_decoder_t* decoder) {
  return decoder->capabilities;
}

// Initializes streaming state in caller-provided storage.
// |storage| must have iree_max_align_t alignment and contain at least
// iree_tokenizer_decoder_state_size() bytes.
static inline iree_status_t iree_tokenizer_decoder_state_initialize(
    const iree_tokenizer_decoder_t* decoder, void* storage,
    iree_tokenizer_decoder_state_t** out_state) {
  return decoder->vtable->state_initialize(decoder, storage, out_state);
}

// Deinitializes streaming state (does not free storage).
static inline void iree_tokenizer_decoder_state_deinitialize(
    iree_tokenizer_decoder_state_t* state) {
  if (state && state->decoder) {
    state->decoder->vtable->state_deinitialize(state);
  }
}

// Minimum output buffer size for decoders. Smaller buffers cannot guarantee
// progress on multi-byte sequences (UTF-8 max 4 bytes, replacement char 3).
#define IREE_TOKENIZER_DECODER_MIN_BUFFER_SIZE 4

// Processes a batch of token strings, writing decoded text.
//
// Reads up to |token_strings.count| strings and writes up to |output.size|
// bytes. Returns strings consumed in |out_strings_consumed| and bytes written
// in |out_bytes_written|.
//
// A token string is "consumed" (counted in |out_strings_consumed|) only if it
// has been fully processed or successfully buffered into internal state. If a
// token cannot be accepted (e.g., output buffer full and no internal buffering
// available), it is not counted. The caller should retry with the unconsumed
// tokens after draining output.
//
// May consume fewer strings than count if the output buffer is full or the
// decoder is waiting for more tokens to complete a sequence (e.g., byte
// fallback). May write fewer bytes than output capacity if input is exhausted
// or the decoder needs more tokens to produce output.
static inline iree_status_t iree_tokenizer_decoder_state_process(
    iree_tokenizer_decoder_state_t* state,
    iree_tokenizer_string_list_t token_strings,
    iree_mutable_string_view_t output, iree_host_size_t* out_strings_consumed,
    iree_host_size_t* out_bytes_written) {
  return state->decoder->vtable->state_process(
      state, token_strings, output, out_strings_consumed, out_bytes_written);
}

// Finalizes the stream, flushing all buffered data. Call after all tokens
// have been provided via state_process(). May need multiple calls if the
// output buffer is too small for buffered data.
static inline iree_status_t iree_tokenizer_decoder_state_finalize(
    iree_tokenizer_decoder_state_t* state, iree_mutable_string_view_t output,
    iree_host_size_t* out_written) {
  return state->decoder->vtable->state_finalize(state, output, out_written);
}

// Returns true if state has pending data that would produce output on
// finalize. Useful for checking if more finalize() calls are needed.
static inline bool iree_tokenizer_decoder_state_has_pending(
    const iree_tokenizer_decoder_state_t* state) {
  return state->decoder->vtable->state_has_pending(state);
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_DECODER_H_
