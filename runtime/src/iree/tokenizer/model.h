// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Model interface for segment tokenization.
//
// BPE, WordLevel, WordPiece, and Unigram models convert normalized
// segments to token IDs.
//
// The encode pipeline is:
//   Input → Normalizer → Segmenter → Model → Token IDs
//
// Design principles:
// - Pull-based: output buffer capacity drives processing
// - Streaming: each model determines which prefixes can be committed
// - Caller-owned state storage and explicit workspace allocation policy
//
// Streaming model:
// - Model tracks position within current segment
// - Tokens are emitted only when additional input cannot change their selection
// - Ambiguous paths stay owned until input or a boundary resolves them

#ifndef IREE_TOKENIZER_MODEL_H_
#define IREE_TOKENIZER_MODEL_H_

#include "iree/base/api.h"
#include "iree/tokenizer/segmenter.h"
#include "iree/tokenizer/types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct iree_tokenizer_model_t iree_tokenizer_model_t;
typedef struct iree_tokenizer_model_state_t iree_tokenizer_model_state_t;
typedef struct iree_tokenizer_model_vtable_t iree_tokenizer_model_vtable_t;

//===----------------------------------------------------------------------===//
// Segment List (for batched input)
//===----------------------------------------------------------------------===//

// List of segments for batched model input. Positions use logical transformed-
// input coordinates, independent of the current buffer's storage location.
typedef struct iree_tokenizer_segment_list_t {
  // Number of segments in values.
  iree_host_size_t count;
  // Borrowed segment ranges, in the same coordinate space as buffer_offset.
  const iree_tokenizer_segment_t* values;
  // When true, the last segment in the list is incomplete — more bytes will be
  // appended in subsequent calls. The caller retains all unreclaimed bytes and
  // resubmits the completed segment. A model may defer the entire incomplete
  // segment; partial input is not a promise of immediate token output.
  bool last_is_partial;
  // Logical position of transform_buffer[0]. A segment's first byte is at
  // transform_buffer.data + (segment.start - buffer_offset). Retained/output
  // offsets remain logical when the caller compacts or reclaims the buffer.
  iree_host_size_t buffer_offset;
} iree_tokenizer_segment_list_t;

// Creates a segment list from an array and count.
static inline iree_tokenizer_segment_list_t iree_tokenizer_make_segment_list(
    const iree_tokenizer_segment_t* values, iree_host_size_t count) {
  iree_tokenizer_segment_list_t list = {count, values,
                                        /*last_is_partial=*/false,
                                        /*buffer_offset=*/0};
  return list;
}

// Returns an empty segment list.
static inline iree_tokenizer_segment_list_t iree_tokenizer_segment_list_empty(
    void) {
  iree_tokenizer_segment_list_t list = {0, NULL, /*last_is_partial=*/false,
                                        /*buffer_offset=*/0};
  return list;
}

//===----------------------------------------------------------------------===//
// Model Base Type
//===----------------------------------------------------------------------===//

// Base model structure. All concrete model types embed this at
// offset 0. The vtable provides type-specific operations; state_size is
// cached at creation time for efficient state allocation.
struct iree_tokenizer_model_t {
  const iree_tokenizer_model_vtable_t* vtable;  // Must be at offset 0.
  // Size of state struct, cached at creation.
  iree_host_size_t state_size;
  // Human-readable model type (e.g., "BPE").
  iree_string_view_t type_name;
};

// Base streaming state structure. All concrete state types embed this at
// offset 0. The model back-pointer enables vtable dispatch from state.
//
// Concrete states own progress within the current segment and any retained
// tokenization work across input arrivals and output backpressure.
struct iree_tokenizer_model_state_t {
  // Borrowed immutable model, which outlives this state.
  const iree_tokenizer_model_t* model;
};

//===----------------------------------------------------------------------===//
// Model VTable
//===----------------------------------------------------------------------===//

// VTable for model implementations.
//
// Streaming model:
// - state_encode() processes segments incrementally
// - Model retains selection progress and pending output independently
// - Output credit controls when determined tokens can be delivered
// - state_finalize() handles any trailing bytes that need special handling
struct iree_tokenizer_model_vtable_t {
  // Releases the immutable model and its owned tables.
  void (*destroy)(iree_tokenizer_model_t* model);
  // Initializes caller storage without allocating workspace.
  void (*state_initialize)(const iree_tokenizer_model_t* model, void* storage,
                           iree_allocator_t workspace_allocator,
                           iree_tokenizer_model_state_t** out_state);
  // Discards progress while retaining allocated workspace for reuse.
  void (*state_reset)(iree_tokenizer_model_state_t* state);
  // Releases workspace without freeing the caller's fixed storage.
  void (*state_deinitialize)(iree_tokenizer_model_state_t* state);
  // Advances input selection and delivers tokens within the supplied credit.
  iree_status_t (*state_encode)(iree_tokenizer_model_state_t* state,
                                iree_const_byte_span_t transform_buffer,
                                iree_tokenizer_segment_list_t segments,
                                iree_tokenizer_token_output_t output,
                                iree_host_size_t* out_segments_consumed,
                                iree_host_size_t* out_token_count);
  // Ends input and drains any retained selection and output.
  iree_status_t (*state_finalize)(iree_tokenizer_model_state_t* state,
                                  iree_tokenizer_token_output_t output,
                                  iree_host_size_t* out_token_count);
  // Reports unresolved input or retained output awaiting completion.
  bool (*state_has_pending)(const iree_tokenizer_model_state_t* state);
  // Optional support for reclaiming an open segment. Given a nonempty
  // partial segment and output space, state_encode must produce tokens or
  // let state_reclaim release leading bytes, even across a split scalar.
  // Models requiring a complete segment leave this NULL.
  iree_host_size_t (*state_reclaim)(iree_tokenizer_model_state_t* state);
  // Borrows the vocabulary spelling for a valid token ID.
  iree_status_t (*get_token_string)(const iree_tokenizer_model_t* model,
                                    iree_tokenizer_token_id_t token_id,
                                    iree_string_view_t* out_string);
  // Optional interior boundary for an independently encodable prefix.
  // Returns zero if the model needs the whole span or prefers to keep it.
  iree_host_size_t (*find_split)(const iree_tokenizer_model_t* model,
                                 iree_string_view_t input, bool complete);
};

//===----------------------------------------------------------------------===//
// Model Public API
//===----------------------------------------------------------------------===//

// Initializes base model fields. Called by concrete implementations
// after allocating the model struct. |type_name| must be a static string
// (e.g., IREE_SV("BPE")) that outlives the model.
void iree_tokenizer_model_initialize(
    iree_tokenizer_model_t* model, const iree_tokenizer_model_vtable_t* vtable,
    iree_host_size_t state_size, iree_string_view_t type_name);

// Frees a model. Safe to call with NULL.
void iree_tokenizer_model_free(iree_tokenizer_model_t* model);

// Returns the size of state storage required for this model.
static inline iree_host_size_t iree_tokenizer_model_state_size(
    const iree_tokenizer_model_t* model) {
  return model->state_size;
}

// Initializes streaming state in caller-provided storage.
// |storage| must have iree_max_align_t alignment and contain at least
// iree_tokenizer_model_state_size() bytes.
// Initialization allocates nothing. Encoding may grow retained workspace
// through |workspace_allocator|, which must remain valid until deinitialize. A
// null or bounded allocator rejects growth when inline storage is insufficient.
static inline void iree_tokenizer_model_state_initialize(
    const iree_tokenizer_model_t* model, void* storage,
    iree_allocator_t workspace_allocator,
    iree_tokenizer_model_state_t** out_state) {
  model->vtable->state_initialize(model, storage, workspace_allocator,
                                  out_state);
}

// Discards retained progress and output while preserving workspace capacity.
// Reset allocates nothing and starts a new logical input coordinate space.
static inline void iree_tokenizer_model_state_reset(
    iree_tokenizer_model_state_t* state) {
  state->model->vtable->state_reset(state);
}

// Deinitializes streaming state (does not free storage).
static inline void iree_tokenizer_model_state_deinitialize(
    iree_tokenizer_model_state_t* state) {
  if (state && state->model) {
    state->model->vtable->state_deinitialize(state);
  }
}

// Encodes segments to token IDs, streaming within each segment.
//
// |transform_buffer| is the normalized text backing |segments|, beginning at
// segments.buffer_offset in logical transformed-input coordinates. Every
// segment must fit within that span. Model output offsets use the same logical
// coordinates; mapping them back through normalization belongs to the caller.
// The model retains unresolved work and emits tokens as their selection becomes
// independent of future input.
//
// Returns the number of fully-processed segments in |out_segments_consumed|
// and the number of tokens written in |out_token_count|. May consume fewer
// segments than provided if the output buffer fills mid-segment. In that case,
// state remembers the position within the partial segment and the next call
// continues from there. A partially-processed segment is not counted in
// |out_segments_consumed| until fully complete.
static inline iree_status_t iree_tokenizer_model_state_encode(
    iree_tokenizer_model_state_t* state,
    iree_const_byte_span_t transform_buffer,
    iree_tokenizer_segment_list_t segments,
    iree_tokenizer_token_output_t output,
    iree_host_size_t* out_segments_consumed,
    iree_host_size_t* out_token_count) {
  return state->model->vtable->state_encode(state, transform_buffer, segments,
                                            output, out_segments_consumed,
                                            out_token_count);
}

// Ends input and drains retained selection/output state. Call after all input
// has been accepted via state_encode(). May require multiple calls as output
// credit arrives. After an encoding error, reset or deinitialize the state.
static inline iree_status_t iree_tokenizer_model_state_finalize(
    iree_tokenizer_model_state_t* state, iree_tokenizer_token_output_t output,
    iree_host_size_t* out_token_count) {
  return state->model->vtable->state_finalize(state, output, out_token_count);
}

// Returns true if state has pending data that would produce output on
// finalize. Useful for checking if more finalize() calls are needed.
static inline bool iree_tokenizer_model_state_has_pending(
    const iree_tokenizer_model_state_t* state) {
  return state->model->vtable->state_has_pending(state);
}

// Releases the model's borrow of leading bytes in the current partial segment.
// The returned count advances the caller's segment start and input buffer
// origin. It never changes logical output coordinates. Retained selection and
// output may outlive these input bytes; the model owns all information needed
// after reclamation. Returns zero when no further input can be released.
static inline iree_host_size_t iree_tokenizer_model_state_reclaim(
    iree_tokenizer_model_state_t* state) {
  return state->model->vtable->state_reclaim
             ? state->model->vtable->state_reclaim(state)
             : 0;
}

// Finds a byte offset strictly inside |input|, or zero to keep it intact.
// Encoding the two sides as separate complete segments preserves all IDs and
// logical offsets. If !|complete|, this must hold for every continuation.
// The caller supplies only committed input, excluding bytes a pending match
// could remove. This query neither consumes input nor retains any state.
static inline iree_host_size_t iree_tokenizer_model_find_split(
    const iree_tokenizer_model_t* model, iree_string_view_t input,
    bool complete) {
  return model->vtable->find_split
             ? model->vtable->find_split(model, input, complete)
             : 0;
}

// Looks up the string representation of a token ID. The returned string is
// valid for the lifetime of the model (typically backed by vocab storage).
// Returns IREE_STATUS_NOT_FOUND if |token_id| is not in the vocabulary.
static inline iree_status_t iree_tokenizer_model_get_token_string(
    const iree_tokenizer_model_t* model, iree_tokenizer_token_id_t token_id,
    iree_string_view_t* out_string) {
  return model->vtable->get_token_string(model, token_id, out_string);
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_MODEL_H_
