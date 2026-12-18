// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/tokenizer.h"

#include <string.h>

#include "iree/base/internal/debugging.h"
#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/decode_table.h"
#include "iree/tokenizer/decoder.h"
#include "iree/tokenizer/model.h"
#include "iree/tokenizer/normalizer.h"
#include "iree/tokenizer/piece_state.h"
#include "iree/tokenizer/postprocessor.h"
#include "iree/tokenizer/segmenter.h"
#include "iree/tokenizer/special_tokens.h"
#include "iree/tokenizer/tokenizer_instance.h"
#include "iree/tokenizer/vocab/vocab.h"

//===----------------------------------------------------------------------===//
// Configuration Constants
//===----------------------------------------------------------------------===//

// Segment batch size. This determines how many segments are buffered
// between the segmenter and model stages. Larger values amortize vtable
// call overhead but use more state storage.
#define IREE_TOKENIZER_SEGMENT_BATCH_SIZE 64

// Default string batch size for decode. This determines how many token strings
// are looked up from vocab before feeding to the decoder. Larger values
// amortize vtable call overhead but use more state storage (16 bytes per slot
// on 64-bit systems for iree_string_view_t).
#define IREE_TOKENIZER_DEFAULT_STRING_BATCH_SIZE 64

//===----------------------------------------------------------------------===//
// Internal Structures
//===----------------------------------------------------------------------===//

// Completion advances only after the preceding producer can emit no more.
// MATCH drains normalized token matching before the segmenter receives EOF.
typedef uint8_t iree_tokenizer_encode_phase_t;
enum iree_tokenizer_encode_phase_e {
  IREE_TOKENIZER_ENCODE_PHASE_PROCESS = 0,
  IREE_TOKENIZER_ENCODE_PHASE_NORMALIZE,
  IREE_TOKENIZER_ENCODE_PHASE_MATCH,
  IREE_TOKENIZER_ENCODE_PHASE_SEGMENT,
  IREE_TOKENIZER_ENCODE_PHASE_MODEL,
  IREE_TOKENIZER_ENCODE_PHASE_SUFFIX,
  IREE_TOKENIZER_ENCODE_PHASE_DONE,
};

// Internal encode state structure.
// Layout in state_storage:
//   [encode_state_t]
//   [segment_buffer (segment_batch_size * sizeof(segment_t))]
//   [piece_state (optional)]
//   [normalizer_state (normalizer->state_size bytes)]
//   [segmenter_state (segmenter->state_size bytes)]
//   [model_state (model->state_size bytes)]
struct iree_tokenizer_encode_state_t {
  // Borrowed immutable tokenizer, which outlives this state.
  const iree_tokenizer_t* tokenizer;
  // Caller-supplied allocator for transform and model overflow storage.
  iree_allocator_t workspace_allocator;

  // Active transform ring, borrowing caller storage until overflow growth.
  iree_byte_span_t transform_buffer;
  // Owned replacement for an exhausted caller ring, retained across resets.
  uint8_t* transform_overflow;
  // Normalized text awaiting piece normalization, or NULL for a shared ring.
  iree_tokenizer_piece_state_t* piece;

  // Flags from initialization.
  iree_tokenizer_encode_flags_t flags;

  // Unresolved raw bytes already consumed from the caller. The view always
  // borrows an immutable token spelling, including any suffix left over
  // when a shorter token wins. It never points into a caller's feed.
  iree_string_view_t raw_prefix;

  // First logical normalized position not ruled out as an added-token start.
  // Retained while segmentation borrows the already searched prefix. Appending
  // normalized bytes, ring wrap, and ring growth preserve earlier rejections.
  iree_host_size_t post_norm_scan_position;

  // Ring buffer position tracking. All positions are logical (cumulative).
  // Physical buffer index = logical_position & capacity_mask.
  // Invariants:
  //   read_position <= segmenter_view_start <= write_position
  //   write_position - read_position <= (capacity_mask + 1)
  //
  // Buffer capacity - 1, for fast & instead of %. Must be power of two minus 1.
  iree_host_size_t capacity_mask;
  // Oldest byte still needed. Bytes before this position can be overwritten.
  iree_host_size_t read_position;
  // Where the next bytes for the segmenter are written.
  iree_host_size_t write_position;
  // Start of segmenter's view. The segmenter sees [segmenter_view_start,
  // write_position). Used for view management and reclaim tracking. Advances
  // when segmenter consumes bytes or when post-norm special tokens skip bytes.
  iree_host_size_t segmenter_view_start;
  // Contiguous ring view borrowed while finalizing a span. Writers and ring
  // growth resume after the last batch. NULL data means no span is draining.
  iree_string_view_t finalizing_span;

  // Number of segments queued for the model.
  iree_host_size_t segment_count;
  // Prefix of the queued segments already consumed by the model.
  iree_host_size_t segments_consumed;

  // Normalizer in trailing stage storage, or NULL.
  iree_tokenizer_normalizer_state_t* normalizer_state;
  // Segmenter in trailing stage storage, or NULL.
  iree_tokenizer_segmenter_state_t* segmenter_state;
  // Model in trailing stage storage.
  iree_tokenizer_model_state_t* model_state;

  // Postprocessor state. When phase is IDLE, all postprocessor operations are
  // no-ops (either ADD_SPECIAL_TOKENS not set or template has no tokens).
  iree_tokenizer_postprocessor_encode_state_t postprocessor;

  // Deferred pre-normalization special token emission.
  //
  // When a special token is matched but the pipeline still has content (ring
  // buffer or pending segments), we defer emission until that content is
  // tokenized. This ensures correct output ordering: "hello<|endoftext|>world"
  // produces [hello_tokens..., <|endoftext|>, world_tokens...], not
  // [<|endoftext|>, hello_tokens..., world_tokens...].
  //
  // -1 means no pending token. When >= 0, emit after pipeline flushes.
  iree_tokenizer_token_id_t pending_special_token;

  // A raw added token opened the input before a conditional Prepend.
  bool first_consumed_by_special_token;

  // Byte length of a viable spelling prefix in the normalized input.
  // Segmentation cannot advance until that prefix grows or the span ends.
  uint8_t post_norm_prefix_length;

  // Producer completion frontier, retained across output backpressure.
  iree_tokenizer_encode_phase_t phase;
  // Batch of segment_batch_size slots, followed by aligned pipeline states.
  iree_tokenizer_segment_t segments[];
};

//===----------------------------------------------------------------------===//
// Ring Buffer Helpers
//===----------------------------------------------------------------------===//

// Returns the number of bytes currently in the ring buffer.
// This is the distance between read and write positions.
static inline iree_host_size_t iree_tokenizer_ring_used(
    const iree_tokenizer_encode_state_t* state) {
  return state->write_position - state->read_position;
}

// Normalization writes directly into the segmenter's ring unless an ordinary
// piece must first be rewritten. The write may extend into the mirror.
static inline iree_mutable_string_view_t iree_tokenizer_ring_output(
    iree_tokenizer_encode_state_t* state) {
  return iree_make_mutable_string_view(
      (char*)state->transform_buffer.data +
          (state->write_position & state->capacity_mask),
      state->capacity_mask + 1 - iree_tokenizer_ring_used(state));
}

static inline iree_mutable_string_view_t iree_tokenizer_normalizer_output(
    iree_tokenizer_encode_state_t* state) {
  return state->piece ? iree_tokenizer_piece_state_output(state->piece)
                      : iree_tokenizer_ring_output(state);
}

// Cold overflow path. Logical positions and segmenter-relative offsets do not
// change; only the mapping into physical ring storage changes. The pump drains
// any finalized span before returning to the producers that can require growth.
static iree_status_t iree_tokenizer_ring_grow(
    iree_tokenizer_encode_state_t* state) {
  iree_host_size_t old_capacity = state->capacity_mask + 1;
  iree_host_size_t allocation_size = 0;
  if (!iree_host_size_checked_mul(old_capacity, 4, &allocation_size)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "tokenizer transform ring size overflow");
  }
  iree_host_size_t new_capacity = allocation_size / 2;
  uint8_t* storage = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      state->workspace_allocator, allocation_size, (void**)&storage));
  iree_host_size_t position = state->read_position;
  while (position < state->write_position) {
    iree_host_size_t old_offset = position & state->capacity_mask;
    iree_host_size_t new_offset = position & (new_capacity - 1);
    iree_host_size_t length = iree_min(
        state->write_position - position,
        iree_min(old_capacity - old_offset, new_capacity - new_offset));
    memcpy(storage + new_offset, state->transform_buffer.data + old_offset,
           length);
    position += length;
  }
  iree_allocator_free(state->workspace_allocator, state->transform_overflow);
  state->transform_overflow = storage;
  state->transform_buffer = iree_make_byte_span(storage, allocation_size);
  state->capacity_mask = new_capacity - 1;
  return iree_ok_status();
}

// Commit a contiguous write, copying the wrapped suffix from the mirror.
static inline void iree_tokenizer_ring_commit(
    iree_tokenizer_encode_state_t* state, iree_host_size_t bytes_written) {
  iree_host_size_t physical_write_start =
      state->write_position & state->capacity_mask;
  state->write_position += bytes_written;
  iree_host_size_t capacity = state->capacity_mask + 1;
  if (physical_write_start + bytes_written > capacity) {
    iree_host_size_t overflow = physical_write_start + bytes_written - capacity;
    memcpy(state->transform_buffer.data,
           state->transform_buffer.data + capacity, overflow);
  }
}

static inline void iree_tokenizer_normalizer_commit(
    iree_tokenizer_encode_state_t* state, iree_host_size_t bytes_written) {
  if (state->piece) {
    state->piece->end += (uint16_t)bytes_written;
  } else {
    iree_tokenizer_ring_commit(state, bytes_written);
  }
}

// Returns a contiguous view of [start, end) in logical ring coordinates.
// The mirrored bytes remain valid until the next write to their source region.
static iree_string_view_t iree_tokenizer_ring_get_view(
    iree_tokenizer_encode_state_t* state, iree_host_size_t start,
    iree_host_size_t end) {
  iree_host_size_t length = end - start;
  iree_host_size_t capacity = state->capacity_mask + 1;
  iree_host_size_t physical_start = start & state->capacity_mask;
  if (physical_start + length > capacity) {
    iree_host_size_t wrap_length = physical_start + length - capacity;
    memcpy(state->transform_buffer.data + capacity,
           state->transform_buffer.data, wrap_length);
  }
  return iree_make_string_view(
      (const char*)state->transform_buffer.data + physical_start, length);
}

//===----------------------------------------------------------------------===//
// Builder Implementation
//===----------------------------------------------------------------------===//

void iree_tokenizer_builder_initialize(iree_allocator_t allocator,
                                       iree_tokenizer_builder_t* out_builder) {
  IREE_TRACE_ZONE_BEGIN(z0);
  memset(out_builder, 0, sizeof(*out_builder));
  out_builder->allocator = allocator;
  out_builder->string_batch_size = IREE_TOKENIZER_DEFAULT_STRING_BATCH_SIZE;
  IREE_TRACE_ZONE_END(z0);
}

void iree_tokenizer_builder_deinitialize(iree_tokenizer_builder_t* builder) {
  if (!builder) {
    return;
  }
  IREE_TRACE_ZONE_BEGIN(z0);

  // Free any components still owned by builder.
  // After successful build(), components are transferred to tokenizer,
  // so this becomes a no-op. Only frees on error path.
  iree_tokenizer_normalizer_free(builder->normalizer);
  iree_tokenizer_segmenter_free(builder->segmenter);
  // Free model BEFORE vocab since model references but doesn't own vocab.
  iree_tokenizer_model_free(builder->model);
  iree_tokenizer_decoder_free(builder->decoder);
  iree_tokenizer_normalizer_free(builder->decode_transform);
  iree_tokenizer_postprocessor_deinitialize(&builder->postprocessor);
  iree_tokenizer_special_tokens_deinitialize(&builder->special_tokens);
  iree_tokenizer_special_tokens_deinitialize(
      &builder->special_tokens_post_norm);
  iree_tokenizer_vocab_free(builder->vocab);

  memset(builder, 0, sizeof(*builder));
  IREE_TRACE_ZONE_END(z0);
}

void iree_tokenizer_builder_set_normalizer(
    iree_tokenizer_builder_t* builder,
    iree_tokenizer_normalizer_t* normalizer) {
  IREE_ASSERT_ARGUMENT(builder);
  // Free existing normalizer if any.
  iree_tokenizer_normalizer_free(builder->normalizer);
  builder->normalizer = normalizer;
}

void iree_tokenizer_builder_set_segmenter(
    iree_tokenizer_builder_t* builder, iree_tokenizer_segmenter_t* segmenter) {
  IREE_ASSERT_ARGUMENT(builder);
  // Free existing segmenter if any.
  iree_tokenizer_segmenter_free(builder->segmenter);
  builder->segmenter = segmenter;
}

void iree_tokenizer_builder_set_model(iree_tokenizer_builder_t* builder,
                                      iree_tokenizer_model_t* model) {
  IREE_ASSERT_ARGUMENT(builder);
  // Free existing model if any.
  iree_tokenizer_model_free(builder->model);
  builder->model = model;
}

void iree_tokenizer_builder_set_decoder(iree_tokenizer_builder_t* builder,
                                        iree_tokenizer_decoder_t* decoder) {
  IREE_ASSERT_ARGUMENT(builder);
  // Free existing decoder if any.
  iree_tokenizer_decoder_free(builder->decoder);
  builder->decoder = decoder;
}

void iree_tokenizer_builder_set_decode_transform(
    iree_tokenizer_builder_t* builder, iree_tokenizer_normalizer_t* transform) {
  IREE_ASSERT_ARGUMENT(builder);
  iree_tokenizer_normalizer_free(builder->decode_transform);
  builder->decode_transform = transform;
}

void iree_tokenizer_builder_set_postprocessor(
    iree_tokenizer_builder_t* builder,
    iree_tokenizer_postprocessor_t postprocessor) {
  IREE_ASSERT_ARGUMENT(builder);
  iree_tokenizer_postprocessor_deinitialize(&builder->postprocessor);
  builder->postprocessor = postprocessor;
}

void iree_tokenizer_builder_set_special_tokens(
    iree_tokenizer_builder_t* builder,
    iree_tokenizer_special_tokens_t* special_tokens) {
  IREE_ASSERT_ARGUMENT(builder);
  IREE_ASSERT_ARGUMENT(special_tokens);
  iree_tokenizer_special_tokens_deinitialize(&builder->special_tokens);
  // Move ownership: copy struct and clear source.
  builder->special_tokens = *special_tokens;
  memset(special_tokens, 0, sizeof(*special_tokens));
}

void iree_tokenizer_builder_set_special_tokens_post_norm(
    iree_tokenizer_builder_t* builder,
    iree_tokenizer_special_tokens_t* special_tokens) {
  IREE_ASSERT_ARGUMENT(builder);
  IREE_ASSERT_ARGUMENT(special_tokens);
  iree_tokenizer_special_tokens_deinitialize(
      &builder->special_tokens_post_norm);
  // Move ownership: copy struct and clear source.
  builder->special_tokens_post_norm = *special_tokens;
  memset(special_tokens, 0, sizeof(*special_tokens));
}

void iree_tokenizer_builder_set_vocab(iree_tokenizer_builder_t* builder,
                                      iree_tokenizer_vocab_t* vocab) {
  IREE_ASSERT_ARGUMENT(builder);
  // Free existing vocab if any.
  iree_tokenizer_vocab_free(builder->vocab);
  builder->vocab = vocab;
}

void iree_tokenizer_builder_set_string_batch_size(
    iree_tokenizer_builder_t* builder, iree_host_size_t batch_size) {
  IREE_ASSERT_ARGUMENT(builder);
  builder->string_batch_size = batch_size;
}

iree_status_t iree_tokenizer_builder_build(iree_tokenizer_builder_t* builder,
                                           iree_tokenizer_t** out_tokenizer) {
  IREE_ASSERT_ARGUMENT(builder);
  IREE_ASSERT_ARGUMENT(out_tokenizer);
  *out_tokenizer = NULL;

  IREE_TRACE_ZONE_BEGIN(z0);

  // Validate required components.
  // Note: segmenter is optional - NULL means passthrough (entire input as one
  // segment). This is used by tokenizers with null pre_tokenizer (TinyLlama,
  // Phi-3, etc.).
  iree_status_t status = iree_ok_status();
  if (!builder->model) {
    status =
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "model is required");
  }
  if (iree_status_is_ok(status) && builder->string_batch_size == 0) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "string_batch_size must be > 0");
  }

  if (iree_status_is_ok(status) && builder->decode_transform &&
      (!builder->decoder || !builder->vocab)) {
    status = iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "decode text transform requires a decoder and vocabulary");
  }

  if (iree_status_is_ok(status) &&
      (builder->piece_normalizer.whitespace > IREE_TOKENIZER_WHITESPACE_SPLIT ||
       builder->piece_normalizer.prepend > IREE_TOKENIZER_PREPEND_ALWAYS ||
       !iree_unicode_utf8_encoded_length(
           builder->piece_normalizer.replacement))) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "invalid tokenizer piece normalizer");
  }

  // Allocate tokenizer struct.
  iree_tokenizer_t* tokenizer = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(builder->allocator, sizeof(*tokenizer),
                                   (void**)&tokenizer);
  }

  if (iree_status_is_ok(status)) {
    tokenizer->allocator = builder->allocator;
    tokenizer->piece_normalizer = builder->piece_normalizer;
    tokenizer->string_batch_size = builder->string_batch_size;

    // Transfer ownership of components from builder to tokenizer.
    tokenizer->normalizer = builder->normalizer;
    tokenizer->segmenter = builder->segmenter;
    tokenizer->model = builder->model;
    tokenizer->decoder = builder->decoder;
    tokenizer->decode_transform = builder->decode_transform;
    tokenizer->postprocessor = builder->postprocessor;
    tokenizer->special_tokens = builder->special_tokens;
    tokenizer->special_tokens_post_norm = builder->special_tokens_post_norm;
    tokenizer->vocab = builder->vocab;

    // Clear builder (ownership transferred).
    builder->normalizer = NULL;
    builder->piece_normalizer = (iree_tokenizer_piece_normalizer_t){0};
    builder->segmenter = NULL;
    builder->model = NULL;
    builder->decoder = NULL;
    builder->decode_transform = NULL;
    memset(&builder->postprocessor, 0, sizeof(builder->postprocessor));
    memset(&builder->special_tokens, 0, sizeof(builder->special_tokens));
    memset(&builder->special_tokens_post_norm, 0,
           sizeof(builder->special_tokens_post_norm));
    builder->vocab = NULL;

    // Build pre-decoded token table for fast-path decode.
    status = iree_tokenizer_decode_table_initialize(
        tokenizer->decoder, tokenizer->vocab, tokenizer->allocator,
        &tokenizer->pre_decoded);
    if (iree_status_is_ok(status) && tokenizer->decode_transform) {
      // UTF-8 repair can expand each vocabulary byte to U+FFFD. Reserve that
      // bound plus a separator and the byte accumulator's unfinished scalar.
      iree_host_size_t capacity = 0;
      if (!iree_host_size_checked_mul(
              iree_tokenizer_vocab_max_token_length(tokenizer->vocab), 3,
              &capacity) ||
          !iree_host_size_checked_add(capacity, 16, &capacity)) {
        status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                  "decoded token size exceeds address space");
      } else {
        tokenizer->decode_transform_capacity = iree_max(
            (iree_host_size_t)256,
            iree_max(capacity, tokenizer->pre_decoded.maximum_token_length));
      }
    }
  }

  if (iree_status_is_ok(status)) {
    *out_tokenizer = tokenizer;
  } else {
    iree_tokenizer_free(tokenizer);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

//===----------------------------------------------------------------------===//
// Tokenizer
//===----------------------------------------------------------------------===//

void iree_tokenizer_free(iree_tokenizer_t* tokenizer) {
  if (!tokenizer) {
    return;
  }

  iree_allocator_t allocator = tokenizer->allocator;

  // Free pre-decoded table (single slab covers offsets + data).
  iree_allocator_free(allocator, tokenizer->pre_decoded.slab);

  // Free owned components.
  iree_tokenizer_normalizer_free(tokenizer->normalizer);
  iree_tokenizer_segmenter_free(tokenizer->segmenter);
  // Free model BEFORE vocab since model references but doesn't own vocab.
  iree_tokenizer_model_free(tokenizer->model);
  iree_tokenizer_decoder_free(tokenizer->decoder);
  iree_tokenizer_normalizer_free(tokenizer->decode_transform);
  iree_tokenizer_postprocessor_deinitialize(&tokenizer->postprocessor);
  iree_tokenizer_special_tokens_deinitialize(&tokenizer->special_tokens);
  iree_tokenizer_special_tokens_deinitialize(
      &tokenizer->special_tokens_post_norm);
  iree_tokenizer_vocab_free(tokenizer->vocab);

  iree_allocator_free(allocator, tokenizer);
}

const iree_tokenizer_vocab_t* iree_tokenizer_vocab(
    const iree_tokenizer_t* tokenizer) {
  return tokenizer->vocab;
}

iree_host_size_t iree_tokenizer_max_special_token_count(
    const iree_tokenizer_t* tokenizer) {
  // Return the larger of single/pair template counts (pair may have more
  // tokens due to infix separators).
  iree_host_size_t single_count =
      iree_tokenizer_postprocessor_template_total_count(
          &tokenizer->postprocessor.single);
  iree_host_size_t pair_count =
      iree_tokenizer_postprocessor_template_total_count(
          &tokenizer->postprocessor.pair);
  return single_count > pair_count ? single_count : pair_count;
}

iree_string_view_t iree_tokenizer_model_type_name(
    const iree_tokenizer_t* tokenizer) {
  return tokenizer->model->type_name;
}

static bool iree_tokenizer_has_exact_predecoded(
    const iree_tokenizer_t* tokenizer) {
  const iree_tokenizer_pre_decoded_t* pre_decoded = &tokenizer->pre_decoded;
  // Exclude tokenizers with post-decode transforms, first-only raw forms
  // (has_raw without raw_bitmap), or position-sensitive ByteLevel raw paths.
  return pre_decoded->slab != NULL && tokenizer->decode_transform == NULL &&
         !(pre_decoded->has_raw && pre_decoded->raw_bitmap == NULL) &&
         !(pre_decoded->first_tokens != NULL && pre_decoded->is_byte_level &&
           pre_decoded->has_raw);
}

void iree_tokenizer_query_vocab_table(
    const iree_tokenizer_t* tokenizer,
    iree_tokenizer_vocab_table_view_t* out_view) {
  if (!out_view) {
    return;
  }
  memset(out_view, 0, sizeof(*out_view));
  if (!tokenizer) {
    return;
  }
  out_view->vocab = tokenizer->vocab;
  out_view->vocab_capacity =
      tokenizer->vocab ? iree_tokenizer_vocab_capacity(tokenizer->vocab) : 0;
  if (!iree_tokenizer_has_exact_predecoded(tokenizer)) {
    return;
  }
  const iree_tokenizer_pre_decoded_t* pre_decoded = &tokenizer->pre_decoded;
  out_view->exact_predecoded = true;
  out_view->position_sensitive = pre_decoded->first_tokens != NULL;
  out_view->needs_byte_accumulator = pre_decoded->has_raw;
  out_view->offsets = pre_decoded->offsets;
  out_view->data = pre_decoded->data;
  out_view->raw_first_id = pre_decoded->raw_first_id;
  out_view->raw_id_span = pre_decoded->raw_id_span;
  out_view->raw_bitmap = pre_decoded->raw_bitmap;
}

iree_string_view_t iree_tokenizer_vocab_table_first_token_text(
    const iree_tokenizer_t* tokenizer, int32_t token_id) {
  if (!tokenizer || !tokenizer->vocab || token_id < 0 ||
      !iree_tokenizer_has_exact_predecoded(tokenizer)) {
    return iree_string_view_empty();
  }
  const iree_tokenizer_pre_decoded_t* pre_decoded = &tokenizer->pre_decoded;
  const iree_host_size_t vocab_capacity =
      iree_tokenizer_vocab_capacity(tokenizer->vocab);
  if ((iree_host_size_t)token_id >= vocab_capacity) {
    return iree_string_view_empty();
  }
  if (iree_any_bit_set(
          iree_tokenizer_vocab_token_attrs(tokenizer->vocab, token_id),
          IREE_TOKENIZER_TOKEN_ATTR_UNUSED)) {
    return iree_string_view_empty();
  }
  if (pre_decoded->first_tokens) {
    const iree_tokenizer_decoded_span_t first =
        pre_decoded->first_tokens[token_id];
    return iree_make_string_view(
        (const char*)(pre_decoded->data + first.offset), first.length);
  }
  const uint32_t start = pre_decoded->offsets[token_id];
  const uint32_t end = pre_decoded->offsets[token_id + 1];
  return iree_make_string_view((const char*)(pre_decoded->data + start),
                               end - start);
}

//===----------------------------------------------------------------------===//
// Batch Encode/Decode
//===----------------------------------------------------------------------===//

// Complete-input callers can diagnose a stall as an exhausted output span or
// incomplete final input. Incremental callers may supply more of either.
static iree_status_t iree_tokenizer_encode_state_feed_internal(
    iree_tokenizer_encode_state_t* state, iree_string_view_t chunk,
    iree_tokenizer_token_output_t output, bool is_final_input,
    iree_host_size_t* out_bytes_consumed, iree_host_size_t* out_token_count);

iree_status_t iree_tokenizer_encode(const iree_tokenizer_t* tokenizer,
                                    iree_string_view_t text,
                                    iree_tokenizer_encode_flags_t flags,
                                    iree_tokenizer_token_output_t output,
                                    iree_allocator_t allocator,
                                    iree_host_size_t* out_token_count) {
  IREE_ASSERT_ARGUMENT(tokenizer);
  IREE_ASSERT_ARGUMENT(output.token_ids);
  IREE_ASSERT_ARGUMENT(out_token_count);
  *out_token_count = 0;
  IREE_TRACE_ZONE_BEGIN(z0);

  // Allocate combined buffer for state + transform.
  iree_host_size_t state_size = 0;
  iree_status_t status =
      iree_tokenizer_encode_state_calculate_size(tokenizer, &state_size);

  // The whole input size is known here. An initial ring proportional to that
  // size avoids repeated growth for pre-tokenizers with infrequent splits
  // (e.g., DeepSeek-V3's Sequence on English text). The streaming size
  // recommendation caps the initial allocation at 16 KiB by default.
  // In either case, normalization can expand a segment beyond the estimate.
  iree_host_size_t transform_size =
      iree_tokenizer_transform_buffer_oneshot_size(text.size);
  iree_host_size_t total_size = 0;
  iree_host_size_t transform_offset = 0;
  if (iree_status_is_ok(status)) {
    status = IREE_STRUCT_LAYOUT(
        state_size, &total_size,
        IREE_STRUCT_ARRAY_FIELD(transform_size, 1, uint8_t, &transform_offset));
  }

  uint8_t* buffer = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(allocator, total_size, (void**)&buffer);
  }

  // Initialize and run pipeline. AT_INPUT_START is always set for fresh
  // encodes. TRACK_OFFSETS is inferred from the output having an offsets
  // buffer.
  iree_tokenizer_encode_state_t* state = NULL;
  if (iree_status_is_ok(status)) {
    iree_tokenizer_encode_flags_t effective_flags =
        flags | IREE_TOKENIZER_ENCODE_FLAG_AT_INPUT_START;
    if (output.token_offsets) {
      effective_flags |= IREE_TOKENIZER_ENCODE_FLAG_TRACK_OFFSETS;
    }
    status = iree_tokenizer_encode_state_initialize(
        tokenizer, iree_make_byte_span(buffer, state_size),
        iree_make_byte_span(buffer + transform_offset, transform_size),
        iree_tokenizer_offset_run_list_empty(), effective_flags, allocator,
        &state);
  }

  // Feed all input, collecting tokens.
  iree_host_size_t total_tokens = 0;
  while (iree_status_is_ok(status) && text.size > 0) {
    iree_host_size_t bytes_consumed = 0;
    iree_host_size_t tokens_written = 0;
    iree_tokenizer_token_output_t sub_output = {
        .capacity = output.capacity - total_tokens,
        .token_ids = &output.token_ids[total_tokens],
        .token_offsets =
            output.token_offsets ? &output.token_offsets[total_tokens] : NULL,
        .type_ids = output.type_ids ? &output.type_ids[total_tokens] : NULL,
    };
    status = iree_tokenizer_encode_state_feed_internal(
        state, text, sub_output, /*is_final_input=*/true, &bytes_consumed,
        &tokens_written);
    total_tokens += tokens_written;
    text.data += bytes_consumed;
    text.size -= bytes_consumed;
  }

  // Finalize to flush remaining tokens.
  if (iree_status_is_ok(status)) {
    iree_host_size_t final_tokens = 0;
    iree_tokenizer_token_output_t final_output = {
        .capacity = output.capacity - total_tokens,
        .token_ids = &output.token_ids[total_tokens],
        .token_offsets =
            output.token_offsets ? &output.token_offsets[total_tokens] : NULL,
        .type_ids = output.type_ids ? &output.type_ids[total_tokens] : NULL,
    };
    status = iree_tokenizer_encode_state_finalize(state, final_output,
                                                  &final_tokens);
    total_tokens += final_tokens;
    if (iree_status_is_ok(status) &&
        iree_tokenizer_encode_state_has_pending(state)) {
      status = iree_make_status(
          IREE_STATUS_RESOURCE_EXHAUSTED,
          "encode output capacity exhausted during finalization");
    }
  }

  if (iree_status_is_ok(status)) {
    *out_token_count = total_tokens;
  }

  // Cleanup.
  iree_tokenizer_encode_state_deinitialize(state);
  iree_allocator_free(allocator, buffer);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

//===----------------------------------------------------------------------===//
// Multi-Item Batch Encode/Decode
//===----------------------------------------------------------------------===//

typedef uint32_t iree_tokenizer_encode_state_reset_flags_t;
enum iree_tokenizer_encode_state_reset_flag_bits_e {
  IREE_TOKENIZER_ENCODE_STATE_RESET_FLAG_NONE = 0u,
  // Preserve postprocessor phase/template while resetting the rest of the
  // encode pipeline. Used between pair sequence A and sequence B.
  IREE_TOKENIZER_ENCODE_STATE_RESET_FLAG_PRESERVE_POSTPROCESSOR = 1u << 0,
};

typedef uint32_t iree_tokenizer_encode_state_finalize_flags_t;
enum iree_tokenizer_encode_state_finalize_flag_bits_e {
  IREE_TOKENIZER_ENCODE_STATE_FINALIZE_FLAG_NONE = 0u,
  // Finalize normalizer/segmenter/model state without transitioning to or
  // emitting the postprocessor suffix. Used after pair sequence A so the
  // caller can emit the pair infix and continue with sequence B.
  IREE_TOKENIZER_ENCODE_STATE_FINALIZE_FLAG_OMIT_SUFFIX = 1u << 0,
};

static iree_status_t iree_tokenizer_encode_state_finalize_internal(
    iree_tokenizer_encode_state_t* state, iree_tokenizer_token_output_t output,
    iree_tokenizer_encode_state_finalize_flags_t finalize_flags,
    iree_host_size_t* out_token_count);

static iree_status_t iree_tokenizer_encode_state_reset_internal(
    iree_tokenizer_encode_state_t* state, iree_tokenizer_encode_flags_t flags,
    iree_tokenizer_encode_state_reset_flags_t reset_flags) {
  if (!state) {
    return iree_ok_status();
  }
  const iree_tokenizer_t* tokenizer = state->tokenizer;

  // Reset model progress while retaining its workspace capacity.
  if (state->model_state) {
    iree_tokenizer_model_state_reset(state->model_state);
  }
  // Reinitialize the fixed-size transform stages.
  iree_tokenizer_segmenter_state_deinitialize(state->segmenter_state);
  iree_tokenizer_normalizer_state_deinitialize(state->normalizer_state);

  // Reset ring buffer positions.
  state->flags = flags;
  state->read_position = 0;
  state->write_position = 0;
  state->segmenter_view_start = 0;
  state->finalizing_span = iree_string_view_empty();
  state->post_norm_scan_position = 0;
  state->post_norm_prefix_length = 0;
  state->segment_count = 0;
  state->segments_consumed = 0;

  // Re-initialize pipeline stage states (storage layout unchanged).
  if (state->piece) {
    iree_tokenizer_piece_state_initialize(&tokenizer->piece_normalizer,
                                          state->piece);
  }
  if (state->normalizer_state) {
    IREE_RETURN_IF_ERROR(iree_tokenizer_normalizer_state_initialize(
        tokenizer->normalizer, (void*)state->normalizer_state,
        &state->normalizer_state));
  }
  if (state->segmenter_state) {
    IREE_RETURN_IF_ERROR(iree_tokenizer_segmenter_state_initialize(
        tokenizer->segmenter, (void*)state->segmenter_state,
        &state->segmenter_state));
  }

  state->raw_prefix = iree_string_view_empty();

  if (!iree_all_bits_set(
          reset_flags,
          IREE_TOKENIZER_ENCODE_STATE_RESET_FLAG_PRESERVE_POSTPROCESSOR)) {
    if (iree_all_bits_set(flags,
                          IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS)) {
      iree_tokenizer_postprocessor_encode_state_initialize(
          &tokenizer->postprocessor, &tokenizer->postprocessor.single,
          &state->postprocessor);
    } else {
      memset(&state->postprocessor, 0, sizeof(state->postprocessor));
    }
  }

  state->pending_special_token = -1;
  state->first_consumed_by_special_token = false;
  state->phase = IREE_TOKENIZER_ENCODE_PHASE_PROCESS;
  return iree_ok_status();
}

static iree_tokenizer_token_output_t iree_tokenizer_sub_token_output(
    iree_tokenizer_token_output_t output, iree_host_size_t token_offset) {
  iree_tokenizer_token_output_t sub_output = {
      .capacity = output.capacity - token_offset,
      .token_ids = output.token_ids ? &output.token_ids[token_offset] : NULL,
      .token_offsets =
          output.token_offsets ? &output.token_offsets[token_offset] : NULL,
      .type_ids = output.type_ids ? &output.type_ids[token_offset] : NULL,
  };
  return sub_output;
}

static iree_status_t iree_tokenizer_encode_batch_feed_sequence(
    iree_tokenizer_encode_state_t* state, iree_string_view_t text,
    iree_tokenizer_token_output_t output,
    iree_tokenizer_encode_state_finalize_flags_t finalize_flags,
    iree_host_size_t* total_tokens) {
  while (text.size > 0) {
    if (*total_tokens >= output.capacity) {
      return iree_make_status(
          IREE_STATUS_RESOURCE_EXHAUSTED,
          "batch encode: output buffer full before input was consumed "
          "(wrote %" PRIhsz " of %" PRIhsz " capacity)",
          *total_tokens, output.capacity);
    }
    iree_host_size_t bytes_consumed = 0;
    iree_host_size_t tokens_written = 0;
    iree_tokenizer_token_output_t sub_output =
        iree_tokenizer_sub_token_output(output, *total_tokens);
    iree_status_t status = iree_tokenizer_encode_state_feed_internal(
        state, text, sub_output, /*is_final_input=*/true, &bytes_consumed,
        &tokens_written);
    *total_tokens += tokens_written;
    if (!iree_status_is_ok(status)) {
      return status;
    }
    text.data += bytes_consumed;
    text.size -= bytes_consumed;
  }

  if (*total_tokens > output.capacity) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "batch encode: output count exceeded capacity "
                            "(wrote %" PRIhsz " of %" PRIhsz " capacity)",
                            *total_tokens, output.capacity);
  }
  iree_host_size_t final_tokens = 0;
  iree_tokenizer_token_output_t final_output =
      iree_tokenizer_sub_token_output(output, *total_tokens);
  iree_status_t status = iree_tokenizer_encode_state_finalize_internal(
      state, final_output, finalize_flags, &final_tokens);
  *total_tokens += final_tokens;
  if (iree_status_is_ok(status) &&
      state->phase != IREE_TOKENIZER_ENCODE_PHASE_DONE) {
    status = iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "batch encode output capacity exhausted during finalization");
  }
  return status;
}

iree_status_t iree_tokenizer_encode_batch(
    const iree_tokenizer_t* tokenizer,
    iree_tokenizer_encode_batch_item_t* items, iree_host_size_t item_count,
    iree_tokenizer_encode_flags_t flags, iree_byte_span_t state_storage,
    iree_byte_span_t transform_buffer,
    iree_tokenizer_offset_run_list_t offset_runs,
    iree_allocator_t workspace_allocator) {
  IREE_ASSERT_ARGUMENT(tokenizer);
  IREE_ASSERT_ARGUMENT(items || item_count == 0);

  // Initialize all output counts to zero.
  for (iree_host_size_t i = 0; i < item_count; ++i) {
    items[i].out_token_count = 0;
  }

  iree_status_t status = iree_ok_status();
  iree_tokenizer_encode_state_t* state = NULL;

  // Process each item, reusing state storage across items. Loop exits early on
  // error; prior items retain their results.
  for (iree_host_size_t i = 0; i < item_count && iree_status_is_ok(status);
       ++i) {
    iree_tokenizer_encode_batch_item_t* item = &items[i];

    // AT_INPUT_START always set for fresh encodes. TRACK_OFFSETS inferred
    // per-item from whether the output has an offsets buffer.
    iree_tokenizer_encode_flags_t effective_flags =
        flags | IREE_TOKENIZER_ENCODE_FLAG_AT_INPUT_START;
    if (item->output.token_offsets) {
      effective_flags |= IREE_TOKENIZER_ENCODE_FLAG_TRACK_OFFSETS;
    }

    bool has_text_pair = iree_all_bits_set(
        item->flags, IREE_TOKENIZER_ENCODE_BATCH_ITEM_FLAG_HAS_TEXT_PAIR);
    iree_tokenizer_encode_batch_item_flags_t unknown_flags =
        item->flags & ~IREE_TOKENIZER_ENCODE_BATCH_ITEM_FLAG_HAS_TEXT_PAIR;
    if (unknown_flags != 0) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "batch encode item has unknown flags 0x%08x",
                                (unsigned)unknown_flags);
    } else if (!has_text_pair && item->text_pair.size > 0) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "batch encode item has non-empty text_pair but HAS_TEXT_PAIR flag "
          "is not set");
    }

    // First item: full initialize. Subsequent items: lightweight reset.
    if (iree_status_is_ok(status) && state == NULL) {
      status = iree_tokenizer_encode_state_initialize(
          tokenizer, state_storage, transform_buffer, offset_runs,
          effective_flags, workspace_allocator, &state);
    } else if (iree_status_is_ok(status)) {
      status = iree_tokenizer_encode_state_reset(state, effective_flags);
    }

    // For pair encoding, re-initialize the postprocessor with the pair
    // template. encode_state_initialize/reset always selects the single
    // template; pair template selection is an encode_batch concern since the
    // streaming API does not support pair encoding.
    if (iree_status_is_ok(status) && has_text_pair &&
        iree_all_bits_set(effective_flags,
                          IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS)) {
      if (!iree_tokenizer_postprocessor_supports_pair(
              &tokenizer->postprocessor)) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "pair encoding requested but tokenizer has no pair template");
      } else {
        iree_tokenizer_postprocessor_encode_state_initialize(
            &tokenizer->postprocessor, &tokenizer->postprocessor.pair,
            &state->postprocessor);
      }
    }

    // Feed all text (sequence A), collecting tokens.
    iree_host_size_t total_tokens = 0;

    if (iree_status_is_ok(status)) {
      iree_tokenizer_encode_state_finalize_flags_t finalize_flags =
          has_text_pair ? IREE_TOKENIZER_ENCODE_STATE_FINALIZE_FLAG_OMIT_SUFFIX
                        : IREE_TOKENIZER_ENCODE_STATE_FINALIZE_FLAG_NONE;
      status = iree_tokenizer_encode_batch_feed_sequence(
          state, item->text, item->output, finalize_flags, &total_tokens);
    }

    // Pair encoding: emit infix tokens, reset pipeline for sequence B, then
    // feed and finalize the second text.
    if (iree_status_is_ok(status) && has_text_pair) {
      // Transition SEQUENCE_A → INFIX (or directly to SEQUENCE_B).
      iree_tokenizer_postprocessor_begin_infix(&state->postprocessor);

      // Emit infix special tokens (e.g., [SEP] between sequences).
      total_tokens += iree_tokenizer_postprocessor_emit_infix(
          &state->postprocessor, item->output, total_tokens);
      if (iree_tokenizer_postprocessor_encode_state_has_pending(
              &state->postprocessor)) {
        status = iree_make_status(
            IREE_STATUS_RESOURCE_EXHAUSTED,
            "batch encode: output buffer full while emitting pair infix "
            "(wrote %" PRIhsz " of %" PRIhsz " capacity)",
            total_tokens, item->output.capacity);
      }
    }

    if (iree_status_is_ok(status) && has_text_pair) {
      // Reset the normalizer/segmenter/model pipeline for sequence B while
      // preserving the postprocessor state (now in SEQUENCE_B phase).
      // AT_INPUT_START is set because sequence B is a fresh input to the
      // normalizer (e.g., prepend_scheme="first" applies per-sequence).
      status = iree_tokenizer_encode_state_reset_internal(
          state, effective_flags,
          IREE_TOKENIZER_ENCODE_STATE_RESET_FLAG_PRESERVE_POSTPROCESSOR);
      if (iree_status_is_ok(status)) {
        status = iree_tokenizer_encode_batch_feed_sequence(
            state, item->text_pair, item->output,
            IREE_TOKENIZER_ENCODE_STATE_FINALIZE_FLAG_NONE, &total_tokens);
      }
    }

    item->out_token_count = total_tokens;
  }

  iree_tokenizer_encode_state_deinitialize(state);
  return status;
}

//===----------------------------------------------------------------------===//
// Streaming Encode
//===----------------------------------------------------------------------===//

// The typed batch precedes opaque stage states, which may end on any byte.
static iree_status_t iree_tokenizer_encode_state_layout(
    const iree_tokenizer_t* tokenizer, iree_host_size_t* out_size,
    iree_host_size_t* out_piece_offset, iree_host_size_t* out_normalizer_offset,
    iree_host_size_t* out_segmenter_offset,
    iree_host_size_t* out_model_offset) {
  iree_host_size_t normalizer_state_size =
      tokenizer->normalizer
          ? iree_tokenizer_normalizer_state_size(tokenizer->normalizer)
          : 0;
  iree_host_size_t segmenter_state_size =
      tokenizer->segmenter
          ? iree_tokenizer_segmenter_state_size(tokenizer->segmenter)
          : 0;
  iree_host_size_t model_state_size =
      tokenizer->model ? iree_tokenizer_model_state_size(tokenizer->model) : 0;

  return IREE_STRUCT_LAYOUT(
      sizeof(iree_tokenizer_encode_state_t), out_size,
      IREE_STRUCT_FIELD_FAM(IREE_TOKENIZER_SEGMENT_BATCH_SIZE,
                            iree_tokenizer_segment_t),
      IREE_STRUCT_FIELD(tokenizer->piece_normalizer.whitespace !=
                            IREE_TOKENIZER_WHITESPACE_NONE,
                        iree_tokenizer_piece_state_t, out_piece_offset),
      IREE_STRUCT_FIELD_ALIGNED(normalizer_state_size, uint8_t,
                                iree_max_align_t, out_normalizer_offset),
      IREE_STRUCT_FIELD_ALIGNED(segmenter_state_size, uint8_t, iree_max_align_t,
                                out_segmenter_offset),
      IREE_STRUCT_FIELD_ALIGNED(model_state_size, uint8_t, iree_max_align_t,
                                out_model_offset));
}

iree_status_t iree_tokenizer_encode_state_calculate_size(
    const iree_tokenizer_t* tokenizer, iree_host_size_t* out_size) {
  IREE_ASSERT_ARGUMENT(tokenizer);
  IREE_ASSERT_ARGUMENT(out_size);
  *out_size = 0;
  return iree_tokenizer_encode_state_layout(tokenizer, out_size, NULL, NULL,
                                            NULL, NULL);
}

iree_status_t iree_tokenizer_encode_state_initialize(
    const iree_tokenizer_t* tokenizer, iree_byte_span_t state_storage,
    iree_byte_span_t transform_buffer,
    iree_tokenizer_offset_run_list_t offset_runs,
    iree_tokenizer_encode_flags_t flags, iree_allocator_t workspace_allocator,
    iree_tokenizer_encode_state_t** out_state) {
  IREE_ASSERT_ARGUMENT(tokenizer);
  IREE_ASSERT_ARGUMENT(out_state);
  *out_state = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_host_size_t total_size = 0;
  iree_host_size_t piece_offset = 0;
  iree_host_size_t normalizer_offset = 0;
  iree_host_size_t segmenter_offset = 0;
  iree_host_size_t model_offset = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_tokenizer_encode_state_layout(tokenizer, &total_size,
                                             &piece_offset, &normalizer_offset,
                                             &segmenter_offset, &model_offset));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_tokenizer_validate_state_storage(state_storage, total_size));

  // Validate transform buffer allocation for double-buffer mode.
  // Allocation must be a power of two. Logical capacity is half the allocation:
  // first half is the working buffer, second half is the mirror region for
  // contiguous wrap-spanning access (see
  // iree_tokenizer_ring_get_view).
  //
  // Minimum allocation is 2 * IREE_UNICODE_UTF8_MAX_BYTE_LENGTH = 8 bytes,
  // ensuring the logical capacity can hold at least one complete UTF-8
  // codepoint. In practice, 8KB-16KB is recommended for streaming.
  iree_host_size_t allocation = transform_buffer.data_length;
  iree_host_size_t min_allocation = 2 * IREE_UNICODE_UTF8_MAX_BYTE_LENGTH;
  if (!transform_buffer.data || allocation < min_allocation ||
      !iree_host_size_is_power_of_two(allocation)) {
    IREE_RETURN_AND_END_ZONE(
        z0, iree_make_status(
                IREE_STATUS_INVALID_ARGUMENT,
                "transform buffer must provide a power of two >= %" PRIhsz
                " bytes, got %" PRIhsz,
                min_allocation, transform_buffer.data ? allocation : 0));
  }

  uint8_t* base = state_storage.data;
  iree_tokenizer_encode_state_t* state = (iree_tokenizer_encode_state_t*)base;
  memset(state, 0, sizeof(*state));
  state->tokenizer = tokenizer;
  state->workspace_allocator = workspace_allocator;
  state->transform_buffer = transform_buffer;
  if (tokenizer->piece_normalizer.whitespace !=
      IREE_TOKENIZER_WHITESPACE_NONE) {
    state->piece = (iree_tokenizer_piece_state_t*)(base + piece_offset);
    iree_tokenizer_piece_state_initialize(&tokenizer->piece_normalizer,
                                          state->piece);
  }
  state->flags = flags;
  state->capacity_mask = allocation / 2 - 1;

  iree_status_t status = iree_ok_status();
  if (tokenizer->normalizer) {
    status = iree_tokenizer_normalizer_state_initialize(
        tokenizer->normalizer, base + normalizer_offset,
        &state->normalizer_state);
  }
  if (iree_status_is_ok(status) && tokenizer->segmenter) {
    status = iree_tokenizer_segmenter_state_initialize(
        tokenizer->segmenter, base + segmenter_offset, &state->segmenter_state);
  }
  if (iree_status_is_ok(status) && tokenizer->model) {
    iree_tokenizer_model_state_initialize(tokenizer->model, base + model_offset,
                                          workspace_allocator,
                                          &state->model_state);
  }
  if (iree_status_is_ok(status)) {
    // Set up postprocessor state if ADD_SPECIAL_TOKENS is requested.
    if (iree_all_bits_set(flags,
                          IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS)) {
      iree_tokenizer_postprocessor_encode_state_initialize(
          &tokenizer->postprocessor, &tokenizer->postprocessor.single,
          &state->postprocessor);
    }

    state->pending_special_token = -1;
    state->first_consumed_by_special_token = false;
    state->phase = IREE_TOKENIZER_ENCODE_PHASE_PROCESS;

    *out_state = state;
  } else {
    // Deinitialize any partially-initialized sub-states.
    iree_tokenizer_encode_state_deinitialize(state);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

void iree_tokenizer_encode_state_deinitialize(
    iree_tokenizer_encode_state_t* state) {
  if (!state) {
    return;
  }

  IREE_TRACE_ZONE_BEGIN(z0);
  // Deinitialize stage states (does not free storage).
  iree_tokenizer_model_state_deinitialize(state->model_state);
  iree_tokenizer_segmenter_state_deinitialize(state->segmenter_state);
  iree_tokenizer_normalizer_state_deinitialize(state->normalizer_state);

  iree_allocator_free(state->workspace_allocator, state->transform_overflow);
  memset(state, 0, sizeof(*state));
  IREE_TRACE_ZONE_END(z0);
}

iree_status_t iree_tokenizer_encode_state_reset(
    iree_tokenizer_encode_state_t* state, iree_tokenizer_encode_flags_t flags) {
  return iree_tokenizer_encode_state_reset_internal(
      state, flags, IREE_TOKENIZER_ENCODE_STATE_RESET_FLAG_NONE);
}

// Returns true if the encode pipeline has content that must be emitted before
// a special token: ring buffer data, pending segments, or normalizer-buffered
// data (e.g., NFC combining sequences).
static inline bool iree_tokenizer_encode_state_pipeline_has_content(
    const iree_tokenizer_encode_state_t* state) {
  if (state->write_position > state->read_position ||
      (state->piece && state->piece->end)) {
    return true;
  }
  if (state->segment_count > 0) {
    return true;
  }
  if (state->normalizer_state &&
      iree_tokenizer_normalizer_state_has_pending(state->normalizer_state)) {
    return true;
  }
  return false;
}

bool iree_tokenizer_encode_state_has_pending(
    const iree_tokenizer_encode_state_t* state) {
  IREE_ASSERT_ARGUMENT(state);

  if (state->phase == IREE_TOKENIZER_ENCODE_PHASE_DONE) {
    return false;
  }
  if (state->phase != IREE_TOKENIZER_ENCODE_PHASE_PROCESS) {
    return true;
  }

  // Check if any stage has pending data (ordered by pipeline position).
  // Deferred special token waiting for pipeline to flush.
  if (state->pending_special_token >= 0) {
    return true;
  }
  if (state->raw_prefix.size > 0) {
    return true;
  }
  if (state->segment_count > state->segments_consumed) {
    return true;
  }
  if (state->write_position > state->segmenter_view_start ||
      (state->piece && state->piece->end)) {
    return true;
  }
  if (state->normalizer_state &&
      iree_tokenizer_normalizer_state_has_pending(state->normalizer_state)) {
    return true;
  }
  if (state->segmenter_state &&
      iree_tokenizer_segmenter_state_has_pending(state->segmenter_state)) {
    return true;
  }
  if (state->model_state &&
      iree_tokenizer_model_state_has_pending(state->model_state)) {
    return true;
  }

  if (iree_tokenizer_postprocessor_encode_state_has_pending(
          &state->postprocessor)) {
    return true;
  }

  return false;
}

//===----------------------------------------------------------------------===//
// Added Token Whitespace
//===----------------------------------------------------------------------===//

// Walk back to the start of a whitespace run claimed by an added token.
static iree_host_size_t iree_tokenizer_whitespace_start(
    iree_string_view_t input, iree_host_size_t end) {
  while (end > 0) {
    iree_host_size_t start = end - 1;
    while (start > 0 && ((uint8_t)input.data[start] & 0xC0) == 0x80) {
      --start;
    }
    iree_host_size_t position = start;
    uint32_t codepoint = iree_unicode_utf8_decode(
        iree_make_string_view(input.data, end), &position);
    if (!iree_unicode_is_whitespace(codepoint)) {
      break;
    }
    end = start;
  }
  return end;
}

// Consume whitespace starting before |limit|. The last codepoint can extend
// past the limit when a borrowed spelling and the current feed meet.
static iree_host_size_t iree_tokenizer_whitespace_end(iree_string_view_t input,
                                                      iree_host_size_t position,
                                                      iree_host_size_t limit) {
  while (position < limit) {
    iree_host_size_t next = position;
    uint32_t codepoint = iree_unicode_utf8_decode(input, &next);
    if (!iree_unicode_is_whitespace(codepoint)) {
      break;
    }
    position = next;
  }
  return position;
}

//===----------------------------------------------------------------------===//
// Post-Normalization Special Token Matching
//===----------------------------------------------------------------------===//

// Result from post-normalization special token matching.
typedef enum iree_tokenizer_post_norm_match_result_e {
  // The segmenter may consume ordinary input up to out_segment_limit.
  // An unresolved candidate limits input without ending the span.
  IREE_TOKENIZER_POST_NORM_OPEN = 0,
  // A special token was matched and emitted. Caller should re-enter loop.
  IREE_TOKENIZER_POST_NORM_MATCHED,
  // Normalized input stays in place until token output has credit.
  // Stop the pump without transferring those bytes to the segmenter/model.
  IREE_TOKENIZER_POST_NORM_OUTPUT_FULL,
  // A confirmed special token ends the ordinary span at out_segment_limit.
  // Earlier model work must retire before the token can be emitted.
  IREE_TOKENIZER_POST_NORM_BOUNDARY,
} iree_tokenizer_post_norm_match_result_t;

// Matches post-normalization special tokens in unmodified normalizer output.
// Called after normalizer writes output, before segmenter reads.
//
// Post-norm tokens have normalized=true in HuggingFace added_tokens.
// They are matched against NORMALIZED text, not raw input. For example, a token
// "yesterday" with a lowercasing normalizer would match input "Yesterday".
//
// Without piece normalization the segmenter and matcher share a ring view.
static iree_tokenizer_post_norm_match_result_t
iree_tokenizer_encode_state_match_post_norm_special_tokens(
    iree_tokenizer_encode_state_t* state, iree_string_view_t normalized_text,
    bool normalized_span_complete, iree_tokenizer_token_output_t output,
    iree_host_size_t* total_tokens, iree_host_size_t* out_segment_limit) {
  *out_segment_limit = normalized_text.size;
  const iree_tokenizer_special_tokens_t* tokens =
      &state->tokenizer->special_tokens_post_norm;
  if (normalized_text.size == 0 ||
      iree_tokenizer_special_tokens_is_empty(tokens) ||
      iree_any_bit_set(state->flags,
                       IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING)) {
    return IREE_TOKENIZER_POST_NORM_OPEN;
  }
  if (*total_tokens == output.capacity) {
    return IREE_TOKENIZER_POST_NORM_OUTPUT_FULL;
  }

  if (state->post_norm_prefix_length == normalized_text.size &&
      !normalized_span_complete) {
    *out_segment_limit = 0;
    return IREE_TOKENIZER_POST_NORM_OPEN;
  }

  // Revisit only an unresolved spelling, even when earlier ordinary bytes
  // remain in the ring or the piece window is compacted.
  iree_host_size_t start =
      state->piece ? state->piece->position : state->segmenter_view_start;
  iree_host_size_t searched = state->post_norm_scan_position - start;
  iree_tokenizer_special_token_match_t match =
      iree_tokenizer_special_tokens_find(
          tokens,
          iree_string_view_substr(normalized_text, searched,
                                  IREE_HOST_SIZE_MAX),
          normalized_span_complete);
  match.offset += searched;
  state->post_norm_scan_position = start + match.offset;
  state->post_norm_prefix_length =
      match.offset == 0 && !match.complete ? (uint8_t)normalized_text.size : 0;
  if (match.offset == normalized_text.size) {
    return IREE_TOKENIZER_POST_NORM_OPEN;
  }

  *out_segment_limit =
      iree_any_bit_set(tokens->flags[match.index],
                       IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_LSTRIP)
          ? iree_tokenizer_whitespace_start(normalized_text, match.offset)
          : match.offset;
  if (!match.complete) {
    return IREE_TOKENIZER_POST_NORM_OPEN;
  }
  if (*out_segment_limit > 0 ||
      (state->piece && state->segmenter_view_start < state->write_position) ||
      (state->segmenter_state &&
       iree_tokenizer_segmenter_state_has_pending(state->segmenter_state))) {
    return IREE_TOKENIZER_POST_NORM_BOUNDARY;
  }

  // Commit the token only after everything preceding it has drained.
  output.token_ids[*total_tokens] = tokens->ids[match.index];
  iree_tokenizer_postprocessor_assign_type_ids(&state->postprocessor, output,
                                               *total_tokens, 1);
  if (output.token_offsets) {
    output.token_offsets[*total_tokens].start = 0;
    output.token_offsets[*total_tokens].end = 0;
  }
  ++*total_tokens;
  iree_host_size_t consumed =
      match.offset +
      iree_tokenizer_special_tokens_content(tokens, match.index).size;
  state->post_norm_scan_position = start + consumed;
  if (state->piece) {
    iree_tokenizer_piece_state_consume(state->piece, consumed);
    iree_tokenizer_piece_state_begin(&state->tokenizer->piece_normalizer,
                                     state->piece);
  } else {
    state->segmenter_view_start += consumed;
    state->read_position = state->segmenter_view_start;
  }
  return IREE_TOKENIZER_POST_NORM_MATCHED;
}

// Attempts to emit a deferred special token.
// Returns true if a token was emitted (caller should re-pump).
static bool iree_tokenizer_try_emit_pending_special_token(
    iree_tokenizer_encode_state_t* state, iree_tokenizer_token_output_t output,
    iree_host_size_t* total_tokens) {
  if (state->pending_special_token < 0) {
    return false;
  }

  // Only emit when pipeline is flushed: no ring buffer content, no segments,
  // and no normalizer-buffered data (e.g., NFC combining sequences).
  bool pipeline_flushed =
      !iree_tokenizer_encode_state_pipeline_has_content(state);
  if (!pipeline_flushed) {
    return false;
  }

  // Emit the deferred token.
  if (output.capacity > *total_tokens) {
    output.token_ids[*total_tokens] = state->pending_special_token;
    iree_tokenizer_postprocessor_assign_type_ids(&state->postprocessor, output,
                                                 *total_tokens, 1);
    (*total_tokens)++;
    state->pending_special_token = -1;
    if (state->piece) {
      iree_tokenizer_piece_state_begin(&state->tokenizer->piece_normalizer,
                                       state->piece);
    }
    return true;
  }
  return false;
}

// Queues a batch for the model using logical ring positions. The model may
// consume it over several calls after the segmenter's input view advances.
static void iree_tokenizer_encode_state_queue_segments(
    iree_tokenizer_encode_state_t* state, iree_host_size_t count) {
  for (iree_host_size_t i = 0; i < count; ++i) {
    state->segments[i].start += state->segmenter_view_start;
    state->segments[i].end += state->segmenter_view_start;
  }
  state->segment_count = count;
}

// Drains one batch from a completed span. Every batch borrows the same bytes
// and offset origin, including when the span crosses the physical ring wrap.
static iree_status_t iree_tokenizer_encode_state_drain_segment_span(
    iree_tokenizer_encode_state_t* state, bool* made_progress) {
  iree_host_size_t count = 0;
  IREE_RETURN_IF_ERROR(iree_tokenizer_segmenter_state_finalize(
      state->segmenter_state, state->finalizing_span,
      iree_tokenizer_make_segment_output(state->segments,
                                         IREE_TOKENIZER_SEGMENT_BATCH_SIZE),
      &count));
  iree_tokenizer_encode_state_queue_segments(state, count);
  if (!iree_tokenizer_segmenter_state_has_pending(state->segmenter_state)) {
    state->segmenter_view_start += state->finalizing_span.size;
    state->finalizing_span = iree_string_view_empty();
    *made_progress = true;
  } else {
    *made_progress |= count > 0;
  }
  return iree_ok_status();
}

// Returns the ordinary prefix when an entry can claim leading whitespace.
// A spelling beyond |write_space| can affect this pump only through a run
// crossing its end. Extend the search lazily, after ruling out earlier
// matches, and leave the caller the exact window used for the decision.
static iree_host_size_t iree_tokenizer_raw_lstrip_prefix(
    const iree_tokenizer_special_tokens_t* tokens, iree_string_view_t raw,
    iree_host_size_t write_space, bool span_complete,
    iree_string_view_t* window, iree_tokenizer_special_token_match_t* match) {
  iree_host_size_t strip_from = match->offset;
  if (window->size < raw.size && match->offset > write_space) {
    iree_host_size_t position =
        write_space -
        iree_unicode_utf8_incomplete_tail_length(raw.data, write_space);
    iree_host_size_t last_start =
        iree_tokenizer_whitespace_end(raw, position, raw.size);
    if (last_start > write_space) {
      window->size =
          last_start + iree_min(raw.size - last_start, tokens->max_length + 1);
      *match =
          iree_tokenizer_special_tokens_find(tokens, *window, span_complete);
      // If the spelling starts at the end of the run, we have already
      // checked every byte back to |position|.
      strip_from = match->offset == last_start ? position : match->offset;
    }
  }
  if (match->offset < window->size &&
      iree_any_bit_set(tokens->flags[match->index],
                       IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_LSTRIP)) {
    return iree_tokenizer_whitespace_start(raw, strip_from);
  }
  return match->offset;
}

// Consume in logical order: retained spelling bytes first, then new input.
// In particular, accepting a shorter spelling may leave a retained suffix
// that must go through the very same search.
static void iree_tokenizer_consume_raw(iree_tokenizer_encode_state_t* state,
                                       iree_string_view_t* chunk,
                                       iree_host_size_t length) {
  if (state->raw_prefix.size > 0) {
    iree_host_size_t retained = iree_min(state->raw_prefix.size, length);
    state->raw_prefix = iree_string_view_substr(state->raw_prefix, retained,
                                                IREE_HOST_SIZE_MAX);
    length -= retained;
  }
  if (length > 0) {
    *chunk = iree_string_view_substr(*chunk, length, IREE_HOST_SIZE_MAX);
  }
}

// Internal helper: run one iteration of the encode pipeline.
// Sets |out_made_progress| to true if data moved through the pipeline.
static iree_status_t iree_tokenizer_encode_state_pump(
    iree_tokenizer_encode_state_t* state, iree_string_view_t* chunk,
    iree_tokenizer_token_output_t* output, iree_host_size_t* total_tokens,
    bool* out_made_progress) {
  const iree_tokenizer_t* tokenizer = state->tokenizer;
  *out_made_progress = false;

  // Reclaim bytes consumed without producing segments (for example whitespace).
  // Logical positions continue across an empty ring; only stream reset starts
  // a new coordinate space. Mirrored storage permits a full-capacity write at
  // any physical position.
  if (state->segment_count == state->segments_consumed &&
      state->segmenter_view_start > state->read_position) {
    state->read_position = state->segmenter_view_start;
  }

  // Tokenize pending segments. Segments are produced by the segmenter and
  // queued for the model. Process them first to make room in the segment
  // buffer.
  if (state->segment_count > state->segments_consumed &&
      output->capacity > *total_tokens) {
    // Keep logical segment positions intact across output backpressure. The
    // segmenter's contiguous view has already prepared any mirrored bytes.
    iree_host_size_t pending_count =
        state->segment_count - state->segments_consumed;
    iree_tokenizer_segment_t* pending_base =
        &state->segments[state->segments_consumed];
    iree_tokenizer_segment_list_t pending_segments = {
        .count = pending_count,
        .values = pending_base,
        .buffer_offset = state->read_position & ~state->capacity_mask,
    };
    iree_tokenizer_token_output_t sub_output = {
        .capacity = output->capacity - *total_tokens,
        .token_ids = &output->token_ids[*total_tokens],
        .token_offsets = output->token_offsets
                             ? &output->token_offsets[*total_tokens]
                             : NULL,
        .type_ids = output->type_ids ? &output->type_ids[*total_tokens] : NULL,
    };

    iree_host_size_t segments_consumed = 0;
    iree_host_size_t tokens_written = 0;
    // The allocation's logical origin maps segments to storage, including the
    // mirror region for segments crossing the physical wrap boundary.
    IREE_RETURN_IF_ERROR(iree_tokenizer_model_state_encode(
        state->model_state,
        iree_make_const_byte_span(state->transform_buffer.data,
                                  state->transform_buffer.data_length),
        pending_segments, sub_output, &segments_consumed, &tokens_written));

    // Assign type_ids to model-produced tokens based on sequence phase.
    iree_tokenizer_postprocessor_assign_type_ids(&state->postprocessor,
                                                 sub_output, 0, tokens_written);
    // Trim offsets on model tokens if requested (ByteLevel/RoBERTa behavior).
    iree_tokenizer_postprocessor_trim_token_offsets(
        &state->postprocessor, state->tokenizer->vocab, sub_output, 0,
        tokens_written);

    state->segments_consumed += segments_consumed;
    *total_tokens += tokens_written;
    if (segments_consumed > 0 || tokens_written > 0) {
      *out_made_progress = true;
    }

    // If all segments consumed, advance read pointer to reclaim space.
    // No data movement - ring buffer just advances the read position.
    if (state->segments_consumed >= state->segment_count) {
      state->segment_count = 0;
      state->segments_consumed = 0;
      // Reclaim bytes up to segmenter_view_start. This includes both bytes
      // that were converted to segments and bytes consumed by the segmenter
      // without producing segments (buffering for word boundaries, etc.).
      state->read_position = state->segmenter_view_start;
    }
  }

  // Queued model output precedes every later span and added token.
  if (state->segment_count > state->segments_consumed) {
    return iree_ok_status();
  }
  if (state->finalizing_span.data) {
    return iree_tokenizer_encode_state_drain_segment_span(state,
                                                          out_made_progress);
  }

  // A raw token boundary or final input completes normalization only after
  // every retained raw prefix byte has been accepted.
  bool finishing_normalizer =
      state->phase == IREE_TOKENIZER_ENCODE_PHASE_NORMALIZE &&
      state->raw_prefix.size == 0;
  if (state->pending_special_token >= 0 || finishing_normalizer) {
    if (state->normalizer_state) {
      iree_host_size_t bytes_written = 0;
      IREE_RETURN_IF_ERROR(iree_tokenizer_normalizer_state_finalize(
          state->normalizer_state, iree_tokenizer_normalizer_output(state),
          &bytes_written));
      iree_tokenizer_normalizer_commit(state, bytes_written);
      *out_made_progress |= bytes_written > 0;
    }
    if (finishing_normalizer && (!state->normalizer_state ||
                                 !iree_tokenizer_normalizer_state_has_pending(
                                     state->normalizer_state))) {
      state->phase = IREE_TOKENIZER_ENCODE_PHASE_MATCH;
      *out_made_progress = true;
    }
  }

  // Emit the retained token after the preceding span and pipeline have drained.
  if (iree_tokenizer_try_emit_pending_special_token(state, *output,
                                                    total_tokens)) {
    *out_made_progress = true;
    return iree_ok_status();
  }

  // Once the segmenter receives EOF, only its queued segments may reach the
  // model. Re-entering process would reopen a completed producer.
  if (state->phase >= IREE_TOKENIZER_ENCODE_PHASE_SEGMENT) {
    return iree_ok_status();
  }

  bool normalized_span_complete =
      state->phase >= IREE_TOKENIZER_ENCODE_PHASE_MATCH ||
      (state->pending_special_token >= 0 &&
       (!state->normalizer_state ||
        !iree_tokenizer_normalizer_state_has_pending(state->normalizer_state)));

  // Match post-normalization special tokens before segmenter runs.
  // These tokens have normalized=true and are matched after the normalizer
  // transforms the input. If matched, the token is emitted directly and we
  // re-enter the loop to check for more matches or continue processing.
  //
  // Pending segmenter work can borrow offsets into this view. Matching still
  // limits its input, including newly normalized bytes, but cannot consume a
  // token or strip leading bytes until that earlier work retires.
  iree_tokenizer_piece_state_t* piece = state->piece;
  iree_string_view_t normalized_text =
      piece ? iree_make_string_view(piece->bytes + piece->begin,
                                    piece->end - piece->begin)
            : iree_tokenizer_ring_get_view(state, state->segmenter_view_start,
                                           state->write_position);
  iree_host_size_t post_norm_segment_limit = 0;
  iree_tokenizer_post_norm_match_result_t post_norm_result =
      iree_tokenizer_encode_state_match_post_norm_special_tokens(
          state, normalized_text, normalized_span_complete, *output,
          total_tokens, &post_norm_segment_limit);
  if (post_norm_result == IREE_TOKENIZER_POST_NORM_MATCHED) {
    *out_made_progress = true;
    return iree_ok_status();
  }
  if (post_norm_result == IREE_TOKENIZER_POST_NORM_OUTPUT_FULL) {
    return iree_ok_status();
  }
  bool post_norm_boundary =
      post_norm_result == IREE_TOKENIZER_POST_NORM_BOUNDARY;

  // Passthrough input can end inside a character. Wait for its remaining
  // bytes while the span is open. At a boundary even a truncated sequence
  // belongs to this span and must reach the model's byte fallback.
  if (!normalized_span_complete && post_norm_segment_limit > 0) {
    normalized_text.size -= iree_unicode_utf8_incomplete_tail_length(
        normalized_text.data, normalized_text.size);
  }
  normalized_text.size =
      iree_min(normalized_text.size, post_norm_segment_limit);
  bool span_complete = post_norm_boundary || normalized_span_complete;
  bool piece_blocked = false;
  if (piece) {
    iree_host_size_t written = 0;
    bool split = false;
    iree_host_size_t consumed = iree_tokenizer_piece_state_process(
        &tokenizer->piece_normalizer, piece, normalized_text,
        iree_tokenizer_ring_output(state),
        state->segmenter_view_start < state->write_position, &written, &split);
    iree_tokenizer_ring_commit(state, written);
    *out_made_progress |= consumed > 0 || written > 0;
    piece_blocked = !split && consumed < normalized_text.size;
    span_complete = split || (span_complete && !piece_blocked);
    normalized_text = iree_tokenizer_ring_get_view(
        state, state->segmenter_view_start, state->write_position);
  }
  if (normalized_text.size > 0 ||
      (post_norm_boundary && state->segmenter_state &&
       iree_tokenizer_segmenter_state_has_pending(state->segmenter_state))) {
    iree_tokenizer_segment_output_t segment_output =
        iree_tokenizer_make_segment_output(state->segments,
                                           IREE_TOKENIZER_SEGMENT_BATCH_SIZE);

    iree_host_size_t bytes_consumed = 0;
    iree_host_size_t segments_produced = 0;
    if (state->segmenter_state) {
      IREE_RETURN_IF_ERROR(iree_tokenizer_segmenter_state_process(
          state->segmenter_state, normalized_text, segment_output,
          &bytes_consumed, &segments_produced));
    } else if (span_complete) {
      // Without a pre-tokenizer the entire unmatched span is one segment.
      // Producer output chunks do not establish segmentation boundaries.
      segment_output.values[0].start = 0;
      segment_output.values[0].end = normalized_text.size;
      bytes_consumed = normalized_text.size;
      segments_produced = 1;
    }

    // Only an established producer boundary can finish a pending segment.
    // A possible added-token prefix reserves bytes without ending the span.
    if (bytes_consumed == 0 && segments_produced == 0 && span_complete &&
        state->segmenter_state) {
      state->finalizing_span = normalized_text;
      return iree_tokenizer_encode_state_drain_segment_span(state,
                                                            out_made_progress);
    }

    iree_tokenizer_encode_state_queue_segments(state, segments_produced);
    state->segmenter_view_start += bytes_consumed;
    if (bytes_consumed > 0 || segments_produced > 0) {
      *out_made_progress = true;
    }
  }

  // A feed normally borrows the caller's entire input. If a previous feed
  // ended inside a spelling, join that prefix with enough lookahead to
  // decide it. The extra UTF-8 character lets a failed prefix normalize
  // even when the saved bytes end partway through a codepoint.
  char joined[UINT8_MAX + IREE_UNICODE_UTF8_MAX_BYTE_LENGTH];
  iree_string_view_t raw = *chunk;
  if (state->raw_prefix.size > 0) {
    raw = state->raw_prefix;
    if (chunk->size > 0) {
      iree_host_size_t appended =
          iree_min(chunk->size, sizeof(joined) - raw.size);
      memcpy(joined, raw.data, raw.size);
      memcpy(joined + raw.size, chunk->data, appended);
      raw = iree_make_string_view(joined, raw.size + appended);
    }
  }

  const iree_tokenizer_special_tokens_t* tokens = &tokenizer->special_tokens;
  iree_mutable_string_view_t destination =
      iree_tokenizer_normalizer_output(state);
  iree_host_size_t write_space = destination.size;
  if (raw.size > 0 && state->pending_special_token < 0 &&
      !iree_tokenizer_special_tokens_is_empty(tokens) &&
      !iree_any_bit_set(state->flags,
                        IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING)) {
    // Include the longest spelling and its right boundary at the last
    // writable position. Only a left-stripping candidate can reach farther.
    iree_string_view_t window = iree_make_string_view(
        raw.data, iree_min(raw.size, write_space + tokens->max_length + 1));
    bool raw_complete = state->phase == IREE_TOKENIZER_ENCODE_PHASE_NORMALIZE;
    iree_tokenizer_special_token_match_t match =
        iree_tokenizer_special_tokens_find(tokens, window, raw_complete);
    iree_host_size_t safe = match.offset;
    if (safe > 0 && tokens->has_lstrip) {
      safe = iree_tokenizer_raw_lstrip_prefix(tokens, raw, write_space,
                                              raw_complete, &window, &match);
    }
    if (safe == 0) {
      iree_tokenizer_special_token_flags_t flags = tokens->flags[match.index];
      iree_string_view_t spelling =
          iree_tokenizer_special_tokens_content(tokens, match.index);
      if (!match.complete) {
        // Every byte has matched the immutable spelling. Borrow those
        // bytes until the next feed or EOF without retaining caller data.
        iree_host_size_t accepted = window.size - state->raw_prefix.size;
        state->raw_prefix =
            iree_make_string_view(spelling.data, window.size - match.offset);
        if (accepted > 0) {
          *chunk =
              iree_string_view_substr(*chunk, accepted, IREE_HOST_SIZE_MAX);
          // Borrowing the entire tail cannot move any downstream stage.
          // Pump again only for earlier work or remaining input.
          *out_made_progress |= chunk->size > 0;
        }
        return iree_ok_status();
      }

      iree_host_size_t consumed = match.offset + spelling.size;
      if (iree_any_bit_set(flags, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_RSTRIP)) {
        iree_host_size_t retained = state->raw_prefix.size;
        if (consumed < retained) {
          consumed = iree_tokenizer_whitespace_end(raw, consumed, retained);
        }
        if (consumed >= retained) {
          consumed = retained + iree_tokenizer_whitespace_end(
                                    *chunk, consumed - retained, chunk->size);
        }
      }
      iree_tokenizer_consume_raw(state, chunk, consumed);
      state->first_consumed_by_special_token |= state->write_position == 0;
      state->pending_special_token = tokens->ids[match.index];
      if (!state->normalizer_state) {
        iree_tokenizer_try_emit_pending_special_token(state, *output,
                                                      total_tokens);
      }
      *out_made_progress = true;
      return iree_ok_status();
    }
    raw.size = safe;
  }

  // Recovered and newly arrived bytes share one path to the normalizer.
  // A pending raw token ends the preceding span and must drain first.
  if (write_space > 0 && raw.size > 0 && state->pending_special_token < 0) {
    iree_host_size_t bytes_consumed = 0;
    iree_host_size_t bytes_written = 0;
    iree_host_size_t length = iree_min(raw.size, write_space);
    if (state->normalizer_state) {
      // Only complete codepoints go to normalization. A tail clipped by
      // producer credit may need growth, whereas a split in the input must
      // wait for more bytes.
      length -= iree_unicode_utf8_incomplete_tail_length(raw.data, length);
      if (length == 0 && raw.size <= write_space) {
        if (state->phase == IREE_TOKENIZER_ENCODE_PHASE_NORMALIZE) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "encode input ends with incomplete UTF-8");
        }
        return iree_ok_status();
      }
      if (length > 0) {
        iree_tokenizer_normalizer_flags_t flags =
            state->first_consumed_by_special_token
                ? IREE_TOKENIZER_NORMALIZER_FLAG_FIRST_CONSUMED
                : IREE_TOKENIZER_NORMALIZER_FLAG_NONE;
        state->first_consumed_by_special_token = false;
        IREE_RETURN_IF_ERROR(iree_tokenizer_normalizer_state_process(
            state->normalizer_state, iree_make_string_view(raw.data, length),
            destination, flags, &bytes_consumed, &bytes_written));
      }
    } else {
      memcpy(destination.data, raw.data, length);
      bytes_consumed = bytes_written = length;
    }

    iree_tokenizer_normalizer_commit(state, bytes_written);
    iree_tokenizer_consume_raw(state, chunk, bytes_consumed);
    *out_made_progress |= bytes_consumed > 0 || bytes_written > 0;
  }

  // Input segmentation, not storage capacity, establishes model boundaries.
  // If more input is blocked by retained bytes, grow the ring and retry the
  // same producer state. Output backpressure never triggers growth.
  bool ring_blocked =
      piece ? piece_blocked
            : chunk->size > 0 ||
                  state->phase == IREE_TOKENIZER_ENCODE_PHASE_NORMALIZE;
  if (!*out_made_progress && output->capacity > *total_tokens && ring_blocked &&
      iree_tokenizer_ring_used(state) > 0 &&
      state->segment_count <= state->segments_consumed) {
    IREE_RETURN_IF_ERROR(iree_tokenizer_ring_grow(state));
    *out_made_progress = true;
  }
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_encode_state_feed_internal(
    iree_tokenizer_encode_state_t* state, iree_string_view_t chunk,
    iree_tokenizer_token_output_t output, bool is_final_input,
    iree_host_size_t* out_bytes_consumed, iree_host_size_t* out_token_count) {
  IREE_ASSERT_ARGUMENT(state);
  IREE_ASSERT_ARGUMENT(output.token_ids);
  IREE_ASSERT_ARGUMENT(out_bytes_consumed);
  IREE_ASSERT_ARGUMENT(out_token_count);
  *out_bytes_consumed = 0;
  *out_token_count = 0;

  if (state->phase != IREE_TOKENIZER_ENCODE_PHASE_PROCESS) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "encode input is already finalized; reset before feed");
  }

  // Verify required pipeline stages are configured.
  // Note: segmenter_state may be NULL (passthrough mode).
  if (!state->model_state) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "encode pipeline not fully configured");
  }

  iree_host_size_t original_chunk_size = chunk.size;
  iree_host_size_t total_tokens = 0;

  // Emit prefix special tokens before any model tokens.
  total_tokens += iree_tokenizer_postprocessor_emit_prefix(
      &state->postprocessor, output, total_tokens);

  // Pull-based processing: pump the pipeline until no more progress or error.
  bool made_progress = true;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status) && made_progress) {
    status = iree_tokenizer_encode_state_pump(state, &chunk, &output,
                                              &total_tokens, &made_progress);
  }

  *out_bytes_consumed = original_chunk_size - chunk.size;
  *out_token_count = total_tokens;

  // Only complete-input callers know that no further input or output capacity
  // will arrive. A streaming caller retains unconsumed bytes while waiting for
  // more input (including a split UTF-8 codepoint) or output credit.
  if (iree_status_is_ok(status) && is_final_input && chunk.size > 0 &&
      *out_bytes_consumed == 0 && total_tokens == 0) {
    if (output.capacity == 0) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "encode: output buffer full with input remaining "
                              "(pending_input=%" PRIhsz " bytes)",
                              chunk.size);
    }
    if (iree_unicode_utf8_incomplete_tail_length(chunk.data, chunk.size) ==
        chunk.size) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "encode input ends with incomplete UTF-8 sequence "
          "(%" PRIhsz " trailing bytes)",
          chunk.size);
    }
    return iree_make_status(
        IREE_STATUS_INTERNAL,
        "encode pump invariant violated: no progress with output room "
        "and no pending pipeline data "
        "(logical_capacity=%" PRIhsz " bytes, used=%" PRIhsz
        " bytes, pending_input=%" PRIhsz " bytes)",
        state->capacity_mask + 1, state->write_position - state->read_position,
        chunk.size);
  }

  return status;
}

iree_status_t iree_tokenizer_encode_state_feed(
    iree_tokenizer_encode_state_t* state, iree_string_view_t chunk,
    iree_tokenizer_token_output_t output, iree_host_size_t* out_bytes_consumed,
    iree_host_size_t* out_token_count) {
  return iree_tokenizer_encode_state_feed_internal(
      state, chunk, output, /*is_final_input=*/false, out_bytes_consumed,
      out_token_count);
}

static iree_status_t iree_tokenizer_encode_state_finalize_internal(
    iree_tokenizer_encode_state_t* state, iree_tokenizer_token_output_t output,
    iree_tokenizer_encode_state_finalize_flags_t finalize_flags,
    iree_host_size_t* out_token_count) {
  IREE_ASSERT_ARGUMENT(state);
  IREE_ASSERT_ARGUMENT(output.token_ids);
  IREE_ASSERT_ARGUMENT(out_token_count);
  *out_token_count = 0;
  if (!state->model_state) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "encode pipeline not fully configured");
  }
  if (state->phase == IREE_TOKENIZER_ENCODE_PHASE_PROCESS) {
    state->phase = IREE_TOKENIZER_ENCODE_PHASE_NORMALIZE;
  }

  iree_host_size_t total_tokens = iree_tokenizer_postprocessor_emit_prefix(
      &state->postprocessor, output, 0);
  iree_status_t status = iree_ok_status();
  bool made_progress = true;
  while (iree_status_is_ok(status) && made_progress &&
         state->phase != IREE_TOKENIZER_ENCODE_PHASE_DONE) {
    made_progress = false;
    if (state->postprocessor.phase ==
        IREE_TOKENIZER_POSTPROCESSOR_PHASE_PREFIX) {
      break;
    }
    if (state->phase <= IREE_TOKENIZER_ENCODE_PHASE_MODEL) {
      iree_string_view_t empty = iree_string_view_empty();
      status = iree_tokenizer_encode_state_pump(state, &empty, &output,
                                                &total_tokens, &made_progress);
      if (!iree_status_is_ok(status) || made_progress) {
        continue;
      }
      if (state->segment_count > state->segments_consumed) {
        break;
      }
      if (state->pending_special_token >= 0 &&
          total_tokens == output.capacity) {
        break;
      }
    }

    if (state->phase == IREE_TOKENIZER_ENCODE_PHASE_MATCH) {
      if (total_tokens == output.capacity &&
          iree_tokenizer_encode_state_pipeline_has_content(state)) {
        break;
      }
      state->phase = IREE_TOKENIZER_ENCODE_PHASE_SEGMENT;
      if (state->segmenter_state) {
        state->finalizing_span = iree_tokenizer_ring_get_view(
            state, state->segmenter_view_start, state->write_position);
        status = iree_tokenizer_encode_state_drain_segment_span(state,
                                                                &made_progress);
      }
    }
    if (state->phase == IREE_TOKENIZER_ENCODE_PHASE_SEGMENT) {
      if (!state->finalizing_span.data) {
        state->segmenter_view_start = state->write_position;
        state->phase = IREE_TOKENIZER_ENCODE_PHASE_MODEL;
        made_progress = true;
      }
      continue;
    }
    if (state->phase == IREE_TOKENIZER_ENCODE_PHASE_MODEL) {
      iree_tokenizer_token_output_t remaining =
          iree_tokenizer_sub_token_output(output, total_tokens);
      iree_host_size_t written = 0;
      status = iree_tokenizer_model_state_finalize(state->model_state,
                                                   remaining, &written);
      if (iree_status_is_ok(status)) {
        iree_tokenizer_postprocessor_assign_type_ids(&state->postprocessor,
                                                     remaining, 0, written);
        iree_tokenizer_postprocessor_trim_token_offsets(&state->postprocessor,
                                                        state->tokenizer->vocab,
                                                        remaining, 0, written);
        total_tokens += written;
        made_progress |= written > 0;
        if (!iree_tokenizer_model_state_has_pending(state->model_state)) {
          if (iree_all_bits_set(
                  finalize_flags,
                  IREE_TOKENIZER_ENCODE_STATE_FINALIZE_FLAG_OMIT_SUFFIX)) {
            state->phase = IREE_TOKENIZER_ENCODE_PHASE_DONE;
          } else {
            iree_tokenizer_postprocessor_begin_suffix(&state->postprocessor);
            state->phase = IREE_TOKENIZER_ENCODE_PHASE_SUFFIX;
          }
          made_progress = true;
        }
      }
    }
    if (state->phase == IREE_TOKENIZER_ENCODE_PHASE_SUFFIX) {
      iree_host_size_t written = iree_tokenizer_postprocessor_emit_suffix(
          &state->postprocessor, output, total_tokens);
      total_tokens += written;
      made_progress |= written > 0;
      if (!iree_tokenizer_postprocessor_encode_state_has_pending(
              &state->postprocessor)) {
        state->phase = IREE_TOKENIZER_ENCODE_PHASE_DONE;
      }
    }
  }
  *out_token_count = total_tokens;
  return status;
}

iree_status_t iree_tokenizer_encode_state_finalize(
    iree_tokenizer_encode_state_t* state, iree_tokenizer_token_output_t output,
    iree_host_size_t* out_token_count) {
  return iree_tokenizer_encode_state_finalize_internal(
      state, output, IREE_TOKENIZER_ENCODE_STATE_FINALIZE_FLAG_NONE,
      out_token_count);
}
