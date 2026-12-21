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
#include "iree/tokenizer/input_tokens.h"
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
static_assert(IREE_TOKENIZER_SEGMENT_BATCH_SIZE <= UINT8_MAX,
              "the batch count must fit in a byte");

// Default string batch size for decode. This determines how many token strings
// are looked up from vocab before feeding to the decoder. Larger values
// amortize vtable call overhead but use more state storage (16 bytes per slot
// on 64-bit systems for iree_string_view_t).
#define IREE_TOKENIZER_DEFAULT_STRING_BATCH_SIZE 64

//===----------------------------------------------------------------------===//
// Internal Structures
//===----------------------------------------------------------------------===//

// Completion advances only after the preceding producer can emit no more.
// MATCH resolves the last normalized tokens and closes their ordinary spans.
typedef uint8_t iree_tokenizer_encode_phase_t;
enum iree_tokenizer_encode_phase_e {
  IREE_TOKENIZER_ENCODE_PHASE_PROCESS = 0,
  IREE_TOKENIZER_ENCODE_PHASE_NORMALIZE,
  IREE_TOKENIZER_ENCODE_PHASE_MATCH,
  IREE_TOKENIZER_ENCODE_PHASE_MODEL,
  IREE_TOKENIZER_ENCODE_PHASE_SUFFIX,
  IREE_TOKENIZER_ENCODE_PHASE_DONE,
};

// Internal encode state structure.
// Layout in state_storage:
//   [encode_state_t]
//   [segment_buffer (segment_batch_size * sizeof(segment_t))]
//   [input_context (optional)]
//   [piece_state (optional)]
//   [normalizer_state (normalizer->state_size bytes)]
//   [segmenter_state (segmenter->state_size bytes)]
//   [model_state (model->state_size bytes)]
struct iree_tokenizer_encode_state_t {
  // Borrowed immutable tokenizer, which outlives this state.
  const iree_tokenizer_t* tokenizer;
  // Caller-supplied allocator for transform and model overflow storage.
  iree_allocator_t workspace_allocator;

  // Contiguous transformed text, initially in caller storage.
  iree_byte_span_t transform_buffer;
  // Owned replacement for exhausted caller storage, retained across resets.
  uint8_t* transform_overflow;
  // Pending piece normalization, or NULL when stages share transform_buffer.
  iree_tokenizer_piece_state_t* piece;

  // Flags from initialization.
  iree_tokenizer_encode_flags_t flags;
  // The queued batch is a single borrowed prefix of an open segment.
  bool partial_segment;
  // Matching the pending raw spelling again cannot select another entry.
  bool pending_raw_repeatable;

  // Number of segments queued for the model.
  uint8_t segment_count;
  // Prefix of the queued segments already consumed by the model.
  uint8_t segments_consumed;

  // Unresolved spelling and partial scalar accepted from earlier input.
  iree_tokenizer_raw_input_t raw_input;
  // Optional added-token context in trailing stage storage.
  iree_tokenizer_input_context_t* context;
  // First logical normalized position not ruled out as a spelling start.
  // A confirmed match stays here while earlier segments drain. Logical
  // positions and table indices survive relocation of either text window.
  iree_tokenizer_special_token_match_t post_norm_match;

  // Logical byte position of transform_buffer.data[0]. Subtract this origin
  // to address transformed text, including segments queued for the model.
  iree_host_size_t buffer_offset;
  // Logical end of the transformed bytes.
  iree_host_size_t write_position;
  // First byte still needed by the segmenter. Earlier bytes can be reclaimed
  // once the model consumes all queued segments.
  iree_host_size_t segmenter_view_start;
  // View held at a fixed address through every batch of span finalization.
  // NULL data means no span is draining.
  iree_string_view_t finalizing_span;

  // Normalizer in trailing stage storage, or NULL.
  iree_tokenizer_normalizer_state_t* normalizer_state;
  // Segmenter in trailing stage storage, or NULL.
  iree_tokenizer_segmenter_state_t* segmenter_state;
  // Model in trailing stage storage.
  iree_tokenizer_model_state_t* model_state;

  // Postprocessor state. When phase is IDLE, all postprocessor operations are
  // no-ops (either ADD_SPECIAL_TOKENS not set or template has no tokens).
  iree_tokenizer_postprocessor_encode_state_t postprocessor;

  // Optional notification after the preceding text has drained.
  iree_tokenizer_raw_token_callback_fn_t raw_token_callback;
  // Borrowed by the callback until reset or deinitialization.
  void* raw_token_user_data;
  // End of the offered input during a feed, or of accepted input between feeds.
  uint64_t input_end;
  // Output position at the start of the current feed or finalize call.
  uint64_t output_begin;
  // Original position of the pending spelling, before its bytes are consumed.
  uint64_t pending_byte_offset;

  // Deferred pre-normalization special token emission.
  //
  // When a special token is matched but the pipeline still has content
  // (transformed bytes or pending segments), we defer emission until it is
  // tokenized. This ensures correct output ordering: "hello<|endoftext|>world"
  // produces [hello_tokens..., <|endoftext|>, world_tokens...], not
  // [<|endoftext|>, hello_tokens..., world_tokens...].
  //
  // Index in the raw added-token table, or UINT32_MAX when none is pending.
  uint32_t pending_raw_index;

  // A raw added token opened the input before a conditional Prepend.
  bool first_consumed_by_special_token;

  // The segmenter has seen text since its last completed span. Even after
  // consuming every byte it can retain context such as a regex anchor.
  bool segmenter_open;

  // Byte length of a viable spelling prefix in the normalized input.
  // Segmentation cannot advance until that prefix grows or the span ends.
  uint8_t post_norm_prefix_length;

  // Producer completion frontier, retained across output backpressure.
  iree_tokenizer_encode_phase_t phase;
  // Batch of segment_batch_size slots, followed by aligned pipeline states.
  iree_tokenizer_segment_t segments[];
};

//===----------------------------------------------------------------------===//
// Transform Buffer
//===----------------------------------------------------------------------===//

static inline iree_string_view_t iree_tokenizer_segmenter_input(
    const iree_tokenizer_encode_state_t* state) {
  return iree_make_string_view(
      (const char*)state->transform_buffer.data +
          (state->segmenter_view_start - state->buffer_offset),
      state->write_position - state->segmenter_view_start);
}

// Reserve space before queuing segments. At this point the live suffix
// starts in the first half and may grow to half the allocation in place.
static inline iree_mutable_string_view_t iree_tokenizer_transform_output(
    iree_tokenizer_encode_state_t* state) {
  return iree_make_mutable_string_view(
      (char*)state->transform_buffer.data +
          (state->write_position - state->buffer_offset),
      state->transform_buffer.data_length / 2 -
          (state->write_position - state->segmenter_view_start));
}

// Without piece rewriting the normalizer writes directly into segmenter input.
static inline iree_mutable_string_view_t iree_tokenizer_normalizer_output(
    iree_tokenizer_encode_state_t* state) {
  return state->piece ? iree_tokenizer_piece_state_output(state->piece)
                      : iree_tokenizer_transform_output(state);
}

// An open raw whitespace run may disappear at the next spelling. Borrow
// the last third of the allocation from the sliding space until the run is
// resolved. The live transform can still fill its usual half. Compaction
// then moves at most three times the reclaimed bytes, even for tiny feeds.
static inline char* iree_tokenizer_raw_spaces(iree_byte_span_t storage) {
  return (char*)storage.data + (storage.data_length - storage.data_length / 3);
}

// Relocate only after the model and span finalizer release their views.
// Both compaction and growth preserve all logical positions.
static inline void iree_tokenizer_transform_relocate(
    iree_tokenizer_encode_state_t* state, iree_byte_span_t storage) {
  iree_string_view_t input = iree_tokenizer_segmenter_input(state);
  memmove(storage.data, input.data, input.size);
  if (state->context && state->context->raw_space_length &&
      storage.data != state->transform_buffer.data) {
    memcpy(iree_tokenizer_raw_spaces(storage),
           iree_tokenizer_raw_spaces(state->transform_buffer),
           state->context->raw_space_length);
  }
  state->transform_buffer = storage;
  state->buffer_offset = state->segmenter_view_start;
}

// Grow only when no stage can release another prefix.
static iree_status_t iree_tokenizer_transform_grow(
    iree_tokenizer_encode_state_t* state, iree_host_size_t raw_length) {
  iree_host_size_t allocation_size = state->transform_buffer.data_length;
  do {
    if (!iree_host_size_checked_mul(allocation_size, 2, &allocation_size)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "tokenizer transform buffer size overflow");
    }
  } while (allocation_size / 3 < raw_length);
  uint8_t* storage = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      state->workspace_allocator, allocation_size, (void**)&storage));
  iree_tokenizer_transform_relocate(
      state, iree_make_byte_span(storage, allocation_size));
  iree_allocator_free(state->workspace_allocator, state->transform_overflow);
  state->transform_overflow = storage;
  return iree_ok_status();
}

// The caller may overwrite a consumed feed. Until a later feed resolves
// the spelling we must be able to replay the exact mix of whitespace bytes.
static iree_status_t iree_tokenizer_hold_raw_spaces(
    iree_tokenizer_encode_state_t* state, iree_string_view_t run) {
  iree_host_size_t length;
  if (!iree_host_size_checked_add(state->context->raw_space_length, run.size,
                                  &length)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "tokenizer whitespace length overflow");
  }
  iree_host_size_t capacity = state->transform_buffer.data_length;
  if (length > capacity / 3) {
    IREE_RETURN_IF_ERROR(iree_tokenizer_transform_grow(state, length));
  } else if (state->write_position - state->buffer_offset >
             capacity - capacity / 3) {
    iree_tokenizer_transform_relocate(state, state->transform_buffer);
  }
  memcpy(iree_tokenizer_raw_spaces(state->transform_buffer) +
             state->context->raw_space_length,
         run.data, run.size);
  state->context->raw_space_length = length;
  return iree_ok_status();
}

static inline void iree_tokenizer_normalizer_commit(
    iree_tokenizer_encode_state_t* state, iree_host_size_t bytes_written) {
  if (state->piece) {
    state->piece->end += (uint16_t)bytes_written;
  } else {
    state->write_position += bytes_written;
  }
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
// Complete Input Encode
//===----------------------------------------------------------------------===//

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

  // The whole input size is known here. Proportional initial storage avoids
  // repeated growth for long indivisible segments. The streaming size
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
    status = iree_allocator_malloc_uninitialized(allocator, total_size,
                                                 (void**)&buffer);
  }

  // Share complete-input handling with batch and pair encodes. Only a
  // successful one-shot encode publishes its count.
  if (iree_status_is_ok(status)) {
    iree_tokenizer_encode_batch_item_t item = {
        .text = text,
        .output = output,
    };
    status = iree_tokenizer_encode_batch(
        tokenizer, &item, 1, flags, iree_make_byte_span(buffer, state_size),
        iree_make_byte_span(buffer + transform_offset, transform_size),
        iree_tokenizer_offset_run_list_empty(), allocator);
    if (iree_status_is_ok(status)) {
      *out_token_count = item.out_token_count;
    }
  }

  iree_allocator_free(allocator, buffer);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

//===----------------------------------------------------------------------===//
// Multi-Item Batch Encode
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

  // Start a new coordinate space in the retained transform buffer.
  state->flags = flags;
  state->buffer_offset = 0;
  state->write_position = 0;
  state->segmenter_view_start = 0;
  state->segmenter_open = false;
  state->finalizing_span = iree_string_view_empty();
  state->post_norm_match = (iree_tokenizer_special_token_match_t){0};
  state->post_norm_prefix_length = 0;
  state->segment_count = 0;
  state->segments_consumed = 0;
  state->partial_segment = false;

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

  memset(&state->raw_input, 0, sizeof(state->raw_input));
  if (state->context) {
    memset(state->context, 0, sizeof(*state->context));
  }
  state->raw_token_callback = NULL;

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

  state->pending_raw_index = UINT32_MAX;
  state->first_consumed_by_special_token = false;
  state->phase = IREE_TOKENIZER_ENCODE_PHASE_PROCESS;
  return iree_ok_status();
}

static iree_tokenizer_token_output_t iree_tokenizer_sub_token_output(
    iree_tokenizer_token_output_t output, iree_host_size_t token_offset) {
  iree_tokenizer_token_output_t sub_output = {
      .capacity = output.capacity - token_offset,
      .token_ids = &output.token_ids[token_offset],
      .token_offsets =
          output.token_offsets ? &output.token_offsets[token_offset] : NULL,
      .type_ids = output.type_ids ? &output.type_ids[token_offset] : NULL,
  };
  return sub_output;
}

// Drain a complete sequence. Every stage through the model can discard text,
// so even queued segments can fit a full destination. Offer one private slot
// after the last caller slot and report overflow only if an ID reaches it.
static iree_status_t iree_tokenizer_encode_sequence(
    iree_tokenizer_encode_state_t* state, iree_string_view_t text,
    iree_tokenizer_token_output_t output,
    iree_tokenizer_encode_state_finalize_flags_t finalize_flags,
    iree_host_size_t* total_tokens) {
  // Resolve a terminal spelling in place, including its right boundary.
  state->raw_input.complete = true;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status) &&
         state->phase != IREE_TOKENIZER_ENCODE_PHASE_DONE) {
    iree_tokenizer_token_id_t overflow_id;
    const bool full = *total_tokens == output.capacity;
    iree_tokenizer_token_output_t sub_output =
        full ? iree_tokenizer_make_token_output(&overflow_id, NULL, NULL, 1)
             : iree_tokenizer_sub_token_output(output, *total_tokens);
    iree_host_size_t consumed = 0;
    iree_host_size_t written = 0;
    if (text.size) {
      status = iree_tokenizer_encode_state_feed(state, text, sub_output,
                                                &consumed, &written);
      text = iree_string_view_remove_prefix(text, consumed);
    } else {
      status = iree_tokenizer_encode_state_finalize_internal(
          state, sub_output, finalize_flags, &written);
    }

    if (!full) {
      *total_tokens += written;
    }
    if (!iree_status_is_ok(status)) {
      break;
    }
    if (full && written) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "encode output exceeds capacity of %" PRIhsz
                                " tokens",
                                output.capacity);
    } else if (!consumed && !written &&
               state->phase != IREE_TOKENIZER_ENCODE_PHASE_DONE) {
      // The entire remaining input was available with room for an ID.
      if (text.size && iree_unicode_utf8_incomplete_tail_length(
                           text.data, text.size) == text.size) {
        status =
            iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "encode input ends with incomplete UTF-8 sequence "
                             "(%" PRIhsz " trailing bytes)",
                             text.size);
      } else {
        status = iree_make_status(
            IREE_STATUS_INTERNAL,
            "encoder stalled with %" PRIhsz " bytes buffered and %" PRIhsz
            " input bytes remaining",
            state->write_position - state->segmenter_view_start, text.size);
      }
    }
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
      status = iree_tokenizer_encode_sequence(state, item->text, item->output,
                                              finalize_flags, &total_tokens);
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
        status = iree_tokenizer_encode_sequence(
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
    iree_host_size_t* out_context_offset, iree_host_size_t* out_piece_offset,
    iree_host_size_t* out_normalizer_offset,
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
      IREE_STRUCT_FIELD(tokenizer->special_tokens.combined_flags ||
                            tokenizer->special_tokens_post_norm.combined_flags,
                        iree_tokenizer_input_context_t, out_context_offset),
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
                                            NULL, NULL, NULL);
}

iree_tokenizer_match_hints_t iree_tokenizer_match_hints(
    const iree_tokenizer_t* tokenizer, iree_tokenizer_encode_flags_t flags) {
  iree_tokenizer_match_hints_t hints = {0};
  if (iree_any_bit_set(flags,
                       IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING)) {
    return hints;
  }
  hints.flags = tokenizer->special_tokens.combined_flags |
                tokenizer->special_tokens_post_norm.combined_flags;
  if (!hints.flags) {
    hints.raw_width = (uint8_t)tokenizer->special_tokens.min_length;
  }
  return hints;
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
  iree_host_size_t context_offset = 0;
  iree_host_size_t piece_offset = 0;
  iree_host_size_t normalizer_offset = 0;
  iree_host_size_t segmenter_offset = 0;
  iree_host_size_t model_offset = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_tokenizer_encode_state_layout(
              tokenizer, &total_size, &context_offset, &piece_offset,
              &normalizer_offset, &segmenter_offset, &model_offset));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_tokenizer_validate_state_storage(state_storage, total_size));

  // The live half of the transform buffer must fit a complete UTF-8 scalar.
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
  if (tokenizer->special_tokens.combined_flags ||
      tokenizer->special_tokens_post_norm.combined_flags) {
    state->context = (iree_tokenizer_input_context_t*)(base + context_offset);
    memset(state->context, 0, sizeof(*state->context));
  }
  if (tokenizer->piece_normalizer.whitespace !=
      IREE_TOKENIZER_WHITESPACE_NONE) {
    state->piece = (iree_tokenizer_piece_state_t*)(base + piece_offset);
    iree_tokenizer_piece_state_initialize(&tokenizer->piece_normalizer,
                                          state->piece);
  }
  state->flags = flags;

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

    state->pending_raw_index = UINT32_MAX;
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

void iree_tokenizer_encode_state_observe_raw_tokens(
    iree_tokenizer_encode_state_t* state,
    iree_tokenizer_raw_token_callback_fn_t callback, void* user_data) {
  state->raw_token_callback = callback;
  state->raw_token_user_data = user_data;
  state->input_end = 0;
  state->output_begin = 0;
}

// Returns true while the preceding span still needs to drain or close.
static inline bool iree_tokenizer_encode_state_pipeline_has_content(
    const iree_tokenizer_encode_state_t* state) {
  if (state->segmenter_open ||
      state->write_position > state->segmenter_view_start ||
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
  if (state->pending_raw_index != UINT32_MAX) {
    return true;
  }
  if ((state->context && state->context->raw_space_length) ||
      iree_tokenizer_raw_prefix_size(&state->raw_input)) {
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
// Post-Normalization Special Token Matching
//===----------------------------------------------------------------------===//

// Result from post-normalization special token matching.
typedef enum iree_tokenizer_post_norm_match_result_e {
  // The segmenter may consume ordinary input up to out_segment_limit.
  // An unresolved candidate limits input without ending the span.
  IREE_TOKENIZER_POST_NORM_OPEN = 0,
  // Only the piece transformer can consume this undecided whitespace.
  IREE_TOKENIZER_POST_NORM_WHITESPACE,
  // A spelling or its right strip was consumed. Re-enter the loop.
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
// Without piece normalization the segmenter and matcher share the same view.
static iree_tokenizer_post_norm_match_result_t
iree_tokenizer_encode_state_match_post_norm_special_tokens(
    iree_tokenizer_encode_state_t* state, iree_string_view_t normalized_text,
    bool normalized_span_complete, iree_tokenizer_token_output_t output,
    iree_host_size_t* total_tokens, iree_host_size_t* out_segment_limit) {
  *out_segment_limit = normalized_text.size;
  const iree_tokenizer_special_tokens_t* tokens =
      &state->tokenizer->special_tokens_post_norm;
  if (iree_tokenizer_special_tokens_is_empty(tokens) ||
      iree_any_bit_set(state->flags,
                       IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING)) {
    return IREE_TOKENIZER_POST_NORM_OPEN;
  }
  iree_tokenizer_input_context_t* context =
      tokens->combined_flags ? state->context : NULL;
  if (!normalized_text.size) {
    if (normalized_span_complete && context) {
      context->piece_pending = 0;
    }
    return IREE_TOKENIZER_POST_NORM_OPEN;
  }
  if (*total_tokens == output.capacity) {
    return IREE_TOKENIZER_POST_NORM_OUTPUT_FULL;
  }

  if (context && !normalized_span_complete) {
    normalized_text.size -= iree_unicode_utf8_incomplete_tail_length(
        normalized_text.data, normalized_text.size);
  }
  if (state->post_norm_prefix_length == normalized_text.size &&
      !normalized_span_complete) {
    *out_segment_limit = 0;
    return IREE_TOKENIZER_POST_NORM_OPEN;
  }

  // Revisit only an unresolved spelling, even when earlier ordinary bytes
  // remain in the transform buffer or the piece window is compacted.
  iree_host_size_t start =
      state->piece ? state->piece->position : state->segmenter_view_start;
  iree_host_size_t skip = 0;
  iree_tokenizer_special_token_match_t match = iree_tokenizer_match_normalized(
      tokens, context, &state->post_norm_match, normalized_text, start,
      normalized_span_complete, &skip);
  if (skip) {
    if (state->piece) {
      iree_tokenizer_piece_state_consume(state->piece, skip);
    } else {
      state->segmenter_view_start += skip;
    }
    return IREE_TOKENIZER_POST_NORM_MATCHED;
  }
  state->post_norm_prefix_length =
      match.offset == 0 && !match.complete ? (uint8_t)normalized_text.size : 0;
  *out_segment_limit = match.offset;
  if (context) {
    *out_segment_limit -= context->normalized.whitespace;
    if (*out_segment_limit || match.complete || normalized_span_complete) {
      // Publish tentative piece output unless the spelling claimed the run.
      if (!*out_segment_limit && match.complete &&
          iree_any_bit_set(tokens->flags[match.index],
                           IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_LSTRIP)) {
        state->write_position -= context->piece_pending;
      }
      context->piece_pending = 0;
    } else if (state->piece && context->normalized.whitespace &&
               normalized_text.size > sizeof(state->piece->bytes) -
                                          IREE_TOKENIZER_MATCH_LOOKAHEAD) {
      // A run can exceed the entire fixed piece window. Rewrite it into
      // transform scratch, withholding the result until the next decision.
      *out_segment_limit = context->normalized.whitespace;
      return IREE_TOKENIZER_POST_NORM_WHITESPACE;
    }
  }
  if (!match.complete) {
    return IREE_TOKENIZER_POST_NORM_OPEN;
  }
  if (*out_segment_limit > 0 || state->segmenter_open ||
      (state->piece && state->segmenter_view_start < state->write_position)) {
    return IREE_TOKENIZER_POST_NORM_BOUNDARY;
  }

  // Commit only after everything preceding the match has drained.
  iree_string_view_t spelling =
      iree_tokenizer_special_tokens_content(tokens, match.index);
  iree_string_view_t suffix =
      match.repeatable
          ? iree_string_view_remove_prefix(normalized_text, spelling.size)
          : iree_string_view_empty();
  iree_host_size_t count = iree_tokenizer_emit_added_tokens(
      &state->postprocessor, tokens->ids[match.index], spelling, suffix, output,
      *total_tokens);
  if (output.token_offsets) {
    memset(output.token_offsets + *total_tokens, 0,
           count * sizeof(*output.token_offsets));
  }
  *total_tokens += count;
  iree_host_size_t consumed = match.offset + count * spelling.size;
  state->post_norm_match.complete = false;
  state->post_norm_match.offset = start + consumed;
  if (context) {
    iree_tokenizer_match_commit(tokens, &context->normalized, match.index,
                                spelling);
  }
  if (state->piece) {
    iree_tokenizer_piece_state_consume(state->piece, consumed);
    iree_tokenizer_piece_state_begin(&state->tokenizer->piece_normalizer,
                                     state->piece);
  } else {
    state->segmenter_view_start += consumed;
  }
  return IREE_TOKENIZER_POST_NORM_MATCHED;
}

// Attempts to emit a deferred special token.
// Returns true if a token was emitted (caller should re-pump).
static bool iree_tokenizer_try_emit_pending_special_token(
    iree_tokenizer_encode_state_t* state, iree_string_view_t* chunk,
    iree_tokenizer_token_output_t output, iree_host_size_t* total_tokens) {
  if (state->pending_raw_index == UINT32_MAX ||
      *total_tokens == output.capacity ||
      iree_tokenizer_encode_state_pipeline_has_content(state)) {
    return false;
  }

  const iree_tokenizer_special_tokens_t* tokens =
      &state->tokenizer->special_tokens;
  const uint32_t index = state->pending_raw_index;
  iree_string_view_t spelling =
      iree_tokenizer_special_tokens_content(tokens, index);
  // Retained bytes from a rejected longer prefix precede the caller's chunk.
  iree_string_view_t suffix =
      state->pending_raw_repeatable &&
              !iree_tokenizer_raw_prefix_size(&state->raw_input)
          ? *chunk
          : iree_string_view_empty();
  iree_host_size_t count = iree_tokenizer_emit_added_tokens(
      &state->postprocessor, tokens->ids[index], spelling, suffix, output,
      *total_tokens);
  if (state->raw_token_callback) {
    const iree_tokenizer_raw_token_run_t run = {
        .byte_offset = state->pending_byte_offset,
        .token_offset = state->output_begin + *total_tokens,
        .count = count,
        .byte_length = (uint32_t)spelling.size,
        .id = tokens->ids[index],
    };
    state->raw_token_callback(state->raw_token_user_data, &run);
  }
  if (count > 1) {
    *chunk =
        iree_string_view_remove_prefix(*chunk, (count - 1) * spelling.size);
  }
  *total_tokens += count;
  state->pending_raw_index = UINT32_MAX;
  // A raw match starts an independent normalized span.
  if (state->context) {
    state->context->normalized = (iree_tokenizer_match_cursor_t){0};
  }
  if (state->piece) {
    iree_tokenizer_piece_state_begin(&state->tokenizer->piece_normalizer,
                                     state->piece);
  }
  return true;
}

// Queues a batch for the model using logical byte positions. The model may
// consume it over several calls after the segmenter's input view advances.
static void iree_tokenizer_encode_state_queue_segments(
    iree_tokenizer_encode_state_t* state, iree_host_size_t count) {
  for (iree_host_size_t i = 0; i < count; ++i) {
    state->segments[i].start += state->segmenter_view_start;
    state->segments[i].end += state->segmenter_view_start;
  }
  state->segment_count = (uint8_t)count;
}

// Drains one batch from a completed span. Every batch borrows the same bytes
// and offset origin until the last batch is queued.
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
    state->segmenter_open = false;
    *made_progress = true;
  } else {
    *made_progress |= count > 0;
  }
  return iree_ok_status();
}

// Find bytes that will belong to the next segment whatever follows.
static iree_host_size_t iree_tokenizer_encode_state_open_prefix(
    iree_tokenizer_encode_state_t* state, iree_string_view_t text) {
  if (!state->segmenter_state) {
    return text.size;
  }
  // The segmenter reserves one byte to deliver its eventual boundary.
  // The model can already use that byte for lookahead.
  const iree_host_size_t available =
      iree_tokenizer_segmenter_state_prefix(state->segmenter_state, 0);
  return available ? available + 1 : 0;
}

// Internal helper: run one iteration of the encode pipeline.
// Sets |out_made_progress| to true if data moved through the pipeline.
static iree_status_t iree_tokenizer_encode_state_pump(
    iree_tokenizer_encode_state_t* state, iree_string_view_t* chunk,
    iree_tokenizer_token_output_t* output, iree_host_size_t* total_tokens,
    bool* out_made_progress) {
  const iree_tokenizer_t* tokenizer = state->tokenizer;
  *out_made_progress = false;

  // Tokenize pending segments. Segments are produced by the segmenter and
  // queued for the model. Process them first to make room in the segment
  // buffer.
  if (state->segment_count > state->segments_consumed &&
      output->capacity > *total_tokens) {
    // Keep the origin and logical segment positions across output backpressure.
    iree_host_size_t pending_count =
        state->segment_count - state->segments_consumed;
    iree_tokenizer_segment_t* pending_base =
        &state->segments[state->segments_consumed];
    iree_tokenizer_segment_list_t pending_segments = {
        .count = pending_count,
        .values = pending_base,
        .last_is_partial = state->partial_segment,
        .buffer_offset = state->buffer_offset,
    };
    iree_tokenizer_token_output_t sub_output =
        iree_tokenizer_sub_token_output(*output, *total_tokens);

    iree_host_size_t segments_consumed = 0;
    iree_host_size_t tokens_written = 0;
    // Models may read ahead across segments, so expose only the written
    // bytes of the transform buffer.
    IREE_RETURN_IF_ERROR(iree_tokenizer_model_state_encode(
        state->model_state,
        iree_make_const_byte_span(state->transform_buffer.data,
                                  state->write_position - state->buffer_offset),
        pending_segments, sub_output, &segments_consumed, &tokens_written));

    // Assign type_ids to model-produced tokens based on sequence phase.
    iree_tokenizer_postprocessor_assign_type_ids(&state->postprocessor,
                                                 sub_output, 0, tokens_written);
    // Trim offsets on model tokens if requested (ByteLevel/RoBERTa behavior).
    iree_tokenizer_postprocessor_trim_token_offsets(
        &state->postprocessor, state->tokenizer->vocab, sub_output, 0,
        tokens_written);

    if (IREE_UNLIKELY(state->partial_segment)) {
      // An interrupted result may still borrow its input. Once the model
      // releases any bytes, ask the producer to extend the remaining view.
      const iree_host_size_t reclaimed =
          iree_min(state->model_state->input_position, pending_base->end - 1) -
          pending_base->start;
      if (reclaimed) {
        if (state->segmenter_state) {
          iree_tokenizer_segmenter_state_prefix(state->segmenter_state,
                                                reclaimed);
        }
        state->segmenter_view_start += reclaimed;
      } else if (!tokens_written) {
        IREE_RETURN_IF_ERROR(iree_tokenizer_transform_grow(state, 0));
      }
      if (reclaimed || !tokens_written) {
        segments_consumed = 1;
        state->partial_segment = false;
      }
    }
    state->segments_consumed += (uint8_t)segments_consumed;
    *total_tokens += tokens_written;
    if (segments_consumed > 0 || tokens_written > 0) {
      *out_made_progress = true;
    }

    if (state->segments_consumed >= state->segment_count) {
      state->segment_count = 0;
      state->segments_consumed = 0;
    }
  }

  // Queued model output precedes every later span and added token.
  if (state->segment_count > state->segments_consumed) {
    return iree_ok_status();
  }
  // Once feed fills its last slot, leave the next pull to the caller. An
  // explicitly zero-capacity feed can still stage input, and finalization
  // can close spans without emitting another ID.
  if (*total_tokens == output->capacity && *total_tokens > 0 &&
      state->phase == IREE_TOKENIZER_ENCODE_PHASE_PROCESS) {
    return iree_ok_status();
  }
  if (state->finalizing_span.data) {
    return iree_tokenizer_encode_state_drain_segment_span(state,
                                                          out_made_progress);
  }

  // Only the segmenter's unconsumed suffix is still live. Reclaim the
  // sliding space before reserving a contiguous producer window.
  const iree_host_size_t raw_space_length =
      state->context ? state->context->raw_space_length : 0;
  iree_host_size_t slide = state->transform_buffer.data_length / 2;
  if (raw_space_length) {
    slide -= state->transform_buffer.data_length / 3;
  }
  if (IREE_UNLIKELY(state->segmenter_view_start - state->buffer_offset >=
                    slide)) {
    iree_tokenizer_transform_relocate(state, state->transform_buffer);
  }

  // A raw token boundary or final input completes normalization only after
  // every retained raw prefix byte has been accepted.
  bool finishing_normalizer =
      state->phase == IREE_TOKENIZER_ENCODE_PHASE_NORMALIZE &&
      !iree_tokenizer_raw_prefix_size(&state->raw_input) && !raw_space_length;
  if (state->pending_raw_index != UINT32_MAX || finishing_normalizer) {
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
  if (iree_tokenizer_try_emit_pending_special_token(state, chunk, *output,
                                                    total_tokens)) {
    *out_made_progress = true;
    return iree_ok_status();
  }

  bool normalized_span_complete =
      state->phase == IREE_TOKENIZER_ENCODE_PHASE_MATCH ||
      (state->pending_raw_index != UINT32_MAX &&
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
            : iree_tokenizer_segmenter_input(state);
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
        iree_tokenizer_transform_output(state),
        state->segmenter_open ||
            state->segmenter_view_start < state->write_position,
        &written, &split);
    state->write_position += written;
    *out_made_progress |= consumed > 0 || written > 0;
    piece_blocked = !split && consumed < normalized_text.size;
    span_complete = split || (span_complete && !piece_blocked);
    normalized_text = iree_tokenizer_segmenter_input(state);
    if (state->context) {
      if (post_norm_result == IREE_TOKENIZER_POST_NORM_WHITESPACE) {
        state->context->normalized.whitespace -= consumed;
        state->context->piece_pending += written;
      }
      normalized_text.size -= state->context->piece_pending;
    }
  }
  // A word break, confirmed added token, or EOF closes the ordinary span
  // even if all its text was consumed. A possible token prefix only limits
  // which bytes can reach the still-open segmenter.
  if (span_complete && state->segmenter_state &&
      (normalized_text.size || state->segmenter_open)) {
    state->finalizing_span = normalized_text;
    return iree_tokenizer_encode_state_drain_segment_span(state,
                                                          out_made_progress);
  }
  // Reserve the producer's write before advancing the segmenter. The new
  // batch may still borrow any of the bytes the segmenter consumes below.
  iree_mutable_string_view_t destination =
      iree_tokenizer_normalizer_output(state);
  if (normalized_text.size > 0) {
    iree_tokenizer_segment_output_t segment_output =
        iree_tokenizer_make_segment_output(state->segments,
                                           IREE_TOKENIZER_SEGMENT_BATCH_SIZE);

    iree_host_size_t bytes_consumed = 0;
    iree_host_size_t segments_produced = 0;
    if (state->segmenter_state) {
      state->segmenter_open = true;
      IREE_RETURN_IF_ERROR(iree_tokenizer_segmenter_state_process(
          state->segmenter_state, normalized_text, segment_output,
          &bytes_consumed, &segments_produced));
    } else if (span_complete) {
      // Without a segmenter the entire unmatched span is a single word.
      bytes_consumed = normalized_text.size;
      segment_output.values[0].start = 0;
      segment_output.values[0].end = bytes_consumed;
      segments_produced = 1;
    }

    iree_tokenizer_encode_state_queue_segments(state, segments_produced);
    state->segmenter_view_start += bytes_consumed;
    if (bytes_consumed > 0 || segments_produced > 0) {
      *out_made_progress = true;
    }
    // Drain full batches while their segments still borrow the window.
    // Refilling between batches would repeatedly search for added tokens
    // over the small amount of space freed by the previous batch.
    if (segments_produced == IREE_TOKENIZER_SEGMENT_BATCH_SIZE) {
      return iree_ok_status();
    }
  }

  char joined[IREE_TOKENIZER_MATCH_LOOKAHEAD];
  iree_string_view_t raw =
      iree_tokenizer_raw_input_view(&state->raw_input, *chunk, joined);
  iree_host_size_t retained = iree_tokenizer_raw_prefix_size(&state->raw_input);

  const iree_tokenizer_special_tokens_t* tokens = &tokenizer->special_tokens;
  iree_host_size_t write_space = destination.size;
  iree_host_size_t ordinary_length = raw.size;
  iree_tokenizer_special_token_match_t match = {0};
  iree_host_size_t accepted = 0;
  iree_tokenizer_input_context_t* context =
      tokens->combined_flags ? state->context : NULL;
  if (context && context->raw_remaining) {
    raw = iree_make_string_view(
        iree_tokenizer_raw_spaces(state->transform_buffer) +
            (raw_space_length - context->raw_remaining),
        context->raw_remaining);
    ordinary_length = raw.size;
  } else if (context && context->raw_ordinary) {
    ordinary_length = iree_min(ordinary_length, context->raw_ordinary);
  } else if ((raw.size || raw_space_length) &&
             state->pending_raw_index == UINT32_MAX &&
             !iree_tokenizer_special_tokens_is_empty(tokens) &&
             !iree_any_bit_set(
                 state->flags,
                 IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING)) {
    // Include every spelling and right neighbor that can affect this grant.
    iree_string_view_t window = iree_make_string_view(
        raw.data, iree_min(raw.size, write_space + tokens->max_length +
                                         IREE_UNICODE_UTF8_MAX_BYTE_LENGTH));
    const bool raw_complete = state->raw_input.complete;
    if (context) {
      iree_host_size_t skip = 0;
      match = iree_tokenizer_match_raw(tokens, context, raw, &window,
                                       raw_complete, &skip);
      if (skip) {
        iree_tokenizer_raw_input_consume(&state->raw_input, chunk, skip);
        *out_made_progress = true;
        return iree_ok_status();
      }
      ordinary_length = context->raw_ordinary;
      if (raw_space_length &&
          (ordinary_length || match.complete || raw_complete)) {
        if (!ordinary_length && match.complete &&
            iree_any_bit_set(tokens->flags[match.index],
                             IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_LSTRIP)) {
          context->raw_space_length = 0;
        } else {
          // These bytes precede the spelling and all newly released input.
          context->raw_remaining = raw_space_length;
          *out_made_progress = true;
          return iree_ok_status();
        }
      }
    } else {
      match = iree_tokenizer_special_tokens_find(
          tokens, window, raw_complete && window.size == raw.size);
      ordinary_length = match.offset;
    }
    if (!ordinary_length && !match.complete) {
      // Only a spelling can be borrowed. Preserve the undecided whitespace
      // and partial scalar on either side before releasing caller storage.
      if (match.offset) {
        if (state->segment_count ||
            (*total_tokens == output->capacity &&
             match.offset >
                 state->transform_buffer.data_length / 3 - raw_space_length)) {
          return iree_ok_status();
        }
        IREE_RETURN_IF_ERROR(iree_tokenizer_hold_raw_spaces(
            state, iree_make_string_view(raw.data, match.offset)));
        context->raw.whitespace -= match.offset;
      }
      iree_tokenizer_raw_input_retain(&state->raw_input, chunk, tokens, match,
                                      raw, window.size);
      *out_made_progress |= chunk->size > 0;
      return iree_ok_status();
    }
  }

  // Recovered and newly arrived bytes share one path to the normalizer.
  // A pending raw token ends the preceding span and must drain first.
  if (write_space > 0 && ordinary_length > 0 &&
      state->pending_raw_index == UINT32_MAX) {
    iree_host_size_t bytes_consumed = 0;
    iree_host_size_t bytes_written = 0;
    iree_host_size_t length = iree_min(ordinary_length, write_space);
    if (state->normalizer_state) {
      // Only complete codepoints go to normalization. A tail clipped by
      // producer credit may need growth, whereas a split in the input must
      // wait for more bytes.
      length -= iree_unicode_utf8_incomplete_tail_length(raw.data, length);
      if (length == 0 && ordinary_length <= write_space) {
        // Only the end of an open feed can supply continuation bytes.
        // A raw added token or end of input closes the normalization span.
        if (ordinary_length < raw.size ||
            state->phase == IREE_TOKENIZER_ENCODE_PHASE_NORMALIZE) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "normalization span ends with incomplete UTF-8");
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
    if (context && context->raw_remaining) {
      context->raw_remaining -= bytes_consumed;
      if (!context->raw_remaining) {
        context->raw_space_length = 0;
      }
    } else {
      accepted = bytes_consumed;
      if (context && context->raw_ordinary) {
        context->raw_ordinary -= bytes_consumed;
      }
    }
    *out_made_progress |= bytes_consumed > 0 || bytes_written > 0;
  }

  // The search already resolved the next spelling. Once the normalizer
  // accepts the ordinary prefix, retire both together. Any queued output
  // still precedes the token, without a second search during span closure.
  if (match.complete && accepted == ordinary_length) {
    iree_string_view_t spelling =
        iree_tokenizer_special_tokens_content(tokens, match.index);
    if (state->raw_token_callback) {
      // A previous feed may already have accepted part of this spelling.
      state->pending_byte_offset =
          state->input_end - chunk->size - retained + match.offset;
    }
    if (context) {
      iree_tokenizer_match_commit(tokens, &context->raw, match.index, spelling);
    }
    iree_tokenizer_raw_input_consume(&state->raw_input, chunk,
                                     match.offset + spelling.size);
    state->first_consumed_by_special_token |= state->write_position == 0;
    state->pending_raw_index = match.index;
    state->pending_raw_repeatable = match.repeatable;
    if (!accepted && !state->normalizer_state) {
      iree_tokenizer_try_emit_pending_special_token(state, chunk, *output,
                                                    total_tokens);
    }
    *out_made_progress = true;
    return iree_ok_status();
  }
  if (accepted) {
    iree_tokenizer_raw_input_consume(&state->raw_input, chunk, accepted);
  }

  // Consult the segmenter and model only under buffer pressure. If neither
  // can release a prefix, grow and retry the same producer state.
  // Output backpressure never triggers a search or growth.
  bool transform_blocked =
      piece ? piece_blocked
            : raw.size > 0 ||
                  state->phase == IREE_TOKENIZER_ENCODE_PHASE_NORMALIZE;
  if (!*out_made_progress && output->capacity > *total_tokens &&
      transform_blocked &&
      state->write_position > state->segmenter_view_start &&
      state->segment_count <= state->segments_consumed) {
    const iree_host_size_t prefix =
        iree_tokenizer_encode_state_open_prefix(state, normalized_text);
    if (prefix > 1) {
      state->partial_segment = true;
      state->segments[0] = (iree_tokenizer_segment_t){0, prefix};
      iree_tokenizer_encode_state_queue_segments(state, 1);
    } else {
      IREE_RETURN_IF_ERROR(iree_tokenizer_transform_grow(state, 0));
    }
    *out_made_progress = true;
  }
  return iree_ok_status();
}

iree_status_t iree_tokenizer_encode_state_feed(
    iree_tokenizer_encode_state_t* state, iree_string_view_t chunk,
    iree_tokenizer_token_output_t output, iree_host_size_t* out_bytes_consumed,
    iree_host_size_t* out_token_count) {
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
  if (state->raw_token_callback) {
    state->input_end += chunk.size;
  }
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
  if (state->raw_token_callback) {
    state->input_end -= chunk.size;
    state->output_begin += total_tokens;
  }
  *out_token_count = total_tokens;
  return status;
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
    state->raw_input.complete = true;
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
    if (state->phase <= IREE_TOKENIZER_ENCODE_PHASE_MATCH) {
      iree_string_view_t empty = iree_string_view_empty();
      status = iree_tokenizer_encode_state_pump(state, &empty, &output,
                                                &total_tokens, &made_progress);
      if (!iree_status_is_ok(status) || made_progress) {
        continue;
      }
      if (state->segment_count > state->segments_consumed) {
        break;
      }
      if (state->pending_raw_index != UINT32_MAX &&
          total_tokens == output.capacity) {
        break;
      }
    }

    if (state->phase == IREE_TOKENIZER_ENCODE_PHASE_MATCH) {
      if (total_tokens == output.capacity &&
          iree_tokenizer_encode_state_pipeline_has_content(state)) {
        break;
      }
      state->phase = IREE_TOKENIZER_ENCODE_PHASE_MODEL;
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
  if (state->raw_token_callback) {
    state->output_begin += total_tokens;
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
