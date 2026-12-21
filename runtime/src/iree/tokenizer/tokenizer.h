// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_TOKENIZER_H_
#define IREE_TOKENIZER_TOKENIZER_H_

#include "iree/base/api.h"
#include "iree/tokenizer/piece.h"
#include "iree/tokenizer/postprocessor.h"
#include "iree/tokenizer/special_tokens.h"
#include "iree/tokenizer/types.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// Transform Buffer Configuration
//===----------------------------------------------------------------------===//

// Recommended initial transform buffer size for streaming encode. Larger
// buffers reduce overflow growth for long pre-tokenizer segments. Capacity
// never establishes a segmentation boundary or changes the resulting tokens.
//
// The segmenter and model borrow a contiguous window of transformed text.
// Up to half the allocation can be live. Once both readers release at least
// that many bytes, the encoder moves the remaining suffix to the start.
//
// Maximum recommended initial transform buffer allocation. When overriding
// this cap, use a power of two at least as large as the minimum below.
// An 8 KiB allocation gives the encoder 4 KiB of logical capacity. The
// default 16 KiB allocation provides 8 KiB of logical capacity.
//
// A smaller buffer leaves more cache space for other pipeline stages, such
// as the DFAs in a multi-stage pre-tokenizer. A larger buffer can accommodate
// a longer unresolved segment before the encoder allocates and copies it.
#ifndef IREE_TOKENIZER_TRANSFORM_BUFFER_MAX_SIZE
#define IREE_TOKENIZER_TRANSFORM_BUFFER_MAX_SIZE (16 * 1024)
#endif

// Normalizer expansion factor for transform buffer sizing.
// The buffer's logical capacity (allocation / 2) must be large enough to
// hold the entire normalized output of a segment. Normalizers can expand input:
// the replace normalizer substitutes 1-byte spaces with 3-byte ▁ (U+2581),
// so that normalizer expands space-heavy text by 3x. This sizing heuristic is
// not a bound on composed normalization. Overflow storage grows when needed.
//
// Increasing this factor can reduce growth for expanding normalizers at the
// cost of larger initial allocations.
#ifndef IREE_TOKENIZER_TRANSFORM_BUFFER_EXPANSION_FACTOR
#define IREE_TOKENIZER_TRANSFORM_BUFFER_EXPANSION_FACTOR 3
#endif

// Minimum initial transform buffer allocation returned by recommended_size().
// Smaller caller buffers are valid but may require overflow growth more often.
//
// The encode_state_initialize function accepts any power-of-two allocation
// >= 8. This constant sets the floor for both size helpers.
#define IREE_TOKENIZER_TRANSFORM_BUFFER_MIN_SIZE 4096

// Tokenizer with builder pattern for construction.
// See README.md for architecture, streaming patterns, and design details.
//
// Example using iree/tokenizer/format/huggingface/tokenizer_json.h.
//
//   // 1. Create builder (stack-allocated)
//   iree_tokenizer_builder_t builder;
//   iree_tokenizer_builder_initialize(allocator, &builder);
//
//   // 2. Format loader populates builder
//   iree_status_t status =
//       iree_tokenizer_parse_huggingface_json(json, &builder);
//
//   // 3. Build tokenizer (transfers ownership from builder)
//   iree_tokenizer_t* tokenizer = NULL;
//   if (iree_status_is_ok(status)) {
//     status = iree_tokenizer_builder_build(&builder, &tokenizer);
//   }
//
//   // 4. Cleanup builder (no-op after successful build)
//   iree_tokenizer_builder_deinitialize(&builder);
//   IREE_RETURN_IF_ERROR(status);
//
//   // 5. Use tokenizer for encode/decode
//   status = iree_tokenizer_encode(tokenizer, text,
//                                  IREE_TOKENIZER_ENCODE_FLAG_NONE, output,
//                                  allocator, out_count);
//
//   // 6. Free tokenizer when done
//   iree_tokenizer_free(tokenizer);
//   return status;
//
// Thread-safe and immutable. Each stream owns independent state and borrows
// the tokenizer until that state is deinitialized.
typedef struct iree_tokenizer_t iree_tokenizer_t;

// Streaming encode state.
typedef struct iree_tokenizer_encode_state_t iree_tokenizer_encode_state_t;

// Streaming decode state.
typedef struct iree_tokenizer_decode_state_t iree_tokenizer_decode_state_t;

// Component forward declarations.
typedef struct iree_tokenizer_normalizer_t iree_tokenizer_normalizer_t;
typedef struct iree_tokenizer_segmenter_t iree_tokenizer_segmenter_t;
typedef struct iree_tokenizer_model_t iree_tokenizer_model_t;
typedef struct iree_tokenizer_decoder_t iree_tokenizer_decoder_t;
typedef struct iree_tokenizer_vocab_t iree_tokenizer_vocab_t;

//===----------------------------------------------------------------------===//
// Offset Run Tracking (Internal)
//===----------------------------------------------------------------------===//

// Run-length encoded offset mapping (internal).
// Describes offset changes through length-changing transforms. The encoder
// accepts storage for this mapping but does not yet populate or apply it.
typedef struct iree_tokenizer_offset_run_t {
  iree_host_size_t transform_position;  // Position in transform buffer.
  iree_host_size_t original_offset;     // Corresponding original input offset.
} iree_tokenizer_offset_run_t;

// List of offset runs for tracking (pointer + capacity).
typedef struct iree_tokenizer_offset_run_list_t {
  // Number of entries available in |values|.
  iree_host_size_t capacity;
  // Caller-owned storage for the runs.
  iree_tokenizer_offset_run_t* values;
} iree_tokenizer_offset_run_list_t;

static inline iree_tokenizer_offset_run_list_t
iree_tokenizer_offset_run_list_empty(void) {
  iree_tokenizer_offset_run_list_t list = {0, NULL};
  return list;
}

//===----------------------------------------------------------------------===//
// Encode Flags
//===----------------------------------------------------------------------===//

// Flags for encode state initialization.
enum iree_tokenizer_encode_flag_bits_e {
  IREE_TOKENIZER_ENCODE_FLAG_NONE = 0u,
  // Indicates the start of a new sequence. Clearing this flag does not
  // preserve normalizer state (e.g., Metaspace prepend) across a reset.
  IREE_TOKENIZER_ENCODE_FLAG_AT_INPUT_START = 1u << 0,
  // Request token spans in output.token_offsets. See iree_tokenizer_offset_t
  // for the distinction between model positions and original input offsets.
  IREE_TOKENIZER_ENCODE_FLAG_TRACK_OFFSETS = 1u << 1,
  // Insert special tokens from the postprocessor template (prefix, suffix).
  // When set, the postprocessor's active template (single or pair) is used
  // to emit special tokens and assign type_ids to model-produced tokens.
  // When not set, no template tokens are inserted and type_ids are not
  // written. Added token spellings in the input can still match.
  IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS = 1u << 2,
  // Disable matching of added tokens before and after normalization, including
  // ordinary added tokens without the SPECIAL attribute. Sequences like
  // <|endoftext|> are tokenized as ordinary text instead of being matched
  // to special token IDs. Equivalent to tiktoken's encode_ordinary()
  // (also known as encode(text, disallowed_special=())).
  IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING = 1u << 3,
};
typedef uint32_t iree_tokenizer_encode_flags_t;

//===----------------------------------------------------------------------===//
// Decode Flags
//===----------------------------------------------------------------------===//

// Flags for decode state initialization.
enum iree_tokenizer_decode_flag_bits_e {
  IREE_TOKENIZER_DECODE_FLAG_NONE = 0u,
  // Skip tokens with the SPECIAL attribute (BOS/EOS/CLS/SEP/PAD/UNK).
  // When set, special tokens produce no output text. This matches the default
  // behavior of HuggingFace's tokenizer.decode(skip_special_tokens=True).
  // When not set, all tokens are decoded including special tokens.
  IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS = 1u << 0,
};
typedef uint32_t iree_tokenizer_decode_flags_t;

//===----------------------------------------------------------------------===//
// Builder (Stack-Allocatable)
//===----------------------------------------------------------------------===//

// Builder for constructing tokenizers.
// Stack-allocated by caller, accumulates heap allocations during loading,
// then transfers ownership to tokenizer via build().
//
// Lifecycle:
//   initialize() -> set_*() ... -> build() -> deinitialize()
//
// After successful build(), deinitialize() is a no-op (ownership transferred).
// On error, deinitialize() frees any partial state.
typedef struct iree_tokenizer_builder_t {
  // Allocates the tokenizer and must outlive it.
  iree_allocator_t allocator;

  // Pipeline components (owned by builder until build() transfers them).
  // Each set_*() method transfers ownership to the builder.
  // Optional - NULL for no-op normalizer.
  iree_tokenizer_normalizer_t* normalizer;
  // Optional - NULL passes the normalized input directly to the model.
  iree_tokenizer_segmenter_t* segmenter;
  // Required - maps segments to token IDs.
  iree_tokenizer_model_t* model;
  // Optional - NULL disables decoding.
  iree_tokenizer_decoder_t* decoder;
  // Optional owned transform on joined decoder text, finalized at decode EOF.
  iree_tokenizer_normalizer_t* decode_transform;

  // Post-processor (value type, embedded directly). When all template counts
  // are zero and both flags are false (the zero-initialized state), runtime
  // postprocessor operations are no-ops.
  iree_tokenizer_postprocessor_t postprocessor;

  // Special tokens for pre-normalization matching (value type, embedded).
  // When empty (zero-initialized), no pre-norm matching is performed.
  iree_tokenizer_special_tokens_t special_tokens;

  // Special tokens for post-normalization matching (value type, embedded).
  // These have normalized=true and are matched after the normalizer runs.
  // When empty (zero-initialized), no post-norm matching is performed.
  iree_tokenizer_special_tokens_t special_tokens_post_norm;

  // Vocabulary (owned by builder until build() transfers it).
  // The model references but does not own the vocab, so vocab must be stored
  // separately and freed after the model.
  iree_tokenizer_vocab_t* vocab;

  // Number of token strings to batch during decode vocab lookups.
  // Larger values amortize vtable overhead but use more state storage.
  // Initialized to IREE_TOKENIZER_DEFAULT_STRING_BATCH_SIZE.
  iree_host_size_t string_batch_size;
  // Optional whitespace policy for ordinary pieces between added tokens.
  iree_tokenizer_piece_normalizer_t piece_normalizer;
} iree_tokenizer_builder_t;

// Initializes a builder (stack-allocated by caller).
void iree_tokenizer_builder_initialize(iree_allocator_t allocator,
                                       iree_tokenizer_builder_t* out_builder);

// Cleans up builder state.
// No-op if build() succeeded (ownership transferred).
// Frees partial state if build() was never called or failed.
void iree_tokenizer_builder_deinitialize(iree_tokenizer_builder_t* builder);

// Sets the normalizer for the tokenizer. Transfers ownership to the builder.
// Optional - if not set, input is copied directly to the transform buffer.
void iree_tokenizer_builder_set_normalizer(
    iree_tokenizer_builder_t* builder, iree_tokenizer_normalizer_t* normalizer);

// Sets the segmenter for the tokenizer. Transfers ownership to the builder.
// Optional - with no pre-tokenizer, the model sees one continuous segment
// between added tokens.
void iree_tokenizer_builder_set_segmenter(
    iree_tokenizer_builder_t* builder, iree_tokenizer_segmenter_t* segmenter);

// Sets the model for the tokenizer. Transfers ownership to the builder.
// Required - must be set before build().
void iree_tokenizer_builder_set_model(iree_tokenizer_builder_t* builder,
                                      iree_tokenizer_model_t* model);

// Sets the decoder for the tokenizer. Transfers ownership to the builder.
// Optional - if not set, decode operations will fail.
void iree_tokenizer_builder_set_decoder(iree_tokenizer_builder_t* builder,
                                        iree_tokenizer_decoder_t* decoder);

// Sets the transform applied to joined decoder text. Transfers ownership to
// the builder. The decoder remains token-oriented and may use predecoded
// tables; this transform receives a continuing UTF-8 stream across all tokens.
// Requires a decoder and vocabulary. NULL leaves decoder output unchanged.
void iree_tokenizer_builder_set_decode_transform(
    iree_tokenizer_builder_t* builder, iree_tokenizer_normalizer_t* transform);

// Sets the post-processor for the tokenizer. Copies the value into the builder.
// Optional - if not set (zero-initialized), postprocessor operations are no-ops
// and no special tokens are inserted during encoding.
void iree_tokenizer_builder_set_postprocessor(
    iree_tokenizer_builder_t* builder,
    iree_tokenizer_postprocessor_t postprocessor);

// Sets the special tokens collection for pre-normalization matching.
// Moves ownership of the collection's slab into the builder. After this call,
// |special_tokens| is left in an empty state and should not be deinitialized.
// Optional - if not set (zero-initialized), no pre-norm matching occurs.
void iree_tokenizer_builder_set_special_tokens(
    iree_tokenizer_builder_t* builder,
    iree_tokenizer_special_tokens_t* special_tokens);

// Sets the special tokens collection for post-normalization matching.
// These tokens have normalized=true in HuggingFace and are matched after the
// normalizer transforms the input. Moves ownership of the collection's slab
// into the builder. After this call, |special_tokens| is left in an empty
// state and should not be deinitialized.
// Optional - if not set (zero-initialized), no post-norm matching occurs.
void iree_tokenizer_builder_set_special_tokens_post_norm(
    iree_tokenizer_builder_t* builder,
    iree_tokenizer_special_tokens_t* special_tokens);

// Sets the vocabulary for the tokenizer. Transfers ownership to the builder.
// Required when using models that need vocabulary lookup (BPE, WordPiece, etc).
// The vocab must outlive the model as the model references but does not own it.
void iree_tokenizer_builder_set_vocab(iree_tokenizer_builder_t* builder,
                                      iree_tokenizer_vocab_t* vocab);

// Sets the string batch size for decode operations.
// This controls how many token strings are looked up before feeding the
// decoder. Larger batches can amortize vtable calls at the cost of more
// decode state storage. Predecoded tables bypass the string batch.
// The size must be nonzero.
void iree_tokenizer_builder_set_string_batch_size(
    iree_tokenizer_builder_t* builder, iree_host_size_t batch_size);

// Builds a tokenizer from the builder.
// Transfers ownership of all components from builder to tokenizer.
// Builder becomes empty after successful build.
iree_status_t iree_tokenizer_builder_build(iree_tokenizer_builder_t* builder,
                                           iree_tokenizer_t** out_tokenizer);

//===----------------------------------------------------------------------===//
// Tokenizer
//===----------------------------------------------------------------------===//

// Frees a tokenizer and all owned components.
void iree_tokenizer_free(iree_tokenizer_t* tokenizer);

// Returns the vocabulary owned by the tokenizer.
// The returned pointer is valid for the lifetime of the tokenizer.
const iree_tokenizer_vocab_t* iree_tokenizer_vocab(
    const iree_tokenizer_t* tokenizer);

// Returns the maximum number of special tokens the post-processor can emit
// during a single encode call (prefix + infix + suffix). This is the number
// of extra tokens beyond the model-produced content tokens. Returns 0 if no
// post-processor is configured.
iree_host_size_t iree_tokenizer_max_special_token_count(
    const iree_tokenizer_t* tokenizer);

// Returns the human-readable model type name (e.g., "BPE").
// The returned string_view is valid for the lifetime of the tokenizer.
iree_string_view_t iree_tokenizer_model_type_name(
    const iree_tokenizer_t* tokenizer);

//===----------------------------------------------------------------------===//
// Batch Encode/Decode (Convenience)
//===----------------------------------------------------------------------===//

// Encodes |text| to token IDs using |tokenizer|. This is a convenience wrapper
// around the streaming encode API equivalent to: initialize -> feed(text) ->
// finalize -> deinitialize.
//
// |flags| controls encoding behavior:
//   IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS: wraps output with
//     prefix/suffix special tokens (BOS, EOS, CLS, SEP) per the postprocessor.
// AT_INPUT_START and TRACK_OFFSETS (when output.token_offsets is non-NULL) are
// set automatically.
//
// Tokens are written to |output|. A non-NULL output.token_offsets requests
// byte ranges as described by iree_tokenizer_offset_t. The actual number of
// tokens produced is returned in |out_token_count|.
//
// Temporary state allocated with |allocator| is released before return.
//
// Returns IREE_STATUS_RESOURCE_EXHAUSTED if the output would exceed
// output.capacity. Retry the entire input with a larger buffer.
iree_status_t iree_tokenizer_encode(const iree_tokenizer_t* tokenizer,
                                    iree_string_view_t text,
                                    iree_tokenizer_encode_flags_t flags,
                                    iree_tokenizer_token_output_t output,
                                    iree_allocator_t allocator,
                                    iree_host_size_t* out_token_count);

// Decodes |tokens| to text using |tokenizer|.
//
// |flags| controls decode behavior. SKIP_SPECIAL_TOKENS causes tokens with the
// SPECIAL attribute to produce no output (matching HuggingFace's default).
//
// Up to |text_output.size| bytes will be written to |text_output.data|. The
// output is raw UTF-8 bytes and is not NUL-terminated. The actual number of
// bytes produced is returned in |out_text_length|.
//
// Temporary state allocated with |allocator| is released before return.
//
// Returns IREE_STATUS_RESOURCE_EXHAUSTED if the output would exceed
// text_output.size. Retry the entire sequence with a larger buffer.
iree_status_t iree_tokenizer_decode(const iree_tokenizer_t* tokenizer,
                                    iree_tokenizer_token_id_list_t tokens,
                                    iree_tokenizer_decode_flags_t flags,
                                    iree_mutable_string_view_t text_output,
                                    iree_allocator_t allocator,
                                    iree_host_size_t* out_text_length);

//===----------------------------------------------------------------------===//
// Multi-Item Batch Encode/Decode
//===----------------------------------------------------------------------===//

// Per-item flags for multi-item batch encoding.
enum iree_tokenizer_encode_batch_item_flag_bits_e {
  IREE_TOKENIZER_ENCODE_BATCH_ITEM_FLAG_NONE = 0u,
  // Indicates that |text_pair| is present and should be encoded as sequence B.
  // This distinguishes an absent pair from an intentionally empty second
  // sequence.
  IREE_TOKENIZER_ENCODE_BATCH_ITEM_FLAG_HAS_TEXT_PAIR = 1u << 0,
};
typedef uint32_t iree_tokenizer_encode_batch_item_flags_t;

// Input/output item for multi-item batch encoding. Caller allocates arrays of
// these items, fills in the inputs (text, output buffers), and the batch
// function fills in out_token_count for each.
typedef struct iree_tokenizer_encode_batch_item_t {
  // Input: text to encode (sequence A).
  iree_string_view_t text;

  // Input: optional second text for pair encoding (sequence B).
  // Only read when |flags| contains HAS_TEXT_PAIR. When ADD_SPECIAL_TOKENS is
  // also set, the postprocessor's pair template is used instead of the single
  // template: the output is [prefix] text [infix] text_pair [suffix] with
  // type_ids assigned per the template's sequence_a_type_id and
  // sequence_b_type_id. Model positions start over for sequence B.
  // Template tokens use zero-length offsets.
  iree_string_view_t text_pair;

  // Input: per-item options controlling batch encoding.
  iree_tokenizer_encode_batch_item_flags_t flags;

  // Input: output buffers for token IDs and optional offsets.
  iree_tokenizer_token_output_t output;

  // Output: actual number of tokens written.
  iree_host_size_t out_token_count;
} iree_tokenizer_encode_batch_item_t;

// Encodes multiple text items in a single call, reusing internal state and
// scratch buffers across items for efficiency.
//
// |flags| controls encoding behavior (same as iree_tokenizer_encode).
// AT_INPUT_START and TRACK_OFFSETS are set automatically per-item.
//
// |state_storage| and |transform_buffer| follow the storage requirements of
// iree_tokenizer_encode_state_initialize. The same |offset_runs| storage
// is available across all items. An empty list is valid.
// |workspace_allocator| owns model workspace growth and remains valid for this
// call. Capacity is reused across items and released before returning.
//
// Each item in |items| must have valid text and output.token_ids pointer. If
// any item's output.token_offsets is non-NULL, offset tracking is enabled for
// that item. See iree_tokenizer_offset_t for the coordinate system.
//
// On success, each item's out_token_count is set to the number of tokens
// produced. Returns IREE_STATUS_RESOURCE_EXHAUSTED if any item's output would
// exceed its output.capacity; in this case, processing stops at the failing
// item and prior items retain their results.
iree_status_t iree_tokenizer_encode_batch(
    const iree_tokenizer_t* tokenizer,
    iree_tokenizer_encode_batch_item_t* items, iree_host_size_t item_count,
    iree_tokenizer_encode_flags_t flags, iree_byte_span_t state_storage,
    iree_byte_span_t transform_buffer,
    iree_tokenizer_offset_run_list_t offset_runs,
    iree_allocator_t workspace_allocator);

// Input/output item for multi-item batch decoding. Caller allocates arrays of
// these items, fills in the inputs (tokens, text_output), and the batch
// function fills in out_text_length for each.
typedef struct iree_tokenizer_decode_batch_item_t {
  // Input: token IDs to decode.
  iree_tokenizer_token_id_list_t tokens;
  // Input: output buffer for text.
  iree_mutable_string_view_t text_output;
  // Output: actual number of bytes written.
  iree_host_size_t out_text_length;
} iree_tokenizer_decode_batch_item_t;

// Decodes multiple token sequences in a single call, reusing internal state
// across items for efficiency.
//
// |flags| controls decode behavior (same as iree_tokenizer_decode).
//
// |state_storage| follows the requirements of
// iree_tokenizer_decode_state_initialize. Each item in |items| must have valid
// tokens (or empty if no tokens) and a valid text_output buffer with capacity
// in text_output.size.
//
// On success, each item's out_text_length is set to the number of bytes
// produced. Returns IREE_STATUS_RESOURCE_EXHAUSTED if any item's output would
// exceed its text_output.size; in this case, processing stops at the failing
// item and prior items retain their results.
iree_status_t iree_tokenizer_decode_batch(
    const iree_tokenizer_t* tokenizer,
    iree_tokenizer_decode_batch_item_t* items, iree_host_size_t item_count,
    iree_tokenizer_decode_flags_t flags, iree_byte_span_t state_storage);

//===----------------------------------------------------------------------===//
// Streaming Encode
//===----------------------------------------------------------------------===//

// Calculates the number of bytes required for encode state storage. Callers
// must provide at least this many bytes aligned to iree_max_align_t to
// iree_tokenizer_encode_state_initialize.
// Returns IREE_STATUS_OUT_OF_RANGE on overflow.
iree_status_t iree_tokenizer_encode_state_calculate_size(
    const iree_tokenizer_t* tokenizer, iree_host_size_t* out_size);

// Added-token matching properties for sizing initial encoder storage.
typedef struct iree_tokenizer_match_hints_t {
  // Shortest raw spelling in bytes, or zero if there are no raw tokens or
  // either matching stage needs surrounding context. A nonzero width lets
  // callers estimate IDs from expected raw runs and size the transform for
  // the largest gap between runs. Either estimate can require growth.
  uint8_t raw_width;
  // Union of word and strip flags before and after normalization. LSTRIP
  // can defer an arbitrarily long run of spaces before the first ID.
  iree_tokenizer_special_token_flags_t flags;
} iree_tokenizer_match_hints_t;

// Both hints are zero when added-token matching is disabled for this call.
iree_tokenizer_match_hints_t iree_tokenizer_match_hints(
    const iree_tokenizer_t* tokenizer, iree_tokenizer_encode_flags_t flags);

// Calculates the recommended transform buffer size for encoding text.
// The returned size is guaranteed to be:
//   - A power of two
//   - At least IREE_TOKENIZER_TRANSFORM_BUFFER_MIN_SIZE
//   - At most IREE_TOKENIZER_TRANSFORM_BUFFER_MAX_SIZE
//
// The text size is multiplied by
// IREE_TOKENIZER_TRANSFORM_BUFFER_EXPANSION_FACTOR to account for normalizer
// expansion (e.g., space → ▁ is 1→3 bytes). The buffer's logical capacity
// is allocation/2. For example, with the defaults a 4 KiB chunk yields a
// 12 KiB estimate, rounded up to a 16 KiB allocation with 8 KiB usable.
//
// For streaming encode with multiple feed() calls, use the max expected chunk
// size as |text_size|. The one-shot helper below uses the full text length.
static inline iree_host_size_t iree_tokenizer_transform_buffer_recommended_size(
    iree_host_size_t text_size) {
  // Account for normalizer expansion (saturating multiply to avoid overflow).
  iree_host_size_t expanded =
      text_size <= IREE_TOKENIZER_TRANSFORM_BUFFER_MAX_SIZE /
                       IREE_TOKENIZER_TRANSFORM_BUFFER_EXPANSION_FACTOR
          ? text_size * IREE_TOKENIZER_TRANSFORM_BUFFER_EXPANSION_FACTOR
          : IREE_TOKENIZER_TRANSFORM_BUFFER_MAX_SIZE;
  // Clamp to minimum.
  if (expanded < IREE_TOKENIZER_TRANSFORM_BUFFER_MIN_SIZE) {
    expanded = IREE_TOKENIZER_TRANSFORM_BUFFER_MIN_SIZE;
  }
  // Round up to next power of two if not already.
  iree_host_size_t size = iree_host_size_next_power_of_two(expanded);
  // Clamp to maximum.
  if (size > IREE_TOKENIZER_TRANSFORM_BUFFER_MAX_SIZE) {
    size = IREE_TOKENIZER_TRANSFORM_BUFFER_MAX_SIZE;
  }
  return size;
}

// Calculates the initial transform buffer size for one-shot encoding.
// When the full input is available, sizing without the streaming cap
// reduces buffer growth and copying for long pre-tokenizer segments.
static inline iree_host_size_t iree_tokenizer_transform_buffer_oneshot_size(
    iree_host_size_t text_size) {
  iree_host_size_t expanded =
      text_size <= SIZE_MAX / IREE_TOKENIZER_TRANSFORM_BUFFER_EXPANSION_FACTOR
          ? text_size * IREE_TOKENIZER_TRANSFORM_BUFFER_EXPANSION_FACTOR
          : SIZE_MAX;
  if (expanded < IREE_TOKENIZER_TRANSFORM_BUFFER_MIN_SIZE) {
    expanded = IREE_TOKENIZER_TRANSFORM_BUFFER_MIN_SIZE;
  }
  return iree_host_size_next_power_of_two(expanded);
}

// Initializes encode state for streaming tokenization. The |tokenizer| must
// outlive the state.
//
// |state_storage| must have iree_max_align_t alignment and at least the size
// returned by iree_tokenizer_encode_state_calculate_size. |transform_buffer|
// is byte-aligned scratch with a power-of-two size of at least 8 bytes.
// Both buffers may be uninitialized. Each stage initializes its own state
// and reads only the live ranges of scratch written by its producers.
// Set AT_INPUT_START for a new sequence. To request token spans, set
// TRACK_OFFSETS and provide a token_offsets destination. The pipeline
// accepts |offset_runs| but does not yet map spans back to the source.
//
// The initialized state is returned in |out_state|. The state does not own the
// initial storage buffers; the caller keeps them valid until deinitialize.
// Transform and model workspace may grow through |workspace_allocator|, which
// must also outlive the state. Reset retains that workspace; deinitialize
// releases it. A null or bounded allocator can explicitly reject growth beyond
// inline storage. Capacity never forces a token or segment boundary.
iree_status_t iree_tokenizer_encode_state_initialize(
    const iree_tokenizer_t* tokenizer, iree_byte_span_t state_storage,
    iree_byte_span_t transform_buffer,
    iree_tokenizer_offset_run_list_t offset_runs,
    iree_tokenizer_encode_flags_t flags, iree_allocator_t workspace_allocator,
    iree_tokenizer_encode_state_t** out_state);

// Cleans up encode state. Does not free |state_storage| or other buffers
// provided at initialization as the caller owns them.
void iree_tokenizer_encode_state_deinitialize(
    iree_tokenizer_encode_state_t* state);

// Resets encode state for reuse with a new input, preserving the existing
// storage layout. This is more efficient than deinitialize+initialize when
// processing multiple inputs with the same tokenizer and buffers.
//
// |flags| can change between resets (e.g., different offset tracking per item).
// The transform_buffer and offset_runs remain as set during initialization.
iree_status_t iree_tokenizer_encode_state_reset(
    iree_tokenizer_encode_state_t* state, iree_tokenizer_encode_flags_t flags);

// Consecutive copies of one added token recognized in the original input.
typedef struct iree_tokenizer_raw_token_run_t {
  // Start of the first spelling in input bytes, excluding stripped whitespace.
  uint64_t byte_offset;
  // Position of the first ID in the output, including any framing tokens.
  uint64_t token_offset;
  // Number of IDs emitted, each at the next consecutive spelling.
  iree_host_size_t count;
  // Bytes per spelling.
  uint32_t byte_length;
  // Vocabulary ID shared by the entire run.
  iree_tokenizer_token_id_t id;
} iree_tokenizer_raw_token_run_t;

// Synchronous notification of emitted IDs. |run| is borrowed for the call.
typedef void (*iree_tokenizer_raw_token_callback_fn_t)(
    void* user_data, const iree_tokenizer_raw_token_run_t* run);

// Observes pre-normalization matches in output order. Install after
// initializing or resetting |state| and before feeding input. Both feed and
// finalize may call |callback|. A run may be split across calls. Normalized,
// model, and template tokens advance the output position without generating
// notifications. This is independent of TRACK_OFFSETS and needs no per-token
// offset storage. Reset clears the callback. |user_data| must remain valid
// until then or until deinitialization. The callback must not reenter or modify
// the encoder.
void iree_tokenizer_encode_state_observe_raw_tokens(
    iree_tokenizer_encode_state_t* state,
    iree_tokenizer_raw_token_callback_fn_t callback, void* user_data);

// Returns true if the encode state retains work that may produce more tokens.
// Finalize must be called at least once after all input is accepted, then
// repeated while this query is true. This query does not modify the state.
bool iree_tokenizer_encode_state_has_pending(
    const iree_tokenizer_encode_state_t* state);

// Feeds an input |chunk| to the encoder. Tokens that can be definitively
// produced are written to |output|. Additional tokens may be produced by
// subsequent feed calls or by finalize once all input has been provided.
//
// Pull-based model: Output buffer capacity drives processing. The encoder
// pulls data through the pipeline (normalizer → segmenter → model) to
// fill the output buffer. After writing the last available token it stops
// pulling more input. It may already have consumed lookahead to determine
// that token. A feed with zero capacity can stage input for a later pull.
//
// Returns:
// - |out_bytes_consumed|: Bytes consumed from |chunk|. May be less than
//   chunk.size due to output capacity or an incomplete character. Retain
//   the remaining bytes starting at chunk.data + *out_bytes_consumed.
// - |out_token_count|: Tokens written to |output|.
//
// The function always makes progress if possible: it will consume input
// and/or produce tokens. Returns iree_ok_status() even if not all input
// was consumed (check out_bytes_consumed). If output has no credit or input
// ends inside a UTF-8 codepoint, it may return without progress. Retain the
// unconsumed bytes and supply more input or output capacity before retrying.
// Once finalize begins, reset is required before feeding another input stream.
iree_status_t iree_tokenizer_encode_state_feed(
    iree_tokenizer_encode_state_t* state, iree_string_view_t chunk,
    iree_tokenizer_token_output_t output, iree_host_size_t* out_bytes_consumed,
    iree_host_size_t* out_token_count);

// Ends input and drains retained work through the pipeline. Call only after
// feed has accepted every input byte. Output credit controls progress; zero
// capacity is valid. Remaining bytes, tokens, and completion state stay owned
// by the encoder when output fills, and the call returns success with the
// number of tokens written in |out_token_count|.
//
// Finalize at least once, even for empty input. Publish the counted IDs on
// each success and provide more output space while state_has_pending() is true.
// Completion is idempotent: subsequent calls emit no tokens. Prefix and suffix
// tokens retain their order across calls. No further feed is allowed until
// reset. Complete encode/batch APIs report insufficient final output capacity
// themselves because their callers cannot supply another output span.
iree_status_t iree_tokenizer_encode_state_finalize(
    iree_tokenizer_encode_state_t* state, iree_tokenizer_token_output_t output,
    iree_host_size_t* out_token_count);

//===----------------------------------------------------------------------===//
// Streaming Decode
//===----------------------------------------------------------------------===//

// Recommended initial output buffer size for decode_state_feed calls.
// Smaller buffers are valid but may require more calls. Four bytes suffice
// for a UTF-8 code point (IREE_TOKENIZER_DECODER_MIN_BUFFER_SIZE). A
// predecoded token can require a larger contiguous span, even beyond the
// recommended size.
#define IREE_TOKENIZER_DECODE_OUTPUT_RECOMMENDED_SIZE 2048

// Calculates the number of bytes required for decode state storage. Callers
// must provide at least this many bytes aligned to iree_max_align_t to
// iree_tokenizer_decode_state_initialize.
// Returns IREE_STATUS_OUT_OF_RANGE on overflow.
iree_status_t iree_tokenizer_decode_state_calculate_size(
    const iree_tokenizer_t* tokenizer, iree_host_size_t* out_size);

// Initializes decode state for streaming detokenization. The |tokenizer| must
// outlive the state.
//
// |flags| controls decode behavior (e.g., SKIP_SPECIAL_TOKENS). Flags are
// stored in the state and apply to all subsequent feed() calls.
//
// |state_storage| must have iree_max_align_t alignment and at least the size
// returned by iree_tokenizer_decode_state_calculate_size. The initialized
// state in |out_state| borrows the buffer until deinitialization.
iree_status_t iree_tokenizer_decode_state_initialize(
    const iree_tokenizer_t* tokenizer, iree_tokenizer_decode_flags_t flags,
    iree_byte_span_t state_storage, iree_tokenizer_decode_state_t** out_state);

// Cleans up decode state. Does not free |state_storage| provided at
// initialization as the caller owns it.
void iree_tokenizer_decode_state_deinitialize(
    iree_tokenizer_decode_state_t* state);

// Feeds |tokens| to the decoder. Text that can be definitively produced is
// written to |text_output| as raw UTF-8 bytes (not NUL-terminated). Additional
// text may be produced by subsequent feed calls or by finalize once all tokens
// have been provided.
//
// Pull-based model: Output buffer capacity drives processing. The decoder
// pulls tokens through the pipeline to fill the text output. Processing
// stops when output is full or tokens are exhausted.
//
// A full output buffer is a successful partial feed. On success, progress
// is indicated by the output parameters:
// - |out_tokens_consumed|: Tokens consumed from |tokens|. May be less than
//   tokens.count if text output fills up. Caller should retry with remaining
//   tokens: tokens.values + *out_tokens_consumed.
// - |out_text_length|: Bytes written to |text_output|.
//
// Either count can be zero. Once an ID is counted as consumed the caller
// can discard it, even if only part of its text fit. An empty feed can drain
// retained text while leaving incomplete UTF-8 characters open for more IDs.
// If IDs remain and both counts are zero, the next text does not fit in
// |text_output|. Publish the bytes from earlier calls and retry the same IDs
// with more contiguous space. Retrying with the same capacity can loop forever.
iree_status_t iree_tokenizer_decode_state_feed(
    iree_tokenizer_decode_state_t* state, iree_tokenizer_token_id_list_t tokens,
    iree_mutable_string_view_t text_output,
    iree_host_size_t* out_tokens_consumed, iree_host_size_t* out_text_length);

// Finalizes decoding by flushing any buffered data through the pipeline. Must
// be called after all tokens have been fed. Any remaining text is written to
// |text_output| as raw UTF-8 bytes (not NUL-terminated).
//
// Returns the number of bytes written in |out_text_length|. Returns
// IREE_STATUS_RESOURCE_EXHAUSTED if the output would exceed text_output.size.
// Queued token strings are processed before decoder finalization. On capacity
// exhaustion, the written prefix is counted and remaining state is retained.
// Publish that prefix, free the exhaustion status, and retry with fresh space.
// If nothing fit, increase the contiguous output capacity. Token decoder
// output drains before any joined-text transform receives end-of-input. Once
// finalization begins, no further feed is allowed until state is reinitialized.
iree_status_t iree_tokenizer_decode_state_finalize(
    iree_tokenizer_decode_state_t* state,
    iree_mutable_string_view_t text_output, iree_host_size_t* out_text_length);

//===----------------------------------------------------------------------===//
// Vocabulary Table Inspection
//===----------------------------------------------------------------------===//

// Read-only view of pre-decoded vocabulary byte tables owned by a tokenizer.
// Valid for the lifetime of the queried iree_tokenizer_t.
typedef struct iree_tokenizer_vocab_table_view_t {
  // True when every token has an exact stateless or byte-accumulated
  // pre-decoded representation (no decode_transform post-normalizer, no
  // raw-byte tokens lacking raw_bitmap, and no conflicting position-sensitive
  // ByteLevel raw path).
  bool exact_predecoded;
  // True when position-0 decoding differs from ordinary decoding
  // (e.g., Metaspace or WordPiece).
  bool position_sensitive;
  // True when ByteFallback or partial ByteLevel tokens use raw byte entries.
  bool needs_byte_accumulator;
  // Vocabulary slot count; offsets has vocab_capacity + 1 entries.
  iree_host_size_t vocab_capacity;
  // Vocabulary handle for attribute queries (NULL when tokenizer is NULL).
  const iree_tokenizer_vocab_t* vocab;
  // Ordinary (position > 0) decoded offsets of length vocab_capacity + 1.
  const uint32_t* offsets;
  // Flat byte storage indexed by offsets[id]..offsets[id + 1].
  const uint8_t* data;
  // Compact raw-byte token bitmap for ByteLevel partial UTF-8 and ByteFallback
  // tokens (matching iree_tokenizer_pre_decoded_t): token |id| is raw iff
  // (uint32_t)id - raw_first_id < raw_id_span and bit (id - raw_first_id) is
  // set in raw_bitmap. NULL / 0 when no raw-byte tokens exist.
  uint32_t raw_first_id;
  uint32_t raw_id_span;
  const uint8_t* raw_bitmap;
} iree_tokenizer_vocab_table_view_t;

// Populates |out_view| with pre-decoded vocabulary byte metadata for
// |tokenizer|. Sets exact_predecoded to false when pre-decoded tables are
// absent, decode_transform alters joined decoder output, raw-byte tokens lack
// raw_bitmap, or position-sensitive first_tokens coexists with ByteLevel raw
// byte accumulation.
void iree_tokenizer_query_vocab_table(
    const iree_tokenizer_t* tokenizer,
    iree_tokenizer_vocab_table_view_t* out_view);

// Returns the position-0 decoded byte slice for |token_id|, or its ordinary
// byte slice if |tokenizer| is not position-sensitive or |token_id| is a
// ByteFallback raw byte token. Returns an empty view when |token_id| is out of
// range, UNUSED, or exact_predecoded is false.
iree_string_view_t iree_tokenizer_vocab_table_first_token_text(
    const iree_tokenizer_t* tokenizer, int32_t token_id);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_TOKENIZER_H_
