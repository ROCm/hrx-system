// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/format/huggingface/tokenizer_json.h"

#include <string.h>

#include "iree/base/internal/json.h"
#include "iree/tokenizer/format/huggingface/added_tokens_json.h"
#include "iree/tokenizer/format/huggingface/decoder_json.h"
#include "iree/tokenizer/format/huggingface/metaspace_json.h"
#include "iree/tokenizer/format/huggingface/model_json.h"
#include "iree/tokenizer/format/huggingface/normalizer_json.h"
#include "iree/tokenizer/format/huggingface/postprocessor_json.h"
#include "iree/tokenizer/format/huggingface/reader.h"
#include "iree/tokenizer/format/huggingface/segmenter_json.h"
#include "iree/tokenizer/normalizer.h"
#include "iree/tokenizer/normalizer/span.h"
#include "iree/tokenizer/special_tokens.h"

//===----------------------------------------------------------------------===//
// tokenizer.json sections
//===----------------------------------------------------------------------===//

enum {
  IREE_TOKENIZER_SECTION_VERSION,
  IREE_TOKENIZER_SECTION_TRUNCATION,
  IREE_TOKENIZER_SECTION_PADDING,
  IREE_TOKENIZER_SECTION_ADDED_TOKENS,
  IREE_TOKENIZER_SECTION_NORMALIZER,
  IREE_TOKENIZER_SECTION_PRE_TOKENIZER,
  IREE_TOKENIZER_SECTION_POST_PROCESSOR,
  IREE_TOKENIZER_SECTION_DECODER,
  IREE_TOKENIZER_SECTION_MODEL,
  IREE_TOKENIZER_SECTION_PIECE_NORMALIZER,
  IREE_TOKENIZER_SECTION_ROLE_TO_TOKEN,
};

// Locate the boundaries of the potentially large model in a single walk.
// Version-dependent validation follows because any key may occur first.
static const iree_tokenizer_huggingface_field_t kSections[] = {
    [IREE_TOKENIZER_SECTION_VERSION] = {IREE_SVL("version"),
                                        IREE_JSON_VALUE_TYPE_STRING, false},
    [IREE_TOKENIZER_SECTION_TRUNCATION] = {IREE_SVL("truncation"),
                                           IREE_JSON_VALUE_TYPE_OBJECT, true},
    [IREE_TOKENIZER_SECTION_PADDING] = {IREE_SVL("padding"),
                                        IREE_JSON_VALUE_TYPE_OBJECT, true},
    [IREE_TOKENIZER_SECTION_ADDED_TOKENS] = {IREE_SVL("added_tokens"),
                                             IREE_JSON_VALUE_TYPE_ARRAY, true},
    [IREE_TOKENIZER_SECTION_NORMALIZER] = {IREE_SVL("normalizer"),
                                           IREE_JSON_VALUE_TYPE_OBJECT, true},
    [IREE_TOKENIZER_SECTION_PRE_TOKENIZER] = {IREE_SVL("pre_tokenizer"),
                                              IREE_JSON_VALUE_TYPE_OBJECT,
                                              true},
    [IREE_TOKENIZER_SECTION_POST_PROCESSOR] = {IREE_SVL("post_processor"),
                                               IREE_JSON_VALUE_TYPE_OBJECT,
                                               true},
    [IREE_TOKENIZER_SECTION_DECODER] = {IREE_SVL("decoder"),
                                        IREE_JSON_VALUE_TYPE_OBJECT, true},
    [IREE_TOKENIZER_SECTION_MODEL] = {IREE_SVL("model"),
                                      IREE_JSON_VALUE_TYPE_OBJECT, false},
    [IREE_TOKENIZER_SECTION_PIECE_NORMALIZER] = {IREE_SVL("piece_normalizer"),
                                                 IREE_JSON_VALUE_TYPE_OBJECT,
                                                 true},
    [IREE_TOKENIZER_SECTION_ROLE_TO_TOKEN] = {IREE_SVL("role_to_token"),
                                              IREE_JSON_VALUE_TYPE_OBJECT,
                                              true},
};

static iree_status_t iree_tokenizer_huggingface_read_document(
    iree_string_view_t json, iree_string_view_t* out_sections,
    iree_tokenizer_huggingface_version_t* out_version) {
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&json));
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_huggingface_read_object(
          json, kSections, IREE_ARRAYSIZE(kSections), out_sections),
      "in tokenizer.json");
  iree_string_view_t version = out_sections[IREE_TOKENIZER_SECTION_VERSION];
  if (iree_string_view_equal(version, IREE_SV("2.0"))) {
    *out_version = IREE_TOKENIZER_HUGGINGFACE_V2;
  } else if (!version.data || iree_string_view_equal(version, IREE_SV("1.0"))) {
    if (out_sections[IREE_TOKENIZER_SECTION_PIECE_NORMALIZER].data ||
        out_sections[IREE_TOKENIZER_SECTION_ROLE_TO_TOKEN].data) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "piece_normalizer and role_to_token require "
                              "tokenizer.json version 2.0");
    }
    *out_version = IREE_TOKENIZER_HUGGINGFACE_V1;
  } else {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "unsupported tokenizer.json version '%.*s' (expected 1.0 or 2.0)",
        (int)version.size, version.data);
  }
  if (!out_sections[IREE_TOKENIZER_SECTION_MODEL].data) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "missing tokenizer.json model");
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Special Tokens Builder
//===----------------------------------------------------------------------===//

// Produces a complete matching pattern in the special-token table's one-byte
// length domain. Scratch state is reused across patterns during cold loading;
// the vocabulary retains the original spelling independently of this pattern.
static iree_status_t iree_tokenizer_huggingface_normalize_added_token(
    const iree_tokenizer_normalizer_t* normalizer, void* state_storage,
    iree_string_view_t content, char* output, iree_host_size_t* out_length) {
  *out_length = 0;
  iree_tokenizer_normalizer_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(iree_tokenizer_normalizer_state_initialize(
      normalizer, state_storage, &state));

  iree_status_t status = iree_ok_status();
  iree_host_size_t length = 0;
  bool finalized = false;
  while (iree_status_is_ok(status) && !finalized) {
    // A fresh output span lets normalizers consume trailing content even when
    // the accumulated pattern is exactly at capacity. One extra byte detects
    // an overflowing result without truncating a matching pattern.
    char chunk[UINT8_MAX + 1];
    iree_mutable_string_view_t chunk_output =
        iree_make_mutable_string_view(chunk, sizeof(chunk));
    iree_host_size_t written = 0;
    if (content.size > 0) {
      iree_host_size_t consumed = 0;
      status = iree_tokenizer_normalizer_state_process(
          state, content, chunk_output, IREE_TOKENIZER_NORMALIZER_FLAG_NONE,
          &consumed, &written);
      // Complete input and space for every codepoint remove both reasons for
      // a streaming normalizer to wait without advancing.
      IREE_ASSERT(!iree_status_is_ok(status) || consumed > 0 || written > 0);
      content = iree_string_view_substr(content, consumed, IREE_HOST_SIZE_MAX);
    } else {
      status = iree_tokenizer_normalizer_state_finalize(state, chunk_output,
                                                        &written);
      finalized = !iree_tokenizer_normalizer_state_has_pending(state);
    }
    if (iree_status_is_ok(status)) {
      if (written > UINT8_MAX - length) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "normalized added token exceeds maximum length of 255 bytes");
      } else {
        memcpy(output + length, chunk, written);
        length += written;
      }
    }
  }

  iree_tokenizer_normalizer_state_deinitialize(state);
  if (iree_status_is_ok(status)) {
    *out_length = length;
  }
  return status;
}

// Builds special_tokens collections from added_tokens.
//
// All added tokens match before segmentation. The special flag controls
// vocabulary attributes and decode filtering, not eligibility for matching.
// This includes raw non-special markers such as Qwen's <think> and normalized
// multi-space tokens such as GPT-NeoX's "  ".
//
// Tokens are split by their normalized flag:
//   - out_special_tokens: normalized=false, matched in raw input before
//     normalization runs (e.g., <|endoftext|>)
//   - out_special_tokens_post_norm: normalized=true, matched after
//     normalization transforms the input but before segmentation.
static iree_status_t iree_tokenizer_huggingface_build_special_tokens(
    const iree_tokenizer_huggingface_added_tokens_t* added_tokens,
    const iree_tokenizer_normalizer_t* normalizer, iree_allocator_t allocator,
    iree_tokenizer_special_tokens_t* out_special_tokens,
    iree_tokenizer_special_tokens_t* out_special_tokens_post_norm) {
  IREE_TRACE_ZONE_BEGIN(z0);

  // Initialize outputs to empty state.
  iree_tokenizer_special_tokens_initialize(out_special_tokens);
  iree_tokenizer_special_tokens_initialize(out_special_tokens_post_norm);

  // Early exit if nothing to process.
  if (added_tokens->count == 0) {
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }

  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, added_tokens->count);

  // Build two separate collections: pre-normalization and post-normalization.
  iree_tokenizer_special_tokens_builder_t builder_pre_norm;
  iree_tokenizer_special_tokens_builder_t builder_post_norm;
  iree_tokenizer_special_tokens_builder_initialize(allocator,
                                                   &builder_pre_norm);
  iree_tokenizer_special_tokens_builder_initialize(allocator,
                                                   &builder_post_norm);

  void* normalizer_storage = NULL;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < added_tokens->count && iree_status_is_ok(status); ++i) {
    const iree_tokenizer_huggingface_added_token_t* token =
        iree_tokenizer_huggingface_added_tokens_get(added_tokens, i);
    bool is_normalized = iree_any_bit_set(
        token->flags, IREE_TOKENIZER_HUGGINGFACE_ADDED_TOKEN_FLAG_NORMALIZED);
    iree_string_view_t content =
        iree_tokenizer_huggingface_added_token_content(added_tokens, token);

    char normalized_content[UINT8_MAX];
    if (is_normalized && normalizer) {
      if (!normalizer_storage) {
        status = iree_allocator_malloc(
            allocator, iree_tokenizer_normalizer_state_size(normalizer),
            &normalizer_storage);
      }
      if (iree_status_is_ok(status)) {
        iree_host_size_t normalized_length = 0;
        status = iree_tokenizer_huggingface_normalize_added_token(
            normalizer, normalizer_storage, content, normalized_content,
            &normalized_length);
        content = iree_make_string_view(normalized_content, normalized_length);
      }
    }

    // Convert HuggingFace flags to special_tokens flags.
    iree_tokenizer_special_token_flags_t special_flags =
        IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE;
    if (iree_any_bit_set(token->flags,
                         IREE_TOKENIZER_HUGGINGFACE_ADDED_TOKEN_FLAG_LSTRIP)) {
      special_flags |= IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_LSTRIP;
    }
    if (iree_any_bit_set(token->flags,
                         IREE_TOKENIZER_HUGGINGFACE_ADDED_TOKEN_FLAG_RSTRIP)) {
      special_flags |= IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_RSTRIP;
    }
    if (iree_any_bit_set(
            token->flags,
            IREE_TOKENIZER_HUGGINGFACE_ADDED_TOKEN_FLAG_SINGLE_WORD)) {
      special_flags |= IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_SINGLE_WORD;
    }

    iree_tokenizer_special_tokens_builder_t* builder =
        is_normalized ? &builder_post_norm : &builder_pre_norm;
    // Normalization can erase the entire spelling. Such an entry still belongs
    // to the vocabulary but cannot consume or match any input.
    if (iree_status_is_ok(status) && content.size > 0) {
      status = iree_tokenizer_special_tokens_builder_add(
          builder, content, token->id, special_flags);
    }
  }

  // Build both collections (builders are cleaned up after).
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_special_tokens_builder_build(
        &builder_pre_norm, allocator, out_special_tokens);
  }
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_special_tokens_builder_build(
        &builder_post_norm, allocator, out_special_tokens_post_norm);
  }

  if (!iree_status_is_ok(status)) {
    iree_tokenizer_special_tokens_deinitialize(out_special_tokens);
    iree_tokenizer_special_tokens_deinitialize(out_special_tokens_post_norm);
  }

  iree_allocator_free(allocator, normalizer_storage);
  iree_tokenizer_special_tokens_builder_deinitialize(&builder_pre_norm);
  iree_tokenizer_special_tokens_builder_deinitialize(&builder_post_norm);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

//===----------------------------------------------------------------------===//
// Public API
//===----------------------------------------------------------------------===//

iree_status_t iree_tokenizer_parse_huggingface_json(
    iree_string_view_t json, iree_tokenizer_builder_t* builder) {
  IREE_ASSERT_ARGUMENT(builder);
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_string_view_t sections[IREE_ARRAYSIZE(kSections)];
  iree_tokenizer_huggingface_version_t version;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_tokenizer_huggingface_read_document(json, sections, &version));
  const iree_tokenizer_huggingface_reader_t reader = {
      .allocator = builder->allocator,
      .version = version,
      .role_to_token = sections[IREE_TOKENIZER_SECTION_ROLE_TO_TOKEN],
  };
  iree_status_t status = iree_ok_status();

  // Other components depend on added tokens regardless of declaration order.
  iree_allocator_t allocator = builder->allocator;
  iree_tokenizer_huggingface_added_tokens_t added_tokens = {0};
  if (iree_status_is_ok(status) &&
      sections[IREE_TOKENIZER_SECTION_ADDED_TOKENS].size) {
    status = iree_tokenizer_huggingface_parse_added_tokens(
        sections[IREE_TOKENIZER_SECTION_ADDED_TOKENS], &reader, &added_tokens);
  }

  // Parse pre_tokenizer section → segmenter + format-level flags (optional).
  iree_tokenizer_segmenter_t* segmenter = NULL;
  iree_tokenizer_huggingface_pre_tokenizer_info_t pre_tokenizer = {0};
  if (iree_status_is_ok(status) &&
      sections[IREE_TOKENIZER_SECTION_PRE_TOKENIZER].size) {
    status = iree_tokenizer_huggingface_parse_segmenter(
        sections[IREE_TOKENIZER_SECTION_PRE_TOKENIZER], &reader, &segmenter,
        &pre_tokenizer);
  }
  if (iree_status_is_ok(status) && segmenter) {
    iree_tokenizer_builder_set_segmenter(builder, segmenter);
  }

  if (iree_status_is_ok(status)) {
    if (sections[IREE_TOKENIZER_SECTION_PIECE_NORMALIZER].size) {
      status = iree_tokenizer_huggingface_parse_piece_normalizer(
          sections[IREE_TOKENIZER_SECTION_PIECE_NORMALIZER],
          &builder->piece_normalizer);
    } else {
      builder->piece_normalizer = pre_tokenizer.piece_normalizer;
    }
  }

  // Parse decoder section (optional).
  iree_tokenizer_decoder_t* decoder = NULL;
  iree_tokenizer_normalizer_t* decode_transform = NULL;
  if (iree_status_is_ok(status)) {
    iree_string_view_t value = sections[IREE_TOKENIZER_SECTION_DECODER];
    status = iree_tokenizer_huggingface_parse_decoder(
        value.size ? value : IREE_SV("null"), &reader, &decoder,
        &decode_transform);
  }
  if (iree_status_is_ok(status) && decoder) {
    iree_tokenizer_builder_set_decoder(builder, decoder);
    iree_tokenizer_builder_set_decode_transform(builder, decode_transform);
  }

  if (iree_status_is_ok(status) &&
      sections[IREE_TOKENIZER_SECTION_POST_PROCESSOR].size) {
    iree_tokenizer_postprocessor_t postprocessor = {0};
    status = iree_tokenizer_huggingface_parse_postprocessor(
        version, sections[IREE_TOKENIZER_SECTION_POST_PROCESSOR],
        &postprocessor);
    if (iree_status_is_ok(status)) {
      iree_tokenizer_builder_set_postprocessor(builder, postprocessor);
    }
  }

  // Parse model section (returns both model and vocab).
  iree_tokenizer_model_t* parsed_model = NULL;
  iree_tokenizer_vocab_t* parsed_vocab = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_huggingface_parse_model(
        sections[IREE_TOKENIZER_SECTION_MODEL], &added_tokens,
        pre_tokenizer.flags, &reader, &parsed_model, &parsed_vocab);
  }
  if (iree_status_is_ok(status) && parsed_model) {
    iree_tokenizer_builder_set_model(builder, parsed_model);
  }
  if (iree_status_is_ok(status) && parsed_vocab) {
    iree_tokenizer_builder_set_vocab(builder, parsed_vocab);
  }

  // The vocabulary builder has released its staging arrays. Large
  // normalization tables and added-token matchers can now reuse that memory.
  iree_tokenizer_normalizer_t* normalizer = NULL;
  if (iree_status_is_ok(status) &&
      sections[IREE_TOKENIZER_SECTION_NORMALIZER].size) {
    status = iree_tokenizer_huggingface_parse_normalizer(
        sections[IREE_TOKENIZER_SECTION_NORMALIZER], &reader, &normalizer);
  }

  // All added tokens are routed by normalized flag: pre-norm (normalized=false)
  // are matched before the normalizer, post-norm (normalized=true) are matched
  // after normalization but before segmentation.
  if (iree_status_is_ok(status) && added_tokens.count > 0) {
    iree_tokenizer_special_tokens_t special_tokens;
    iree_tokenizer_special_tokens_t special_tokens_post_norm;
    status = iree_tokenizer_huggingface_build_special_tokens(
        &added_tokens, normalizer, allocator, &special_tokens,
        &special_tokens_post_norm);
    special_tokens.policy = special_tokens_post_norm.policy =
        version == IREE_TOKENIZER_HUGGINGFACE_V2
            ? IREE_TOKENIZER_SPECIAL_TOKEN_POLICY_HUGGINGFACE_V2
            : IREE_TOKENIZER_SPECIAL_TOKEN_POLICY_HUGGINGFACE_V1;
    if (iree_status_is_ok(status) &&
        !iree_tokenizer_special_tokens_is_empty(&special_tokens)) {
      iree_tokenizer_builder_set_special_tokens(builder, &special_tokens);
    }
    if (iree_status_is_ok(status) &&
        !iree_tokenizer_special_tokens_is_empty(&special_tokens_post_norm)) {
      iree_tokenizer_builder_set_special_tokens_post_norm(
          builder, &special_tokens_post_norm);
    }
  }

  // Both the model and the matchers now own their spelling bytes.
  iree_tokenizer_huggingface_added_tokens_free(&added_tokens);

  // Raw added tokens delimit independent invocations of the declared
  // normalizer. Normalized added tokens delimit pieces within each span.
  if (iree_status_is_ok(status) && normalizer) {
    iree_tokenizer_normalizer_t* span = NULL;
    status =
        iree_tokenizer_normalizer_span_allocate(normalizer, allocator, &span);
    if (iree_status_is_ok(status)) {
      iree_tokenizer_builder_set_normalizer(builder, span);
      normalizer = NULL;  // Owned by the span.
    }
  }
  iree_tokenizer_normalizer_free(normalizer);

  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t iree_tokenizer_from_huggingface_json(
    iree_string_view_t json, iree_allocator_t allocator,
    iree_tokenizer_t** out_tokenizer) {
  IREE_ASSERT_ARGUMENT(out_tokenizer);
  *out_tokenizer = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  // Initialize builder (must be deinitialized on all paths).
  iree_tokenizer_builder_t builder;
  iree_tokenizer_builder_initialize(allocator, &builder);

  // Parse JSON into builder, then build tokenizer.
  iree_status_t status = iree_tokenizer_parse_huggingface_json(json, &builder);
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_builder_build(&builder, out_tokenizer);
  }

  iree_tokenizer_builder_deinitialize(&builder);
  IREE_TRACE_ZONE_END(z0);
  return status;
}
