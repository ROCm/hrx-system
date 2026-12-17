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
#include "iree/tokenizer/format/huggingface/model_json.h"
#include "iree/tokenizer/format/huggingface/normalizer_json.h"
#include "iree/tokenizer/format/huggingface/postprocessor_json.h"
#include "iree/tokenizer/format/huggingface/segmenter_json.h"
#include "iree/tokenizer/normalizer.h"
#include "iree/tokenizer/normalizer/prepend.h"
#include "iree/tokenizer/normalizer/regex_replace.h"
#include "iree/tokenizer/normalizer/replace.h"
#include "iree/tokenizer/normalizer/sequence.h"
#include "iree/tokenizer/normalizer/span.h"
#include "iree/tokenizer/normalizer/strip.h"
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
};

static const iree_string_view_t kSectionNames[] = {
    [IREE_TOKENIZER_SECTION_VERSION] = IREE_SVL("version"),
    [IREE_TOKENIZER_SECTION_TRUNCATION] = IREE_SVL("truncation"),
    [IREE_TOKENIZER_SECTION_PADDING] = IREE_SVL("padding"),
    [IREE_TOKENIZER_SECTION_ADDED_TOKENS] = IREE_SVL("added_tokens"),
    [IREE_TOKENIZER_SECTION_NORMALIZER] = IREE_SVL("normalizer"),
    [IREE_TOKENIZER_SECTION_PRE_TOKENIZER] = IREE_SVL("pre_tokenizer"),
    [IREE_TOKENIZER_SECTION_POST_PROCESSOR] = IREE_SVL("post_processor"),
    [IREE_TOKENIZER_SECTION_DECODER] = IREE_SVL("decoder"),
    [IREE_TOKENIZER_SECTION_MODEL] = IREE_SVL("model"),
};

// Borrow each section in a single walk. In particular, the potentially large
// vocabulary is traversed only once to find the boundaries of the sections.
static iree_status_t iree_tokenizer_huggingface_read_section(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  iree_string_view_t* sections = user_data;
  iree_host_size_t index = 0;
  while (index < IREE_ARRAYSIZE(kSectionNames) &&
         !iree_string_view_equal(key, kSectionNames[index])) {
    ++index;
  }
  if (index == IREE_ARRAYSIZE(kSectionNames) || sections[index].data) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT, "%s tokenizer.json section '%.*s'",
        index == IREE_ARRAYSIZE(kSectionNames) ? "unknown" : "duplicate",
        (int)key.size, key.data);
  }

  if (index == IREE_TOKENIZER_SECTION_VERSION) {
    if (type != IREE_JSON_VALUE_TYPE_STRING ||
        !iree_string_view_equal(value, IREE_SV("1.0"))) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "tokenizer.json version must be the string '1.0'");
    }
  } else if (type == IREE_JSON_VALUE_TYPE_NULL &&
             index != IREE_TOKENIZER_SECTION_MODEL) {
    // A null section has no contents. Retain its address to detect duplicates.
    value.size = 0;
  } else if (index == IREE_TOKENIZER_SECTION_ADDED_TOKENS) {
    if (type != IREE_JSON_VALUE_TYPE_ARRAY) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "added_tokens must be an array or null");
    }
  } else if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT, "%.*s must be an object%s", (int)key.size,
        key.data, index == IREE_TOKENIZER_SECTION_MODEL ? "" : " or null");
  }

  sections[index] = value;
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

  iree_string_view_t sections[IREE_ARRAYSIZE(kSectionNames)] = {0};
  iree_status_t status = iree_json_consume_insignificant(&json);
  if (iree_status_is_ok(status)) {
    status = iree_json_enumerate_object_typed(
        json, iree_tokenizer_huggingface_read_section, sections);
  }
  if (iree_status_is_ok(status) &&
      !sections[IREE_TOKENIZER_SECTION_MODEL].data) {
    status =
        iree_make_status(IREE_STATUS_NOT_FOUND, "missing tokenizer.json model");
  }

  // Other components depend on added tokens regardless of declaration order.
  iree_allocator_t allocator = builder->allocator;
  iree_tokenizer_huggingface_added_tokens_t added_tokens = {0};
  if (iree_status_is_ok(status) &&
      sections[IREE_TOKENIZER_SECTION_ADDED_TOKENS].size) {
    status = iree_tokenizer_huggingface_parse_added_tokens(
        sections[IREE_TOKENIZER_SECTION_ADDED_TOKENS], allocator,
        &added_tokens);
  }

  iree_tokenizer_normalizer_t* normalizer = NULL;
  if (iree_status_is_ok(status) &&
      sections[IREE_TOKENIZER_SECTION_NORMALIZER].size) {
    status = iree_tokenizer_huggingface_parse_normalizer(
        sections[IREE_TOKENIZER_SECTION_NORMALIZER], allocator, &normalizer);
  }

  // Build special_tokens collections from added_tokens.
  // All added tokens are routed by normalized flag: pre-norm (normalized=false)
  // are matched before the normalizer, post-norm (normalized=true) are matched
  // after normalization but before segmentation.
  if (iree_status_is_ok(status) && added_tokens.count > 0) {
    iree_tokenizer_special_tokens_t special_tokens;
    iree_tokenizer_special_tokens_t special_tokens_post_norm;
    status = iree_tokenizer_huggingface_build_special_tokens(
        &added_tokens, normalizer, allocator, &special_tokens,
        &special_tokens_post_norm);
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

  // Raw added tokens delimit independent invocations of the declared
  // normalizer. Preserve that lifetime before composing pre-tokenizer
  // transforms, whose prefix policy can span the entire original input.
  if (iree_status_is_ok(status) && normalizer) {
    iree_tokenizer_normalizer_t* span = NULL;
    status =
        iree_tokenizer_normalizer_span_allocate(normalizer, allocator, &span);
    if (iree_status_is_ok(status)) {
      normalizer = span;
    }
  }

  // Parse pre_tokenizer section → segmenter + format-level flags (optional).
  iree_tokenizer_segmenter_t* segmenter = NULL;
  iree_tokenizer_huggingface_pre_tokenizer_flags_t pre_tokenizer_flags =
      IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE;
  if (iree_status_is_ok(status) &&
      sections[IREE_TOKENIZER_SECTION_PRE_TOKENIZER].size) {
    status = iree_tokenizer_huggingface_parse_segmenter(
        sections[IREE_TOKENIZER_SECTION_PRE_TOKENIZER], allocator, &segmenter,
        &pre_tokenizer_flags);
  }
  if (iree_status_is_ok(status) && segmenter) {
    iree_tokenizer_builder_set_segmenter(builder, segmenter);
  }

  // Synthesize normalizers from Metaspace pre_tokenizer flags.
  // Chain order: [existing_normalizer, strip_right, replace, prepend].
  // U+2581 LOWER ONE EIGHTH BLOCK = 0xE2 0x96 0x81 in UTF-8.
  static const char kMetaspaceReplacement[] = "\xE2\x96\x81";

  // When WhitespaceSplit and Metaspace are both present, strip trailing
  // whitespace BEFORE the space→▁ replacement. This matches HuggingFace's
  // behavior where WhitespaceSplit discards trailing whitespace before
  // Metaspace runs. Without this, trailing spaces become trailing ▁ segments
  // that produce spurious tokens.
  if (iree_status_is_ok(status) &&
      iree_all_bits_set(
          pre_tokenizer_flags,
          IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_HAS_WHITESPACE_SPLIT |
              IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_METASPACE_REPLACE)) {
    iree_tokenizer_normalizer_t* strip_normalizer = NULL;
    status = iree_tokenizer_normalizer_strip_allocate(
        /*strip_left=*/false, /*strip_right=*/true, allocator,
        &strip_normalizer);
    if (iree_status_is_ok(status)) {
      if (normalizer) {
        iree_tokenizer_normalizer_t* children[2] = {normalizer,
                                                    strip_normalizer};
        iree_tokenizer_normalizer_t* sequence = NULL;
        status = iree_tokenizer_normalizer_sequence_allocate(
            children, 2, allocator, &sequence);
        if (iree_status_is_ok(status)) {
          normalizer = sequence;
        } else {
          iree_tokenizer_normalizer_free(strip_normalizer);
        }
      } else {
        normalizer = strip_normalizer;
      }
    }
  }

  // Synthesize a replace normalizer for space→▁ substitution. The Metaspace
  // pre_tokenizer requires all 0x20 bytes to be replaced with the replacement
  // character so that the vocabulary can distinguish word boundaries.
  //
  // When WhitespaceSplit is also present, consecutive whitespace must collapse
  // to a single ▁. HuggingFace's Sequence[WhitespaceSplit, Metaspace] works by:
  //   1. WhitespaceSplit removes whitespace, producing ["word1", "word2"]
  //   2. Metaspace adds ▁ prefix per segment: ["▁word1", "▁word2"]
  // Our architecture runs normalizers before segmenters, so we collapse during
  // replacement: "  multiple   spaces" → "▁multiple▁spaces" (not
  // "▁▁multiple▁▁▁spaces").
  if (iree_status_is_ok(status) &&
      iree_any_bit_set(
          pre_tokenizer_flags,
          IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_METASPACE_REPLACE)) {
    iree_tokenizer_normalizer_t* replace_normalizer = NULL;
    if (iree_any_bit_set(
            pre_tokenizer_flags,
            IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_HAS_WHITESPACE_SPLIT)) {
      // Collapse consecutive whitespace to single ▁ (regex: "\s+" → "▁").
      // WhitespaceSplit treats all Unicode whitespace as word boundaries, so
      // spaces, tabs, and newlines all become ▁ prefix on the following word.
      status = iree_tokenizer_normalizer_regex_replace_allocate(
          IREE_SV("\\s+"), iree_make_string_view(kMetaspaceReplacement, 3),
          allocator, &replace_normalizer);
    } else {
      // Simple 1:1 replacement (each space becomes ▁).
      status = iree_tokenizer_normalizer_replace_allocate(
          IREE_SV(" "), iree_make_string_view(kMetaspaceReplacement, 3),
          allocator, &replace_normalizer);
    }
    if (iree_status_is_ok(status)) {
      if (normalizer) {
        iree_tokenizer_normalizer_t* children[2] = {normalizer,
                                                    replace_normalizer};
        iree_tokenizer_normalizer_t* sequence = NULL;
        status = iree_tokenizer_normalizer_sequence_allocate(
            children, 2, allocator, &sequence);
        if (iree_status_is_ok(status)) {
          normalizer = sequence;
        } else {
          iree_tokenizer_normalizer_free(replace_normalizer);
        }
      } else {
        normalizer = replace_normalizer;
      }
    }
  }

  // Synthesize a prepend normalizer when the Metaspace pre_tokenizer has
  // prepend_scheme="first" or "always". The prepend emits the replacement
  // character (▁) before the first byte of input, which is required for
  // SentencePiece-style vocabularies where word-initial tokens include the
  // metaspace marker.
  if (iree_status_is_ok(status) &&
      iree_any_bit_set(
          pre_tokenizer_flags,
          IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_METASPACE_PREPEND)) {
    iree_tokenizer_normalizer_t* prepend_normalizer = NULL;
    status = iree_tokenizer_normalizer_prepend_allocate(
        iree_make_string_view(kMetaspaceReplacement, 3),
        /*skip_if_prefix_matches=*/true, allocator, &prepend_normalizer);
    if (iree_status_is_ok(status)) {
      if (normalizer) {
        iree_tokenizer_normalizer_t* children[2] = {normalizer,
                                                    prepend_normalizer};
        iree_tokenizer_normalizer_t* sequence = NULL;
        status = iree_tokenizer_normalizer_sequence_allocate(
            children, 2, allocator, &sequence);
        if (iree_status_is_ok(status)) {
          normalizer = sequence;
        } else {
          iree_tokenizer_normalizer_free(prepend_normalizer);
        }
      } else {
        normalizer = prepend_normalizer;
      }
    }
  }

  // Synthesize a prepend normalizer when the ByteLevel pre_tokenizer has
  // add_prefix_space=true. The prepend emits a space before the first byte of
  // input, ensuring the first token gets a leading space marker in GPT-2/Llama
  // style vocabularies.
  if (iree_status_is_ok(status) &&
      iree_any_bit_set(
          pre_tokenizer_flags,
          IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_ADD_PREFIX_SPACE)) {
    iree_tokenizer_normalizer_t* prepend_normalizer = NULL;
    status = iree_tokenizer_normalizer_prepend_allocate(
        IREE_SV(" "), /*skip_if_prefix_matches=*/true, allocator,
        &prepend_normalizer);
    if (iree_status_is_ok(status)) {
      if (normalizer) {
        iree_tokenizer_normalizer_t* children[2] = {normalizer,
                                                    prepend_normalizer};
        iree_tokenizer_normalizer_t* sequence = NULL;
        status = iree_tokenizer_normalizer_sequence_allocate(
            children, 2, allocator, &sequence);
        if (iree_status_is_ok(status)) {
          normalizer = sequence;
        } else {
          iree_tokenizer_normalizer_free(prepend_normalizer);
        }
      } else {
        normalizer = prepend_normalizer;
      }
    }
  }

  if (iree_status_is_ok(status) && normalizer) {
    iree_tokenizer_builder_set_normalizer(builder, normalizer);
  } else if (normalizer) {
    iree_tokenizer_normalizer_free(normalizer);
    normalizer = NULL;
  }

  // Parse decoder section (optional).
  iree_tokenizer_decoder_t* decoder = NULL;
  iree_tokenizer_normalizer_t* decode_transform = NULL;
  if (iree_status_is_ok(status)) {
    iree_string_view_t value = sections[IREE_TOKENIZER_SECTION_DECODER];
    status = iree_tokenizer_huggingface_parse_decoder(
        value.size ? value : IREE_SV("null"), allocator, &decoder,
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
        sections[IREE_TOKENIZER_SECTION_POST_PROCESSOR], &postprocessor);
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
        pre_tokenizer_flags, allocator, &parsed_model, &parsed_vocab);
  }
  if (iree_status_is_ok(status) && parsed_model) {
    iree_tokenizer_builder_set_model(builder, parsed_model);
  }
  if (iree_status_is_ok(status) && parsed_vocab) {
    iree_tokenizer_builder_set_vocab(builder, parsed_vocab);
  }

  // Free added_tokens now that all section parsers have extracted what they
  // need. Each component stores its own copy of relevant data.
  iree_tokenizer_huggingface_added_tokens_free(&added_tokens);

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
