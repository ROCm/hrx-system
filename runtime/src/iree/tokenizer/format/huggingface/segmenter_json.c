// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/format/huggingface/segmenter_json.h"

#include <string.h>

#include "iree/base/internal/json.h"
#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/format/huggingface/metaspace_json.h"
#include "iree/tokenizer/format/huggingface/pattern_json.h"
#include "iree/tokenizer/regex/compile.h"
#include "iree/tokenizer/segmenter/character.h"
#include "iree/tokenizer/segmenter/metaspace.h"
#include "iree/tokenizer/segmenter/sequence.h"
#include "iree/tokenizer/segmenter/split.h"
#include "iree/tokenizer/segmenter/whitespace.h"

static iree_status_t iree_tokenizer_parse_pre_tokenizer(
    iree_string_view_t pre_tokenizer_value,
    const iree_tokenizer_huggingface_reader_t* reader,
    iree_tokenizer_huggingface_pre_tokenizer_info_t* info,
    iree_tokenizer_segmenter_t** out_segmenter);

// Takes ownership of a freshly compiled table, including on failure.
static iree_status_t iree_tokenizer_take_split_tables(
    iree_tokenizer_regex_dfa_t dfa, uint8_t* storage,
    iree_tokenizer_regex_split_behavior_t behavior, bool invert,
    iree_allocator_t allocator, iree_tokenizer_segmenter_t** out_segmenter) {
  iree_status_t status = iree_tokenizer_segmenter_split_allocate(
      dfa, storage, behavior, invert, allocator, out_segmenter);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(allocator, storage);
  }
  return status;
}

//===----------------------------------------------------------------------===//
// ByteLevel Pre-Tokenizer
//===----------------------------------------------------------------------===//

// Maximum unescaped regex pattern length for Split pre_tokenizers.
// Real-world patterns (GPT-2, cl100k_base, Llama-3) are all < 256 bytes.
#define IREE_TOKENIZER_SPLIT_MAX_REGEX_LENGTH 1024

// GPT-2 regex pattern for ByteLevel pre_tokenizer with use_regex=true.
// This pattern matches tokens (contractions, words, numbers, punctuation,
// whitespace) and is used with Split in ISOLATED mode.
static const char kGPT2RegexPattern[] =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| "
    "?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";

// Parses a ByteLevel pre_tokenizer and creates a Split segmenter.
// JSON structure:
//   {
//     "type": "ByteLevel",
//     "add_prefix_space": false,   // Reported via info
//     "trim_offsets": true,        // Reported via info
//     "use_regex": true            // If true (default), use GPT-2 regex
//   }
//
// ByteLevel pre_tokenizer does two things:
//   - Regex splitting to find word boundaries (handled by Split segmenter)
//   - Byte→Unicode encoding (handled by BPE model with byte_level_input flag)
//
// When use_regex=false, no segmenter is created (passthrough).
static iree_status_t iree_tokenizer_parse_byte_level_pre_tokenizer(
    iree_string_view_t pre_tokenizer_value, iree_allocator_t allocator,
    iree_tokenizer_huggingface_pre_tokenizer_info_t* info,
    iree_tokenizer_segmenter_t** out_segmenter) {
  *out_segmenter = NULL;

  // Report ByteLevel presence to the orchestrator.
  info->flags |= IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_BYTE_LEVEL;

  // Parse add_prefix_space (required, no serde default in HF).
  bool add_prefix_space = false;
  IREE_RETURN_IF_ERROR(iree_json_lookup_bool(
      pre_tokenizer_value, IREE_SV("add_prefix_space"), &add_prefix_space));
  if (add_prefix_space) {
    info->piece_normalizer = (iree_tokenizer_piece_normalizer_t){
        .replacement = ' ',
        .prepend = IREE_TOKENIZER_PREPEND_ALWAYS,
        .whitespace = IREE_TOKENIZER_WHITESPACE_ONLY_SPACE,
    };
  }

  // Parse trim_offsets (required, no serde default in HF).
  // This flag is passed through to the postprocessor and only affects offset
  // tracking (training). Inference without offset tracking is unaffected.
  bool trim_offsets = false;
  IREE_RETURN_IF_ERROR(iree_json_lookup_bool(
      pre_tokenizer_value, IREE_SV("trim_offsets"), &trim_offsets));
  if (trim_offsets) {
    info->flags |= IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_TRIM_OFFSETS;
  }

  // Parse use_regex (optional, default true).
  bool use_regex = true;
  IREE_RETURN_IF_ERROR(
      iree_json_try_lookup_bool(pre_tokenizer_value, IREE_SV("use_regex"),
                                /*default_value=*/true, &use_regex));

  // If use_regex=false, no segmenter needed (passthrough).
  if (!use_regex) {
    return iree_ok_status();
  }

  // ByteLevel with use_regex=true produces word-level segments via the GPT-2
  // regex, enabling the word cache optimization in the BPE model.
  info->flags |= IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_WORD_LEVEL_SPLIT;

  // Compile the GPT-2 regex pattern to a DFA.
  iree_tokenizer_regex_dfa_t dfa;
  uint8_t* dfa_data = NULL;
  iree_tokenizer_regex_compile_error_t compile_error = {0};
  iree_status_t status = iree_tokenizer_regex_compile_and_load(
      iree_make_cstring_view(kGPT2RegexPattern),
      IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_NONE, allocator, &dfa, &dfa_data,
      &compile_error);
  if (!iree_status_is_ok(status)) {
    return iree_status_annotate_f(
        status, "failed to compile GPT-2 regex pattern at position %zu: %s",
        compile_error.position, compile_error.message);
  }

  return iree_tokenizer_take_split_tables(
      dfa, dfa_data, IREE_TOKENIZER_UTIL_REGEX_SPLIT_ISOLATED,
      /*invert=*/false, allocator, out_segmenter);
}

//===----------------------------------------------------------------------===//
// Split Pre-Tokenizer
//===----------------------------------------------------------------------===//

// Maps a HuggingFace SplitDelimiterBehavior string to our enum.
static iree_status_t iree_tokenizer_parse_split_behavior(
    iree_string_view_t behavior_str,
    iree_tokenizer_regex_split_behavior_t* out_behavior) {
  if (iree_string_view_equal(behavior_str, IREE_SV("Removed"))) {
    *out_behavior = IREE_TOKENIZER_UTIL_REGEX_SPLIT_REMOVED;
  } else if (iree_string_view_equal(behavior_str, IREE_SV("Isolated"))) {
    *out_behavior = IREE_TOKENIZER_UTIL_REGEX_SPLIT_ISOLATED;
  } else if (iree_string_view_equal(behavior_str,
                                    IREE_SV("MergedWithPrevious"))) {
    *out_behavior = IREE_TOKENIZER_UTIL_REGEX_SPLIT_MERGED_WITH_PREVIOUS;
  } else if (iree_string_view_equal(behavior_str, IREE_SV("MergedWithNext"))) {
    *out_behavior = IREE_TOKENIZER_UTIL_REGEX_SPLIT_MERGED_WITH_NEXT;
  } else if (iree_string_view_equal(behavior_str, IREE_SV("Contiguous"))) {
    *out_behavior = IREE_TOKENIZER_UTIL_REGEX_SPLIT_CONTIGUOUS;
  } else {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unknown Split behavior: '%.*s'",
                            (int)behavior_str.size, behavior_str.data);
  }
  return iree_ok_status();
}

// Parses a Split pre_tokenizer and creates a Split segmenter.
// JSON structure:
//   {
//     "type": "Split",
//     "pattern": {"Regex": "..."} or {"String": "..."},
//     "behavior": "Removed"|"Isolated"|"MergedWithPrevious"|...,
//     "invert": true|false
//   }
//
// Behavior and invert are required in 1.0. Schema 2.0 allows both defaults.
static iree_status_t iree_tokenizer_parse_split_pre_tokenizer(
    iree_string_view_t pre_tokenizer_value,
    const iree_tokenizer_huggingface_reader_t* reader,
    iree_tokenizer_segmenter_t** out_segmenter) {
  iree_allocator_t allocator = reader->allocator;
  *out_segmenter = NULL;

  iree_tokenizer_huggingface_pattern_t source;
  IREE_RETURN_IF_ERROR(iree_tokenizer_huggingface_lookup_pattern(
      reader->version, pre_tokenizer_value, &source));

  iree_string_view_t behavior_str;
  bool invert = false;
  if (reader->version == IREE_TOKENIZER_HUGGINGFACE_V1) {
    IREE_RETURN_IF_ERROR(iree_json_lookup_object_value(
        pre_tokenizer_value, IREE_SV("behavior"), &behavior_str));
    IREE_RETURN_IF_ERROR(
        iree_json_lookup_bool(pre_tokenizer_value, IREE_SV("invert"), &invert));
  } else {
    IREE_RETURN_IF_ERROR(iree_json_try_lookup_object_value(
        pre_tokenizer_value, IREE_SV("behavior"), &behavior_str));
    IREE_RETURN_IF_ERROR(iree_json_try_lookup_bool(
        pre_tokenizer_value, IREE_SV("invert"), false, &invert));
  }
  iree_tokenizer_regex_split_behavior_t behavior =
      IREE_TOKENIZER_UTIL_REGEX_SPLIT_ISOLATED;
  if (behavior_str.data) {
    IREE_RETURN_IF_ERROR(
        iree_tokenizer_parse_split_behavior(behavior_str, &behavior));
  }

  char pattern_buffer[IREE_TOKENIZER_SPLIT_MAX_REGEX_LENGTH];
  iree_host_size_t pattern_length = 0;
  IREE_RETURN_IF_ERROR(iree_json_unescape_string(
      source.escaped, sizeof(pattern_buffer), pattern_buffer, &pattern_length));
  iree_string_view_t pattern =
      iree_make_string_view(pattern_buffer, pattern_length);
  if (!source.is_regex) {
    // Canonical Metaspace separates rewriting from cutting at one marker.
    // An equivalent literal Split can reuse the same small segmenter.
    uint32_t marker;
    if (!invert && pattern.size &&
        behavior == IREE_TOKENIZER_UTIL_REGEX_SPLIT_MERGED_WITH_NEXT &&
        iree_unicode_utf8_decode_sequence((const uint8_t*)pattern.data,
                                          pattern.size,
                                          &marker) == pattern.size) {
      return iree_tokenizer_segmenter_metaspace_allocate(
          marker, /*split_enabled=*/true, allocator, out_segmenter);
    }
    return iree_tokenizer_segmenter_split_literal_allocate(
        pattern, behavior, invert, allocator, out_segmenter);
  }

  // Compile the regex pattern to a DFA.
  iree_tokenizer_regex_dfa_t dfa;
  uint8_t* dfa_data = NULL;
  iree_tokenizer_regex_compile_error_t compile_error = {0};
  iree_status_t status = iree_tokenizer_regex_compile_and_load(
      pattern, source.flags, allocator, &dfa, &dfa_data, &compile_error);
  if (!iree_status_is_ok(status)) {
    return iree_status_annotate_f(
        status, "failed to compile Split regex at position %" PRIhsz ": %s",
        compile_error.position, compile_error.message);
  }

  return iree_tokenizer_take_split_tables(dfa, dfa_data, behavior, invert,
                                          allocator, out_segmenter);
}

//===----------------------------------------------------------------------===//
// Punctuation Pre-Tokenizer
//===----------------------------------------------------------------------===//

// Parses a Punctuation pre_tokenizer and creates a Punctuation segmenter.
// JSON structure:
//   {
//     "type": "Punctuation",
//     "behavior": "Isolated"  // Optional, default "Isolated"
//   }
//
// The behavior field uses the same SplitDelimiterBehavior enum as Split:
// "Removed", "Isolated", "MergedWithPrevious", "MergedWithNext", "Contiguous".
static iree_status_t iree_tokenizer_parse_punctuation_pre_tokenizer(
    iree_string_view_t pre_tokenizer_value,
    const iree_tokenizer_huggingface_reader_t* reader,
    iree_tokenizer_segmenter_t** out_segmenter) {
  *out_segmenter = NULL;

  // Parse behavior (optional, default "Isolated").
  iree_tokenizer_regex_split_behavior_t behavior =
      IREE_TOKENIZER_UTIL_REGEX_SPLIT_ISOLATED;
  iree_string_view_t behavior_value = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_json_try_lookup_object_value(
      pre_tokenizer_value, IREE_SV("behavior"), &behavior_value));
  if (behavior_value.data) {
    IREE_RETURN_IF_ERROR(
        iree_tokenizer_parse_split_behavior(behavior_value, &behavior));
  }

  // tokenizers 1.0 uses the same Unicode 16 scanner as BERT for isolated
  // and removed punctuation. Its merge and contiguous modes still use
  // unicode_categories' Unicode 8 assignments.
  const bool uses_unicode_16 =
      reader->version == IREE_TOKENIZER_HUGGINGFACE_V2 &&
      (behavior == IREE_TOKENIZER_UTIL_REGEX_SPLIT_ISOLATED ||
       behavior == IREE_TOKENIZER_UTIL_REGEX_SPLIT_REMOVED);
  return iree_tokenizer_segmenter_punctuation_allocate(
      uses_unicode_16 ? IREE_TOKENIZER_PUNCTUATION_16
                      : IREE_TOKENIZER_PUNCTUATION_8,
      behavior, reader->allocator, out_segmenter);
}

//===----------------------------------------------------------------------===//
// Sequence Pre-Tokenizer
//===----------------------------------------------------------------------===//

// Plan a run of isolated splits before computing the per-stream layout.
// A literal or a different delimiter policy ends the run. Keep each pair
// in the caller's cleanup list until its replacement owns the new tables.
static iree_status_t iree_tokenizer_try_combine_splits(
    iree_tokenizer_segmenter_t** children, iree_host_size_t* child_count,
    iree_allocator_t allocator) {
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i + 1 < *child_count;) {
    const iree_tokenizer_regex_dfa_t*
        patterns[IREE_TOKENIZER_SEGMENTER_SEQUENCE_MAX_DEPTH];
    iree_host_size_t count = 0;
    while (i + count < *child_count) {
      patterns[count] =
          iree_tokenizer_segmenter_split_isolated_dfa(children[i + count]);
      if (!patterns[count]) {
        break;
      }
      ++count;
    }

    iree_host_size_t partner = 0;
    iree_tokenizer_regex_dfa_t dfa;
    uint8_t* storage = NULL;
    status = iree_tokenizer_regex_try_combine_isolated(
        patterns, count, allocator, &partner, &dfa, &storage);
    if (!iree_status_is_ok(status)) {
      break;
    }
    if (!partner) {
      ++i;
      continue;
    }

    iree_tokenizer_segmenter_t* combined = NULL;
    status = iree_tokenizer_take_split_tables(
        dfa, storage, IREE_TOKENIZER_UTIL_REGEX_SPLIT_ISOLATED,
        /*invert=*/false, allocator, &combined);
    if (!iree_status_is_ok(status)) {
      break;
    }
    iree_tokenizer_segmenter_free(children[i]);
    iree_tokenizer_segmenter_free(children[i + partner]);
    children[i + partner] = combined;
    --*child_count;
    memmove(children + i, children + i + 1,
            (*child_count - i) * sizeof(*children));
  }
  return status;
}

// Parses a Sequence pre_tokenizer that chains multiple child pre-tokenizers.
// JSON structure:
//   {
//     "type": "Sequence",
//     "pretokenizers": [
//       {"type": "Split", ...},
//       {"type": "ByteLevel", ...},
//       ...
//     ]
//   }
//
// Children that parse to NULL (e.g., ByteLevel with use_regex=false) are
// skipped. If only one non-NULL child remains, it is returned directly
// without wrapping in a Sequence.
static iree_status_t iree_tokenizer_parse_sequence_pre_tokenizer(
    iree_string_view_t pre_tokenizer_value,
    const iree_tokenizer_huggingface_reader_t* reader,
    iree_tokenizer_huggingface_pre_tokenizer_info_t* info,
    iree_tokenizer_segmenter_t** out_segmenter) {
  iree_allocator_t allocator = reader->allocator;
  *out_segmenter = NULL;

  // Get the pretokenizers array (required).
  iree_string_view_t array_value = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_json_lookup_object_value(
      pre_tokenizer_value, IREE_SV("pretokenizers"), &array_value));

  iree_host_size_t array_length = 0;
  IREE_RETURN_IF_ERROR(iree_json_array_length(array_value, &array_length));

  if (array_length == 0) {
    return iree_ok_status();
  }
  if (array_length > IREE_TOKENIZER_SEGMENTER_SEQUENCE_MAX_DEPTH) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "Sequence pretokenizers array too large (%" PRIhsz " > %d)",
        array_length, IREE_TOKENIZER_SEGMENTER_SEQUENCE_MAX_DEPTH);
  }

  // WhitespaceSplit followed by Metaspace rewrites *words* instead of
  // individual spaces. Once the marker carries those boundaries, applying a
  // second whitespace segmenter would split the rewritten text again.
  bool split_words = false;
  if (reader->version == IREE_TOKENIZER_HUGGINGFACE_V1 && array_length >= 2) {
    iree_string_view_t first, second, type;
    IREE_RETURN_IF_ERROR(iree_json_array_get(array_value, 0, &first));
    IREE_RETURN_IF_ERROR(
        iree_json_try_lookup_object_value(first, IREE_SV("type"), &type));
    if (iree_string_view_equal(type, IREE_SV("WhitespaceSplit"))) {
      IREE_RETURN_IF_ERROR(iree_json_array_get(array_value, 1, &second));
      IREE_RETURN_IF_ERROR(
          iree_json_try_lookup_object_value(second, IREE_SV("type"), &type));
      split_words = iree_string_view_equal(type, IREE_SV("Metaspace"));
    }
  }

  // Parse remaining children recursively. A passthrough child is NULL.
  iree_tokenizer_segmenter_t*
      children[IREE_TOKENIZER_SEGMENTER_SEQUENCE_MAX_DEPTH];
  iree_host_size_t child_count = 0;
  iree_status_t status = iree_ok_status();

  for (iree_host_size_t i = split_words ? 1 : 0;
       i < array_length && iree_status_is_ok(status); ++i) {
    iree_string_view_t element_value = iree_string_view_empty();
    status = iree_json_array_get(array_value, i, &element_value);
    if (!iree_status_is_ok(status)) {
      break;
    }

    iree_tokenizer_segmenter_t* child = NULL;
    status =
        iree_tokenizer_parse_pre_tokenizer(element_value, reader, info, &child);
    if (iree_status_is_ok(status) && split_words && i == 1) {
      // When every word starts with a marker and the segmenter splits on
      // markers, the rewrite itself carries all word boundaries. Otherwise
      // those boundaries must reach the segmenter independently.
      info->piece_normalizer.whitespace =
          child && info->piece_normalizer.prepend ==
                       IREE_TOKENIZER_PREPEND_ALWAYS
              ? IREE_TOKENIZER_WHITESPACE_ANY_UNICODE
              : IREE_TOKENIZER_WHITESPACE_SPLIT;
      info->flags |=
          IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_WORD_LEVEL_SPLIT;
    }
    if (iree_status_is_ok(status) && child) {
      children[child_count++] = child;
    }
  }
  if (iree_status_is_ok(status) && child_count > 1) {
    status =
        iree_tokenizer_try_combine_splits(children, &child_count, allocator);
  }

  // If only one non-NULL child, return it directly (no sequence wrapper).
  if (iree_status_is_ok(status)) {
    if (child_count == 0) {
      return iree_ok_status();
    } else if (child_count == 1) {
      *out_segmenter = children[0];
      return iree_ok_status();
    }
    status = iree_tokenizer_segmenter_sequence_allocate(
        children, child_count, allocator, out_segmenter);
  }

  // On any failure (parsing or allocation), free already-parsed children.
  if (!iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0; i < child_count; ++i) {
      iree_tokenizer_segmenter_free(children[i]);
    }
  }
  return status;
}

//===----------------------------------------------------------------------===//
// Metaspace Pre-Tokenizer
//===----------------------------------------------------------------------===//

// Keep normalization and splitting on the same authored marker. Space
// replacement runs once before segmentation, including when split is false.
static iree_status_t iree_tokenizer_parse_metaspace_pre_tokenizer(
    iree_string_view_t value, iree_allocator_t allocator,
    iree_tokenizer_huggingface_pre_tokenizer_info_t* info,
    iree_tokenizer_segmenter_t** out_segmenter) {
  iree_tokenizer_huggingface_metaspace_t options;
  IREE_RETURN_IF_ERROR(iree_tokenizer_huggingface_parse_metaspace(
      IREE_TOKENIZER_HUGGINGFACE_V1, value, &options));
  if (info->piece_normalizer.whitespace &&
      info->piece_normalizer.replacement != options.replacement) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "cannot combine different Metaspace markers");
  }
  info->piece_normalizer = (iree_tokenizer_piece_normalizer_t){
      .replacement = options.replacement,
      .prepend = options.prepend,
      .whitespace = IREE_TOKENIZER_WHITESPACE_ONLY_SPACE,
  };
  if (!options.split) {
    return iree_ok_status();
  }
  info->flags |= IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_WORD_LEVEL_SPLIT;
  return iree_tokenizer_segmenter_metaspace_allocate(
      options.replacement, options.split, allocator, out_segmenter);
}

//===----------------------------------------------------------------------===//
// Top-Level Segmenter Dispatcher
//===----------------------------------------------------------------------===//

static iree_status_t iree_tokenizer_parse_pre_tokenizer(
    iree_string_view_t pre_tokenizer_value,
    const iree_tokenizer_huggingface_reader_t* reader,
    iree_tokenizer_huggingface_pre_tokenizer_info_t* info,
    iree_tokenizer_segmenter_t** out_segmenter) {
  iree_allocator_t allocator = reader->allocator;
  *out_segmenter = NULL;

  // Handle null pre_tokenizer.
  if (iree_string_view_equal(pre_tokenizer_value, IREE_SV("null"))) {
    return iree_ok_status();
  }

  // Get pre_tokenizer type.
  iree_string_view_t type_value = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_json_lookup_object_value(
      pre_tokenizer_value, IREE_SV("type"), &type_value));

  if (reader->version == IREE_TOKENIZER_HUGGINGFACE_V2 &&
      (iree_string_view_equal(type_value, IREE_SV("ByteLevel")) ||
       iree_string_view_equal(type_value, IREE_SV("Metaspace")))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "%.*s is not a 2.0 pre_tokenizer (use "
                            "model.byte_level or piece_normalizer and Split)",
                            (int)type_value.size, type_value.data);
  }

  // Dispatch based on type.
  if (iree_string_view_equal(type_value, IREE_SV("BertPreTokenizer"))) {
    // BertPreTokenizer produces word-level segments (whitespace + punctuation
    // splitting). No additional JSON fields to parse.
    info->flags |=
        IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_WORD_LEVEL_SPLIT;
    return iree_tokenizer_segmenter_bert_allocate(
        reader->version == IREE_TOKENIZER_HUGGINGFACE_V2
            ? IREE_TOKENIZER_PUNCTUATION_16
            : IREE_TOKENIZER_PUNCTUATION_8,
        allocator, out_segmenter);
  } else if (iree_string_view_equal(type_value, IREE_SV("ByteLevel"))) {
    return iree_tokenizer_parse_byte_level_pre_tokenizer(
        pre_tokenizer_value, allocator, info, out_segmenter);
  } else if (iree_string_view_equal(type_value, IREE_SV("Digits"))) {
    // Digits pre-tokenizer splits on digit boundaries. Produces word-level
    // segments separating digits from non-digits.
    info->flags |=
        IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_WORD_LEVEL_SPLIT;
    bool individual_digits = false;
    IREE_RETURN_IF_ERROR(iree_json_try_lookup_bool(
        pre_tokenizer_value, IREE_SV("individual_digits"),
        /*default_value=*/false, &individual_digits));
    return iree_tokenizer_segmenter_digits_allocate(
        reader->version == IREE_TOKENIZER_HUGGINGFACE_V2
            ? IREE_TOKENIZER_NUMBER_18
            : IREE_TOKENIZER_NUMBER_17,
        individual_digits, allocator, out_segmenter);
  } else if (iree_string_view_equal(type_value, IREE_SV("Metaspace"))) {
    return iree_tokenizer_parse_metaspace_pre_tokenizer(
        pre_tokenizer_value, allocator, info, out_segmenter);
  } else if (iree_string_view_equal(type_value, IREE_SV("Punctuation"))) {
    // Punctuation pre-tokenizer produces word-level segments by isolating
    // punctuation characters.
    info->flags |=
        IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_WORD_LEVEL_SPLIT;
    return iree_tokenizer_parse_punctuation_pre_tokenizer(
        pre_tokenizer_value, reader, out_segmenter);
  } else if (iree_string_view_equal(type_value, IREE_SV("Split"))) {
    // Split pre-tokenizer always produces word-level segments via regex.
    info->flags |=
        IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_WORD_LEVEL_SPLIT;
    return iree_tokenizer_parse_split_pre_tokenizer(pre_tokenizer_value, reader,
                                                    out_segmenter);
  } else if (iree_string_view_equal(type_value, IREE_SV("Sequence"))) {
    return iree_tokenizer_parse_sequence_pre_tokenizer(
        pre_tokenizer_value, reader, info, out_segmenter);
  } else if (iree_string_view_equal(type_value, IREE_SV("Whitespace")) ||
             iree_string_view_equal(type_value, IREE_SV("WhitespaceSplit"))) {
    info->flags |=
        IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_WORD_LEVEL_SPLIT;
    return iree_tokenizer_segmenter_whitespace_allocate(
        /*split_words=*/iree_string_view_equal(type_value,
                                               IREE_SV("Whitespace")),
        allocator, out_segmenter);
  }

  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "pre_tokenizer type not yet supported: '%.*s'",
                          (int)type_value.size, type_value.data);
}

iree_status_t iree_tokenizer_huggingface_parse_segmenter(
    iree_string_view_t pre_tokenizer_value,
    const iree_tokenizer_huggingface_reader_t* reader,
    iree_tokenizer_segmenter_t** out_segmenter,
    iree_tokenizer_huggingface_pre_tokenizer_info_t* out_info) {
  IREE_ASSERT_ARGUMENT(out_segmenter);
  IREE_ASSERT_ARGUMENT(out_info);
  *out_info = (iree_tokenizer_huggingface_pre_tokenizer_info_t){0};
  return iree_tokenizer_parse_pre_tokenizer(pre_tokenizer_value, reader,
                                            out_info, out_segmenter);
}
