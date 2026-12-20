// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/format/huggingface/model_json.h"

#include <float.h>
#include <math.h>

#include "iree/base/internal/json.h"
#include "iree/tokenizer/byte_level_alphabet.h"
#include "iree/tokenizer/model/bpe.h"
#include "iree/tokenizer/model/unigram.h"
#include "iree/tokenizer/model/word_level.h"
#include "iree/tokenizer/model/wordpiece.h"
#include "iree/tokenizer/vocab/vocab_builder.h"

//===----------------------------------------------------------------------===//
// Internal Constants and Helpers
//===----------------------------------------------------------------------===//

// Model type for internal dispatch. Auto-detected from JSON.
typedef enum iree_tokenizer_model_type_e {
  IREE_TOKENIZER_MODEL_TYPE_UNKNOWN = 0,
  IREE_TOKENIZER_MODEL_TYPE_BPE,
  IREE_TOKENIZER_MODEL_TYPE_WORD_LEVEL,
  IREE_TOKENIZER_MODEL_TYPE_WORDPIECE,
  IREE_TOKENIZER_MODEL_TYPE_UNIGRAM,
} iree_tokenizer_model_type_t;

// Matches a named model field and rejects ambiguous duplicate declarations,
// including fields whose first value was null.
static iree_status_t iree_tokenizer_model_json_field_index(
    const char* model_name, iree_string_view_t key,
    const iree_string_view_t* names, iree_host_size_t count, bool* seen,
    iree_host_size_t* out_index) {
  iree_host_size_t i = 0;
  while (i < count && !iree_string_view_equal(key, names[i])) {
    ++i;
  }
  if (i == count || seen[i]) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "%s %s field '%.*s'",
                            i == count ? "unknown" : "duplicate", model_name,
                            (int)key.size, key.data);
  }
  seen[i] = true;
  *out_index = i;
  return iree_ok_status();
}

// Borrows unescaped source strings directly and reuses scratch for escaped
// spellings. The result remains valid until the next call using this scratch.
static iree_status_t iree_tokenizer_model_json_unescape(
    iree_string_view_t input, iree_string_builder_t* scratch,
    iree_string_view_t* out_unescaped) {
  *out_unescaped = iree_string_view_empty();
  if (iree_string_view_find_char(input, '\\', 0) == IREE_STRING_VIEW_NPOS) {
    *out_unescaped = input;
    return iree_ok_status();
  }
  char* buffer = NULL;
  iree_host_size_t buffer_capacity = 0;
  IREE_RETURN_IF_ERROR(iree_string_builder_reserve_for_append(
      scratch, input.size, &buffer, &buffer_capacity));
  iree_host_size_t unescaped_length = 0;
  IREE_RETURN_IF_ERROR(iree_json_unescape_string(input, buffer_capacity, buffer,
                                                 &unescaped_length));
  *out_unescaped = iree_make_string_view(buffer, unescaped_length);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Shared Parsing Helpers
//===----------------------------------------------------------------------===//

// Shared vocabulary and merge list visitor state.
typedef struct iree_tokenizer_vocab_parse_context_t {
  // Borrowed destination for vocabulary entries and resolved merges.
  iree_tokenizer_vocab_builder_t* builder;
  // Borrowed reusable spelling storage owned by the model parser.
  iree_string_builder_t* scratch;
  // True when enumerating triples in an explicit BPE rank list.
  bool ranked_merges;
  // Space-separated rules are a 1.0 spelling of unranked merges only.
  bool string_merges;
  // Callback failure retained because JSON treats CANCELLED as early success.
  iree_status_t status;
} iree_tokenizer_vocab_parse_context_t;

// Visitor callback for parsing vocab object entries.
static iree_status_t iree_tokenizer_vocab_entry_visitor(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected an integer token ID for '%.*s'",
                            (int)key.size, key.data);
  }
  iree_tokenizer_vocab_parse_context_t* context =
      (iree_tokenizer_vocab_parse_context_t*)user_data;

  // Unescape the key (token text).
  iree_string_view_t token_text = iree_string_view_empty();
  iree_status_t status =
      iree_tokenizer_model_json_unescape(key, context->scratch, &token_text);

  // Parse the value (token ID).
  int64_t token_id_raw = 0;
  if (iree_status_is_ok(status)) {
    status = iree_json_parse_int64(value, &token_id_raw);
    if (!iree_status_is_ok(status)) {
      status = iree_status_annotate_f(status, "invalid token ID for '%.*s'",
                                      (int)token_text.size, token_text.data);
    }
  }

  // Validate ID range.
  if (iree_status_is_ok(status)) {
    if (token_id_raw < 0 || token_id_raw > INT32_MAX) {
      status = iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "token ID %" PRId64 " for '%.*s' out of valid range [0, %" PRId32 "]",
          token_id_raw, (int)token_text.size, token_text.data, INT32_MAX);
    }
  }

  // Add token to builder.
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_vocab_builder_add_token_with_id(
        context->builder, (int32_t)token_id_raw, token_text, 0.0f,
        IREE_TOKENIZER_TOKEN_ATTR_NONE);
  }

  context->status = status;
  return iree_status_is_ok(context->status)
             ? iree_ok_status()
             : iree_status_from_code(IREE_STATUS_CANCELLED);
}

// Parses vocab object into a vocab builder.
static iree_status_t iree_tokenizer_parse_vocab_object(
    iree_string_view_t vocab_json, iree_tokenizer_vocab_builder_t* builder,
    iree_string_builder_t* scratch) {
  iree_tokenizer_vocab_parse_context_t context = {
      .builder = builder,
      .scratch = scratch,
  };
  iree_status_t status = iree_json_enumerate_object_typed(
      vocab_json, iree_tokenizer_vocab_entry_visitor, &context);
  return iree_status_join(context.status, status);
}

// Apply attributes to base model IDs and append supplemental entries to the
// same vocabulary for decoding. The builder remembers which IDs it appended.
static iree_status_t iree_tokenizer_apply_added_tokens(
    iree_tokenizer_vocab_builder_t* builder,
    const iree_tokenizer_huggingface_added_tokens_t* added_tokens) {
  if (!added_tokens) {
    return iree_ok_status();
  }
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < added_tokens->count && iree_status_is_ok(status); ++i) {
    const iree_tokenizer_huggingface_added_token_t* token =
        &added_tokens->tokens[i];
    iree_tokenizer_token_attr_t attrs =
        iree_any_bit_set(token->flags,
                         IREE_TOKENIZER_HUGGINGFACE_ADDED_TOKEN_FLAG_SPECIAL)
            ? IREE_TOKENIZER_TOKEN_ATTR_SPECIAL
            : IREE_TOKENIZER_TOKEN_ATTR_NONE;
    if (iree_any_bit_set(token->flags,
                         IREE_TOKENIZER_HUGGINGFACE_ADDED_TOKEN_FLAG_CONTROL)) {
      attrs |= IREE_TOKENIZER_TOKEN_ATTR_CONTROL;
    }
    status = iree_tokenizer_vocab_builder_ensure_token(
        builder, token->id,
        iree_tokenizer_huggingface_added_token_content(added_tokens, token),
        0.0f, attrs);
  }
  return status;
}

// Bind metadata by spelling after the original and added entries share
// one lookup index. No name table or input JSON survives in the tokenizer.
static iree_status_t iree_tokenizer_bind_roles(
    iree_string_view_t roles, iree_tokenizer_vocab_builder_t* builder,
    iree_string_builder_t* scratch) {
  static const iree_tokenizer_huggingface_field_t
      kRoles[IREE_TOKENIZER_SPECIAL_TOKEN_COUNT] = {
          [IREE_TOKENIZER_SPECIAL_TOKEN_UNK] = {IREE_SVL("unk_token"),
                                                IREE_JSON_VALUE_TYPE_STRING,
                                                false},
          [IREE_TOKENIZER_SPECIAL_TOKEN_BOS] = {IREE_SVL("bos_token"),
                                                IREE_JSON_VALUE_TYPE_STRING,
                                                false},
          [IREE_TOKENIZER_SPECIAL_TOKEN_EOS] = {IREE_SVL("eos_token"),
                                                IREE_JSON_VALUE_TYPE_STRING,
                                                false},
          [IREE_TOKENIZER_SPECIAL_TOKEN_PAD] = {IREE_SVL("pad_token"),
                                                IREE_JSON_VALUE_TYPE_STRING,
                                                false},
          [IREE_TOKENIZER_SPECIAL_TOKEN_SEP] = {IREE_SVL("sep_token"),
                                                IREE_JSON_VALUE_TYPE_STRING,
                                                false},
          [IREE_TOKENIZER_SPECIAL_TOKEN_CLS] = {IREE_SVL("cls_token"),
                                                IREE_JSON_VALUE_TYPE_STRING,
                                                false},
          [IREE_TOKENIZER_SPECIAL_TOKEN_MASK] = {IREE_SVL("mask_token"),
                                                 IREE_JSON_VALUE_TYPE_STRING,
                                                 false},
      };
  iree_string_view_t fields[IREE_ARRAYSIZE(kRoles)];
  IREE_RETURN_IF_ERROR(iree_tokenizer_huggingface_read_object(
                           roles, kRoles, IREE_ARRAYSIZE(kRoles), fields),
                       "in role_to_token");
  IREE_RETURN_IF_ERROR(iree_tokenizer_vocab_builder_seal_tokens(builder));
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(kRoles) && iree_status_is_ok(status); ++i) {
    if (!fields[i].data) {
      continue;
    }
    iree_string_view_t spelling;
    status = iree_tokenizer_model_json_unescape(fields[i], scratch, &spelling);
    if (iree_status_is_ok(status)) {
      status = iree_status_annotate(
          iree_tokenizer_vocab_builder_bind_role(
              builder, (iree_tokenizer_special_token_t)i, spelling),
          kRoles[i].name);
    }
  }
  return status;
}

// All model families resolve explicit roles on the final vocabulary.
// Only success consumes the builder.
static iree_status_t iree_tokenizer_build_model_vocab(
    const iree_tokenizer_huggingface_reader_t* reader,
    iree_tokenizer_vocab_builder_t* builder, iree_string_builder_t* scratch,
    iree_tokenizer_vocab_t** out_vocab) {
  if (reader->role_to_token.size) {
    IREE_RETURN_IF_ERROR(
        iree_tokenizer_bind_roles(reader->role_to_token, builder, scratch));
  }
  return iree_tokenizer_vocab_builder_build(builder, out_vocab);
}

// WordPiece and WordLevel both identify the unknown model entry by spelling.
static iree_status_t iree_tokenizer_parse_word_vocab(
    const char* model_name, iree_string_view_t vocab_json,
    iree_string_view_t unknown_token,
    const iree_tokenizer_huggingface_added_tokens_t* added_tokens,
    const iree_tokenizer_huggingface_reader_t* reader,
    iree_tokenizer_vocab_t** out_vocab) {
  iree_allocator_t allocator = reader->allocator;
  *out_vocab = NULL;
  iree_host_size_t capacity =
      iree_tokenizer_huggingface_estimate_vocab_capacity(vocab_json.size);
  iree_tokenizer_vocab_builder_t* builder = NULL;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_vocab_builder_allocate(capacity, allocator, &builder));
  iree_string_builder_t scratch;
  iree_string_builder_initialize(allocator, &scratch);
  iree_status_t status =
      iree_tokenizer_parse_vocab_object(vocab_json, builder, &scratch);
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_apply_added_tokens(builder, added_tokens);
  }
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_vocab_builder_seal_tokens(builder);
    iree_string_view_t spelling = iree_string_view_empty();
    if (iree_status_is_ok(status)) {
      status = iree_tokenizer_model_json_unescape(unknown_token, &scratch,
                                                  &spelling);
    }
    if (iree_status_is_ok(status)) {
      iree_tokenizer_token_id_t id =
          iree_tokenizer_vocab_builder_lookup_model_token(builder, spelling);
      if (id == IREE_TOKENIZER_TOKEN_ID_INVALID) {
        status = iree_make_status(
            IREE_STATUS_NOT_FOUND,
            "%s unk_token '%.*s' not found in model vocabulary", model_name,
            (int)spelling.size, spelling.data);
      } else {
        status = iree_tokenizer_vocab_builder_set_special_token(
            builder, IREE_TOKENIZER_SPECIAL_TOKEN_UNK, id);
      }
    }
  }
  if (iree_status_is_ok(status)) {
    status =
        iree_tokenizer_build_model_vocab(reader, builder, &scratch, out_vocab);
  }
  if (!iree_status_is_ok(status)) {
    iree_tokenizer_vocab_builder_free(builder);
  }
  iree_string_builder_deinitialize(&scratch);
  return status;
}

// The two spellings in a tuple are separate JSON strings. A legacy
// "left right" entry instead splits one already-unescaped string.
typedef struct iree_tokenizer_merge_fields_t {
  // Left and right spellings in input order.
  iree_string_view_t operands[2];
  // Borrowed numeric literal in an explicitly ranked triple.
  iree_string_view_t rank;
} iree_tokenizer_merge_fields_t;

static iree_status_t iree_tokenizer_merge_field(void* user_data,
                                                iree_host_size_t index,
                                                iree_json_value_type_t type,
                                                iree_string_view_t value) {
  iree_tokenizer_merge_fields_t* fields = user_data;
  if (index < 2 && type == IREE_JSON_VALUE_TYPE_STRING) {
    fields->operands[index] = value;
  } else if (index == 2 && type == IREE_JSON_VALUE_TYPE_NUMBER) {
    fields->rank = value;
  } else {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unexpected merge element at index %" PRIhsz,
                            index);
  }
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_parse_merge(
    iree_tokenizer_vocab_parse_context_t* context, iree_json_value_type_t type,
    iree_string_view_t value) {
  iree_tokenizer_merge_fields_t fields = {0};
  if (type == IREE_JSON_VALUE_TYPE_ARRAY) {
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        value, iree_tokenizer_merge_field, &fields));
  } else if (type == IREE_JSON_VALUE_TYPE_STRING && context->string_merges) {
    iree_string_view_t text = iree_string_view_empty();
    IREE_RETURN_IF_ERROR(
        iree_tokenizer_model_json_unescape(value, context->scratch, &text));
    if (iree_string_view_split(text, ' ', &fields.operands[0],
                               &fields.operands[1]) < 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "expected a 'left right' merge");
    }
  }
  if (!fields.operands[0].size || !fields.operands[1].size ||
      (fields.rank.data != NULL) != context->ranked_merges) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT, "expected %s with nonempty spellings",
        context->ranked_merges ? "[left, right, rank]" : "[left, right]");
  }

  // Resolve each tuple element before reusing the scratch storage for the
  // next. The legacy string already occupies that storage.
  uint32_t ids[2];
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < 2 && iree_status_is_ok(status); ++i) {
    iree_string_view_t text = fields.operands[i];
    if (type == IREE_JSON_VALUE_TYPE_ARRAY) {
      status = iree_tokenizer_model_json_unescape(fields.operands[i],
                                                  context->scratch, &text);
    }
    if (iree_status_is_ok(status)) {
      int32_t id = iree_tokenizer_vocab_builder_lookup_model_token(
          context->builder, text);
      if (id < 0) {
        status = iree_make_status(
            IREE_STATUS_NOT_FOUND, "unknown %s token '%.*s'",
            i == 0 ? "left" : "right", (int)text.size, text.data);
      } else {
        ids[i] = (uint32_t)id;
      }
    }
  }
  IREE_RETURN_IF_ERROR(status);

  if (!context->ranked_merges) {
    return iree_tokenizer_vocab_builder_add_merge(context->builder, ids[0],
                                                  ids[1]);
  }
  uint64_t rank = 0;
  IREE_RETURN_IF_ERROR(iree_json_parse_uint64(fields.rank, &rank));
  if (rank > UINT32_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "BPE rank %" PRIu64 " exceeds UINT32_MAX", rank);
  }
  return iree_tokenizer_vocab_builder_add_merge_with_rank(
      context->builder, ids[0], ids[1], (uint32_t)rank);
}

static iree_status_t iree_tokenizer_merge_visitor(void* user_data,
                                                  iree_host_size_t index,
                                                  iree_json_value_type_t type,
                                                  iree_string_view_t value) {
  iree_tokenizer_vocab_parse_context_t* context = user_data;
  iree_status_t status = iree_tokenizer_parse_merge(context, type, value);
  if (!iree_status_is_ok(status)) {
    context->status =
        iree_status_annotate_f(status, "BPE merge at index %" PRIhsz, index);
    return iree_status_from_code(IREE_STATUS_CANCELLED);
  }
  return iree_ok_status();
}

// Parses merges array into a vocab builder.
static iree_status_t iree_tokenizer_parse_merges_array(
    iree_tokenizer_huggingface_version_t version,
    iree_string_view_t merges_json, bool ranked_merges,
    iree_tokenizer_vocab_builder_t* builder, iree_string_builder_t* scratch) {
  iree_tokenizer_vocab_parse_context_t context = {
      .builder = builder,
      .scratch = scratch,
      .ranked_merges = ranked_merges,
      .string_merges =
          version == IREE_TOKENIZER_HUGGINGFACE_V1 && !ranked_merges,
  };

  iree_status_t status = iree_json_enumerate_array_typed(
      merges_json, iree_tokenizer_merge_visitor, &context);
  return iree_status_join(context.status, status);
}

//===----------------------------------------------------------------------===//
// BPE Model Parser
//===----------------------------------------------------------------------===//

// Maximum pre-allocation hint for vocabulary capacity. This clamps the initial
// allocation size to prevent a pathological JSON input from requesting an
// unreasonable amount of memory upfront. The builder still grows dynamically
// beyond this if the actual token count is higher.
// 2^22 = 4,194,304 tokens — 16x the largest real-world tokenizer (Gemma-3 at
// 262,144 tokens).
#define IREE_TOKENIZER_MAX_VOCAB_CAPACITY_HINT (4 * 1024 * 1024)

iree_host_size_t iree_tokenizer_huggingface_estimate_vocab_capacity(
    iree_host_size_t json_size) {
  // Heuristic: ~40 bytes per vocab entry on average.
  iree_host_size_t estimate = json_size / 40;
  estimate = iree_max(estimate, (iree_host_size_t)1000);
  if (estimate > IREE_TOKENIZER_MAX_VOCAB_CAPACITY_HINT) {
    return IREE_TOKENIZER_MAX_VOCAB_CAPACITY_HINT;
  }
  return estimate;
}

typedef enum iree_tokenizer_bpe_field_e {
  IREE_TOKENIZER_BPE_FIELD_TYPE,
  IREE_TOKENIZER_BPE_FIELD_VOCAB,
  IREE_TOKENIZER_BPE_FIELD_MERGES,
  IREE_TOKENIZER_BPE_FIELD_RANKED_MERGES,
  IREE_TOKENIZER_BPE_FIELD_UNK_TOKEN,
  IREE_TOKENIZER_BPE_FIELD_CONTINUING_SUBWORD_PREFIX,
  IREE_TOKENIZER_BPE_FIELD_END_OF_WORD_SUFFIX,
  IREE_TOKENIZER_BPE_FIELD_BYTE_LEVEL,
  IREE_TOKENIZER_BPE_FIELD_BYTE_FALLBACK,
  IREE_TOKENIZER_BPE_FIELD_FUSE_UNK,
  IREE_TOKENIZER_BPE_FIELD_IGNORE_MERGES,
  IREE_TOKENIZER_BPE_FIELD_DROPOUT,
} iree_tokenizer_bpe_field_t;

static const iree_string_view_t kBPEFieldNames[] = {
    [IREE_TOKENIZER_BPE_FIELD_TYPE] = IREE_SVL("type"),
    [IREE_TOKENIZER_BPE_FIELD_VOCAB] = IREE_SVL("vocab"),
    [IREE_TOKENIZER_BPE_FIELD_MERGES] = IREE_SVL("merges"),
    [IREE_TOKENIZER_BPE_FIELD_RANKED_MERGES] = IREE_SVL("ranked_merges"),
    [IREE_TOKENIZER_BPE_FIELD_UNK_TOKEN] = IREE_SVL("unk_token"),
    [IREE_TOKENIZER_BPE_FIELD_CONTINUING_SUBWORD_PREFIX] =
        IREE_SVL("continuing_subword_prefix"),
    [IREE_TOKENIZER_BPE_FIELD_END_OF_WORD_SUFFIX] =
        IREE_SVL("end_of_word_suffix"),
    [IREE_TOKENIZER_BPE_FIELD_BYTE_LEVEL] = IREE_SVL("byte_level"),
    [IREE_TOKENIZER_BPE_FIELD_BYTE_FALLBACK] = IREE_SVL("byte_fallback"),
    [IREE_TOKENIZER_BPE_FIELD_FUSE_UNK] = IREE_SVL("fuse_unk"),
    [IREE_TOKENIZER_BPE_FIELD_IGNORE_MERGES] = IREE_SVL("ignore_merges"),
    [IREE_TOKENIZER_BPE_FIELD_DROPOUT] = IREE_SVL("dropout"),
};

// BPE fields are unordered. Borrow each value in one pass while its JSON
// type is still available: a suffix or unknown spelled "null" is real text.
typedef struct iree_tokenizer_bpe_fields_t {
  // Presence is independent of the value, including explicit nulls.
  bool seen[IREE_ARRAYSIZE(kBPEFieldNames)];
  // Original model spellings and IDs, before the added-token overlay.
  iree_string_view_t vocab;
  // The single declared list of ordered pairs or explicitly ranked triples.
  iree_string_view_t merges;
  // Borrowed escaped spelling, or a null view if unknowns are disabled.
  iree_string_view_t unknown;
  // Borrowed escaped suffix on the last symbol of each segment.
  iree_string_view_t suffix;
  // Model behavior declared by the JSON, independent of pre-tokenization.
  iree_tokenizer_bpe_flags_t flags;
} iree_tokenizer_bpe_fields_t;

static iree_status_t iree_tokenizer_bpe_field(void* user_data,
                                              iree_string_view_t key,
                                              iree_json_value_type_t type,
                                              iree_string_view_t value) {
  iree_tokenizer_bpe_fields_t* fields = (iree_tokenizer_bpe_fields_t*)user_data;
  iree_host_size_t field;
  IREE_RETURN_IF_ERROR(iree_tokenizer_model_json_field_index(
      "BPE", key, kBPEFieldNames, IREE_ARRAYSIZE(kBPEFieldNames), fields->seen,
      &field));
  switch ((iree_tokenizer_bpe_field_t)field) {
    case IREE_TOKENIZER_BPE_FIELD_TYPE:
      if (type != IREE_JSON_VALUE_TYPE_STRING ||
          !iree_string_view_equal(value, IREE_SV("BPE"))) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "expected a BPE model");
      }
      break;
    case IREE_TOKENIZER_BPE_FIELD_VOCAB:
      if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "BPE vocab must be an object");
      }
      fields->vocab = value;
      break;
    case IREE_TOKENIZER_BPE_FIELD_MERGES:
    case IREE_TOKENIZER_BPE_FIELD_RANKED_MERGES:
      if (fields->merges.data) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "BPE merges and ranked_merges are mutually exclusive");
      }
      if (type != IREE_JSON_VALUE_TYPE_ARRAY) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "BPE %.*s must be an array", (int)key.size,
                                key.data);
      }
      fields->merges = value;
      break;
    case IREE_TOKENIZER_BPE_FIELD_UNK_TOKEN:
    case IREE_TOKENIZER_BPE_FIELD_END_OF_WORD_SUFFIX:
    case IREE_TOKENIZER_BPE_FIELD_CONTINUING_SUBWORD_PREFIX:
      if (type == IREE_JSON_VALUE_TYPE_NULL) {
        break;
      }
      if (type != IREE_JSON_VALUE_TYPE_STRING) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "BPE %.*s must be a string or null",
                                (int)key.size, key.data);
      }
      if (field == IREE_TOKENIZER_BPE_FIELD_UNK_TOKEN) {
        fields->unknown = value;
      } else if (field == IREE_TOKENIZER_BPE_FIELD_END_OF_WORD_SUFFIX) {
        fields->suffix = value;
      } else if (value.size) {
        return iree_make_status(
            IREE_STATUS_UNIMPLEMENTED,
            "BPE continuing_subword_prefix is not supported");
      }
      break;
    case IREE_TOKENIZER_BPE_FIELD_BYTE_LEVEL:
      if (type == IREE_JSON_VALUE_TYPE_TRUE) {
        fields->flags |= IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT;
      } else if (type != IREE_JSON_VALUE_TYPE_FALSE) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "BPE byte_level must be a boolean");
      }
      break;
    case IREE_TOKENIZER_BPE_FIELD_BYTE_FALLBACK:
    case IREE_TOKENIZER_BPE_FIELD_FUSE_UNK:
    case IREE_TOKENIZER_BPE_FIELD_IGNORE_MERGES:
      if (type == IREE_JSON_VALUE_TYPE_FALSE ||
          type == IREE_JSON_VALUE_TYPE_NULL) {
        break;
      }
      if (type != IREE_JSON_VALUE_TYPE_TRUE) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "expected a boolean for BPE %.*s",
                                (int)key.size, key.data);
      }
      if (field == IREE_TOKENIZER_BPE_FIELD_BYTE_FALLBACK) {
        fields->flags &= ~IREE_TOKENIZER_BPE_FLAG_NO_BYTE_FALLBACK;
      } else if (field == IREE_TOKENIZER_BPE_FIELD_FUSE_UNK) {
        fields->flags |= IREE_TOKENIZER_BPE_FLAG_FUSE_UNK;
      } else {
        fields->flags |= IREE_TOKENIZER_BPE_FLAG_IGNORE_MERGES;
      }
      break;
    case IREE_TOKENIZER_BPE_FIELD_DROPOUT:
      if (type != IREE_JSON_VALUE_TYPE_NUMBER &&
          type != IREE_JSON_VALUE_TYPE_NULL) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "expected a number or null for BPE dropout");
      }
      break;
  }
  return iree_ok_status();
}

// Undecorated ByteLevel input always starts with exactly one alphabet
// spelling per byte. A missing configured unknown is unreachable only if
// the original model supplies every one. A matcher entry or <0xNN> fallback
// does not establish that invariant.
static iree_status_t iree_tokenizer_bpe_resolve_alphabet(
    iree_tokenizer_vocab_builder_t* builder, iree_string_view_t unknown,
    bool byte_level_alphabet) {
  unsigned byte = 0;
  if (byte_level_alphabet) {
    for (; byte < 256; ++byte) {
      char bytes[2];
      uint8_t length =
          iree_tokenizer_byte_level_encode_byte((uint8_t)byte, bytes);
      iree_string_view_t symbol = iree_make_string_view(bytes, length);
      if (iree_tokenizer_vocab_builder_lookup_model_token(builder, symbol) <
          0) {
        break;
      }
    }
    if (byte == 256) {
      iree_tokenizer_vocab_builder_set_byte_alphabet(builder);
    }
  }
  if (!unknown.data) {
    return iree_ok_status();
  }
  int32_t id =
      iree_tokenizer_vocab_builder_lookup_model_token(builder, unknown);
  if (id >= 0) {
    return iree_tokenizer_vocab_builder_set_special_token(
        builder, IREE_TOKENIZER_SPECIAL_TOKEN_UNK, id);
  }
  if (!byte_level_alphabet) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "unk_token '%.*s' not found in model vocabulary",
                            (int)unknown.size, unknown.data);
  }
  if (byte < 256) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "model vocabulary lacks unk_token '%.*s' and "
                            "the ByteLevel spelling of 0x%02X",
                            (int)unknown.size, unknown.data, byte);
  }
  return iree_ok_status();
}

iree_status_t iree_tokenizer_huggingface_parse_bpe_model(
    iree_string_view_t model_json,
    const iree_tokenizer_huggingface_added_tokens_t* added_tokens,
    iree_tokenizer_bpe_flags_t extra_flags,
    const iree_tokenizer_huggingface_reader_t* reader,
    iree_tokenizer_model_t** out_model, iree_tokenizer_vocab_t** out_vocab) {
  iree_allocator_t allocator = reader->allocator;
  IREE_ASSERT_ARGUMENT(out_model);
  IREE_ASSERT_ARGUMENT(out_vocab);
  *out_model = NULL;
  *out_vocab = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_tokenizer_bpe_fields_t fields = {
      .flags = IREE_TOKENIZER_BPE_FLAG_NO_BYTE_FALLBACK,
  };
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_json_enumerate_object_typed(model_json, iree_tokenizer_bpe_field,
                                           &fields));
  if (!fields.vocab.data || !fields.merges.data) {
    IREE_RETURN_AND_END_ZONE(
        z0, iree_make_status(IREE_STATUS_NOT_FOUND, "BPE model missing %s",
                             fields.vocab.data ? "merges" : "vocab"));
  }
  if (fields.seen[IREE_TOKENIZER_BPE_FIELD_BYTE_LEVEL] !=
      (reader->version == IREE_TOKENIZER_HUGGINGFACE_V2)) {
    IREE_RETURN_AND_END_ZONE(
        z0,
        iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "BPE byte_level is required in 2.0 and must be omitted in 1.0"));
  }
  bool ranked_merges = fields.seen[IREE_TOKENIZER_BPE_FIELD_RANKED_MERGES];
  if (ranked_merges && !fields.seen[IREE_TOKENIZER_BPE_FIELD_TYPE]) {
    IREE_RETURN_AND_END_ZONE(
        z0,
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "ranked_merges requires an explicit BPE model type"));
  }
  iree_tokenizer_bpe_flags_t flags = extra_flags | fields.flags;

  // Resources that need cleanup from this point forward.
  iree_tokenizer_vocab_builder_t* builder = NULL;
  iree_tokenizer_vocab_t* vocab = NULL;
  iree_tokenizer_model_t* model = NULL;
  iree_string_builder_t scratch;
  iree_string_builder_initialize(allocator, &scratch);

  // Estimate capacity and create builder.
  iree_host_size_t capacity =
      iree_tokenizer_huggingface_estimate_vocab_capacity(fields.vocab.size);
  iree_status_t status =
      iree_tokenizer_vocab_builder_allocate(capacity, allocator, &builder);

  // Parse the vocabulary once into the builder.
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_parse_vocab_object(fields.vocab, builder, &scratch);
  }

  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_apply_added_tokens(builder, added_tokens);
  }

  // Seal once to create the text-to-ID index used by merge resolution and the
  // final vocabulary.
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_vocab_builder_seal_tokens(builder);
  }

  iree_string_view_t unknown = iree_string_view_empty();
  if (iree_status_is_ok(status) && fields.unknown.data) {
    status =
        iree_tokenizer_model_json_unescape(fields.unknown, &scratch, &unknown);
  }
  if (iree_status_is_ok(status)) {
    const bool byte_level_alphabet =
        iree_any_bit_set(flags, IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT) &&
        fields.suffix.size == 0;
    status = iree_tokenizer_bpe_resolve_alphabet(builder, unknown,
                                                 byte_level_alphabet);
  }

  // Resolve merge token IDs against the same index transferred at build().
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_parse_merges_array(
        reader->version, fields.merges, ranked_merges, builder, &scratch);
  }

  // Build final vocab.
  if (iree_status_is_ok(status)) {
    status =
        iree_tokenizer_build_model_vocab(reader, builder, &scratch, &vocab);
    if (iree_status_is_ok(status)) {
      builder = NULL;  // Consumed by build on success.
    }
  }

  // Create BPE model.
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_bpe_model_allocate(vocab, flags, allocator, &model);
  }

  // Set end_of_word_suffix if specified (e.g., "</w>" for CLIP).
  if (iree_status_is_ok(status) && fields.suffix.size > 0) {
    iree_string_view_t suffix = iree_string_view_empty();
    status =
        iree_tokenizer_model_json_unescape(fields.suffix, &scratch, &suffix);
    if (iree_status_is_ok(status)) {
      status = iree_tokenizer_bpe_model_set_end_of_word_suffix(model, suffix);
    }
  }

  if (iree_status_is_ok(status)) {
    *out_model = model;
    *out_vocab = vocab;
  } else {
    iree_tokenizer_model_free(model);
    iree_tokenizer_vocab_free(vocab);
    iree_tokenizer_vocab_builder_free(builder);
  }
  iree_string_builder_deinitialize(&scratch);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

//===----------------------------------------------------------------------===//
// WordLevel Model Parser
//===----------------------------------------------------------------------===//

static iree_status_t iree_tokenizer_huggingface_parse_word_level_model(
    iree_string_view_t model_json,
    const iree_tokenizer_huggingface_added_tokens_t* added_tokens,
    bool byte_level_input, const iree_tokenizer_huggingface_reader_t* reader,
    iree_tokenizer_model_t** out_model, iree_tokenizer_vocab_t** out_vocab) {
  iree_allocator_t allocator = reader->allocator;
  enum { TYPE, VOCAB, UNKNOWN };
  static const iree_tokenizer_huggingface_field_t kFields[] = {
      [TYPE] = {IREE_SVL("type"), IREE_JSON_VALUE_TYPE_STRING, false},
      [VOCAB] = {IREE_SVL("vocab"), IREE_JSON_VALUE_TYPE_OBJECT, false},
      [UNKNOWN] = {IREE_SVL("unk_token"), IREE_JSON_VALUE_TYPE_STRING, false},
  };
  iree_string_view_t fields[IREE_ARRAYSIZE(kFields)];
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_huggingface_read_object(model_json, kFields,
                                             IREE_ARRAYSIZE(kFields), fields),
      "in WordLevel");
  if (!fields[VOCAB].data || !fields[UNKNOWN].data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "WordLevel requires vocab and unk_token");
  }
  iree_tokenizer_vocab_t* vocab = NULL;
  IREE_RETURN_IF_ERROR(iree_tokenizer_parse_word_vocab(
      "WordLevel", fields[VOCAB], fields[UNKNOWN], added_tokens, reader,
      &vocab));
  iree_status_t status = iree_tokenizer_word_level_model_allocate(
      vocab, byte_level_input, allocator, out_model);
  if (iree_status_is_ok(status)) {
    *out_vocab = vocab;
  } else {
    iree_tokenizer_vocab_free(vocab);
  }
  return status;
}

//===----------------------------------------------------------------------===//
// WordPiece Model Parser
//===----------------------------------------------------------------------===//

typedef enum iree_tokenizer_wordpiece_field_e {
  IREE_TOKENIZER_WORDPIECE_FIELD_TYPE,
  IREE_TOKENIZER_WORDPIECE_FIELD_VOCAB,
  IREE_TOKENIZER_WORDPIECE_FIELD_UNK_TOKEN,
  IREE_TOKENIZER_WORDPIECE_FIELD_PREFIX,
  IREE_TOKENIZER_WORDPIECE_FIELD_MAX_CHARS,
} iree_tokenizer_wordpiece_field_t;

static const iree_string_view_t kWordPieceFieldNames[] = {
    [IREE_TOKENIZER_WORDPIECE_FIELD_TYPE] = IREE_SVL("type"),
    [IREE_TOKENIZER_WORDPIECE_FIELD_VOCAB] = IREE_SVL("vocab"),
    [IREE_TOKENIZER_WORDPIECE_FIELD_UNK_TOKEN] = IREE_SVL("unk_token"),
    [IREE_TOKENIZER_WORDPIECE_FIELD_PREFIX] =
        IREE_SVL("continuing_subword_prefix"),
    [IREE_TOKENIZER_WORDPIECE_FIELD_MAX_CHARS] =
        IREE_SVL("max_input_chars_per_word"),
};

typedef struct iree_tokenizer_wordpiece_fields_t {
  // Schema 1.0 permits defaults, while 2.0 uses null for an unlimited word.
  iree_tokenizer_huggingface_version_t version;
  // Presence is independent of the value, including explicit nulls.
  bool seen[IREE_ARRAYSIZE(kWordPieceFieldNames)];
  // Borrowed object mapping token spellings to IDs.
  iree_string_view_t vocab;
  // Escaped spelling to resolve in the vocabulary.
  iree_string_view_t unknown_token;
  // Escaped continuation prefix, including an explicitly empty prefix.
  iree_string_view_t prefix;
  // Maximum Unicode characters in a word before emitting the unknown token.
  iree_host_size_t max_input_chars_per_word;
} iree_tokenizer_wordpiece_fields_t;

static iree_status_t iree_tokenizer_wordpiece_field(void* user_data,
                                                    iree_string_view_t key,
                                                    iree_json_value_type_t type,
                                                    iree_string_view_t value) {
  iree_tokenizer_wordpiece_fields_t* fields = user_data;
  iree_host_size_t field;
  IREE_RETURN_IF_ERROR(iree_tokenizer_model_json_field_index(
      "WordPiece", key, kWordPieceFieldNames,
      IREE_ARRAYSIZE(kWordPieceFieldNames), fields->seen, &field));
  switch ((iree_tokenizer_wordpiece_field_t)field) {
    case IREE_TOKENIZER_WORDPIECE_FIELD_TYPE:
      if (type != IREE_JSON_VALUE_TYPE_STRING ||
          !iree_string_view_equal(value, IREE_SV("WordPiece"))) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "expected a WordPiece model");
      }
      break;
    case IREE_TOKENIZER_WORDPIECE_FIELD_VOCAB:
      if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "WordPiece vocab must be an object");
      }
      fields->vocab = value;
      break;
    case IREE_TOKENIZER_WORDPIECE_FIELD_UNK_TOKEN:
      if (type != IREE_JSON_VALUE_TYPE_STRING) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "WordPiece unk_token must be a string");
      }
      fields->unknown_token = value;
      break;
    case IREE_TOKENIZER_WORDPIECE_FIELD_PREFIX:
      if (type == IREE_JSON_VALUE_TYPE_NULL &&
          fields->version == IREE_TOKENIZER_HUGGINGFACE_V1) {
        break;
      }
      if (type != IREE_JSON_VALUE_TYPE_STRING) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "expected a WordPiece continuing_subword_prefix string");
      }
      fields->prefix = value;
      break;
    case IREE_TOKENIZER_WORDPIECE_FIELD_MAX_CHARS: {
      if (type == IREE_JSON_VALUE_TYPE_NULL) {
        if (fields->version == IREE_TOKENIZER_HUGGINGFACE_V2) {
          fields->max_input_chars_per_word = IREE_HOST_SIZE_MAX;
        }
        break;
      }
      if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "WordPiece max_input_chars_per_word must be an integer or null");
      }
      uint64_t limit = 0;
      IREE_RETURN_IF_ERROR(iree_json_parse_uint64(value, &limit));
      if ((!limit && fields->version == IREE_TOKENIZER_HUGGINGFACE_V1) ||
          limit > IREE_HOST_SIZE_MAX) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "invalid WordPiece max_input_chars_per_word");
      }
      fields->max_input_chars_per_word = (iree_host_size_t)limit;
      break;
    }
  }
  return iree_ok_status();
}

iree_status_t iree_tokenizer_huggingface_parse_wordpiece_model(
    iree_string_view_t model_json,
    const iree_tokenizer_huggingface_added_tokens_t* added_tokens,
    const iree_tokenizer_huggingface_reader_t* reader,
    iree_tokenizer_model_t** out_model, iree_tokenizer_vocab_t** out_vocab) {
  iree_allocator_t allocator = reader->allocator;
  IREE_ASSERT_ARGUMENT(out_model);
  IREE_ASSERT_ARGUMENT(out_vocab);
  *out_model = NULL;
  *out_vocab = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_tokenizer_wordpiece_fields_t fields = {
      .version = reader->version,
      .unknown_token = IREE_SV("[UNK]"),
      .prefix = IREE_SV("##"),
      .max_input_chars_per_word = 100,
  };
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_json_enumerate_object_typed(
              model_json, iree_tokenizer_wordpiece_field, &fields));
  if (!fields.vocab.data) {
    IREE_RETURN_AND_END_ZONE(z0,
                             iree_make_status(IREE_STATUS_NOT_FOUND,
                                              "WordPiece model missing vocab"));
  }
  if (reader->version == IREE_TOKENIZER_HUGGINGFACE_V2 &&
      (!fields.seen[IREE_TOKENIZER_WORDPIECE_FIELD_UNK_TOKEN] ||
       !fields.seen[IREE_TOKENIZER_WORDPIECE_FIELD_PREFIX] ||
       !fields.seen[IREE_TOKENIZER_WORDPIECE_FIELD_MAX_CHARS])) {
    IREE_RETURN_AND_END_ZONE(
        z0, iree_make_status(
                IREE_STATUS_INVALID_ARGUMENT,
                "WordPiece 2.0 requires unk_token, continuing_subword_prefix "
                "and max_input_chars_per_word"));
  }
  iree_tokenizer_vocab_t* vocab = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_tokenizer_parse_word_vocab("WordPiece", fields.vocab,
                                          fields.unknown_token, added_tokens,
                                          reader, &vocab));
  iree_string_builder_t scratch;
  iree_string_builder_initialize(allocator, &scratch);
  iree_string_view_t prefix;
  iree_status_t status =
      iree_tokenizer_model_json_unescape(fields.prefix, &scratch, &prefix);
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_wordpiece_model_allocate(
        vocab, prefix, fields.max_input_chars_per_word,
        IREE_TOKENIZER_WORDPIECE_FLAG_NONE, allocator, out_model);
  }
  iree_string_builder_deinitialize(&scratch);
  if (iree_status_is_ok(status)) {
    *out_vocab = vocab;
  } else {
    iree_tokenizer_vocab_free(vocab);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

//===----------------------------------------------------------------------===//
// Unigram Model Parser
//===----------------------------------------------------------------------===//

// Reference: tokenizers/src/models/unigram/serialization.rs
typedef enum iree_tokenizer_unigram_field_e {
  IREE_TOKENIZER_UNIGRAM_FIELD_TYPE,
  IREE_TOKENIZER_UNIGRAM_FIELD_VOCAB,
  IREE_TOKENIZER_UNIGRAM_FIELD_UNK_ID,
  IREE_TOKENIZER_UNIGRAM_FIELD_BYTE_FALLBACK,
} iree_tokenizer_unigram_field_t;

static const iree_string_view_t kUnigramFieldNames[] = {
    [IREE_TOKENIZER_UNIGRAM_FIELD_TYPE] = IREE_SVL("type"),
    [IREE_TOKENIZER_UNIGRAM_FIELD_VOCAB] = IREE_SVL("vocab"),
    [IREE_TOKENIZER_UNIGRAM_FIELD_UNK_ID] = IREE_SVL("unk_id"),
    [IREE_TOKENIZER_UNIGRAM_FIELD_BYTE_FALLBACK] = IREE_SVL("byte_fallback"),
};

typedef struct iree_tokenizer_unigram_fields_t {
  // Presence is independent of the value, including explicit nulls.
  bool seen[IREE_ARRAYSIZE(kUnigramFieldNames)];
  // Borrowed array of scored tokens in token ID order.
  iree_string_view_t vocab;
  // Index into the original vocabulary, or -1 when disabled.
  int64_t unknown_id;
  // Model behavior specified by the optional byte_fallback field.
  iree_tokenizer_unigram_flags_t flags;
} iree_tokenizer_unigram_fields_t;

static iree_status_t iree_tokenizer_unigram_field(void* user_data,
                                                  iree_string_view_t key,
                                                  iree_json_value_type_t type,
                                                  iree_string_view_t value) {
  iree_tokenizer_unigram_fields_t* fields = user_data;
  iree_host_size_t field;
  IREE_RETURN_IF_ERROR(iree_tokenizer_model_json_field_index(
      "Unigram", key, kUnigramFieldNames, IREE_ARRAYSIZE(kUnigramFieldNames),
      fields->seen, &field));
  switch ((iree_tokenizer_unigram_field_t)field) {
    case IREE_TOKENIZER_UNIGRAM_FIELD_TYPE:
      if (type != IREE_JSON_VALUE_TYPE_STRING ||
          !iree_string_view_equal(value, IREE_SV("Unigram"))) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "expected a Unigram model");
      }
      break;
    case IREE_TOKENIZER_UNIGRAM_FIELD_VOCAB:
      if (type != IREE_JSON_VALUE_TYPE_ARRAY) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "Unigram vocab must be an array");
      }
      fields->vocab = value;
      break;
    case IREE_TOKENIZER_UNIGRAM_FIELD_UNK_ID:
      if (type == IREE_JSON_VALUE_TYPE_NULL) {
        break;
      }
      if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "Unigram unk_id must be an integer or null");
      }
      return iree_json_parse_int64(value, &fields->unknown_id);
    case IREE_TOKENIZER_UNIGRAM_FIELD_BYTE_FALLBACK:
      if (type == IREE_JSON_VALUE_TYPE_FALSE) {
        fields->flags |= IREE_TOKENIZER_UNIGRAM_FLAG_NO_BYTE_FALLBACK;
      } else if (type != IREE_JSON_VALUE_TYPE_TRUE &&
                 type != IREE_JSON_VALUE_TYPE_NULL) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "expected a boolean for Unigram byte_fallback");
      }
      break;
  }
  return iree_ok_status();
}

// Context for Unigram vocab array enumeration.
typedef struct iree_tokenizer_unigram_vocab_parse_context_t {
  // Borrowed destination for original model vocabulary entries.
  iree_tokenizer_vocab_builder_t* builder;
  // Original model size before any added tokens extend the ID range.
  iree_host_size_t token_count;
  // Smallest original model score, before added tokens extend the vocabulary.
  double minimum_score;
  // Borrowed reusable spelling storage owned by the model parser.
  iree_string_builder_t* scratch;
  // Callback failure retained because JSON treats CANCELLED as early success.
  iree_status_t status;
} iree_tokenizer_unigram_vocab_parse_context_t;

typedef struct iree_tokenizer_unigram_entry_t {
  // Borrowed spelling inside the JSON string, potentially empty or escaped.
  iree_string_view_t token;
  // Borrowed score literal, empty until the second field is present.
  iree_string_view_t score;
} iree_tokenizer_unigram_entry_t;

static iree_status_t iree_tokenizer_unigram_entry_field(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  iree_tokenizer_unigram_entry_t* fields = user_data;
  if (index == 0 && type == IREE_JSON_VALUE_TYPE_STRING) {
    fields->token = value;
  } else if (index == 1 && type == IREE_JSON_VALUE_TYPE_NUMBER) {
    fields->score = value;
  } else {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected [string, number], invalid field %" PRIhsz,
                            index);
  }
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_parse_unigram_entry(
    iree_tokenizer_unigram_vocab_parse_context_t* context,
    iree_json_value_type_t type, iree_string_view_t value) {
  iree_tokenizer_unigram_entry_t fields = {0};
  if (type == IREE_JSON_VALUE_TYPE_ARRAY) {
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        value, iree_tokenizer_unigram_entry_field, &fields));
  }
  if (!fields.score.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected a [string, number] pair");
  }

  // Tiny scores may round to signed zero. Only finite binary64 scores
  // participate in comparisons and the unknown-token penalty.
  double score;
  IREE_RETURN_IF_ERROR(iree_json_parse_double(fields.score, &score));
  if (!isfinite(score)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected a finite Unigram score");
  }
  iree_string_view_t text;
  IREE_RETURN_IF_ERROR(iree_tokenizer_model_json_unescape(
      fields.token, context->scratch, &text));
  if (score < context->minimum_score) {
    context->minimum_score = score;
  }
  // Original tokens are appended in array order before any added tokens.
  return iree_tokenizer_vocab_builder_add_token(context->builder, text, score,
                                                IREE_TOKENIZER_TOKEN_ATTR_NONE);
}

static iree_status_t iree_tokenizer_unigram_vocab_entry_visitor(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  iree_tokenizer_unigram_vocab_parse_context_t* context = user_data;
  iree_status_t status =
      iree_tokenizer_parse_unigram_entry(context, type, value);
  if (!iree_status_is_ok(status)) {
    context->status = iree_status_annotate_f(
        status, "Unigram vocab entry at index %" PRIhsz, index);
    return iree_status_from_code(IREE_STATUS_CANCELLED);
  }
  context->token_count = index + 1;
  return iree_ok_status();
}

iree_status_t iree_tokenizer_huggingface_parse_unigram_model(
    iree_string_view_t model_json,
    const iree_tokenizer_huggingface_added_tokens_t* added_tokens,
    const iree_tokenizer_huggingface_reader_t* reader,
    iree_tokenizer_model_t** out_model, iree_tokenizer_vocab_t** out_vocab) {
  iree_allocator_t allocator = reader->allocator;
  IREE_ASSERT_ARGUMENT(out_model);
  IREE_ASSERT_ARGUMENT(out_vocab);
  *out_model = NULL;
  *out_vocab = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_tokenizer_unigram_fields_t fields = {
      .unknown_id = IREE_TOKENIZER_TOKEN_ID_INVALID,
  };
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_json_enumerate_object_typed(
              model_json, iree_tokenizer_unigram_field, &fields));
  if (!fields.vocab.data) {
    IREE_RETURN_AND_END_ZONE(
        z0,
        iree_make_status(IREE_STATUS_NOT_FOUND, "Unigram model missing vocab"));
  }

  iree_tokenizer_vocab_builder_t* builder = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_tokenizer_vocab_builder_allocate(
          iree_tokenizer_huggingface_estimate_vocab_capacity(fields.vocab.size),
          allocator, &builder));
  iree_string_builder_t scratch;
  iree_string_builder_initialize(allocator, &scratch);
  iree_tokenizer_unigram_vocab_parse_context_t context = {
      .builder = builder,
      .minimum_score = DBL_MAX,
      .scratch = &scratch,
  };
  iree_status_t status = iree_json_enumerate_array_typed(
      fields.vocab, iree_tokenizer_unigram_vocab_entry_visitor, &context);
  status = iree_status_join(context.status, status);

  // The unknown ID indexes the original scored array. Added tokens may
  // extend the ID range and leave unused slots in it.
  if (iree_status_is_ok(status) &&
      (fields.unknown_id < IREE_TOKENIZER_TOKEN_ID_INVALID ||
       fields.unknown_id >= (int64_t)context.token_count)) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "Unigram unk_id %" PRId64
                              " is outside the original %" PRIhsz " tokens",
                              fields.unknown_id, context.token_count);
  }
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_apply_added_tokens(builder, added_tokens);
  }
  if (iree_status_is_ok(status) &&
      fields.unknown_id != IREE_TOKENIZER_TOKEN_ID_INVALID) {
    status = iree_tokenizer_vocab_builder_set_special_token(
        builder, IREE_TOKENIZER_SPECIAL_TOKEN_UNK, (int32_t)fields.unknown_id);
  }
  iree_tokenizer_vocab_t* vocab = NULL;
  if (iree_status_is_ok(status)) {
    status =
        iree_tokenizer_build_model_vocab(reader, builder, &scratch, &vocab);
  }
  iree_string_builder_deinitialize(&scratch);
  if (!iree_status_is_ok(status)) {
    iree_tokenizer_vocab_builder_free(builder);
    IREE_RETURN_AND_END_ZONE(z0, status);
  }

  status = iree_tokenizer_unigram_model_allocate(
      vocab, (iree_tokenizer_token_id_t)fields.unknown_id,
      context.minimum_score - 10.0, fields.flags, allocator, out_model);
  if (iree_status_is_ok(status)) {
    *out_vocab = vocab;
  } else {
    iree_tokenizer_vocab_free(vocab);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

//===----------------------------------------------------------------------===//
// Generic Model Parser
//===----------------------------------------------------------------------===//

// Detects the model type from JSON structure.
static iree_status_t iree_tokenizer_detect_model_type(
    iree_tokenizer_huggingface_version_t version, iree_string_view_t model_json,
    iree_tokenizer_model_type_t* out_type) {
  *out_type = IREE_TOKENIZER_MODEL_TYPE_UNKNOWN;

  // Check for explicit type field.
  iree_string_view_t type_str = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_json_try_lookup_object_value(
      model_json, IREE_SV("type"), &type_str));

  if (version == IREE_TOKENIZER_HUGGINGFACE_V2 && !type_str.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tokenizer.json 2.0 requires model.type");
  }
  if (type_str.size > 0) {
    if (iree_string_view_equal(type_str, IREE_SV("BPE"))) {
      *out_type = IREE_TOKENIZER_MODEL_TYPE_BPE;
      return iree_ok_status();
    } else if (iree_string_view_equal(type_str, IREE_SV("WordLevel"))) {
      *out_type = IREE_TOKENIZER_MODEL_TYPE_WORD_LEVEL;
      return iree_ok_status();
    } else if (iree_string_view_equal(type_str, IREE_SV("WordPiece"))) {
      *out_type = IREE_TOKENIZER_MODEL_TYPE_WORDPIECE;
      return iree_ok_status();
    } else if (iree_string_view_equal(type_str, IREE_SV("Unigram"))) {
      *out_type = IREE_TOKENIZER_MODEL_TYPE_UNIGRAM;
      return iree_ok_status();
    } else {
      return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "unsupported model type: '%.*s'",
                              (int)type_str.size, type_str.data);
    }
  }

  // No explicit type - infer from structure.
  // BPE has "merges" array.
  iree_string_view_t merges = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_json_try_lookup_object_value(
      model_json, IREE_SV("merges"), &merges));
  if (merges.size > 0) {
    *out_type = IREE_TOKENIZER_MODEL_TYPE_BPE;
    return iree_ok_status();
  }

  // WordPiece has "continuing_subword_prefix".
  iree_string_view_t prefix = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_json_try_lookup_object_value(
      model_json, IREE_SV("continuing_subword_prefix"), &prefix));
  if (prefix.size > 0) {
    *out_type = IREE_TOKENIZER_MODEL_TYPE_WORDPIECE;
    return iree_ok_status();
  }

  // Unigram has "unk_id" as integer.
  iree_string_view_t unk_id = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_json_try_lookup_object_value(
      model_json, IREE_SV("unk_id"), &unk_id));
  if (unk_id.size > 0) {
    *out_type = IREE_TOKENIZER_MODEL_TYPE_UNIGRAM;
    return iree_ok_status();
  }

  // WordLevel specifies just a vocabulary and its unknown spelling.
  iree_string_view_t unknown_token = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_json_try_lookup_object_value(
      model_json, IREE_SV("unk_token"), &unknown_token));
  if (unknown_token.data) {
    *out_type = IREE_TOKENIZER_MODEL_TYPE_WORD_LEVEL;
    return iree_ok_status();
  }
  return iree_make_status(
      IREE_STATUS_INVALID_ARGUMENT,
      "expected a BPE, WordPiece, WordLevel, or Unigram model");
}

iree_status_t iree_tokenizer_huggingface_parse_model(
    iree_string_view_t model_json,
    const iree_tokenizer_huggingface_added_tokens_t* added_tokens,
    iree_tokenizer_huggingface_pre_tokenizer_flags_t pre_tokenizer_flags,
    const iree_tokenizer_huggingface_reader_t* reader,
    iree_tokenizer_model_t** out_model, iree_tokenizer_vocab_t** out_vocab) {
  IREE_ASSERT_ARGUMENT(out_model);
  IREE_ASSERT_ARGUMENT(out_vocab);
  *out_model = NULL;
  *out_vocab = NULL;

  // Auto-detect model type from JSON.
  iree_tokenizer_model_type_t model_type = IREE_TOKENIZER_MODEL_TYPE_UNKNOWN;
  IREE_RETURN_IF_ERROR(iree_tokenizer_detect_model_type(
      reader->version, model_json, &model_type));

  // Map format-level pre_tokenizer flags to BPE-specific flags.
  iree_tokenizer_bpe_flags_t extra_flags = IREE_TOKENIZER_BPE_FLAG_NONE;
  if (iree_any_bit_set(
          pre_tokenizer_flags,
          IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_BYTE_LEVEL)) {
    extra_flags |= IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT;
  }
  if (iree_any_bit_set(
          pre_tokenizer_flags,
          IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_WORD_LEVEL_SPLIT)) {
    extra_flags |= IREE_TOKENIZER_BPE_FLAG_ENABLE_WORD_CACHE;
  }

  // Dispatch to type-specific parser.
  switch (model_type) {
    case IREE_TOKENIZER_MODEL_TYPE_BPE:
      return iree_tokenizer_huggingface_parse_bpe_model(
          model_json, added_tokens, extra_flags, reader, out_model, out_vocab);

    case IREE_TOKENIZER_MODEL_TYPE_WORD_LEVEL:
      return iree_tokenizer_huggingface_parse_word_level_model(
          model_json, added_tokens,
          iree_any_bit_set(
              pre_tokenizer_flags,
              IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_BYTE_LEVEL),
          reader, out_model, out_vocab);

    case IREE_TOKENIZER_MODEL_TYPE_WORDPIECE:
      return iree_tokenizer_huggingface_parse_wordpiece_model(
          model_json, added_tokens, reader, out_model, out_vocab);

    case IREE_TOKENIZER_MODEL_TYPE_UNIGRAM:
      return iree_tokenizer_huggingface_parse_unigram_model(
          model_json, added_tokens, reader, out_model, out_vocab);

    case IREE_TOKENIZER_MODEL_TYPE_UNKNOWN:
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unknown model type");
  }
}
