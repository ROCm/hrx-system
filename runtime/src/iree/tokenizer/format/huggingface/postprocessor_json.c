// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/format/huggingface/postprocessor_json.h"

#include "iree/base/internal/json.h"

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

// Locate an unambiguous field without losing its JSON type. String contents
// can look like arrays, objects or numbers after their quotes are stripped.
typedef struct iree_postprocessor_field_t {
  // Name of the required field.
  iree_string_view_t name;
  // JSON type before quote stripping.
  iree_json_value_type_t type;
  // Borrowed source span, including for an empty string. NULL until found.
  iree_string_view_t value;
} iree_postprocessor_field_t;

static iree_status_t iree_tokenizer_visit_postprocessor_field(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  iree_postprocessor_field_t* field = (iree_postprocessor_field_t*)user_data;
  if (!iree_string_view_equal(key, field->name)) {
    return iree_ok_status();
  }
  if (field->value.data || type != field->type) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "%s field '%.*s'",
                            field->value.data ? "duplicate" : "wrong type for",
                            (int)key.size, key.data);
  }
  field->value = value;
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_require_postprocessor_field(
    iree_string_view_t json, iree_string_view_t name,
    iree_json_value_type_t type, iree_string_view_t* out_value) {
  iree_postprocessor_field_t field = {.name = name, .type = type};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      json, iree_tokenizer_visit_postprocessor_field, &field));
  if (!field.value.data) {
    return iree_make_status(IREE_STATUS_NOT_FOUND, "missing field '%.*s'",
                            (int)name.size, name.data);
  }
  *out_value = field.value;
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_parse_postprocessor_token_id(
    iree_json_value_type_t type, iree_string_view_t value,
    iree_tokenizer_token_id_t* out_token_id) {
  if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "special token ID must be an integer");
  }
  uint64_t id = 0;
  IREE_RETURN_IF_ERROR(iree_json_parse_uint64(value, &id));
  if (id > INT32_MAX) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "special token ID %" PRIu64 " outside [0, %" PRId32 "]", id, INT32_MAX);
  }
  *out_token_id = (iree_tokenizer_token_id_t)id;
  return iree_ok_status();
}

// BertProcessing and RobertaProcessing both use [token name, token ID].
static iree_status_t iree_tokenizer_visit_token_tuple(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  if (index == 0 && type == IREE_JSON_VALUE_TYPE_STRING) {
    return iree_ok_status();
  }
  if (index != 1) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected a [string, token ID] tuple");
  }
  return iree_tokenizer_parse_postprocessor_token_id(
      type, value, (iree_tokenizer_token_id_t*)user_data);
}

static iree_status_t iree_tokenizer_parse_token_tuple(
    iree_string_view_t json, iree_string_view_t field_name,
    iree_tokenizer_token_id_t* out_token_id) {
  iree_string_view_t tuple_value = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_tokenizer_require_postprocessor_field(
      json, field_name, IREE_JSON_VALUE_TYPE_ARRAY, &tuple_value));
  *out_token_id = IREE_TOKENIZER_TOKEN_ID_INVALID;
  IREE_RETURN_IF_ERROR(iree_status_annotate(
      iree_json_enumerate_array_typed(
          tuple_value, iree_tokenizer_visit_token_tuple, out_token_id),
      field_name));
  if (*out_token_id == IREE_TOKENIZER_TOKEN_ID_INVALID) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "incomplete '%.*s' tuple", (int)field_name.size,
                            field_name.data);
  }
  return iree_ok_status();
}

// ByteLevel and RoBERTa use the same offset settings.
static iree_status_t iree_tokenizer_parse_postprocessor_offsets(
    iree_string_view_t json, iree_tokenizer_postprocessor_flags_t* out_flags) {
  bool trim_offsets = false;
  bool add_prefix_space = false;
  IREE_RETURN_IF_ERROR(
      iree_json_lookup_bool(json, IREE_SV("trim_offsets"), &trim_offsets));
  IREE_RETURN_IF_ERROR(iree_json_lookup_bool(json, IREE_SV("add_prefix_space"),
                                             &add_prefix_space));
  if (trim_offsets) {
    *out_flags |= IREE_TOKENIZER_POSTPROCESSOR_FLAG_TRIM_OFFSETS;
  }
  if (add_prefix_space) {
    *out_flags |= IREE_TOKENIZER_POSTPROCESSOR_FLAG_ADD_PREFIX_SPACE;
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// BertProcessing and RobertaProcessing
//===----------------------------------------------------------------------===//

// Both wrap a single input as [CLS] $A [SEP]. BERT assigns type 1 to $B
// and its trailing [SEP]. RoBERTa uses two separators before $B and type 0
// throughout.
static iree_status_t iree_tokenizer_parse_bert_postprocessor(
    iree_string_view_t json, bool is_roberta,
    iree_tokenizer_postprocessor_t* out_postprocessor) {
  iree_tokenizer_postprocessor_flags_t flags =
      IREE_TOKENIZER_POSTPROCESSOR_FLAG_NONE;
  if (is_roberta) {
    static const iree_string_view_t kAllowedKeys[] = {
        IREE_SVL("type"),
        IREE_SVL("sep"),
        IREE_SVL("cls"),
        IREE_SVL("trim_offsets"),
        IREE_SVL("add_prefix_space"),
    };
    IREE_RETURN_IF_ERROR(iree_json_validate_object_keys(
        json, kAllowedKeys, IREE_ARRAYSIZE(kAllowedKeys)));
    IREE_RETURN_IF_ERROR(
        iree_tokenizer_parse_postprocessor_offsets(json, &flags));
  } else {
    static const iree_string_view_t kAllowedKeys[] = {
        IREE_SVL("type"),
        IREE_SVL("sep"),
        IREE_SVL("cls"),
    };
    IREE_RETURN_IF_ERROR(iree_json_validate_object_keys(
        json, kAllowedKeys, IREE_ARRAYSIZE(kAllowedKeys)));
  }

  iree_tokenizer_token_id_t cls_id = 0;
  iree_tokenizer_token_id_t sep_id = 0;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_parse_token_tuple(json, IREE_SV("cls"), &cls_id));
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_parse_token_tuple(json, IREE_SV("sep"), &sep_id));

  iree_tokenizer_postprocessor_template_t single = {
      .prefix_count = 1,
      .suffix_count = 1,
      .token_ids = {cls_id, sep_id},
  };
  iree_tokenizer_postprocessor_template_t pair = single;
  pair.infix_count = 1;
  pair.token_ids[2] = sep_id;
  if (is_roberta) {
    pair.infix_count = 2;
    pair.token_ids[3] = sep_id;
  } else {
    pair.sequence_b_type_id = 1;
    pair.type_ids[2] = 1;
  }
  return iree_tokenizer_postprocessor_initialize(&single, &pair, flags,
                                                 out_postprocessor);
}

//===----------------------------------------------------------------------===//
// ByteLevel
//===----------------------------------------------------------------------===//

// JSON: {"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,
//        "use_regex":true}
//
// No special tokens. Only offset trimming behavior.
static iree_status_t iree_tokenizer_parse_byte_level_postprocessor(
    iree_string_view_t json,
    iree_tokenizer_postprocessor_t* out_postprocessor) {
  static const iree_string_view_t kAllowedKeys[] = {
      IREE_SVL("type"),
      IREE_SVL("add_prefix_space"),
      IREE_SVL("trim_offsets"),
      IREE_SVL("use_regex"),
  };
  IREE_RETURN_IF_ERROR(iree_json_validate_object_keys(
      json, kAllowedKeys, IREE_ARRAYSIZE(kAllowedKeys)));

  // use_regex affects pre-tokenization only.
  iree_tokenizer_postprocessor_flags_t flags =
      IREE_TOKENIZER_POSTPROCESSOR_FLAG_NONE;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_parse_postprocessor_offsets(json, &flags));
  iree_tokenizer_postprocessor_template_t empty = {0};
  return iree_tokenizer_postprocessor_initialize(&empty, /*pair_template=*/NULL,
                                                 flags, out_postprocessor);
}

//===----------------------------------------------------------------------===//
// TemplateProcessing
//===----------------------------------------------------------------------===//

// Phase tracking for walking piece arrays.
typedef enum {
  IREE_TEMPLATE_PHASE_PREFIX = 0,
  IREE_TEMPLATE_PHASE_INFIX,
  IREE_TEMPLATE_PHASE_SUFFIX,
} iree_template_phase_t;

// Compile in output order. The encoder visits A once for a single input and
// A then B for a pair. No runtime interpretation of pieces is required.
typedef struct iree_template_compile_context_t {
  // Destination for special tokens and sequence type IDs.
  iree_tokenizer_postprocessor_template_t* template_out;
  // Entries used to expand each SpecialToken name into one or more IDs.
  iree_string_view_t special_tokens_value;
  // Phase receiving the next special token.
  iree_template_phase_t phase;
  // Whether sequence B must follow A.
  bool is_pair;
  // Type ID shared by all IDs expanded from the current piece.
  uint8_t type_id;
} iree_template_compile_context_t;

static iree_status_t iree_tokenizer_template_append_id(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  iree_template_compile_context_t* context =
      (iree_template_compile_context_t*)user_data;
  iree_tokenizer_postprocessor_template_t* t = context->template_out;
  const uint32_t total = iree_tokenizer_postprocessor_template_total_count(t);
  if (total >= IREE_TOKENIZER_POSTPROCESSOR_MAX_PIECES) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "template exceeds maximum of %u special token IDs",
                            (unsigned)IREE_TOKENIZER_POSTPROCESSOR_MAX_PIECES);
  }
  IREE_RETURN_IF_ERROR(iree_tokenizer_parse_postprocessor_token_id(
      type, value, &t->token_ids[total]));
  t->type_ids[total] = context->type_id;
  switch (context->phase) {
    case IREE_TEMPLATE_PHASE_PREFIX:
      ++t->prefix_count;
      break;
    case IREE_TEMPLATE_PHASE_INFIX:
      ++t->infix_count;
      break;
    case IREE_TEMPLATE_PHASE_SUFFIX:
      ++t->suffix_count;
      break;
  }
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_template_emit_special_token(
    iree_template_compile_context_t* context, iree_string_view_t name) {
  iree_string_view_t entry = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_tokenizer_require_postprocessor_field(
      context->special_tokens_value, name, IREE_JSON_VALUE_TYPE_OBJECT,
      &entry));
  iree_string_view_t ids = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_tokenizer_require_postprocessor_field(
      entry, IREE_SV("ids"), IREE_JSON_VALUE_TYPE_ARRAY, &ids));

  const uint32_t start =
      iree_tokenizer_postprocessor_template_total_count(context->template_out);
  IREE_RETURN_IF_ERROR(
      iree_status_annotate(iree_json_enumerate_array_typed(
                               ids, iree_tokenizer_template_append_id, context),
                           name));
  if (iree_tokenizer_postprocessor_template_total_count(
          context->template_out) == start) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "special token '%.*s' has empty ids array",
                            (int)name.size, name.data);
  }
  return iree_ok_status();
}

// Each piece is an externally tagged Sequence or SpecialToken object.
typedef struct iree_template_piece_t {
  // Object containing the string id and integer type_id.
  iree_string_view_t value;
  // True for Sequence and false for SpecialToken.
  bool is_sequence;
} iree_template_piece_t;

static iree_status_t iree_tokenizer_template_visit_tag(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  iree_template_piece_t* piece = (iree_template_piece_t*)user_data;
  bool is_sequence = iree_string_view_equal(key, IREE_SV("Sequence"));
  if (piece->value.data || type != IREE_JSON_VALUE_TYPE_OBJECT ||
      (!is_sequence && !iree_string_view_equal(key, IREE_SV("SpecialToken")))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected one Sequence or SpecialToken object");
  }
  piece->is_sequence = is_sequence;
  piece->value = value;
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_template_piece_visitor(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  iree_template_compile_context_t* context =
      (iree_template_compile_context_t*)user_data;
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected template piece object at index %zu",
                            index);
  }
  iree_template_piece_t piece = {0};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      value, iree_tokenizer_template_visit_tag, &piece));
  if (!piece.value.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "empty template piece at index %zu", index);
  }

  iree_string_view_t id = iree_string_view_empty();
  iree_string_view_t type_id_value = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_tokenizer_require_postprocessor_field(
      piece.value, IREE_SV("id"), IREE_JSON_VALUE_TYPE_STRING, &id));
  IREE_RETURN_IF_ERROR(iree_tokenizer_require_postprocessor_field(
      piece.value, IREE_SV("type_id"), IREE_JSON_VALUE_TYPE_NUMBER,
      &type_id_value));
  uint64_t type_id = 0;
  IREE_RETURN_IF_ERROR(iree_json_parse_uint64(type_id_value, &type_id));
  if (type_id > UINT8_MAX) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "type ID %" PRIu64 " outside [0, %u]", type_id,
                            (unsigned)UINT8_MAX);
  }
  context->type_id = (uint8_t)type_id;
  if (!piece.is_sequence) {
    return iree_tokenizer_template_emit_special_token(context, id);
  }

  if (iree_string_view_equal(id, IREE_SV("A"))) {
    if (context->phase != IREE_TEMPLATE_PHASE_PREFIX) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "duplicate Sequence A in template");
    }
    context->template_out->sequence_a_type_id = context->type_id;
    context->phase = context->is_pair ? IREE_TEMPLATE_PHASE_INFIX
                                      : IREE_TEMPLATE_PHASE_SUFFIX;
  } else if (iree_string_view_equal(id, IREE_SV("B"))) {
    if (!context->is_pair || context->phase == IREE_TEMPLATE_PHASE_PREFIX) {
      return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "Sequence B must follow A in a pair template");
    }
    if (context->phase == IREE_TEMPLATE_PHASE_SUFFIX) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "duplicate Sequence B in template");
    }
    context->template_out->sequence_b_type_id = context->type_id;
    context->phase = IREE_TEMPLATE_PHASE_SUFFIX;
  } else {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unknown Sequence id '%.*s' (expected A or B)",
                            (int)id.size, id.data);
  }
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_compile_template_pieces(
    iree_string_view_t pieces, iree_string_view_t special_tokens, bool is_pair,
    iree_tokenizer_postprocessor_template_t* out_template) {
  iree_template_compile_context_t context = {
      .template_out = out_template,
      .special_tokens_value = special_tokens,
      .phase = IREE_TEMPLATE_PHASE_PREFIX,
      .is_pair = is_pair,
  };
  IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
      pieces, iree_tokenizer_template_piece_visitor, &context));
  // An explicitly empty pair is the runtime's pass-through pair template.
  if (is_pair && context.phase == IREE_TEMPLATE_PHASE_PREFIX &&
      !out_template->prefix_count) {
    return iree_ok_status();
  }
  if (context.phase != IREE_TEMPLATE_PHASE_SUFFIX) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED, "template must include Sequence %s",
        context.phase == IREE_TEMPLATE_PHASE_PREFIX ? "A" : "B");
  }
  return iree_ok_status();
}

// JSON: {"type":"TemplateProcessing",
//        "single":[...pieces...],
//        "pair":[...pieces...],
//        "special_tokens":{...map...}}
static iree_status_t iree_tokenizer_parse_template_postprocessor(
    iree_string_view_t json,
    iree_tokenizer_postprocessor_t* out_postprocessor) {
  static const iree_string_view_t kAllowedKeys[] = {
      IREE_SVL("type"),
      IREE_SVL("single"),
      IREE_SVL("pair"),
      IREE_SVL("special_tokens"),
  };
  IREE_RETURN_IF_ERROR(iree_json_validate_object_keys(
      json, kAllowedKeys, IREE_ARRAYSIZE(kAllowedKeys)));

  // All three fields are required for TemplateProcessing.
  iree_string_view_t single_value = iree_string_view_empty();
  iree_string_view_t pair_value = iree_string_view_empty();
  iree_string_view_t special_tokens_value = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_tokenizer_require_postprocessor_field(
      json, IREE_SV("single"), IREE_JSON_VALUE_TYPE_ARRAY, &single_value));
  IREE_RETURN_IF_ERROR(iree_tokenizer_require_postprocessor_field(
      json, IREE_SV("pair"), IREE_JSON_VALUE_TYPE_ARRAY, &pair_value));
  IREE_RETURN_IF_ERROR(iree_tokenizer_require_postprocessor_field(
      json, IREE_SV("special_tokens"), IREE_JSON_VALUE_TYPE_OBJECT,
      &special_tokens_value));

  // Compile single template.
  iree_tokenizer_postprocessor_template_t single_template = {0};
  IREE_RETURN_IF_ERROR(iree_status_annotate(
      iree_tokenizer_compile_template_pieces(single_value, special_tokens_value,
                                             /*is_pair=*/false,
                                             &single_template),
      IREE_SV("in TemplateProcessing single template")));

  // Compile pair template.
  iree_tokenizer_postprocessor_template_t pair_template = {0};
  IREE_RETURN_IF_ERROR(iree_status_annotate(
      iree_tokenizer_compile_template_pieces(pair_value, special_tokens_value,
                                             /*is_pair=*/true, &pair_template),
      IREE_SV("in TemplateProcessing pair template")));

  return iree_tokenizer_postprocessor_initialize(
      &single_template, &pair_template, IREE_TOKENIZER_POSTPROCESSOR_FLAG_NONE,
      out_postprocessor);
}

//===----------------------------------------------------------------------===//
// Sequence
//===----------------------------------------------------------------------===//

// A Sequence can merge offset settings with one template. Descend through
// nested Sequences so a child containing only ByteLevel never hides a later
// token-producing child.
static iree_status_t iree_tokenizer_sequence_processor_visitor(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  iree_tokenizer_postprocessor_t* result =
      (iree_tokenizer_postprocessor_t*)user_data;
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected processor object at index %zu", index);
  }
  iree_tokenizer_postprocessor_t child;
  IREE_RETURN_IF_ERROR(iree_status_annotate_f(
      iree_tokenizer_huggingface_parse_postprocessor(value, &child),
      "in Sequence processor at index %zu", index));
  // All HuggingFace processors with a token template define a pair.
  if (child.has_pair) {
    if (result->has_pair) {
      return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "multiple token templates in Sequence");
    }
    child.flags |= result->flags;
    *result = child;
  } else {
    result->flags |= child.flags;
  }
  return iree_ok_status();
}

// JSON: {"type":"Sequence","processors":[...]}
static iree_status_t iree_tokenizer_parse_sequence_postprocessor(
    iree_string_view_t json,
    iree_tokenizer_postprocessor_t* out_postprocessor) {
  static const iree_string_view_t kAllowedKeys[] = {
      IREE_SVL("type"),
      IREE_SVL("processors"),
  };
  IREE_RETURN_IF_ERROR(iree_json_validate_object_keys(
      json, kAllowedKeys, IREE_ARRAYSIZE(kAllowedKeys)));

  iree_string_view_t processors = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_tokenizer_require_postprocessor_field(
      json, IREE_SV("processors"), IREE_JSON_VALUE_TYPE_ARRAY, &processors));
  iree_tokenizer_postprocessor_t result = {0};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
      processors, iree_tokenizer_sequence_processor_visitor, &result));
  *out_postprocessor = result;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Top-Level Dispatch
//===----------------------------------------------------------------------===//

iree_status_t iree_tokenizer_huggingface_parse_postprocessor(
    iree_string_view_t postprocessor_value,
    iree_tokenizer_postprocessor_t* out_postprocessor) {
  IREE_ASSERT_ARGUMENT(out_postprocessor);
  memset(out_postprocessor, 0, sizeof(*out_postprocessor));

  // Handle null/empty (no post-processor configured).
  if (postprocessor_value.size == 0 ||
      iree_string_view_equal(postprocessor_value, IREE_SV("null"))) {
    return iree_ok_status();
  }

  // Get the type discriminator.
  iree_string_view_t type_str = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_tokenizer_require_postprocessor_field(
      postprocessor_value, IREE_SV("type"), IREE_JSON_VALUE_TYPE_STRING,
      &type_str));

  iree_status_t status;
  if (iree_string_view_equal(type_str, IREE_SV("BertProcessing"))) {
    status = iree_tokenizer_parse_bert_postprocessor(
        postprocessor_value, /*is_roberta=*/false, out_postprocessor);
  } else if (iree_string_view_equal(type_str, IREE_SV("RobertaProcessing"))) {
    status = iree_tokenizer_parse_bert_postprocessor(
        postprocessor_value, /*is_roberta=*/true, out_postprocessor);
  } else if (iree_string_view_equal(type_str, IREE_SV("ByteLevel"))) {
    status = iree_tokenizer_parse_byte_level_postprocessor(postprocessor_value,
                                                           out_postprocessor);
  } else if (iree_string_view_equal(type_str, IREE_SV("TemplateProcessing"))) {
    status = iree_tokenizer_parse_template_postprocessor(postprocessor_value,
                                                         out_postprocessor);
  } else if (iree_string_view_equal(type_str, IREE_SV("Sequence"))) {
    status = iree_tokenizer_parse_sequence_postprocessor(postprocessor_value,
                                                         out_postprocessor);
  } else {
    status = iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "unsupported post_processor type \"%.*s\"",
                              (int)type_str.size, type_str.data);
  }

  if (!iree_status_is_ok(status)) {
    status =
        iree_status_annotate_f(status, "parsing post_processor type \"%.*s\"",
                               (int)type_str.size, type_str.data);
  }
  return status;
}
