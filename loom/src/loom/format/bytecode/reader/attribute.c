// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/format/bytecode/reader/attribute.h"

#include <string.h>

#include "iree/base/internal/unicode.h"
#include "loom/error/error_catalog.h"
#include "loom/format/bytecode/reader/type.h"
#include "loom/ir/type_descriptor.h"

bool loom_bytecode_attribute_read_bytes(loom_bytecode_reader_decoder_t* decoder,
                                        loom_bytecode_reader_cursor_t* cursor,
                                        loom_bytecode_attr_kind_t kind,
                                        loom_attribute_t* out_attr) {
  const uint64_t offset = loom_bytecode_reader_cursor_absolute_position(cursor);
  uint64_t byte_length = 0;
  LOOM_BYTECODE_RETURN_IF_REJECTED(
      loom_bytecode_reader_read_uvarint(decoder, cursor, &byte_length));
  if (byte_length > UINT32_MAX || byte_length > IREE_HOST_SIZE_MAX) {
    return loom_bytecode_reader_emit_count_exceeds(
        decoder, IREE_SV("bytes_attribute"), byte_length, UINT32_MAX, offset);
  }
  iree_const_byte_span_t bytes = iree_const_byte_span_empty();
  LOOM_BYTECODE_RETURN_IF_REJECTED(
      loom_bytecode_reader_read_span(decoder, cursor, byte_length, &bytes));
  *out_attr = loom_attr_bytes(bytes.data, (uint32_t)bytes.data_length);
  if (kind == LOOM_BYTECODE_ATTR_UTF8) {
    if (!iree_unicode_utf8_validate(iree_make_string_view(
            (const char*)bytes.data, bytes.data_length))) {
      return loom_bytecode_reader_emit_invalid_field(
          decoder, cursor->range_name, IREE_SV("attribute"), 0,
          IREE_SV("utf8_data"), offset,
          IREE_SV("attribute_payload_is_not_valid_utf_8"));
    }
    out_attr->flags = LOOM_ATTR_BYTES_UTF8;
  }
  return true;
}

bool loom_bytecode_skip_type_bindings(loom_bytecode_reader_decoder_t* decoder,
                                      loom_bytecode_reader_cursor_t* cursor) {
  uint64_t length = 0;
  LOOM_BYTECODE_RETURN_IF_REJECTED(
      loom_bytecode_reader_read_uvarint(decoder, cursor, &length));
  iree_const_byte_span_t unused;
  return loom_bytecode_reader_read_span(decoder, cursor, length, &unused);
}

typedef enum loom_bytecode_attribute_value_domain_e {
  LOOM_BYTECODE_ATTRIBUTE_VALUE_DOMAIN_NAMED = 0,
  LOOM_BYTECODE_ATTRIBUTE_VALUE_DOMAIN_SSA = 1,
  LOOM_BYTECODE_ATTRIBUTE_VALUE_DOMAIN_NONE = 2,
} loom_bytecode_attribute_value_domain_t;

typedef struct loom_bytecode_attribute_validation_scope_t {
  // Concrete wire namespace used by predicate VALUE arguments.
  loom_bytecode_attribute_value_domain_t value_domain;
  // SSA validation bounds when |value_domain| selects SSA numbers.
  loom_bytecode_attribute_ssa_validation_scope_t ssa;
  // Completed-node bound for TYPE parameters in a scoped record, or NULL
  // when TYPE attributes carry their ordinary type-reference grammar.
  const uint64_t* completed_type_count;
} loom_bytecode_attribute_validation_scope_t;

static bool loom_bytecode_attribute_validate_string_ref(
    const loom_bytecode_attribute_validator_t* validator, uint64_t string_id,
    iree_string_view_t field_name, uint64_t offset,
    iree_string_view_t* out_string) {
  const loom_bytecode_reader_module_view_t* module_view =
      validator->module_view;
  if (string_id >= module_view->strings.count) {
    const loom_diagnostic_param_t params[] = {
        loom_param_string(field_name),
        loom_param_u64(string_id),
        loom_param_u64(module_view->strings.count),
    };
    return loom_bytecode_reader_emit_error(validator->decoder,
                                           LOOM_ERR_BYTECODE_010, params,
                                           IREE_ARRAYSIZE(params), offset, 0);
  }
  *out_string = module_view->strings.values[string_id];
  return true;
}

static bool loom_bytecode_attribute_validate_type_ref(
    const loom_bytecode_attribute_validator_t* validator, uint64_t type_id,
    iree_host_size_t available_type_count, uint64_t offset) {
  if (type_id >= available_type_count) {
    return loom_bytecode_reader_emit_table_ref(validator->decoder,
                                               IREE_SV("TYPES"), type_id,
                                               available_type_count, offset);
  }
  return true;
}

static bool loom_bytecode_attribute_validate_encoding_ref(
    const loom_bytecode_attribute_validator_t* validator, uint64_t encoding_id,
    uint64_t offset) {
  const iree_host_size_t encoding_count =
      validator->module_view->encodings.count;
  if (encoding_id == 0 || encoding_id > encoding_count) {
    return loom_bytecode_reader_emit_table_ref(
        validator->decoder, IREE_SV("ENCODINGS"), encoding_id, encoding_count,
        offset);
  }
  return true;
}

static bool loom_bytecode_attribute_emit_invalid_ssa_value(
    loom_bytecode_reader_decoder_t* decoder, iree_string_view_t symbol_name,
    uint64_t offset) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(symbol_name),
      loom_param_u64(offset),
      loom_param_string(
          IREE_SV("predicate value reference must target a previously defined "
                  "value")),
  };
  return loom_bytecode_reader_emit_error(decoder, LOOM_ERR_BYTECODE_016, params,
                                         IREE_ARRAYSIZE(params), offset, 0);
}

uint8_t loom_bytecode_attribute_find_parameter_index(
    const loom_attr_descriptor_t* parameter_descriptors,
    uint8_t parameter_count, iree_string_view_t parameter_name,
    uint8_t start_index) {
  uint8_t relative_index = LOOM_ATTR_INDEX_NONE;
  const loom_attr_descriptor_t* descriptor = loom_attr_descriptor_find_by_name(
      parameter_descriptors + start_index,
      (uint8_t)(parameter_count - start_index), parameter_name,
      &relative_index);
  return descriptor ? (uint8_t)(start_index + relative_index)
                    : LOOM_ATTR_INDEX_NONE;
}

bool loom_bytecode_attribute_read_predicate(
    loom_bytecode_reader_decoder_t* decoder,
    loom_bytecode_reader_cursor_t* cursor, uint64_t predicate_index,
    loom_bytecode_wire_predicate_t* out_predicate) {
  loom_bytecode_wire_predicate_t predicate = {0};
  const uint64_t kind_offset =
      loom_bytecode_reader_cursor_absolute_position(cursor);
  LOOM_BYTECODE_RETURN_IF_REJECTED(
      loom_bytecode_reader_read_u8(decoder, cursor, &predicate.value.kind));
  if (predicate.value.kind >= LOOM_PREDICATE_COUNT_) {
    return loom_bytecode_reader_emit_enum_value(
        decoder, IREE_SV("predicate_kind"), predicate.value.kind,
        LOOM_PREDICATE_COUNT_, kind_offset);
  }
  LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_u8(
      decoder, cursor, &predicate.value.arg_count));
  const uint8_t expected_arg_count =
      loom_predicate_kind_argument_count(predicate.value.kind);
  if (predicate.value.arg_count != expected_arg_count ||
      predicate.value.arg_count > IREE_ARRAYSIZE(predicate.value.args)) {
    return loom_bytecode_reader_emit_invalid_field(
        decoder, cursor->range_name, IREE_SV("predicate"), predicate_index,
        IREE_SV("arg_count"), kind_offset + 1,
        IREE_SV("predicate_arity_does_not_match_its_kind"));
  }
  for (uint8_t i = 0; i < predicate.value.arg_count; ++i) {
    const uint64_t tag_offset =
        loom_bytecode_reader_cursor_absolute_position(cursor);
    LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_u8(
        decoder, cursor, &predicate.value.arg_tags[i]));
    predicate.argument_offsets[i] =
        loom_bytecode_reader_cursor_absolute_position(cursor);
    switch (predicate.value.arg_tags[i]) {
      case LOOM_PRED_ARG_VALUE: {
        LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_uvarint(
            decoder, cursor, &predicate.value_numbers[i]));
        break;
      }
      case LOOM_PRED_ARG_F64: {
        uint64_t bits;
        LOOM_BYTECODE_RETURN_IF_REJECTED(
            loom_bytecode_reader_read_u64_le(decoder, cursor, &bits));
        predicate.value.args[i] = (int64_t)bits;
        break;
      }
      case LOOM_PRED_ARG_CONST: {
        LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_svarint(
            decoder, cursor, &predicate.value.args[i]));
        break;
      }
      default:
        return loom_bytecode_reader_emit_enum_value(
            decoder, IREE_SV("predicate_arg_tag"), predicate.value.arg_tags[i],
            LOOM_PRED_ARG_COUNT_, tag_offset);
    }
  }
  *out_predicate = predicate;
  return true;
}

bool loom_bytecode_attribute_read_predicate_count(
    loom_bytecode_reader_decoder_t* decoder,
    loom_bytecode_reader_cursor_t* cursor, uint16_t* out_predicate_count) {
  const uint64_t count_offset =
      loom_bytecode_reader_cursor_absolute_position(cursor);
  uint64_t predicate_count = 0;
  LOOM_BYTECODE_RETURN_IF_REJECTED(
      loom_bytecode_reader_read_uvarint(decoder, cursor, &predicate_count));
  if (predicate_count > UINT16_MAX || predicate_count > IREE_HOST_SIZE_MAX) {
    return loom_bytecode_reader_emit_count_exceeds(
        decoder, IREE_SV("predicate_list"), predicate_count, UINT16_MAX,
        count_offset);
  }
  LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_validate_count_bytes(
      decoder, cursor, IREE_SV("predicate_list"), predicate_count,
      /*minimum_entry_length=*/2, /*minimum_trailing_length=*/0, count_offset));
  *out_predicate_count = (uint16_t)predicate_count;
  return true;
}

bool loom_bytecode_attribute_read_signed_enum_set(
    loom_bytecode_reader_decoder_t* decoder,
    loom_bytecode_reader_cursor_t* cursor,
    const loom_attr_descriptor_t* descriptor,
    loom_bytecode_wire_signed_enum_set_t* out_set) {
  const uint64_t payload_offset =
      loom_bytecode_reader_cursor_absolute_position(cursor);
  if (!descriptor || descriptor->attr_kind != LOOM_ATTR_SIGNED_ENUM_SET ||
      iree_any_bit_set(descriptor->flags, LOOM_ATTR_OPEN_ENUM)) {
    return loom_bytecode_reader_emit_invalid_field(
        decoder, cursor->range_name, IREE_SV("attribute"), 0,
        IREE_SV("signed_enum_set"), payload_offset,
        IREE_SV("signed_enum_set_requires_a_closed_descriptor_backed_field"));
  }

  loom_bytecode_wire_signed_enum_set_t set = {0};
  LOOM_BYTECODE_RETURN_IF_REJECTED(
      loom_bytecode_reader_read_u8(decoder, cursor, &set.word_count));
  if (set.word_count > LOOM_SIGNED_ENUM_SET_MAX_WORD_COUNT) {
    return loom_bytecode_reader_emit_count_exceeds(
        decoder, IREE_SV("signed_enum_set_word_count"), set.word_count,
        LOOM_SIGNED_ENUM_SET_MAX_WORD_COUNT, payload_offset);
  }
  for (iree_host_size_t i = 0; i < (iree_host_size_t)set.word_count * 2; ++i) {
    LOOM_BYTECODE_RETURN_IF_REJECTED(
        loom_bytecode_reader_read_u64_le(decoder, cursor, &set.words[i]));
  }

  const uint64_t* negative_words = set.words + set.word_count;
  for (iree_host_size_t i = 0; i < set.word_count; ++i) {
    if ((set.words[i] & negative_words[i]) != 0) {
      return loom_bytecode_reader_emit_invalid_field(
          decoder, cursor->range_name, IREE_SV("attribute"), 0,
          IREE_SV("signed_enum_set"), payload_offset,
          IREE_SV("signed_enum_set_contains_contradictory_assertions"));
    }
  }
  if (set.word_count > 0 && set.words[set.word_count - 1] == 0 &&
      negative_words[set.word_count - 1] == 0) {
    return loom_bytecode_reader_emit_invalid_field(
        decoder, cursor->range_name, IREE_SV("attribute"), 0,
        IREE_SV("signed_enum_set"), payload_offset,
        IREE_SV("signed_enum_set_is_not_canonically_trimmed"));
  }

  const loom_signed_enum_set_t value =
      loom_make_signed_enum_set(set.words, set.word_count);
  for (iree_host_size_t i = 0; i < 256; ++i) {
    if (!loom_signed_enum_set_contains_positive(value, (uint8_t)i) &&
        !loom_signed_enum_set_contains_negative(value, (uint8_t)i)) {
      continue;
    }
    if (!loom_attr_descriptor_has_enum_case(descriptor, (uint8_t)i)) {
      return loom_bytecode_reader_emit_invalid_field(
          decoder, cursor->range_name, IREE_SV("attribute"), 0,
          IREE_SV("signed_enum_set"), payload_offset,
          IREE_SV("signed_enum_set_value_is_not_declared"));
    }
  }

  *out_set = set;
  return true;
}

static bool loom_bytecode_attribute_retain_predicate_list(
    loom_bytecode_attribute_validator_t* validator,
    loom_bytecode_reader_cursor_t* cursor,
    const loom_bytecode_attribute_validation_scope_t* scope,
    iree_arena_allocator_t* retained_arena,
    const loom_predicate_t** out_predicates, uint16_t* out_predicate_count) {
  uint16_t predicate_count = 0;
  LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_attribute_read_predicate_count(
      validator->decoder, cursor, &predicate_count));
  loom_predicate_t* predicates = NULL;
  if (retained_arena != NULL && predicate_count != 0) {
    LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_check_status(
        validator->decoder,
        iree_arena_allocate_array(retained_arena, predicate_count,
                                  sizeof(*predicates), (void**)&predicates)));
  }
  for (uint16_t predicate_index = 0; predicate_index < predicate_count;
       ++predicate_index) {
    loom_bytecode_wire_predicate_t predicate;
    LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_attribute_read_predicate(
        validator->decoder, cursor, predicate_index, &predicate));
    for (uint8_t i = 0; i < predicate.value.arg_count; ++i) {
      if (predicate.value.arg_tags[i] != LOOM_PRED_ARG_VALUE) {
        continue;
      }
      const uint64_t value_number = predicate.value_numbers[i];
      if (scope->value_domain == LOOM_BYTECODE_ATTRIBUTE_VALUE_DOMAIN_NONE) {
        return loom_bytecode_reader_emit_invalid_field(
            validator->decoder, cursor->range_name, IREE_SV("type"), 0,
            IREE_SV("predicate_value"), predicate.argument_offsets[i],
            IREE_SV("ssa_predicates_require_a_scoped_type"));
      } else if (scope->value_domain ==
                 LOOM_BYTECODE_ATTRIBUTE_VALUE_DOMAIN_NAMED) {
        iree_string_view_t unused = iree_string_view_empty();
        LOOM_BYTECODE_RETURN_IF_REJECTED(
            loom_bytecode_attribute_validate_string_ref(
                validator, value_number, IREE_SV("predicate_value_name"),
                predicate.argument_offsets[i], &unused));
      } else if (value_number >= scope->ssa.value_count) {
        return loom_bytecode_attribute_emit_invalid_ssa_value(
            validator->decoder, scope->ssa.symbol_name,
            predicate.argument_offsets[i]);
      }
      predicate.value.args[i] = (int64_t)value_number;
    }
    if (predicates != NULL) {
      predicates[predicate_index] = predicate.value;
    }
  }
  if (out_predicates != NULL) {
    *out_predicates = predicates;
  }
  *out_predicate_count = predicate_count;
  return true;
}

bool loom_bytecode_attribute_validate_kind(
    loom_bytecode_reader_decoder_t* decoder,
    const loom_bytecode_reader_cursor_t* cursor,
    const loom_attr_descriptor_t* descriptor, loom_bytecode_attr_kind_t kind) {
  // Wire kinds and native attribute kinds have independent numbering. UTF8
  // carries the BYTES payload kind with an additional validated form flag.
  static const uint8_t native_kinds[] = {
      [LOOM_BYTECODE_ATTR_I64] = LOOM_ATTR_I64,
      [LOOM_BYTECODE_ATTR_F64] = LOOM_ATTR_F64,
      [LOOM_BYTECODE_ATTR_STRING] = LOOM_ATTR_STRING,
      [LOOM_BYTECODE_ATTR_BOOL] = LOOM_ATTR_BOOL,
      [LOOM_BYTECODE_ATTR_ENUM] = LOOM_ATTR_ENUM,
      [LOOM_BYTECODE_ATTR_I64_ARRAY] = LOOM_ATTR_I64_ARRAY,
      [LOOM_BYTECODE_ATTR_SYMBOL] = LOOM_ATTR_SYMBOL,
      [LOOM_BYTECODE_ATTR_TYPE] = LOOM_ATTR_TYPE,
      [LOOM_BYTECODE_ATTR_PREDICATE_LIST] = LOOM_ATTR_PREDICATE_LIST,
      [LOOM_BYTECODE_ATTR_DICT] = LOOM_ATTR_DICT,
      [LOOM_BYTECODE_ATTR_ENCODING] = LOOM_ATTR_ENCODING,
      [LOOM_BYTECODE_ATTR_BYTES] = LOOM_ATTR_BYTES,
      [LOOM_BYTECODE_ATTR_SCOPED_ENUM] = LOOM_ATTR_SCOPED_ENUM,
      [LOOM_BYTECODE_ATTR_ENUM_ARRAY] = LOOM_ATTR_ENUM_ARRAY,
      [LOOM_BYTECODE_ATTR_PARAMETERIZED] = LOOM_ATTR_PARAMETERIZED,
      [LOOM_BYTECODE_ATTR_PARAMETERIZED_ARRAY] = LOOM_ATTR_PARAMETERIZED_ARRAY,
      [LOOM_BYTECODE_ATTR_SIGNED_ENUM_SET] = LOOM_ATTR_SIGNED_ENUM_SET,
      [LOOM_BYTECODE_ATTR_SYMBOL_ARRAY] = LOOM_ATTR_SYMBOL_ARRAY,
      [LOOM_BYTECODE_ATTR_SYMBOL_SET] = LOOM_ATTR_SYMBOL_SET,
      [LOOM_BYTECODE_ATTR_STRING_ARRAY] = LOOM_ATTR_STRING_ARRAY,
      [LOOM_BYTECODE_ATTR_UTF8] = LOOM_ATTR_BYTES,
      [LOOM_BYTECODE_ATTR_F64_ARRAY] = LOOM_ATTR_F64_ARRAY,
  };
  static_assert(IREE_ARRAYSIZE(native_kinds) == LOOM_BYTECODE_ATTR_COUNT,
                "every wire kind must have a native attribute kind");
  if (descriptor && !loom_attr_descriptor_accepts_kind(
                        descriptor, (loom_attr_kind_t)native_kinds[kind])) {
    return loom_bytecode_reader_emit_invalid_field(
        decoder, cursor->range_name, IREE_SV("attribute"), 0,
        IREE_SV("value_kind"),
        loom_bytecode_reader_cursor_absolute_position(cursor),
        IREE_SV("attribute_kind_does_not_match_its_descriptor"));
  }
  return true;
}

static bool loom_bytecode_attribute_validate_at_depth(
    loom_bytecode_attribute_validator_t* validator,
    loom_bytecode_reader_cursor_t* cursor,
    const loom_attr_descriptor_t* descriptor, loom_bytecode_attr_kind_t kind,
    iree_host_size_t available_type_count,
    const loom_bytecode_attribute_validation_scope_t* scope,
    uint8_t aggregate_depth) {
  LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_attribute_validate_kind(
      validator->decoder, cursor, descriptor, kind));
  switch (kind) {
    case LOOM_BYTECODE_ATTR_I64: {
      int64_t value = 0;
      return loom_bytecode_reader_read_svarint(validator->decoder, cursor,
                                               &value);
    }
    case LOOM_BYTECODE_ATTR_F64: {
      uint64_t bits = 0;
      return loom_bytecode_reader_read_u64_le(validator->decoder, cursor,
                                              &bits);
    }
    case LOOM_BYTECODE_ATTR_F64_ARRAY: {
      const uint64_t count_offset =
          loom_bytecode_reader_cursor_absolute_position(cursor);
      uint64_t count = 0;
      LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_uvarint(
          validator->decoder, cursor, &count));
      if (count > UINT16_MAX) {
        return loom_bytecode_reader_emit_count_exceeds(
            validator->decoder, IREE_SV("f64_array"), count, UINT16_MAX,
            count_offset);
      }
      for (uint64_t i = 0; i < count; ++i) {
        uint64_t bits = 0;
        LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_u64_le(
            validator->decoder, cursor, &bits));
      }
      return true;
    }
    case LOOM_BYTECODE_ATTR_STRING:
    case LOOM_BYTECODE_ATTR_SCOPED_ENUM: {
      const uint64_t offset =
          loom_bytecode_reader_cursor_absolute_position(cursor);
      uint64_t string_id = 0;
      LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_uvarint(
          validator->decoder, cursor, &string_id));
      iree_string_view_t unused = iree_string_view_empty();
      return loom_bytecode_attribute_validate_string_ref(
          validator, string_id, IREE_SV("attribute_string"), offset, &unused);
    }
    case LOOM_BYTECODE_ATTR_ENUM: {
      uint8_t value = 0;
      return loom_bytecode_reader_read_u8(validator->decoder, cursor, &value);
    }
    case LOOM_BYTECODE_ATTR_BOOL: {
      const uint64_t offset =
          loom_bytecode_reader_cursor_absolute_position(cursor);
      uint8_t value = 0;
      LOOM_BYTECODE_RETURN_IF_REJECTED(
          loom_bytecode_reader_read_u8(validator->decoder, cursor, &value));
      if (value > 1) {
        return loom_bytecode_reader_emit_enum_value(
            validator->decoder, IREE_SV("bool_attribute"), value, 2, offset);
      }
      return true;
    }
    case LOOM_BYTECODE_ATTR_I64_ARRAY: {
      uint64_t count = 0;
      LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_uvarint(
          validator->decoder, cursor, &count));
      for (uint64_t i = 0; i < count; ++i) {
        int64_t value = 0;
        LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_svarint(
            validator->decoder, cursor, &value));
      }
      return true;
    }
    case LOOM_BYTECODE_ATTR_STRING_ARRAY: {
      const uint64_t count_offset =
          loom_bytecode_reader_cursor_absolute_position(cursor);
      uint64_t count = 0;
      LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_uvarint(
          validator->decoder, cursor, &count));
      if (count > UINT16_MAX) {
        return loom_bytecode_reader_emit_count_exceeds(
            validator->decoder, IREE_SV("string_array"), count, UINT16_MAX,
            count_offset);
      }
      for (uint64_t i = 0; i < count; ++i) {
        const uint64_t string_offset =
            loom_bytecode_reader_cursor_absolute_position(cursor);
        uint64_t string_id = 0;
        LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_uvarint(
            validator->decoder, cursor, &string_id));
        iree_string_view_t unused = iree_string_view_empty();
        LOOM_BYTECODE_RETURN_IF_REJECTED(
            loom_bytecode_attribute_validate_string_ref(
                validator, string_id, IREE_SV("string_array_element"),
                string_offset, &unused));
      }
      return true;
    }
    case LOOM_BYTECODE_ATTR_ENUM_ARRAY: {
      const uint64_t count_offset =
          loom_bytecode_reader_cursor_absolute_position(cursor);
      if (!descriptor || descriptor->attr_kind != LOOM_ATTR_ENUM_ARRAY) {
        return loom_bytecode_reader_emit_invalid_field(
            validator->decoder, cursor->range_name, IREE_SV("attribute"), 0,
            IREE_SV("enum_array"), count_offset,
            IREE_SV("enum_array_requires_a_descriptor_backed_field"));
      }
      uint64_t count = 0;
      LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_uvarint(
          validator->decoder, cursor, &count));
      if (count > UINT16_MAX) {
        return loom_bytecode_reader_emit_count_exceeds(
            validator->decoder, IREE_SV("enum_array"), count, UINT16_MAX,
            count_offset);
      }
      iree_const_byte_span_t unused = iree_const_byte_span_empty();
      return loom_bytecode_reader_read_span(validator->decoder, cursor, count,
                                            &unused);
    }
    case LOOM_BYTECODE_ATTR_SIGNED_ENUM_SET: {
      loom_bytecode_wire_signed_enum_set_t set;
      return loom_bytecode_attribute_read_signed_enum_set(
          validator->decoder, cursor, descriptor, &set);
    }
    case LOOM_BYTECODE_ATTR_BYTES:
    case LOOM_BYTECODE_ATTR_UTF8: {
      loom_attribute_t unused;
      return loom_bytecode_attribute_read_bytes(validator->decoder, cursor,
                                                kind, &unused);
    }
    case LOOM_BYTECODE_ATTR_SYMBOL: {
      const uint64_t offset =
          loom_bytecode_reader_cursor_absolute_position(cursor);
      uint64_t symbol_name_id = 0;
      LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_uvarint(
          validator->decoder, cursor, &symbol_name_id));
      iree_string_view_t unused = iree_string_view_empty();
      return loom_bytecode_attribute_validate_string_ref(
          validator, symbol_name_id, IREE_SV("attribute_symbol"), offset,
          &unused);
    }
    case LOOM_BYTECODE_ATTR_SYMBOL_ARRAY:
    case LOOM_BYTECODE_ATTR_SYMBOL_SET: {
      const bool is_set = kind == LOOM_BYTECODE_ATTR_SYMBOL_SET;
      const loom_attr_kind_t expected_kind =
          is_set ? LOOM_ATTR_SYMBOL_SET : LOOM_ATTR_SYMBOL_ARRAY;
      const iree_string_view_t collection_name =
          is_set ? IREE_SV("symbol_set") : IREE_SV("symbol_array");
      const uint64_t count_offset =
          loom_bytecode_reader_cursor_absolute_position(cursor);
      if (!descriptor || descriptor->attr_kind != expected_kind) {
        return loom_bytecode_reader_emit_invalid_field(
            validator->decoder, cursor->range_name, IREE_SV("attribute"), 0,
            collection_name, count_offset,
            IREE_SV("symbol_collection_requires_a_matching_descriptor"));
      }
      uint64_t count = 0;
      LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_uvarint(
          validator->decoder, cursor, &count));
      if (count > UINT16_MAX) {
        return loom_bytecode_reader_emit_count_exceeds(
            validator->decoder, collection_name, count, UINT16_MAX,
            count_offset);
      }
      iree_string_view_t previous_name = iree_string_view_empty();
      for (uint64_t i = 0; i < count; ++i) {
        const uint64_t name_offset =
            loom_bytecode_reader_cursor_absolute_position(cursor);
        uint64_t name_id = 0;
        LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_uvarint(
            validator->decoder, cursor, &name_id));
        iree_string_view_t name = iree_string_view_empty();
        LOOM_BYTECODE_RETURN_IF_REJECTED(
            loom_bytecode_attribute_validate_string_ref(
                validator, name_id, IREE_SV("symbol_collection_element"),
                name_offset, &name));
        if (is_set && i > 0 &&
            iree_string_view_compare(previous_name, name) >= 0) {
          return loom_bytecode_reader_emit_invalid_field(
              validator->decoder, cursor->range_name, collection_name, i,
              IREE_SV("symbol"), name_offset,
              IREE_SV("symbol_set_elements_are_not_sorted_and_unique"));
        }
        previous_name = name;
      }
      return true;
    }
    case LOOM_BYTECODE_ATTR_TYPE: {
      const uint64_t offset =
          loom_bytecode_reader_cursor_absolute_position(cursor);
      uint64_t type_id = 0;
      LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_uvarint(
          validator->decoder, cursor, &type_id));
      if (scope->completed_type_count) {
        return loom_bytecode_type_validate_completed_reference(
            validator->decoder, cursor, type_id, available_type_count,
            *scope->completed_type_count);
      }
      if (scope->value_domain == LOOM_BYTECODE_ATTRIBUTE_VALUE_DOMAIN_SSA) {
        if (type_id != 1) {
          LOOM_BYTECODE_RETURN_IF_REJECTED(
              loom_bytecode_attribute_validate_type_ref(
                  validator, type_id >> 1, available_type_count, offset));
        }
        return loom_bytecode_skip_type_bindings(validator->decoder, cursor);
      }
      LOOM_BYTECODE_RETURN_IF_REJECTED(
          loom_bytecode_attribute_validate_type_ref(
              validator, type_id, available_type_count, offset));
      return true;
    }
    case LOOM_BYTECODE_ATTR_PREDICATE_LIST: {
      uint16_t unused_predicate_count = 0;
      return loom_bytecode_attribute_retain_predicate_list(
          validator, cursor, scope, /*retained_arena=*/NULL,
          /*out_predicates=*/NULL, &unused_predicate_count);
    }
    case LOOM_BYTECODE_ATTR_DICT: {
      if (aggregate_depth >= LOOM_ATTR_AGGREGATE_MAX_NESTING_DEPTH) {
        return loom_bytecode_reader_emit_invalid_field(
            validator->decoder, cursor->range_name, IREE_SV("attribute"), 0,
            IREE_SV("aggregate_depth"),
            loom_bytecode_reader_cursor_absolute_position(cursor),
            IREE_SV("aggregate_attribute_nesting_exceeds_maximum_depth"));
      }
      uint64_t entry_count = 0;
      LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_uvarint(
          validator->decoder, cursor, &entry_count));
      iree_string_view_t previous_key = iree_string_view_empty();
      for (uint64_t i = 0; i < entry_count; ++i) {
        const uint64_t key_offset =
            loom_bytecode_reader_cursor_absolute_position(cursor);
        uint64_t key_id = 0;
        LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_uvarint(
            validator->decoder, cursor, &key_id));
        iree_string_view_t key = iree_string_view_empty();
        LOOM_BYTECODE_RETURN_IF_REJECTED(
            loom_bytecode_attribute_validate_string_ref(
                validator, key_id, IREE_SV("dict_key"), key_offset, &key));
        if (i > 0 && iree_string_view_compare(key, previous_key) <= 0) {
          return loom_bytecode_reader_emit_invalid_field(
              validator->decoder, cursor->range_name, IREE_SV("dict"), i,
              IREE_SV("key_id"), key_offset,
              IREE_SV("dictionary_keys_are_not_in_canonical_order"));
        }
        previous_key = key;
        loom_bytecode_attr_kind_t value_kind = LOOM_BYTECODE_ATTR_I64;
        LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_attribute_read_kind(
            validator->decoder, cursor, &value_kind));
        LOOM_BYTECODE_RETURN_IF_REJECTED(
            loom_bytecode_attribute_validate_at_depth(
                validator, cursor, /*descriptor=*/NULL, value_kind,
                available_type_count, scope, aggregate_depth + 1));
      }
      return true;
    }
    case LOOM_BYTECODE_ATTR_ENCODING: {
      const uint64_t offset =
          loom_bytecode_reader_cursor_absolute_position(cursor);
      uint64_t encoding_id = 0;
      LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_uvarint(
          validator->decoder, cursor, &encoding_id));
      return loom_bytecode_attribute_validate_encoding_ref(validator,
                                                           encoding_id, offset);
    }
    case LOOM_BYTECODE_ATTR_PARAMETERIZED: {
      if (aggregate_depth >= LOOM_ATTR_AGGREGATE_MAX_NESTING_DEPTH) {
        return loom_bytecode_reader_emit_invalid_field(
            validator->decoder, cursor->range_name, IREE_SV("attribute"), 0,
            IREE_SV("aggregate_depth"),
            loom_bytecode_reader_cursor_absolute_position(cursor),
            IREE_SV("aggregate_attribute_nesting_exceeds_maximum_depth"));
      }
      const uint64_t family_offset =
          loom_bytecode_reader_cursor_absolute_position(cursor);
      uint64_t family_name_id = 0;
      LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_uvarint(
          validator->decoder, cursor, &family_name_id));
      iree_string_view_t family_name = iree_string_view_empty();
      LOOM_BYTECODE_RETURN_IF_REJECTED(
          loom_bytecode_attribute_validate_string_ref(
              validator, family_name_id, IREE_SV("parameterized_family"),
              family_offset, &family_name));
      const loom_parameterized_attr_descriptor_t* family_descriptor =
          loom_context_lookup_parameterized_attr_by_name(validator->context,
                                                         family_name);
      if (!family_descriptor) {
        return loom_bytecode_reader_emit_invalid_field(
            validator->decoder, cursor->range_name, IREE_SV("attribute"), 0,
            IREE_SV("family_name"), family_offset,
            IREE_SV("parameterized_attribute_family_is_not_registered"));
      }
      if (descriptor && descriptor->attr_kind != LOOM_ATTR_PARAMETERIZED) {
        return loom_bytecode_reader_emit_invalid_field(
            validator->decoder, cursor->range_name, IREE_SV("attribute"), 0,
            IREE_SV("family_name"), family_offset,
            IREE_SV("parameterized_attribute_does_not_match_field_kind"));
      }
      if (descriptor &&
          descriptor->reference.parameterized_attr_kind !=
              LOOM_PARAMETERIZED_ATTR_KIND_ANY &&
          descriptor->reference.parameterized_attr_kind !=
              family_descriptor->kind) {
        return loom_bytecode_reader_emit_invalid_field(
            validator->decoder, cursor->range_name, IREE_SV("attribute"), 0,
            IREE_SV("family_name"), family_offset,
            IREE_SV("parameterized_attribute_family_does_not_match_field_"
                    "contract"));
      }
      const uint64_t present_count_offset =
          loom_bytecode_reader_cursor_absolute_position(cursor);
      uint64_t present_count = 0;
      LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_uvarint(
          validator->decoder, cursor, &present_count));
      if (present_count > family_descriptor->parameter_count) {
        return loom_bytecode_reader_emit_count_exceeds(
            validator->decoder, IREE_SV("parameterized_parameters"),
            present_count, family_descriptor->parameter_count,
            present_count_offset);
      }
      uint8_t next_parameter_index = 0;
      for (uint64_t i = 0; i < present_count; ++i) {
        const uint64_t parameter_offset =
            loom_bytecode_reader_cursor_absolute_position(cursor);
        uint64_t parameter_name_id = 0;
        LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_uvarint(
            validator->decoder, cursor, &parameter_name_id));
        iree_string_view_t parameter_name = iree_string_view_empty();
        LOOM_BYTECODE_RETURN_IF_REJECTED(
            loom_bytecode_attribute_validate_string_ref(
                validator, parameter_name_id,
                IREE_SV("parameterized_parameter"), parameter_offset,
                &parameter_name));
        const uint8_t parameter_index =
            loom_bytecode_attribute_find_parameter_index(
                family_descriptor->parameter_descriptors,
                family_descriptor->parameter_count, parameter_name,
                next_parameter_index);
        if (parameter_index == LOOM_ATTR_INDEX_NONE) {
          const bool declared_before_cursor =
              loom_bytecode_attribute_find_parameter_index(
                  family_descriptor->parameter_descriptors,
                  family_descriptor->parameter_count, parameter_name,
                  /*start_index=*/0) != LOOM_ATTR_INDEX_NONE;
          return loom_bytecode_reader_emit_invalid_field(
              validator->decoder, cursor->range_name, IREE_SV("attribute"), i,
              IREE_SV("parameter_name"), parameter_offset,
              declared_before_cursor
                  ? IREE_SV("parameterized_attribute_parameters_are_not_in_"
                            "declaration_order")
                  : IREE_SV(
                        "parameterized_attribute_parameter_is_not_declared"));
        }
        next_parameter_index = parameter_index + 1;
        loom_bytecode_attr_kind_t value_kind = LOOM_BYTECODE_ATTR_I64;
        LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_attribute_read_kind(
            validator->decoder, cursor, &value_kind));
        LOOM_BYTECODE_RETURN_IF_REJECTED(
            loom_bytecode_attribute_validate_at_depth(
                validator, cursor,
                &family_descriptor->parameter_descriptors[parameter_index],
                value_kind, available_type_count, scope, aggregate_depth + 1));
      }
      return true;
    }
    case LOOM_BYTECODE_ATTR_PARAMETERIZED_ARRAY: {
      const uint64_t count_offset =
          loom_bytecode_reader_cursor_absolute_position(cursor);
      if (!descriptor ||
          descriptor->attr_kind != LOOM_ATTR_PARAMETERIZED_ARRAY) {
        return loom_bytecode_reader_emit_invalid_field(
            validator->decoder, cursor->range_name, IREE_SV("attribute"), 0,
            IREE_SV("element_count"), count_offset,
            IREE_SV("parameterized_attribute_array_requires_a_descriptor_"
                    "backed_field"));
      }
      if (aggregate_depth >= LOOM_ATTR_AGGREGATE_MAX_NESTING_DEPTH) {
        return loom_bytecode_reader_emit_invalid_field(
            validator->decoder, cursor->range_name, IREE_SV("attribute"), 0,
            IREE_SV("aggregate_depth"), count_offset,
            IREE_SV("aggregate_attribute_nesting_exceeds_maximum_depth"));
      }
      uint64_t element_count = 0;
      LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_reader_read_uvarint(
          validator->decoder, cursor, &element_count));
      if (element_count > UINT16_MAX) {
        return loom_bytecode_reader_emit_count_exceeds(
            validator->decoder, IREE_SV("parameterized_attribute_array"),
            element_count, UINT16_MAX, count_offset);
      }
      loom_attr_descriptor_t element_descriptor = *descriptor;
      element_descriptor.attr_kind = LOOM_ATTR_PARAMETERIZED;
      for (uint64_t i = 0; i < element_count; ++i) {
        LOOM_BYTECODE_RETURN_IF_REJECTED(
            loom_bytecode_attribute_validate_at_depth(
                validator, cursor, &element_descriptor,
                LOOM_BYTECODE_ATTR_PARAMETERIZED, available_type_count, scope,
                aggregate_depth + 1));
      }
      return true;
    }
    case LOOM_BYTECODE_ATTR_COUNT:
      break;
  }
  return loom_bytecode_reader_emit_enum_value(
      validator->decoder, IREE_SV("attribute_kind"), kind,
      LOOM_BYTECODE_ATTR_COUNT,
      loom_bytecode_reader_cursor_absolute_position(cursor));
}

bool loom_bytecode_attribute_validate_named(
    loom_bytecode_attribute_validator_t* validator,
    loom_bytecode_reader_cursor_t* cursor,
    const loom_attr_descriptor_t* descriptor, loom_bytecode_attr_kind_t kind,
    iree_host_size_t available_type_count) {
  const loom_bytecode_attribute_validation_scope_t scope = {
      .value_domain = LOOM_BYTECODE_ATTRIBUTE_VALUE_DOMAIN_NAMED,
  };
  return loom_bytecode_attribute_validate_at_depth(
      validator, cursor, descriptor, kind, available_type_count, &scope,
      /*aggregate_depth=*/0);
}

bool loom_bytecode_attribute_validate_type_parameter(
    loom_bytecode_attribute_validator_t* validator,
    loom_bytecode_reader_cursor_t* cursor,
    const loom_attr_descriptor_t* descriptor, loom_bytecode_attr_kind_t kind,
    iree_host_size_t available_type_count) {
  const loom_bytecode_attribute_validation_scope_t scope = {
      .value_domain = LOOM_BYTECODE_ATTRIBUTE_VALUE_DOMAIN_NONE,
  };
  return loom_bytecode_attribute_validate_at_depth(
      validator, cursor, descriptor, kind, available_type_count, &scope, 0);
}

bool loom_bytecode_attribute_validate_complete_type(
    loom_bytecode_attribute_validator_t* validator,
    loom_bytecode_reader_cursor_t* cursor,
    const loom_bytecode_attribute_ssa_validation_scope_t* ssa_scope,
    uint64_t completed_type_count) {
  const loom_bytecode_reader_module_view_t* view = validator->module_view;
  loom_bytecode_type_parameters_t parameters;
  LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_type_parameters_begin(
      validator->decoder, cursor, validator->context, view->strings.values,
      view->strings.count, /*type_id=*/0, &parameters));
  const loom_bytecode_attribute_validation_scope_t scope = {
      .value_domain = LOOM_BYTECODE_ATTRIBUTE_VALUE_DOMAIN_SSA,
      .ssa = *ssa_scope,
      .completed_type_count = &completed_type_count,
  };
  for (uint8_t i = 0; i < parameters.present_count; ++i) {
    uint8_t index = 0;
    LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_type_parameters_next(
        validator->decoder, cursor, &parameters, &index));
    loom_bytecode_attr_kind_t kind;
    LOOM_BYTECODE_RETURN_IF_REJECTED(
        loom_bytecode_attribute_read_kind(validator->decoder, cursor, &kind));
    LOOM_BYTECODE_RETURN_IF_REJECTED(loom_bytecode_attribute_validate_at_depth(
        validator, cursor, &parameters.descriptor->parameter_descriptors[index],
        kind, view->types.count, &scope, /*aggregate_depth=*/0));
  }
  return loom_bytecode_type_parameters_finish(validator->decoder, cursor,
                                              &parameters);
}

bool loom_bytecode_attribute_validate_ssa(
    loom_bytecode_attribute_validator_t* validator,
    loom_bytecode_reader_cursor_t* cursor,
    const loom_attr_descriptor_t* descriptor, loom_bytecode_attr_kind_t kind,
    iree_host_size_t available_type_count,
    const loom_bytecode_attribute_ssa_validation_scope_t* ssa_scope) {
  const loom_bytecode_attribute_validation_scope_t scope = {
      .value_domain = LOOM_BYTECODE_ATTRIBUTE_VALUE_DOMAIN_SSA,
      .ssa = *ssa_scope,
  };
  return loom_bytecode_attribute_validate_at_depth(
      validator, cursor, descriptor, kind, available_type_count, &scope,
      /*aggregate_depth=*/0);
}

bool loom_bytecode_attribute_validate_predicate_list_ssa(
    loom_bytecode_attribute_validator_t* validator,
    loom_bytecode_reader_cursor_t* cursor,
    const loom_bytecode_attribute_ssa_validation_scope_t* ssa_scope,
    uint16_t* out_predicate_count) {
  const loom_bytecode_attribute_validation_scope_t scope = {
      .value_domain = LOOM_BYTECODE_ATTRIBUTE_VALUE_DOMAIN_SSA,
      .ssa = *ssa_scope,
  };
  return loom_bytecode_attribute_retain_predicate_list(
      validator, cursor, &scope, /*retained_arena=*/NULL,
      /*out_predicates=*/NULL, out_predicate_count);
}

bool loom_bytecode_attribute_retain_predicate_list_ssa(
    loom_bytecode_attribute_validator_t* validator,
    loom_bytecode_reader_cursor_t* cursor,
    const loom_bytecode_attribute_ssa_validation_scope_t* ssa_scope,
    iree_arena_allocator_t* retained_arena,
    const loom_predicate_t** out_predicates, uint16_t* out_predicate_count) {
  const loom_bytecode_attribute_validation_scope_t scope = {
      .value_domain = LOOM_BYTECODE_ATTRIBUTE_VALUE_DOMAIN_SSA,
      .ssa = *ssa_scope,
  };
  return loom_bytecode_attribute_retain_predicate_list(
      validator, cursor, &scope, retained_arena, out_predicates,
      out_predicate_count);
}

typedef loom_bytecode_attribute_materializer_t
    loom_bytecode_attribute_policy_materializer_t;

#define LOOM_BYTECODE_ATTRIBUTE_SELECTED 0
#define LOOM_BYTECODE_ATTRIBUTE_TABLES(materializer) \
  ((materializer)->module_view)
#define LOOM_BYTECODE_ATTRIBUTE_DECODE_COMPLETE_TYPE \
  loom_bytecode_attribute_decode_complete_type
#define LOOM_BYTECODE_ATTRIBUTE_DECODE_NAMED \
  loom_bytecode_attribute_decode_named
#define LOOM_BYTECODE_ATTRIBUTE_MATERIALIZE_NAMED \
  loom_bytecode_attribute_materialize_named
#define LOOM_BYTECODE_ATTRIBUTE_MATERIALIZE_SSA \
  loom_bytecode_attribute_materialize_ssa
#define LOOM_BYTECODE_TYPE_PROJECT_COMPLETED \
  loom_bytecode_type_project_completed
#define LOOM_BYTECODE_TYPE_MATERIALIZE_BINDINGS \
  loom_bytecode_type_materialize_bindings
#include "loom/format/bytecode/reader/attribute_materializer_impl.inl"
#include "loom/format/bytecode/reader/scoped_type_impl.inl"
#undef LOOM_BYTECODE_TYPE_MATERIALIZE_BINDINGS
#undef LOOM_BYTECODE_TYPE_PROJECT_COMPLETED
#undef LOOM_BYTECODE_ATTRIBUTE_MATERIALIZE_SSA
#undef LOOM_BYTECODE_ATTRIBUTE_MATERIALIZE_NAMED
#undef LOOM_BYTECODE_ATTRIBUTE_DECODE_NAMED
#undef LOOM_BYTECODE_ATTRIBUTE_DECODE_COMPLETE_TYPE
#undef LOOM_BYTECODE_ATTRIBUTE_TABLES
#undef LOOM_BYTECODE_ATTRIBUTE_SELECTED
