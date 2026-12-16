// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/chat_fields.h"

#include <string.h>

typedef struct loom_serve_text_chat_fields_t {
  // Number of declared fields.
  iree_host_size_t count;
  // Mutable decoding destinations.
  loom_serve_text_chat_field_t* values;
  // Whether fields outside this consumer's view may pass through.
  loom_serve_text_chat_field_flags_t flags;
} loom_serve_text_chat_fields_t;

// Native keys have literal spellings. An escaped alias must not pass as an
// extension and let a caller default or repeat a field the client supplied.
static iree_status_t loom_serve_text_chat_check_extension(
    const loom_serve_text_chat_fields_t* fields, iree_string_view_t key) {
  if (iree_string_view_find_char(key, '\\', 0) == IREE_STRING_VIEW_NPOS) {
    return iree_ok_status();
  }
  // Bound scratch by the protocol vocabulary. Each ASCII byte takes at most
  // six bytes in JSON (\uXXXX), even if the entire key is escaped.
  iree_host_size_t max_length = 0;
  for (iree_host_size_t i = 0; i < fields->count; ++i) {
    max_length = iree_max(max_length, strlen(fields->values[i].name));
  }
  if (key.size > 6 * max_length) {
    return iree_ok_status();
  }
  char* decoded = (char*)iree_alloca(key.size);
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(
      iree_json_unescape_string(key, key.size, decoded, &length));
  const iree_string_view_t name = iree_make_string_view(decoded, length);
  for (iree_host_size_t i = 0; i < fields->count; ++i) {
    const char* field = fields->values[i].name;
    if (iree_string_view_equal(name, iree_make_cstring_view(field))) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "escaped chat field '%s' must be spelled literally", field);
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_text_chat_field_visit(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_text_chat_fields_t* fields = user_data;
  for (iree_host_size_t i = 0; i < fields->count; ++i) {
    loom_serve_text_chat_field_t* field = &fields->values[i];
    if (!iree_string_view_equal(key, iree_make_cstring_view(field->name))) {
      continue;
    }
    if (field->value.data) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "duplicate chat field '%s'", field->name);
    }
    if (!(field->types & (1u << type))) {
      static const iree_bitfield_string_mapping_t type_names[] = {
          {LOOM_SERVE_TEXT_CHAT_STRING, IREE_SVL("string")},
          {LOOM_SERVE_TEXT_CHAT_NUMBER, IREE_SVL("number")},
          {LOOM_SERVE_TEXT_CHAT_OBJECT, IREE_SVL("object")},
          {LOOM_SERVE_TEXT_CHAT_ARRAY, IREE_SVL("array")},
          {LOOM_SERVE_TEXT_CHAT_BOOL, IREE_SVL("boolean")},
          {LOOM_SERVE_TEXT_CHAT_NULL, IREE_SVL("null")},
      };
      iree_bitfield_string_temp_t storage;
      iree_string_view_t types = iree_bitfield_format_inline(
          field->types, IREE_ARRAYSIZE(type_names), type_names, &storage);
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "chat field '%s' expects JSON type %.*s",
                              field->name, (int)types.size, types.data);
    }
    field->value = value;
    field->type = type;
    return iree_ok_status();
  }
  if (iree_any_bit_set(fields->flags,
                       LOOM_SERVE_TEXT_CHAT_FIELDS_IGNORE_UNKNOWN)) {
    return loom_serve_text_chat_check_extension(fields, key);
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "unsupported chat field '%.*s'", (int)key.size,
                          key.data);
}

iree_status_t loom_serve_text_chat_fields_read(
    iree_string_view_t object, iree_host_size_t count,
    loom_serve_text_chat_field_t* fields,
    loom_serve_text_chat_field_flags_t flags) {
  loom_serve_text_chat_fields_t context = {count, fields, flags};
  return iree_json_enumerate_object_typed(
      object, loom_serve_text_chat_field_visit, &context);
}

iree_status_t loom_serve_text_chat_required(
    const loom_serve_text_chat_field_t* field) {
  if (!field->value.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing chat field '%s'", field->name);
  }
  return iree_ok_status();
}
