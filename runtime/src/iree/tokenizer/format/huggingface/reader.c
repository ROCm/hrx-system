// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/format/huggingface/reader.h"

#include <string.h>

typedef struct iree_tokenizer_huggingface_object_t {
  // Descriptions in output slot order.
  const iree_tokenizer_huggingface_field_t* fields;
  // Number of descriptions and output slots.
  iree_host_size_t count;
  // Borrowed contents indexed by field.
  iree_string_view_t* values;
} iree_tokenizer_huggingface_object_t;

static iree_status_t iree_tokenizer_huggingface_read_field(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  iree_tokenizer_huggingface_object_t* object = user_data;
  iree_host_size_t i = 0;
  while (i < object->count &&
         !iree_string_view_equal(key, object->fields[i].name)) {
    ++i;
  }
  if (i == object->count || object->values[i].data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "%s field '%.*s'",
                            i == object->count ? "unknown" : "duplicate",
                            (int)key.size, key.data);
  }
  if (object->fields[i].nullable && type == IREE_JSON_VALUE_TYPE_NULL) {
    value.size = 0;
  } else if (type != object->fields[i].type) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid JSON type for field '%.*s'", (int)key.size,
                            key.data);
  }
  object->values[i] = value;
  return iree_ok_status();
}

iree_status_t iree_tokenizer_huggingface_read_object(
    iree_string_view_t json, const iree_tokenizer_huggingface_field_t* fields,
    iree_host_size_t field_count, iree_string_view_t* out_values) {
  memset(out_values, 0, field_count * sizeof(*out_values));
  iree_tokenizer_huggingface_object_t object = {fields, field_count,
                                                out_values};
  return iree_json_enumerate_object_typed(
      json, iree_tokenizer_huggingface_read_field, &object);
}
