// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_FORMAT_HUGGINGFACE_READER_H_
#define IREE_TOKENIZER_FORMAT_HUGGINGFACE_READER_H_

#include "iree/base/api.h"
#include "iree/base/internal/json.h"

#ifdef __cplusplus
extern "C" {
#endif

// The version describes the JSON schema, independent of the library release.
typedef enum iree_tokenizer_huggingface_version_e {
  IREE_TOKENIZER_HUGGINGFACE_V1,
  IREE_TOKENIZER_HUGGINGFACE_V2,
} iree_tokenizer_huggingface_version_t;

// Cold section readers share the resolved version regardless of key order.
// No view into the input document survives construction.
typedef struct iree_tokenizer_huggingface_reader_t {
  // Allocates native components and temporary parsing storage.
  iree_allocator_t allocator;
  // Absent version declarations select schema 1.0.
  iree_tokenizer_huggingface_version_t version;
  // Optional role-to-spelling object resolved when sealing the vocabulary.
  iree_string_view_t role_to_token;
} iree_tokenizer_huggingface_reader_t;

// A fixed set of fields whose JSON types must survive removal of string
// quotes. Model vocabularies and other open-ended maps have their own visitors.
typedef struct iree_tokenizer_huggingface_field_t {
  // Spelling in the JSON object.
  iree_string_view_t name;
  // Required type when present and non-null.
  iree_json_value_type_t type;
  // Whether null denotes an explicitly absent section.
  bool nullable;
} iree_tokenizer_huggingface_field_t;

// Borrows each field once, rejecting unknown, duplicate and mistyped fields.
// The caller supplies |field_count| slots. Missing fields have null data.
// Explicit nulls have a non-null address and size zero.
iree_status_t iree_tokenizer_huggingface_read_object(
    iree_string_view_t json, const iree_tokenizer_huggingface_field_t* fields,
    iree_host_size_t field_count, iree_string_view_t* out_values);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_FORMAT_HUGGINGFACE_READER_H_
