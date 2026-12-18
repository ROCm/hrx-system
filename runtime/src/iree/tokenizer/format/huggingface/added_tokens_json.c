// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/format/huggingface/added_tokens_json.h"

#include "iree/base/internal/json.h"

//===----------------------------------------------------------------------===//
// Added Token Parsing
//===----------------------------------------------------------------------===//

// Context for the first pass: counting tokens and total content size.
typedef struct {
  // Number of token records to allocate.
  iree_host_size_t token_count;
  // Bytes required by all decoded spellings including their terminators.
  iree_host_size_t total_content_size;
} iree_tokenizer_huggingface_added_tokens_count_ctx_t;

// Visitor for counting pass.
static iree_status_t iree_tokenizer_huggingface_added_tokens_count_visitor(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t token_json) {
  iree_tokenizer_huggingface_added_tokens_count_ctx_t* ctx =
      (iree_tokenizer_huggingface_added_tokens_count_ctx_t*)user_data;

  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "added_tokens[%" PRIhsz "] must be an object",
                            index);
  }

  // Measure the required JSON string before reserving storage.
  iree_host_size_t unescaped_length = 0;
  IREE_RETURN_IF_ERROR(iree_json_lookup_string(token_json, IREE_SV("content"),
                                               iree_mutable_string_view_empty(),
                                               &unescaped_length),
                       "in added_tokens[%" PRIhsz "].content", index);

  // Every token requires one terminator, including an empty spelling.
  iree_host_size_t content_with_nul = 0;
  if (!iree_host_size_checked_add(unescaped_length, 1, &content_with_nul) ||
      !iree_host_size_checked_add(ctx->total_content_size, content_with_nul,
                                  &ctx->total_content_size)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "added_tokens total content size overflow");
  }
  ++ctx->token_count;

  return iree_ok_status();
}

// Required boolean fields in an added token declaration.
static const struct {
  // JSON member name.
  iree_string_view_t name;
  // Flag set when the member is true.
  iree_tokenizer_huggingface_added_token_flags_t flag;
} kAddedTokenFlags[] = {
    {IREE_SVL("single_word"),
     IREE_TOKENIZER_HUGGINGFACE_ADDED_TOKEN_FLAG_SINGLE_WORD},
    {IREE_SVL("lstrip"), IREE_TOKENIZER_HUGGINGFACE_ADDED_TOKEN_FLAG_LSTRIP},
    {IREE_SVL("rstrip"), IREE_TOKENIZER_HUGGINGFACE_ADDED_TOKEN_FLAG_RSTRIP},
    {IREE_SVL("normalized"),
     IREE_TOKENIZER_HUGGINGFACE_ADDED_TOKEN_FLAG_NORMALIZED},
    {IREE_SVL("special"), IREE_TOKENIZER_HUGGINGFACE_ADDED_TOKEN_FLAG_SPECIAL},
    {IREE_SVL("control"), IREE_TOKENIZER_HUGGINGFACE_ADDED_TOKEN_FLAG_CONTROL},
};

typedef struct {
  // Output record. Its ID remains -1 until a valid ID is read.
  iree_tokenizer_huggingface_added_token_t* token;
  // Escaped spelling in the measured JSON object.
  iree_string_view_t content;
  // Flags declared with either a true or false value.
  iree_tokenizer_huggingface_added_token_flags_t seen;
} iree_tokenizer_huggingface_added_token_fields_t;

static iree_status_t iree_tokenizer_huggingface_read_added_token_field(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  iree_tokenizer_huggingface_added_token_fields_t* fields = user_data;
  if (iree_string_view_equal(key, IREE_SV("content"))) {
    // The sizing pass checked the string type and measured its decoded bytes.
    if (fields->content.data) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "duplicate content");
    }
    fields->content = value;
  } else if (iree_string_view_equal(key, IREE_SV("id"))) {
    if (fields->token->id >= 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "duplicate id");
    }
    if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "id must be an integer");
    }
    int64_t id = 0;
    IREE_RETURN_IF_ERROR(iree_json_parse_int64(value, &id));
    if (id < 0 || id > INT32_MAX) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "id must fit a nonnegative int32, got %" PRId64,
                              id);
    }
    fields->token->id = (iree_tokenizer_token_id_t)id;
  } else {
    iree_host_size_t i = 0;
    while (i < IREE_ARRAYSIZE(kAddedTokenFlags) &&
           !iree_string_view_equal(key, kAddedTokenFlags[i].name)) {
      ++i;
    }
    if (i == IREE_ARRAYSIZE(kAddedTokenFlags)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unknown field '%.*s'", (int)key.size, key.data);
    }
    iree_tokenizer_huggingface_added_token_flags_t flag =
        kAddedTokenFlags[i].flag;
    if (iree_any_bit_set(fields->seen, flag)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "duplicate field '%.*s'", (int)key.size,
                              key.data);
    }
    fields->seen |= flag;
    if (type == IREE_JSON_VALUE_TYPE_TRUE) {
      fields->token->flags |= flag;
    } else if (type != IREE_JSON_VALUE_TYPE_FALSE) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "%.*s must be a boolean", (int)key.size,
                              key.data);
    }
  }
  return iree_ok_status();
}

// Context for the second pass: parsing tokens into the allocated buffer.
typedef struct {
  // All flags are required except control on a legacy file.
  iree_tokenizer_huggingface_added_token_flags_t optional_flags;
  // Token array sized to the number of entries in the measured source.
  iree_tokenizer_huggingface_added_token_t* tokens;
  // Storage for all decoded spellings and their terminators.
  char* string_pool;
  // Size of the pool in bytes, bounded by UINT32_MAX before allocation.
  iree_host_size_t string_pool_size;
  // Byte offset of the next spelling.
  iree_host_size_t string_pool_offset;
} iree_tokenizer_huggingface_added_tokens_parse_ctx_t;

// Visitor for parsing pass.
static iree_status_t iree_tokenizer_huggingface_added_tokens_parse_visitor(
    void* user_data, iree_host_size_t index, iree_string_view_t token_json) {
  iree_tokenizer_huggingface_added_tokens_parse_ctx_t* ctx =
      (iree_tokenizer_huggingface_added_tokens_parse_ctx_t*)user_data;

  iree_tokenizer_huggingface_added_token_t* token = &ctx->tokens[index];
  token->id = -1;
  token->flags = IREE_TOKENIZER_HUGGINGFACE_ADDED_TOKEN_FLAG_NONE;
  iree_tokenizer_huggingface_added_token_fields_t fields = {.token = token};
  IREE_RETURN_IF_ERROR(
      iree_json_enumerate_object_typed(
          token_json, iree_tokenizer_huggingface_read_added_token_field,
          &fields),
      "in added_tokens[%" PRIhsz "]", index);
  if (token->id < 0) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "missing added_tokens[%" PRIhsz "].id", index);
  }
  iree_host_size_t i = 0;
  while (i < IREE_ARRAYSIZE(kAddedTokenFlags) &&
         iree_any_bit_set(fields.seen | ctx->optional_flags,
                          kAddedTokenFlags[i].flag)) {
    ++i;
  }
  if (i != IREE_ARRAYSIZE(kAddedTokenFlags)) {
    return iree_make_status(
        IREE_STATUS_NOT_FOUND, "missing added_tokens[%" PRIhsz "].%.*s", index,
        (int)kAddedTokenFlags[i].name.size, kAddedTokenFlags[i].name.data);
  }

  // The first pass measured these same strings and reserved a terminator
  // for each one. Both the offset and the decoded length fit in the pool.
  char* content = ctx->string_pool + ctx->string_pool_offset;
  iree_host_size_t remaining = ctx->string_pool_size - ctx->string_pool_offset;
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(iree_json_unescape_string(fields.content, remaining - 1,
                                                 content, &length),
                       "in added_tokens[%" PRIhsz "].content", index);
  token->content_offset = (uint32_t)ctx->string_pool_offset;
  token->content_length = (uint32_t)length;
  content[length] = '\0';
  ctx->string_pool_offset += length + 1;

  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Lifetime
//===----------------------------------------------------------------------===//

void iree_tokenizer_huggingface_added_tokens_free(
    iree_tokenizer_huggingface_added_tokens_t* tokens) {
  if (!tokens || tokens->count == 0) {
    return;
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_allocator_t allocator = tokens->allocator;
  iree_allocator_free(allocator, (void*)tokens->tokens);
  memset(tokens, 0, sizeof(*tokens));
  IREE_TRACE_ZONE_END(z0);
}

//===----------------------------------------------------------------------===//
// Parser
//===----------------------------------------------------------------------===//

iree_status_t iree_tokenizer_huggingface_parse_added_tokens(
    iree_string_view_t added_tokens_array,
    const iree_tokenizer_huggingface_reader_t* reader,
    iree_tokenizer_huggingface_added_tokens_t* out_tokens) {
  iree_allocator_t allocator = reader->allocator;
  IREE_ASSERT_ARGUMENT(out_tokens);
  IREE_TRACE_ZONE_BEGIN(z0);
  memset(out_tokens, 0, sizeof(*out_tokens));

  // Measure the complete array before reserving one token and spelling pool.
  iree_tokenizer_huggingface_added_tokens_count_ctx_t count_ctx = {0};
  iree_status_t status = iree_json_enumerate_array_typed(
      added_tokens_array, iree_tokenizer_huggingface_added_tokens_count_visitor,
      &count_ctx);

  // Empty array is valid.
  if (iree_status_is_ok(status) && count_ctx.token_count == 0) {
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }

  // Calculate allocation size using checked math.
  // Layout: [tokens array (aligned)][string pool]
  iree_host_size_t tokens_array_size = 0;
  if (iree_status_is_ok(status) &&
      !iree_host_size_checked_mul(
          count_ctx.token_count,
          sizeof(iree_tokenizer_huggingface_added_token_t),
          &tokens_array_size)) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "added_tokens array size overflow");
  }

  // Validate total sizes fit in uint32_t (for offsets/lengths).
  if (iree_status_is_ok(status) && tokens_array_size > UINT32_MAX) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "added_tokens array exceeds 4GB limit");
  }
  if (iree_status_is_ok(status) && count_ctx.total_content_size > UINT32_MAX) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "added_tokens string pool exceeds 4GB limit");
  }

  iree_host_size_t total_size = 0;
  if (iree_status_is_ok(status) &&
      !iree_host_size_checked_add(tokens_array_size,
                                  count_ctx.total_content_size, &total_size)) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "added_tokens total size overflow");
  }

  // Allocate combined buffer.
  uint8_t* buffer = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(allocator, total_size, (void**)&buffer);
  }

  // Second pass: parse tokens into the buffer.
  iree_tokenizer_huggingface_added_token_t* tokens_array = NULL;
  char* string_pool = NULL;
  if (iree_status_is_ok(status)) {
    // The token array is at the start (naturally aligned since buffer is
    // aligned).
    tokens_array = (iree_tokenizer_huggingface_added_token_t*)buffer;
    string_pool = (char*)(buffer + tokens_array_size);

    iree_tokenizer_huggingface_added_tokens_parse_ctx_t parse_ctx = {
        .optional_flags =
            reader->version == IREE_TOKENIZER_HUGGINGFACE_V1
                ? IREE_TOKENIZER_HUGGINGFACE_ADDED_TOKEN_FLAG_CONTROL
                : 0,
        .tokens = tokens_array,
        .string_pool = string_pool,
        .string_pool_size = count_ctx.total_content_size,
    };
    status = iree_json_enumerate_array(
        added_tokens_array,
        iree_tokenizer_huggingface_added_tokens_parse_visitor, &parse_ctx);
  }

  if (iree_status_is_ok(status)) {
    // Success - fill output struct.
    out_tokens->count = count_ctx.token_count;
    out_tokens->string_pool_size = count_ctx.total_content_size;
    out_tokens->allocator = allocator;
    out_tokens->tokens = tokens_array;
    out_tokens->string_pool = string_pool;
  } else {
    iree_allocator_free(allocator, buffer);
  }

  IREE_TRACE_ZONE_END(z0);
  return status;
}
