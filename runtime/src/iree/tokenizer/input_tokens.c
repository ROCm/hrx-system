// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/input_tokens.h"

#include "iree/tokenizer/word.h"

static iree_host_size_t iree_tokenizer_leading_spaces(
    iree_string_view_t input) {
  iree_host_size_t position = 0;
  while (position < input.size) {
    iree_host_size_t next = position;
    if (!iree_unicode_is_whitespace(iree_unicode_utf8_decode(input, &next))) {
      break;
    }
    position = next;
  }
  return position;
}

iree_tokenizer_special_token_match_t iree_tokenizer_match_context(
    const iree_tokenizer_special_tokens_t* tokens,
    iree_tokenizer_match_cursor_t* cursor, iree_string_view_t input,
    iree_host_size_t searched, bool span_complete, iree_host_size_t* out_skip) {
  *out_skip = 0;
  if (cursor->stripping &&
      tokens->policy != IREE_TOKENIZER_SPECIAL_TOKEN_POLICY_HUGGINGFACE_V1) {
    *out_skip = iree_tokenizer_leading_spaces(input);
    cursor->stripping = *out_skip == input.size && !span_complete;
    if (*out_skip) {
      cursor->previous = 0;  // A space cannot be a word character.
      return (iree_tokenizer_special_token_match_t){.offset = *out_skip};
    }
  }

  iree_tokenizer_special_token_match_t match =
      iree_tokenizer_special_tokens_scan(
          tokens, iree_string_view_substr(input, searched, IREE_HOST_SIZE_MAX),
          cursor->previous, span_complete);
  match.offset += searched;
  if (cursor->stripping) {
    // Schema 1 selects nonoverlapping literals before applying flags. A
    // spelling can begin inside the preceding token's right strip.
    *out_skip = iree_tokenizer_leading_spaces(
        iree_make_string_view(input.data, match.offset));
    if (*out_skip == match.offset && match.complete &&
        iree_any_bit_set(tokens->flags[match.index],
                         IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_LSTRIP)) {
      // A left strip cannot reclaim text already stripped on the right.
      // A whitespace-only spelling then covers an empty span.
      iree_string_view_t spelling =
          iree_tokenizer_special_tokens_content(tokens, match.index);
      if (iree_tokenizer_leading_spaces(spelling) == spelling.size) {
        cursor->previous = 0;
        *out_skip += spelling.size;
        return (iree_tokenizer_special_token_match_t){.offset = *out_skip};
      }
    }
    cursor->stripping =
        *out_skip == match.offset && !match.complete && !span_complete;
  }
  if (match.offset > searched &&
      iree_any_bit_set(tokens->combined_flags,
                       IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_SINGLE_WORD)) {
    iree_host_size_t end = match.offset;
    cursor->previous = iree_tokenizer_previous_scalar(input.data, &end);
  }

  // An undecided spelling may still select a shorter stripping entry. Only
  // newly searched text can extend or terminate the previously withheld run.
  iree_tokenizer_special_token_flags_t flags =
      match.complete  ? tokens->flags[match.index]
      : span_complete ? 0
                      : tokens->combined_flags;
  if (iree_any_bit_set(flags, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_LSTRIP)) {
    iree_host_size_t start = match.offset;
    iree_host_size_t limit = iree_max(*out_skip, searched);
    while (start > limit) {
      iree_host_size_t before = start;
      if (!iree_unicode_is_whitespace(
              iree_tokenizer_previous_scalar(input.data, &before))) {
        break;
      }
      start = before;
    }
    cursor->whitespace =
        (start == searched ? cursor->whitespace : 0) + match.offset - start;
  } else {
    cursor->whitespace = 0;
  }
  return match;
}

iree_tokenizer_special_token_match_t iree_tokenizer_match_raw(
    const iree_tokenizer_special_tokens_t* tokens,
    iree_tokenizer_input_context_t* context, iree_string_view_t input,
    iree_string_view_t* window, bool span_complete,
    iree_host_size_t* out_skip) {
  // Include one full spelling and scalar beyond any known whitespace.
  iree_host_size_t searched = iree_min(context->raw.whitespace, input.size);
  iree_host_size_t size = iree_max(
      window->size, searched + iree_min(input.size - searched,
                                        tokens->max_length +
                                            IREE_UNICODE_UTF8_MAX_BYTE_LENGTH));
  iree_tokenizer_special_token_match_t match;
  for (;;) {
    window->size = size;
    if (!span_complete || size < input.size) {
      window->size -=
          iree_unicode_utf8_incomplete_tail_length(window->data, size);
    }
    if (window->size < context->raw.whitespace) {
      // The caller reoffered only part of a previously searched run.
      *out_skip = 0;
      match = (iree_tokenizer_special_token_match_t){.offset = window->size};
      break;
    }
    match = iree_tokenizer_match_context(
        tokens, &context->raw, *window, context->raw.whitespace,
        span_complete && size == input.size, out_skip);
    context->raw_ordinary = match.offset - *out_skip - context->raw.whitespace;
    if (context->raw_ordinary || *out_skip || match.complete ||
        size == input.size) {
      break;
    }
    // Resolve a contiguous run in place, without copying it to scratch.
    size += iree_min(size, input.size - size);
  }
  return match;
}

void iree_tokenizer_match_commit(const iree_tokenizer_special_tokens_t* tokens,
                                 iree_tokenizer_match_cursor_t* cursor,
                                 uint32_t index, iree_string_view_t spelling) {
  cursor->whitespace = 0;
  cursor->stripping = iree_any_bit_set(
      tokens->flags[index], IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_RSTRIP);
  if (iree_any_bit_set(tokens->combined_flags,
                       IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_SINGLE_WORD)) {
    iree_host_size_t end = spelling.size;
    cursor->previous = iree_tokenizer_previous_scalar(spelling.data, &end);
  }
}

// Emit the accepted token and any identical copies in |suffix| that fit.
// Only an unconditional leaf can supply a nonempty suffix. After verifying
// one copy in it, comparing a block with itself shifted by one spelling
// proves that every byte continues the same period.
iree_host_size_t iree_tokenizer_emit_added_tokens(
    iree_tokenizer_postprocessor_encode_state_t* postprocessor,
    iree_tokenizer_token_id_t id, iree_string_view_t spelling,
    iree_string_view_t suffix, iree_tokenizer_token_output_t output,
    iree_host_size_t first) {
  const iree_host_size_t capacity = output.capacity - first;
  iree_host_size_t count = 1;
  if (capacity > 1 && suffix.size >= spelling.size &&
      memcmp(suffix.data, spelling.data, spelling.size) == 0) {
    ++count;
    iree_host_size_t offset = spelling.size;
    const iree_host_size_t block_count = 16;
    const iree_host_size_t block_size = block_count * spelling.size;
    while (capacity - count >= block_count &&
           suffix.size - offset >= block_size &&
           memcmp(suffix.data + offset - spelling.size, suffix.data + offset,
                  block_size) == 0) {
      count += block_count;
      offset += block_size;
    }
    while (count < capacity && suffix.size - offset >= spelling.size &&
           memcmp(suffix.data + offset, spelling.data, spelling.size) == 0) {
      ++count;
      offset += spelling.size;
    }
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    output.token_ids[first + i] = id;
  }
  iree_tokenizer_postprocessor_assign_type_ids(postprocessor, output, first,
                                               count);
  return count;
}
