// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Fuzz target for Metaspace decoder.
//
// Tests the metaspace-to-space replacement against:
// - Various replacement codepoints (default U+2581, custom codepoints)
// - All prepend_scheme modes (ALWAYS, NEVER, FIRST)
// - Metaspace at token boundaries (start, middle, end)
// - Multiple consecutive metaspaces
// - Partial metaspace sequences (incomplete UTF-8)
// - Mixed metaspace and regular content
// - Limited output capacity
//
// See https://iree.dev/developers/debugging/fuzzing/ for build and run info.

#include <stddef.h>
#include <stdint.h>

#include <cstdlib>
#include <cstring>
#include <vector>

#include "iree/base/api.h"
#include "iree/tokenizer/decoder/metaspace.h"

// Maximum limits to prevent OOM during fuzzing.
static constexpr iree_host_size_t kMaxTokens = 64;
static constexpr iree_host_size_t kMaxTokenLength = 255;

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size < 4) {
    return 0;
  }

  iree_host_size_t pos = 0;

  //===--------------------------------------------------------------------===//
  // Phase 1: Parse decoder configuration
  //===--------------------------------------------------------------------===//

  // Byte 0: Prepend scheme (0-2).
  iree_tokenizer_decoder_metaspace_prepend_scheme_t prepend_scheme =
      (iree_tokenizer_decoder_metaspace_prepend_scheme_t)(data[pos++] % 3);

  // Use both the basic plane and supplementary scalars, including zero.
  uint32_t replacement_codepoint =
      (uint32_t)data[pos] | ((uint32_t)data[pos + 1] << 8);
  if (data[0] & 0x80) {
    replacement_codepoint |= (uint32_t)(1 + (data[0] & 15)) << 16;
  }
  pos += 2;

  // Byte 3: Token count.
  iree_host_size_t token_count = data[pos++];
  if (token_count > kMaxTokens) {
    token_count = kMaxTokens;
  }
  if (token_count == 0) {
    return 0;
  }

  //===--------------------------------------------------------------------===//
  // Phase 2: Create decoder
  //===--------------------------------------------------------------------===//

  iree_tokenizer_decoder_t* decoder = NULL;
  iree_status_t status = iree_tokenizer_decoder_metaspace_allocate(
      replacement_codepoint, prepend_scheme, iree_allocator_system(), &decoder);
  if (!iree_status_is_ok(status)) {
    // Invalid codepoint - expected for some fuzz inputs.
    iree_status_ignore(status);
    return 0;
  }

  //===--------------------------------------------------------------------===//
  // Phase 3: Parse token list
  //===--------------------------------------------------------------------===//

  iree_string_view_t tokens[kMaxTokens];
  iree_host_size_t actual_token_count = 0;

  for (iree_host_size_t i = 0; i < token_count && pos < size; ++i) {
    iree_host_size_t length = data[pos++];
    if (length > kMaxTokenLength) {
      length = kMaxTokenLength;
    }
    if (pos + length > size) {
      length = size - pos;
    }

    tokens[actual_token_count] = iree_make_string_view(
        reinterpret_cast<const char*>(data + pos), length);
    pos += length;
    ++actual_token_count;
  }

  if (actual_token_count == 0) {
    iree_tokenizer_decoder_free(decoder);
    return 0;
  }

  //===--------------------------------------------------------------------===//
  // Phase 4: Allocate state and output buffer
  //===--------------------------------------------------------------------===//

  iree_host_size_t state_size = iree_tokenizer_decoder_state_size(decoder);
  void* state_storage = NULL;
  status = iree_allocator_malloc(iree_allocator_system(), state_size,
                                 &state_storage);
  if (!iree_status_is_ok(status)) {
    iree_tokenizer_decoder_free(decoder);
    iree_status_ignore(status);
    return 0;
  }

  // For a shrinking decoder one byte more than the input lets the decoder
  // consume even trailing empty tokens in the full-capacity call.
  iree_host_size_t input_size = 0;
  for (iree_host_size_t i = 0; i < actual_token_count; ++i) {
    input_size += tokens[i].size;
  }
  std::vector<char> full(input_size + 1);
  iree_tokenizer_decoder_state_t* state = nullptr;
  IREE_CHECK_OK(
      iree_tokenizer_decoder_state_initialize(decoder, state_storage, &state));
  iree_host_size_t consumed = 0;
  iree_host_size_t length = 0;
  IREE_CHECK_OK(iree_tokenizer_decoder_state_process(
      state, iree_tokenizer_make_string_list(tokens, actual_token_count),
      iree_make_mutable_string_view(full.data(), full.size()), &consumed,
      &length));
  if (consumed != actual_token_count || length > input_size) {
    std::abort();
  }
  iree_tokenizer_decoder_state_deinitialize(state);

  // Every resubmission must make progress and produce exactly the next
  // bytes of the full-capacity result, independent of token batch size.
  IREE_CHECK_OK(
      iree_tokenizer_decoder_state_initialize(decoder, state_storage, &state));
  char output[8];
  const iree_host_size_t capacity = 1 + data[0] % sizeof(output);
  const iree_host_size_t batch_size = 1 + data[3] % actual_token_count;
  iree_host_size_t index = 0;
  iree_host_size_t offset = 0;
  while (index < actual_token_count) {
    const iree_host_size_t count =
        iree_min(batch_size, actual_token_count - index);
    iree_host_size_t written = 0;
    IREE_CHECK_OK(iree_tokenizer_decoder_state_process(
        state, iree_tokenizer_make_string_list(tokens + index, count),
        iree_make_mutable_string_view(output, capacity), &consumed, &written));
    if ((!consumed && !written) || consumed > count || written > capacity ||
        written > length - offset ||
        memcmp(output, full.data() + offset, written) != 0) {
      std::abort();
    }
    index += consumed;
    offset += written;
  }
  iree_host_size_t written = 0;
  IREE_CHECK_OK(iree_tokenizer_decoder_state_finalize(
      state, iree_make_mutable_string_view(output, sizeof(output)), &written));
  if (offset != length || written) {
    std::abort();
  }
  iree_tokenizer_decoder_state_deinitialize(state);

  iree_allocator_free(iree_allocator_system(), state_storage);
  iree_tokenizer_decoder_free(decoder);

  return 0;
}
