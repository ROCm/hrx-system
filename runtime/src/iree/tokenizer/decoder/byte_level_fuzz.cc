// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Compare ByteLevel decoding across input batches and short writes. A
// second comparison treats the same bytes as one logical string, both
// as a complete token and as scalar fragments after Fuse.
#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/decoder/byte_level.h"

static iree_tokenizer_decoder_t* g_decoder = nullptr;
static iree_tokenizer_normalizer_t* g_joined = nullptr;

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  IREE_CHECK_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), &g_decoder));
  IREE_CHECK_OK(iree_tokenizer_decoder_byte_level_allocate_text_transform(
      iree_allocator_system(), &g_joined));
  return 0;
}

static std::string Decode(iree_tokenizer_string_list_t tokens, size_t batch,
                          size_t credit) {
  std::vector<uint8_t> storage(iree_tokenizer_decoder_state_size(g_decoder));
  iree_tokenizer_decoder_state_t* state = nullptr;
  IREE_CHECK_OK(iree_tokenizer_decoder_state_initialize(
      g_decoder, storage.data(), &state));

  std::string result;
  std::vector<char> output(
      std::max<size_t>(credit, IREE_TOKENIZER_DECODER_MIN_BUFFER_SIZE));
  size_t capacity = credit;
  while (tokens.count) {
    const size_t count = std::min(batch, tokens.count);
    size_t consumed = 0, written = 0;
    IREE_CHECK_OK(iree_tokenizer_decoder_state_process(
        state, {count, tokens.values}, {output.data(), capacity}, &consumed,
        &written));
    if (consumed > count || written > capacity) {
      iree_abort();
    }
    tokens.values += consumed;
    tokens.count -= consumed;
    result.append(output.data(), written);
    // A short write can stop before a complete scalar. One retry with
    // enough room for that scalar must consume input or produce output.
    if (!consumed && !written) {
      if (capacity == output.size()) {
        iree_abort();
      }
      capacity = output.size();
    } else {
      capacity = credit;
    }
  }
  size_t written = 0;
  IREE_CHECK_OK(iree_tokenizer_decoder_state_finalize(
      state, {output.data(), output.size()}, &written));
  if (written > output.size() ||
      iree_tokenizer_decoder_state_has_pending(state)) {
    iree_abort();
  }
  result.append(output.data(), written);
  iree_tokenizer_decoder_state_deinitialize(state);
  return result;
}

static std::string DecodeJoined(iree_string_view_t input) {
  std::vector<uint8_t> storage(iree_tokenizer_normalizer_state_size(g_joined));
  iree_tokenizer_normalizer_state_t* state = nullptr;
  IREE_CHECK_OK(iree_tokenizer_normalizer_state_initialize(
      g_joined, storage.data(), &state));

  std::string result;
  char output[IREE_TOKENIZER_DECODER_MIN_BUFFER_SIZE];
  size_t position = 0;
  while (position < input.size) {
    size_t end = position;
    iree_unicode_utf8_decode(input, &end);
    size_t consumed = 0, written = 0;
    IREE_CHECK_OK(iree_tokenizer_normalizer_state_process(
        state, {input.data + position, end - position},
        {output, sizeof(output)}, IREE_TOKENIZER_NORMALIZER_FLAG_NONE,
        &consumed, &written));
    if (consumed > end - position || written > sizeof(output) ||
        (!consumed && !written)) {
      iree_abort();
    }
    result.append(output, written);
    position += consumed;
  }
  bool pending = true;
  while (pending) {
    size_t written = 0;
    IREE_CHECK_OK(iree_tokenizer_normalizer_state_finalize(
        state, {output, sizeof(output)}, &written));
    pending = iree_tokenizer_normalizer_state_has_pending(state);
    if (written > sizeof(output) || (pending && !written)) {
      iree_abort();
    }
    result.append(output, written);
  }
  iree_tokenizer_normalizer_state_deinitialize(state);
  return result;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (!size) {
    return 0;
  }
  // Preserve the corpus encoding of one count and length-prefixed spellings.
  // Arbitrary bytes include partial UTF-8 and valid non-alphabet characters.
  iree_string_view_t tokens[64];
  const size_t limit = std::min<size_t>(data[0], IREE_ARRAYSIZE(tokens));
  std::string joined;
  size_t count = 0;
  for (size_t offset = 1; offset < size && count < limit;) {
    size_t length = data[offset++];
    length = std::min(length, size - offset);
    auto token = iree_make_string_view((const char*)data + offset, length);
    tokens[count++] = token;
    joined.append(token.data, token.size);
    offset += length;
  }
  // A malformed input byte expands to at most one three-byte replacement.
  const size_t full =
      3 * joined.size() + IREE_TOKENIZER_DECODER_MIN_BUFFER_SIZE;
  if (Decode({count, tokens}, count, full) !=
      Decode({count, tokens}, 1, data[0] & 7)) {
    iree_abort();
  }
  const auto spelling = iree_make_string_view(
      joined.data(),
      std::min<size_t>(joined.size(), IREE_TOKENIZER_BYTE_LEVEL_LOOKAHEAD));
  if (Decode({1, &spelling}, 1, full) != DecodeJoined(spelling)) {
    iree_abort();
  }
  return 0;
}
