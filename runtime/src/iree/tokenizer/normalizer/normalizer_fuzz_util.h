// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_NORMALIZER_NORMALIZER_FUZZ_UTIL_H_
#define IREE_TOKENIZER_NORMALIZER_NORMALIZER_FUZZ_UTIL_H_

#include <optional>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/normalizer.h"

namespace iree::tokenizer::testing {

// A zero chunk size supplies all input at once. Otherwise split only at
// scalar boundaries, including one-byte recovery for malformed UTF-8.
// Interleave empty feeds to drain available output without closing the stream.
inline std::optional<std::string> FuzzNormalize(
    iree_tokenizer_normalizer_t* normalizer, iree_string_view_t input,
    size_t chunk, size_t capacity, bool may_exhaust_storage) {
  std::vector<uint8_t> storage(
      iree_tokenizer_normalizer_state_size(normalizer));
  iree_tokenizer_normalizer_state_t* state = nullptr;
  IREE_CHECK_OK(iree_tokenizer_normalizer_state_initialize(
      normalizer, storage.data(), &state));

  std::string result;
  std::vector<char> buffer(capacity);
  iree_mutable_string_view_t output = {buffer.data(), capacity};
  size_t position = 0;
  size_t end = chunk ? 0 : input.size;
  iree_status_t status = iree_ok_status();
  while (position < input.size) {
    if (end == position) {
      for (size_t i = 0; i < chunk && end < input.size; ++i) {
        iree_unicode_utf8_decode(input, &end);
      }
    }
    size_t consumed = 0, written = 0;
    status = iree_tokenizer_normalizer_state_process(
        state, {input.data + position, end - position}, output,
        IREE_TOKENIZER_NORMALIZER_FLAG_NONE, &consumed, &written);
    if (!iree_status_is_ok(status)) {
      break;
    }
    if ((!written && !consumed) || consumed > end - position ||
        written > capacity) {
      iree_abort();
    }
    result.append(buffer.data(), written);
    position += consumed;
    if (chunk) {
      IREE_CHECK_OK(iree_tokenizer_normalizer_state_process(
          state, {}, output, IREE_TOKENIZER_NORMALIZER_FLAG_NONE, &consumed,
          &written));
      if (consumed || written > capacity) {
        iree_abort();
      }
      result.append(buffer.data(), written);
    }
  }
  bool pending = iree_status_is_ok(status);
  while (pending) {
    size_t written = 0;
    IREE_CHECK_OK(
        iree_tokenizer_normalizer_state_finalize(state, output, &written));
    pending = iree_tokenizer_normalizer_state_has_pending(state);
    if (written > capacity || (pending && !written)) {
      iree_abort();
    }
    result.append(buffer.data(), written);
  }
  iree_tokenizer_normalizer_state_deinitialize(state);
  if (may_exhaust_storage && iree_status_is_resource_exhausted(status)) {
    iree_status_ignore(status);
    return std::nullopt;
  }
  IREE_CHECK_OK(status);
  return result;
}

// Both schedules must deliver the same bytes or exhaust the same bound.
inline void CheckStreaming(iree_tokenizer_normalizer_t* normalizer,
                           iree_string_view_t input, size_t chunk,
                           size_t capacity, bool may_exhaust_storage = false) {
  if (FuzzNormalize(normalizer, input, 0, 4096, may_exhaust_storage) !=
      FuzzNormalize(normalizer, input, chunk, capacity, may_exhaust_storage)) {
    iree_abort();
  }
}

}  // namespace iree::tokenizer::testing

#endif  // IREE_TOKENIZER_NORMALIZER_NORMALIZER_FUZZ_UTIL_H_
