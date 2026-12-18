// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Normalizing with arbitrary input partitions and tight output credit must
// produce the same result or hit the same nonstarter limit as a single feed.
// Even malformed UTF-8 must produce well-formed, idempotent output.

#include <optional>
#include <string>

#include "iree/base/api.h"
#include "iree/base/internal/unicode.h"
#include "iree/base/internal/unicode_normalization.h"

static std::optional<std::string> Normalize(
    iree_unicode_normalization_form_t form, iree_string_view_t input,
    size_t chunk, size_t capacity) {
  iree_unicode_normalization_state_t state = {};
  char buffer[256];
  std::string result;
  size_t position = 0;
  size_t end = chunk ? 0 : input.size;
  iree_status_t status = iree_ok_status();
  while (position < input.size ||
         iree_unicode_normalization_has_pending(&state)) {
    if (chunk && position == end) {
      for (size_t i = 0; i < chunk && end < input.size; ++i) {
        iree_unicode_utf8_decode(input, &end);
      }
    }
    iree_string_view_t part = {input.data + position, end - position};
    // Exercise finalization both on the last feed and as a separate drain.
    bool final = !chunk || position == input.size;
    size_t consumed = 0, written = 0;
    if (chunk) {
      IREE_CHECK_OK(iree_unicode_normalize(&state, form, part, {}, final,
                                           &consumed, &written));
      if (consumed || written) {
        iree_abort();
      }
    }
    status = iree_unicode_normalize(&state, form, part, {buffer, capacity},
                                    final, &consumed, &written);
    if (!iree_status_is_ok(status)) {
      break;
    }
    if (consumed > part.size || written > capacity || (!consumed && !written)) {
      iree_abort();
    }
    position += consumed;
    result.append(buffer, written);
  }
  if (iree_status_is_resource_exhausted(status)) {
    iree_status_ignore(status);
    return std::nullopt;
  }
  IREE_CHECK_OK(status);
  return result;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (!size) {
    return 0;
  }
  auto form = static_cast<iree_unicode_normalization_form_t>(data[0] & 3);
  iree_string_view_t input = {reinterpret_cast<const char*>(data + 1),
                              size - 1};
  auto expected = Normalize(form, input, 0, 256);
  if (expected !=
      Normalize(form, input, 1 + (data[0] >> 5), 1 + ((data[0] >> 2) & 7))) {
    iree_abort();
  }
  if (expected) {
    iree_string_view_t normalized = {expected->data(), expected->size()};
    if (!iree_unicode_utf8_validate(normalized) ||
        Normalize(form, normalized, 0, 256) != expected) {
      iree_abort();
    }
  }
  return 0;
}
