// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string>

#include "iree/base/internal/json.h"

namespace {

// Try the original input as a quoted string. If the lexer rejects it, still
// exercise the unescaper on arbitrary bytes as the contents of a string.
void CheckSpelling(iree_string_view_t input) {
  iree_string_view_t cursor = input;
  iree_string_view_t contents;
  const auto code =
      iree_status_consume_code(iree_json_consume_string(&cursor, &contents));
  if (code == IREE_STATUS_OK) {
    if (input.size < 2 || contents.size > input.size - 2 ||
        contents.data != input.data + 1 || input.data[0] != '"' ||
        input.data[contents.size + 1] != '"' ||
        cursor.data != input.data + contents.size + 2 ||
        cursor.size != input.size - contents.size - 2) {
      __builtin_trap();
    }
  } else {
    if (code != IREE_STATUS_INVALID_ARGUMENT || cursor.data != input.data ||
        cursor.size != input.size || contents.size != 0) {
      __builtin_trap();
    }
    contents = input;
  }

  // Even a lexically valid string may contain an unpaired surrogate.
  // Measuring and writing must agree on validity and required capacity.
  iree_host_size_t required = 0;
  const auto measured = iree_status_consume_code(
      iree_json_unescape_string(contents, 0, nullptr, &required));
  std::string output(contents.size / 2, '\0');
  iree_host_size_t length = 0;
  const auto written = iree_status_consume_code(iree_json_unescape_string(
      contents, output.size(), output.data(), &length));
  if (measured == IREE_STATUS_OK) {
    const auto expected = required > output.size()
                              ? IREE_STATUS_RESOURCE_EXHAUSTED
                              : IREE_STATUS_OK;
    if (written != expected || length != required || required > contents.size) {
      __builtin_trap();
    }
  } else if (measured != IREE_STATUS_INVALID_ARGUMENT || written != measured) {
    __builtin_trap();
  }
}

// Quote arbitrary bytes independently of the runtime's escape table. Raw
// high bytes survive lexical processing even if they are invalid UTF-8.
void CheckRoundTrip(iree_string_view_t input) {
  constexpr char kHex[] = "0123456789abcdef";
  std::string quoted = "\"";
  for (iree_host_size_t i = 0; i < input.size; ++i) {
    const uint8_t byte = static_cast<uint8_t>(input.data[i]);
    if (byte < 0x20) {
      quoted += "\\u00";
      quoted += kHex[byte >> 4];
      quoted += kHex[byte & 0xF];
    } else {
      if (byte == '"' || byte == '\\') {
        quoted += '\\';
      }
      quoted += input.data[i];
    }
  }
  quoted += '"';

  iree_string_view_t cursor =
      iree_make_string_view(quoted.data(), quoted.size());
  iree_string_view_t contents;
  IREE_CHECK_OK(iree_json_consume_string(&cursor, &contents));
  std::string output(input.size, '\0');
  iree_host_size_t length = 0;
  IREE_CHECK_OK(iree_json_unescape_string(contents, output.size(),
                                          output.data(), &length));
  if (cursor.size != 0 || length != input.size ||
      !iree_string_view_equal(input,
                              iree_make_string_view(output.data(), length))) {
    __builtin_trap();
  }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  const auto input =
      iree_make_string_view(reinterpret_cast<const char*>(data), size);
  CheckSpelling(input);
  CheckRoundTrip(input);
  return 0;
}
