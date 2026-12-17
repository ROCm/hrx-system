// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Native side of the tokenizer smoke tests. The model is loaded once.
// Each input and output is one JSON value per line. A string encodes to
// an ID array and an ID array decodes to text. Each line starts a fresh
// stream, including when the input is "" or [].

#include <stdio.h>

#include <iostream>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/base/internal/json.h"
#include "iree/base/tooling/flags.h"
#include "iree/tokenizer/testing/model_file.h"
#include "iree/tokenizer/tokenizer.h"

IREE_FLAG(string, tokenizer, "", "Path to a tokenizer.json or .tiktoken file.");
IREE_FLAG(string, encoding, "",
          "Tiktoken encoding (defaults to the filename stem).");
IREE_FLAG(bool, special, true, "Add configured prefix and suffix tokens.");
IREE_FLAG(bool, match_special, true,
          "Match added token spellings in text, including <|endoftext|>. "
          "Matching is independent of template insertion (--special).");
IREE_FLAG(bool, decode_special, false,
          "Include special tokens in decoded text.");

namespace {

iree_status_t Encode(const iree_tokenizer_t* tokenizer,
                     iree_string_view_t text) {
  iree_tokenizer_encode_flags_t flags =
      IREE_TOKENIZER_ENCODE_FLAG_AT_INPUT_START;
  if (FLAG_special) {
    flags |= IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS;
  }
  if (!FLAG_match_special) {
    flags |= IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING;
  }
  iree_host_size_t state_size = 0;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_encode_state_calculate_size(tokenizer, &state_size));
  std::vector<uint8_t> storage(state_size);
  std::vector<uint8_t> transform(
      iree_tokenizer_transform_buffer_oneshot_size(text.size));
  iree_tokenizer_encode_state_t* state = nullptr;
  IREE_RETURN_IF_ERROR(iree_tokenizer_encode_state_initialize(
      tokenizer, {storage.data(), storage.size()},
      {transform.data(), transform.size()},
      iree_tokenizer_offset_run_list_empty(), flags, iree_allocator_system(),
      &state));

  fputc('[', stdout);
  bool first = true;
  iree_tokenizer_token_id_t ids[256];
  auto output = iree_tokenizer_make_token_output(ids, nullptr, nullptr,
                                                 IREE_ARRAYSIZE(ids));
  iree_status_t status = iree_ok_status();
  bool done = false;
  while (iree_status_is_ok(status) && !done) {
    iree_host_size_t consumed = 0;
    iree_host_size_t count = 0;
    if (text.size) {
      status = iree_tokenizer_encode_state_feed(state, text, output, &consumed,
                                                &count);
      text = iree_string_view_remove_prefix(text, consumed);
    } else {
      status = iree_tokenizer_encode_state_finalize(state, output, &count);
      done = !iree_tokenizer_encode_state_has_pending(state);
    }
    if (!iree_status_is_ok(status)) {
      break;
    }
    // The entire remaining input and a fresh output span were available.
    if (!done && !consumed && !count) {
      status = iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "encoder stalled with %" PRIhsz " input bytes left", text.size);
    }
    for (iree_host_size_t i = 0; i < count; ++i) {
      fprintf(stdout, "%s%" PRId32, first ? "" : ",", ids[i]);
      first = false;
    }
  }
  iree_tokenizer_encode_state_deinitialize(state);
  if (iree_status_is_ok(status)) {
    fputs("]\n", stdout);
  }
  return status;
}

// Encode control bytes, quotes and backslashes so arbitrary decoded text
// remains a single JSON record. The input span need not be NUL-terminated.
void PrintEscapedText(const char* text, iree_host_size_t length) {
  for (iree_host_size_t i = 0; i < length; ++i) {
    unsigned char c = text[i];
    if (c < 0x20) {
      fprintf(stdout, "\\u%04x", (unsigned)c);
    } else {
      if (c == '"' || c == '\\') {
        fputc('\\', stdout);
      }
      fputc(c, stdout);
    }
  }
}

iree_status_t Decode(const iree_tokenizer_t* tokenizer,
                     iree_tokenizer_token_id_list_t tokens) {
  iree_host_size_t state_size = 0;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_decode_state_calculate_size(tokenizer, &state_size));
  std::vector<uint8_t> storage(state_size);
  iree_tokenizer_decode_state_t* state = nullptr;
  IREE_RETURN_IF_ERROR(iree_tokenizer_decode_state_initialize(
      tokenizer,
      FLAG_decode_special ? IREE_TOKENIZER_DECODE_FLAG_NONE
                          : IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS,
      {storage.data(), storage.size()}, &state));

  fputc('"', stdout);
  std::vector<char> buffer(IREE_TOKENIZER_DECODE_OUTPUT_RECOMMENDED_SIZE);
  iree_status_t status = iree_ok_status();
  bool done = false;
  while (iree_status_is_ok(status) && !done) {
    iree_host_size_t consumed = 0;
    iree_host_size_t written = 0;
    iree_mutable_string_view_t output = {buffer.data(), buffer.size()};
    if (tokens.count) {
      status = iree_tokenizer_decode_state_feed(state, tokens, output,
                                                &consumed, &written);
      tokens.values += consumed;
      tokens.count -= consumed;
    } else {
      status = iree_tokenizer_decode_state_finalize(state, output, &written);
      if (iree_status_is_resource_exhausted(status)) {
        // The recorded prefix is valid and the decoder retains the rest.
        iree_status_free(status);
        status = iree_ok_status();
      } else {
        done = true;
      }
    }
    if (!iree_status_is_ok(status)) {
      break;
    }
    PrintEscapedText(buffer.data(), written);
    if (!done && !consumed && !written) {
      // An individual token may require more contiguous space.
      buffer.resize(buffer.size() * 2);
    }
  }
  iree_tokenizer_decode_state_deinitialize(state);
  if (iree_status_is_ok(status)) {
    fputs("\"\n", stdout);
  }
  return status;
}

iree_status_t IREE_API_PTR AppendId(void* user_data, iree_host_size_t index,
                                    iree_json_value_type_t type,
                                    iree_string_view_t value) {
  if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected integer token ID at index %" PRIhsz,
                            index);
  }
  int64_t id = 0;
  IREE_RETURN_IF_ERROR(iree_json_parse_int64(value, &id));
  if (id < INT32_MIN || id > INT32_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "token ID does not fit in int32");
  }
  static_cast<std::vector<int32_t>*>(user_data)->push_back(
      static_cast<int32_t>(id));
  return iree_ok_status();
}

iree_status_t ProcessLine(const iree_tokenizer_t* tokenizer,
                          iree_string_view_t line) {
  line = iree_string_view_trim(line);
  if (iree_string_view_starts_with_char(line, '[')) {
    iree_string_view_t array;
    IREE_RETURN_IF_ERROR(iree_json_consume_array(&line, &array));
    if (!iree_string_view_is_empty(line)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "trailing input after ID array");
    }
    std::vector<int32_t> ids;
    IREE_RETURN_IF_ERROR(
        iree_json_enumerate_array_typed(array, AppendId, &ids));
    return Decode(tokenizer, {ids.size(), ids.data()});
  }
  iree_string_view_t escaped;
  IREE_RETURN_IF_ERROR(iree_json_consume_string(&line, &escaped));
  if (!iree_string_view_is_empty(line)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "trailing input after string");
  }
  std::string text(escaped.size, '\0');
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(
      iree_json_unescape_string(escaped, text.size(), text.data(), &length));
  return Encode(tokenizer, iree_make_string_view(text.data(), length));
}

}  // namespace

int main(int argc, char** argv) {
  iree_flags_set_usage("iree-tokenize", R"help(
Read one JSON string or token ID array per line on stdin.
Write the encoded IDs or decoded string as JSON on stdout.

  printf '%s\n' '"hello world"' '[98,105,110]' | iree-tokenize \
    --tokenizer=runtime/src/iree/tokenizer/testdata/bpe_bytelevel_minimal.json

The example prints [98,105,110] and "hello world" on separate lines.
)help");
  iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv);
  if (!FLAG_tokenizer[0] || argc != 1) {
    fprintf(stderr, "Expected --tokenizer=<file> and JSON lines on stdin.\n");
    return EXIT_FAILURE;
  }
  iree_tokenizer_t* tokenizer = nullptr;
  iree_status_t status =
      iree_tokenizer_test_load_file(FLAG_tokenizer, FLAG_encoding, &tokenizer);
  iree_host_size_t count = 0;
  std::string line;
  while (iree_status_is_ok(status) && std::getline(std::cin, line)) {
    ++count;
    status =
        ProcessLine(tokenizer, iree_make_string_view(line.data(), line.size()));
    if (!iree_status_is_ok(status)) {
      status = iree_status_annotate_f(status, "input line %" PRIhsz, count);
    }
  }
  iree_tokenizer_free(tokenizer);
  if (!iree_status_is_ok(status)) {
    iree_status_fprint(stderr, status);
    iree_status_free(status);
    return EXIT_FAILURE;
  }
  if (std::cin.bad() || !std::cin.eof() || ferror(stdin)) {
    perror("reading stdin");
    return EXIT_FAILURE;
  }
  if (!count) {
    fprintf(stderr, "No tokenizer inputs.\n");
    return EXIT_FAILURE;
  }
  if (fflush(stdout) || ferror(stdout)) {
    perror("writing stdout");
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
