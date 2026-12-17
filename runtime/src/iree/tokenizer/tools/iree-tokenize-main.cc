// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Native side of the tokenizer smoke tests. The model is loaded once.
// Each line encodes a string or a pair of strings, or decodes an ID array.
// Single inputs start a fresh stream, including when the input is "" or [].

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
IREE_FLAG(bool, offsets, false,
          "Report the byte ranges returned by the model.");
IREE_FLAG(bool, type_ids, false,
          "Report the type IDs assigned by the template.");

namespace {

// Print IDs as they arrive. Retain only the optional columns until the ID
// array is complete. Some tokens leave their offset slots untouched, which
// must be distinguishable from the [0,0] span of an inserted template token.
class TokenWriter {
 public:
  iree_tokenizer_token_output_t Prepare(iree_host_size_t capacity) {
    ids_.resize(capacity);
    if (FLAG_offsets) {
      offsets_.resize(count_);
      offsets_.resize(count_ + capacity, {SIZE_MAX, SIZE_MAX});
    }
    if (FLAG_type_ids) {
      // An inactive template leaves type IDs untouched. Initializing them to
      // zero would look like a successful assignment to sequence A.
      type_ids_.resize(count_);
      type_ids_.resize(count_ + capacity, UINT8_MAX);
    }
    return iree_tokenizer_make_token_output(
        ids_.data(), FLAG_offsets ? offsets_.data() + count_ : nullptr,
        FLAG_type_ids ? type_ids_.data() + count_ : nullptr, capacity);
  }

  void Append(iree_host_size_t count) {
    for (iree_host_size_t i = 0; i < count; ++i) {
      fprintf(stdout, "%s%" PRId32, count_ + i ? "," : "", ids_[i]);
    }
    count_ += count;
  }

  void Finish() {
    fputc(']', stdout);
    if (FLAG_offsets) {
      fputs(",\"offsets\":[", stdout);
      for (iree_host_size_t i = 0; i < count_; ++i) {
        if (i) {
          fputc(',', stdout);
        }
        auto span = offsets_[i];
        if (span.start == SIZE_MAX && span.end == SIZE_MAX) {
          fputs("null", stdout);
        } else {
          fprintf(stdout, "[%" PRIhsz ",%" PRIhsz "]", span.start, span.end);
        }
      }
      fputc(']', stdout);
    }
    if (FLAG_type_ids) {
      fputs(",\"type_ids\":[", stdout);
      for (iree_host_size_t i = 0; i < count_; ++i) {
        fprintf(stdout, "%s%u", i ? "," : "", (unsigned)type_ids_[i]);
      }
      fputc(']', stdout);
    }
    fputs(FLAG_offsets || FLAG_type_ids ? "}\n" : "\n", stdout);
  }

 private:
  // Number of IDs printed so far and length of each populated column.
  iree_host_size_t count_ = 0;
  // Scratch for a single stream call or a complete pair.
  std::vector<iree_tokenizer_token_id_t> ids_;
  // Byte ranges in token order.
  std::vector<iree_tokenizer_offset_t> offsets_;
  // Segment IDs in token order.
  std::vector<uint8_t> type_ids_;
};

iree_status_t Encode(const iree_tokenizer_t* tokenizer, iree_string_view_t text,
                     const iree_string_view_t* text_pair = nullptr) {
  if (FLAG_type_ids && !FLAG_special) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "type IDs require template insertion");
  }
  iree_tokenizer_encode_flags_t flags =
      IREE_TOKENIZER_ENCODE_FLAG_AT_INPUT_START;
  if (FLAG_special) {
    flags |= IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS;
  }
  if (!FLAG_match_special) {
    flags |= IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING;
  }
  if (FLAG_offsets) {
    flags |= IREE_TOKENIZER_ENCODE_FLAG_TRACK_OFFSETS;
  }
  iree_host_size_t state_size = 0;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_encode_state_calculate_size(tokenizer, &state_size));
  std::vector<uint8_t> storage(state_size);
  std::vector<uint8_t> transform(iree_tokenizer_transform_buffer_oneshot_size(
      text_pair ? iree_max(text.size, text_pair->size) : text.size));

  fputs(FLAG_offsets || FLAG_type_ids ? "{\"ids\":[" : "[", stdout);
  TokenWriter writer;
  if (text_pair) {
    // Only the batch API selects a pair template. If the output fills,
    // retry the complete pair before printing any of its token IDs.
    iree_tokenizer_encode_batch_item_t item = {
        .text = text,
        .text_pair = *text_pair,
        .flags = IREE_TOKENIZER_ENCODE_BATCH_ITEM_FLAG_HAS_TEXT_PAIR,
        .output = writer.Prepare(256),
        .out_token_count = 0,
    };
    iree_status_t status;
    while (true) {
      status = iree_tokenizer_encode_batch(
          tokenizer, &item, 1, flags, {storage.data(), storage.size()},
          {transform.data(), transform.size()},
          iree_tokenizer_offset_run_list_empty(), iree_allocator_system());
      if (!iree_status_is_resource_exhausted(status) ||
          item.out_token_count != item.output.capacity) {
        break;
      }
      iree_status_free(status);
      item.output = writer.Prepare(item.output.capacity * 2);
    }
    IREE_RETURN_IF_ERROR(status);
    writer.Append(item.out_token_count);
    writer.Finish();
    return iree_ok_status();
  }

  iree_tokenizer_encode_state_t* state = nullptr;
  IREE_RETURN_IF_ERROR(iree_tokenizer_encode_state_initialize(
      tokenizer, {storage.data(), storage.size()},
      {transform.data(), transform.size()},
      iree_tokenizer_offset_run_list_empty(), flags, iree_allocator_system(),
      &state));

  iree_status_t status = iree_ok_status();
  bool done = false;
  while (iree_status_is_ok(status) && !done) {
    auto output = writer.Prepare(256);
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
    writer.Append(count);
  }
  iree_tokenizer_encode_state_deinitialize(state);
  if (iree_status_is_ok(status)) {
    writer.Finish();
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

iree_status_t Unescape(iree_string_view_t value, std::string& text) {
  text.resize(value.size);
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(
      iree_json_unescape_string(value, text.size(), text.data(), &length));
  text.resize(length);
  return iree_ok_status();
}

struct ArrayInput {
  // A nonempty text array must contain both sequences, even if either is "".
  std::vector<std::string> pair;
  // An empty array or a sequence of integer IDs requests decoding.
  std::vector<int32_t> ids;
};

iree_status_t IREE_API_PTR AppendInput(void* user_data, iree_host_size_t index,
                                       iree_json_value_type_t type,
                                       iree_string_view_t value) {
  auto& input = *static_cast<ArrayInput*>(user_data);
  if (type == IREE_JSON_VALUE_TYPE_STRING && input.ids.empty() && index < 2) {
    return Unescape(value, input.pair.emplace_back());
  }
  if (type != IREE_JSON_VALUE_TYPE_NUMBER || !input.pair.empty()) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "expected a text pair or ID array at index %" PRIhsz, index);
  }
  int64_t id = 0;
  IREE_RETURN_IF_ERROR(iree_json_parse_int64(value, &id));
  if (id < INT32_MIN || id > INT32_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "token ID does not fit in int32");
  }
  input.ids.push_back(static_cast<int32_t>(id));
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
                              "trailing input after array");
    }
    ArrayInput input;
    IREE_RETURN_IF_ERROR(
        iree_json_enumerate_array_typed(array, AppendInput, &input));
    if (input.pair.empty()) {
      return Decode(tokenizer, {input.ids.size(), input.ids.data()});
    }
    if (input.pair.size() != 2) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "expected two strings for a text pair");
    }
    auto first =
        iree_make_string_view(input.pair[0].data(), input.pair[0].size());
    auto second =
        iree_make_string_view(input.pair[1].data(), input.pair[1].size());
    return Encode(tokenizer, first, &second);
  }
  iree_string_view_t escaped;
  IREE_RETURN_IF_ERROR(iree_json_consume_string(&line, &escaped));
  if (!iree_string_view_is_empty(line)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "trailing input after string");
  }
  std::string text;
  IREE_RETURN_IF_ERROR(Unescape(escaped, text));
  return Encode(tokenizer, iree_make_string_view(text.data(), text.size()));
}

}  // namespace

int main(int argc, char** argv) {
  iree_flags_set_usage("iree-tokenize", R"help(
Read one JSON string, pair of strings or token ID array per line on stdin.
Write the encoded IDs or decoded string as JSON on stdout.
With --offsets or --type_ids, encodes return an object with IDs and the
requested columns. An unwritten offset is null. Type IDs require a template.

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
