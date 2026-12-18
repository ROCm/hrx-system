// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Fuzz target for regex compilation and execution.
//
// Tests the regex engine's robustness against:
// - Invalid regex syntax (unclosed brackets, invalid escapes)
// - Patterns that could cause exponential state explosion
// - Unicode edge cases (invalid UTF-8, surrogate pairs)
// - Very long patterns and inputs
// - Edge cases in lookahead assertions
// - Patterns with many alternations/groups
//
// See https://iree.dev/developers/debugging/fuzzing/ for build and run info.

#include <stddef.h>
#include <stdint.h>

#include <vector>

#include "iree/base/api.h"
#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/regex/compile.h"
#include "iree/tokenizer/regex/exec.h"

struct Matches {
  // One entry per nonempty match in a full-input scan.
  std::vector<iree_tokenizer_regex_match_t> expected;
  // Next match to compare in the incremental scan.
  size_t position = 0;
};

static iree_status_t CollectMatch(void* user_data,
                                  iree_tokenizer_regex_match_t match) {
  auto& matches = static_cast<Matches*>(user_data)->expected;
  if (match.start >= match.end ||
      (!matches.empty() && matches.back().end > match.start)) {
    iree_abort();
  }
  matches.push_back(match);
  return iree_ok_status();
}

static iree_status_t CompareMatch(void* user_data,
                                  iree_tokenizer_regex_match_t match) {
  auto& matches = *static_cast<Matches*>(user_data);
  if (matches.position >= matches.expected.size()) {
    iree_abort();
  }
  const auto expected = matches.expected[matches.position++];
  if (match.start != expected.start || match.end != expected.end) {
    iree_abort();
  }
  return iree_ok_status();
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size < 4) {
    return 0;
  }

  const uint16_t control = (uint16_t)(data[0] | (data[1] << 8));
  data += 2;
  size -= 2;
  // Preserve the corpus's pattern/input split. The high bits select case
  // folding and the chunk schedule.
  const size_t pattern_size = iree_max(1u, control % (size / 2 + 1));
  const auto pattern =
      iree_make_string_view(reinterpret_cast<const char*>(data), pattern_size);
  const auto input = iree_make_string_view(
      reinterpret_cast<const char*>(data + pattern_size), size - pattern_size);
  const auto flags =
      (control & 0x8000)
          ? IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_CASE_INSENSITIVE
          : IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_NONE;

  uint8_t* dfa_data = NULL;
  iree_host_size_t dfa_size = 0;
  iree_tokenizer_regex_compile_error_t compile_error = {0};
  iree_status_t status =
      iree_tokenizer_regex_compile(pattern, flags, iree_allocator_system(),
                                   &dfa_data, &dfa_size, &compile_error);

  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    // A rejected pattern must leave no partial result and its diagnostic
    // must refer to bytes within the original input (or its end).
    if (dfa_data || dfa_size || !compile_error.message ||
        compile_error.position > pattern.size ||
        compile_error.length > pattern.size - compile_error.position) {
      iree_abort();
    }
    return 0;
  }
  if (!iree_unicode_utf8_validate(pattern)) {
    iree_abort();
  }

  // Every compiled pattern must pass the loader and produce bounded,
  // ordered spans without replay limits when the entire input is available.
  iree_tokenizer_regex_dfa_t dfa;
  IREE_CHECK_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(dfa_data, dfa_size), &dfa));
  Matches matches;
  IREE_CHECK_OK(iree_tokenizer_regex_exec(&dfa, input, CollectMatch, &matches));
  if (!matches.expected.empty() && matches.expected.back().end > input.size) {
    iree_abort();
  }
  iree_host_size_t match_count = 0;
  IREE_CHECK_OK(iree_tokenizer_regex_count_matches(&dfa, input, &match_count));
  if (match_count != matches.expected.size()) {
    iree_abort();
  }

  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);
  size_t offset = 0;
  while (iree_status_is_ok(status) && offset < input.size) {
    size_t end = offset;
    if (control & 0x4000) {
      // Feeding one scalar at a time forces the executor to preserve each
      // endpoint that the full-input scan may have skipped.
      (void)iree_unicode_utf8_decode(input, &end);
    } else {
      end += iree_min(4 + offset % 13, input.size - offset);
      if (end < input.size) {
        end -= iree_unicode_utf8_incomplete_tail_length(input.data + offset,
                                                        end - offset);
      }
    }
    status = iree_tokenizer_regex_exec_feed(
        &dfa, &state, iree_make_string_view(input.data + offset, end - offset),
        offset, CompareMatch, &matches);
    offset = end;
  }
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_regex_exec_finalize(&dfa, &state, input.size,
                                                iree_string_view_empty(),
                                                CompareMatch, &matches);
  }
  if (iree_status_is_out_of_range(status) &&
      offset > IREE_TOKENIZER_UTIL_REGEX_REWIND_BUFFER_SIZE) {
    // Every span emitted before exhausting the retained tail was checked.
    iree_status_ignore(status);
  } else {
    IREE_CHECK_OK(status);
    if (matches.position != matches.expected.size()) {
      iree_abort();
    }
  }
  iree_allocator_free(iree_allocator_system(), dfa_data);
  return 0;
}
