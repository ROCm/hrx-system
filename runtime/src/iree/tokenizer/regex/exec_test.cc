// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/regex/exec.h"

#include <cstring>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

//===----------------------------------------------------------------------===//
// Test DFA Builder
//===----------------------------------------------------------------------===//

// Helper class to build hand-crafted DFA binaries for testing.
class TestDfaBuilder {
 public:
  void SetNumStates(uint16_t count) {
    header_.magic = IREE_TOKENIZER_UTIL_REGEX_DFA_MAGIC;
    header_.version = IREE_TOKENIZER_UTIL_REGEX_DFA_VERSION;
    header_.num_branches = 1;
    header_.num_states = count;
    rows_.resize(count);
    for (auto& row : rows_) {
      memset(row.transitions, 0xFF, sizeof(row.transitions));
      row.accept_branch = row.fallback_branch = row.end_branch =
          IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH;
    }
  }

  void SetStartState(uint16_t start) {
    header_.start_state = header_.unanchored_start_state = start;
  }

  void SetUnanchoredStartState(uint16_t start) {
    header_.unanchored_start_state = start;
  }

  void SetFlags(iree_tokenizer_regex_dfa_flags_t flags) {
    header_.flags = flags;
  }

  void AddTransition(uint16_t state, uint8_t byte, uint16_t next_state) {
    rows_[state].transitions[byte] = next_state;
  }

  void AddTransitionRange(uint16_t state, uint8_t lo, uint8_t hi,
                          uint16_t next_state) {
    for (int b = lo; b <= hi; ++b) {
      AddTransition(state, static_cast<uint8_t>(b), next_state);
    }
  }

  void SetAccepting(uint16_t state) {
    auto& row = rows_[state];
    row.accept_branch = row.fallback_branch = row.end_branch = 0;
    ++header_.num_accepting;
  }

  void SetLookaheadNegChar(uint16_t state, uint8_t reject_char) {
    auto& row = rows_[state];
    row.lookahead_type = IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_CHAR;
    row.lookahead_data = reject_char;
    row.fallback_branch = IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH;
  }

  void SetLookaheadNegShorthand(uint16_t state,
                                iree_tokenizer_regex_shorthand_t shorthand) {
    auto& row = rows_[state];
    row.lookahead_type = IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_SHORTHAND;
    row.lookahead_data = static_cast<uint8_t>(shorthand);
    row.fallback_branch = IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH;
  }

  void SetFallback(uint16_t state) {
    header_.num_branches = 2;
    rows_[state].fallback_branch = 1;
  }

  std::vector<uint8_t> Build() const {
    const auto layout =
        iree_tokenizer_regex_dfa_layout(header_.num_states, header_.flags);
    std::vector<uint8_t> data(layout.ranges, 0);
    memcpy(data.data(), &header_, sizeof(header_));
    memcpy(data.data() + sizeof(header_), rows_.data(),
           rows_.size() * sizeof(rows_[0]));
    return data;
  }

 private:
  // Header describing the fixture's ordinary and unanchored entry points.
  iree_tokenizer_regex_dfa_header_t header_ = {};
  // Rows in state order. These fixtures have no interval overrides.
  std::vector<iree_tokenizer_regex_dfa_row_t> rows_;
};

// Build a DFA that matches exactly "abc".
// States: 0 (start) --'a'--> 1 --'b'--> 2 --'c'--> 3 (accept)
std::vector<uint8_t> BuildAbcDfa() {
  TestDfaBuilder builder;
  builder.SetNumStates(4);
  builder.SetStartState(0);
  builder.AddTransition(0, 'a', 1);
  builder.AddTransition(1, 'b', 2);
  builder.AddTransition(2, 'c', 3);
  builder.SetAccepting(3);
  return builder.Build();
}

// Build a DFA that matches [a-z]+ (one or more lowercase letters).
// States: 0 (start) --[a-z]--> 1 (accept, self-loop)
std::vector<uint8_t> BuildLowerAlphaDfa() {
  TestDfaBuilder builder;
  builder.SetNumStates(2);
  builder.SetStartState(0);
  builder.AddTransitionRange(0, 'a', 'z', 1);
  builder.AddTransitionRange(1, 'a', 'z', 1);
  builder.SetAccepting(1);
  return builder.Build();
}

// Build a DFA that matches [a-z]+ in Unicode mode.
// This enables UTF-8 decoding so we can test UTF-8 validation.
std::vector<uint8_t> BuildLowerAlphaUnicodeDfa() {
  TestDfaBuilder builder;
  builder.SetNumStates(2);
  builder.SetStartState(0);
  builder.SetFlags(IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_UNICODE);
  builder.AddTransitionRange(0, 'a', 'z', 1);
  builder.AddTransitionRange(1, 'a', 'z', 1);
  builder.SetAccepting(1);
  return builder.Build();
}

// Build a DFA that matches an invalid UTF-8 byte followed by '@'. Invalid
// sequences map to the OTHER pseudo-byte as one replacement character.
std::vector<uint8_t> BuildInvalidAtDfa() {
  TestDfaBuilder builder;
  builder.SetNumStates(3);
  builder.SetStartState(0);
  builder.SetFlags(IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_UNICODE);
  builder.AddTransition(0, IREE_TOKENIZER_UTIL_REGEX_PSEUDO_OTHER, 1);
  builder.AddTransition(1, '@', 2);
  builder.SetAccepting(2);
  return builder.Build();
}

// Build a DFA that matches [0-9]+ (one or more digits).
std::vector<uint8_t> BuildDigitsDfa() {
  TestDfaBuilder builder;
  builder.SetNumStates(2);
  builder.SetStartState(0);
  builder.AddTransitionRange(0, '0', '9', 1);
  builder.AddTransitionRange(1, '0', '9', 1);
  builder.SetAccepting(1);
  return builder.Build();
}

// Build a DFA that matches "a|b|c" (single char: a OR b OR c).
std::vector<uint8_t> BuildAltDfa() {
  TestDfaBuilder builder;
  builder.SetNumStates(2);
  builder.SetStartState(0);
  builder.AddTransition(0, 'a', 1);
  builder.AddTransition(0, 'b', 1);
  builder.AddTransition(0, 'c', 1);
  builder.SetAccepting(1);
  return builder.Build();
}

// Build a DFA that matches "a|abc|b" to test match resumption.
// When matching "abd":
//   - Matches "a" at position 0, continues trying "abc"
//   - Fails at 'd' (position 2) with last_accept = 1
//   - Should resume at position 1 to find "b"
// States:
//   0 (start) --'a'--> 1 (accept), --'b'--> 4 (accept)
//   1 --'b'--> 2
//   2 --'c'--> 3 (accept)
std::vector<uint8_t> BuildAOrAbcOrBDfa() {
  TestDfaBuilder builder;
  builder.SetNumStates(5);
  builder.SetStartState(0);
  builder.AddTransition(0, 'a', 1);
  builder.AddTransition(0, 'b', 4);
  builder.AddTransition(1, 'b', 2);
  builder.AddTransition(2, 'c', 3);
  builder.SetAccepting(1);  // "a"
  builder.SetAccepting(3);  // "abc"
  builder.SetAccepting(4);  // "b"
  return builder.Build();
}

//===----------------------------------------------------------------------===//
// Match Collection Helper
//===----------------------------------------------------------------------===//

struct MatchCollector {
  // Ordered byte ranges with exclusive upper bounds.
  std::vector<std::pair<size_t, size_t>> matches;

  static iree_status_t Callback(void* user_data,
                                iree_tokenizer_regex_match_t match) {
    auto* self = (MatchCollector*)user_data;
    self->matches.push_back({match.start, match.end});
    return iree_ok_status();
  }
};

//===----------------------------------------------------------------------===//
// Loading Tests
//===----------------------------------------------------------------------===//

TEST(DfaLoad, ValidDfa) {
  auto data = BuildAbcDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_EXPECT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  EXPECT_EQ(iree_tokenizer_regex_dfa_state_count(&dfa), 4);
  EXPECT_EQ(iree_tokenizer_regex_dfa_start_state(&dfa), 0);
  EXPECT_FALSE(iree_tokenizer_regex_dfa_is_accepting(&dfa, 0));
  EXPECT_FALSE(iree_tokenizer_regex_dfa_is_accepting(&dfa, 1));
  EXPECT_FALSE(iree_tokenizer_regex_dfa_is_accepting(&dfa, 2));
  EXPECT_TRUE(iree_tokenizer_regex_dfa_is_accepting(&dfa, 3));
}

TEST(DfaLoad, NullData) {
  iree_tokenizer_regex_dfa_t dfa;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_tokenizer_regex_dfa_load(
                            iree_make_const_byte_span(nullptr, 16), &dfa));
}

TEST(DfaLoad, TooSmall) {
  uint8_t data[4] = {0};
  iree_tokenizer_regex_dfa_t dfa;
  iree_status_t status = iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data, sizeof(data)), &dfa);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
}

TEST(DfaLoad, InvalidMagic) {
  auto data = BuildAbcDfa();
  // Corrupt magic.
  data[0] = 'X';
  iree_tokenizer_regex_dfa_t dfa;
  iree_status_t status = iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION, status);
}

TEST(DfaLoad, UnsupportedVersion) {
  for (uint16_t version : {0, 1, 2, 4}) {
    SCOPED_TRACE(version);
    auto data = BuildAbcDfa();
    auto* header = (iree_tokenizer_regex_dfa_header_t*)data.data();
    header->version = version;
    iree_tokenizer_regex_dfa_t dfa;
    iree_status_t status = iree_tokenizer_regex_dfa_load(
        iree_make_const_byte_span(data.data(), data.size()), &dfa);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, status);
  }
}

TEST(DfaLoad, TruncatedData) {
  auto data = BuildAbcDfa();
  // Only provide half the data.
  iree_tokenizer_regex_dfa_t dfa;
  iree_status_t status = iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size() / 2), &dfa);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
}

TEST(DfaLoad, UnalignedDataRejected) {
  auto data = BuildAbcDfa();
  std::vector<uint8_t> buffer(data.size() + 4);
  for (size_t offset = 1; offset <= 4; ++offset) {
    SCOPED_TRACE(offset);
    memcpy(buffer.data() + offset, data.data(), data.size());
    iree_tokenizer_regex_dfa_t dfa;
    iree_status_t status = iree_tokenizer_regex_dfa_load(
        iree_make_const_byte_span(buffer.data() + offset, data.size()), &dfa);
    if (offset == 4) {
      IREE_EXPECT_OK(status);
    } else {
      IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
    }
  }
}

//===----------------------------------------------------------------------===//
// Validation Tests
//===----------------------------------------------------------------------===//

TEST(DfaValidate, ValidDfa) {
  auto data = BuildAbcDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_EXPECT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));
}

TEST(DfaValidate, AcceptingCountMismatch) {
  auto data = BuildAbcDfa();
  // Corrupt accepting count in header.
  auto* header = (iree_tokenizer_regex_dfa_header_t*)data.data();
  header->num_accepting = 5;  // Wrong - only 1 accepting state.

  iree_tokenizer_regex_dfa_t dfa;
  iree_status_t status = iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS, status);
}

TEST(DfaValidate, InvalidLookaheadRejected) {
  auto data = BuildAbcDfa();
  auto* header =
      reinterpret_cast<iree_tokenizer_regex_dfa_header_t*>(data.data());
  auto& accept =
      reinterpret_cast<iree_tokenizer_regex_dfa_row_t*>(header + 1)[3];
  accept.fallback_branch = IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH;
  for (uint8_t type : {0, 1, 2, 3, 255}) {
    SCOPED_TRACE(type);
    accept.lookahead_type = type;
    accept.lookahead_data = 255;
    iree_tokenizer_regex_dfa_t dfa;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_DATA_LOSS,
        iree_tokenizer_regex_dfa_load(
            iree_make_const_byte_span(data.data(), data.size()), &dfa));
    EXPECT_EQ(nullptr, dfa.rows);
  }
}

TEST(DfaValidate, EmptyStringMatchRejected) {
  // Start state as accepting without end anchor = empty-string match.
  TestDfaBuilder builder;
  builder.SetNumStates(1);
  builder.SetStartState(0);
  builder.SetAccepting(0);
  auto data = builder.Build();

  iree_tokenizer_regex_dfa_t dfa;
  iree_status_t status = iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
}

TEST(DfaLoad, SentinelCollisionRejected) {
  // The last row in a table of this size would collide with SPAN_END.
  auto data = BuildAbcDfa();
  auto* header =
      reinterpret_cast<iree_tokenizer_regex_dfa_header_t*>(data.data());
  header->num_states = 0xFFFF;

  iree_tokenizer_regex_dfa_t dfa;
  iree_status_t status = iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
}

TEST(DfaLoad, NeitherStartCanEndASpan) {
  for (int start : {0, 1}) {
    auto data = BuildAbcDfa();
    auto* header =
        reinterpret_cast<iree_tokenizer_regex_dfa_header_t*>(data.data());
    header->unanchored_start_state = 1;
    auto* rows = reinterpret_cast<iree_tokenizer_regex_dfa_row_t*>(header + 1);
    rows[start].transitions['a'] = IREE_TOKENIZER_UTIL_REGEX_SPAN_END;
    iree_tokenizer_regex_dfa_t dfa;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_DATA_LOSS,
        iree_tokenizer_regex_dfa_load(
            iree_make_const_byte_span(data.data(), data.size()), &dfa));
  }
}

//===----------------------------------------------------------------------===//
// Step Function Tests
//===----------------------------------------------------------------------===//

TEST(DfaStep, BasicTransitions) {
  auto data = BuildAbcDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  // Follow the "abc" path.
  // For ASCII bytes, codepoint == byte.
  EXPECT_EQ(iree_tokenizer_regex_dfa_step(&dfa, 0, 'a', 'a'), 1);
  EXPECT_EQ(iree_tokenizer_regex_dfa_step(&dfa, 1, 'b', 'b'), 2);
  EXPECT_EQ(iree_tokenizer_regex_dfa_step(&dfa, 2, 'c', 'c'), 3);

  // Non-matching transitions.
  EXPECT_EQ(iree_tokenizer_regex_dfa_step(&dfa, 0, 'x', 'x'),
            IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION);
  EXPECT_EQ(iree_tokenizer_regex_dfa_step(&dfa, 1, 'a', 'a'),
            IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION);
}

//===----------------------------------------------------------------------===//
// Execution Tests
//===----------------------------------------------------------------------===//

TEST(DfaExec, ExactMatch) {
  auto data = BuildAbcDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_string_view_t text = IREE_SVL("abc");
  IREE_EXPECT_OK(iree_tokenizer_regex_exec(&dfa, text, MatchCollector::Callback,
                                           &collector));

  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 0);
  EXPECT_EQ(collector.matches[0].second, 3);
}

TEST(DfaExec, MultipleMatches) {
  auto data = BuildAbcDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_string_view_t text = IREE_SVL("abcXabc");
  IREE_EXPECT_OK(iree_tokenizer_regex_exec(&dfa, text, MatchCollector::Callback,
                                           &collector));

  ASSERT_EQ(collector.matches.size(), 2);
  EXPECT_EQ(collector.matches[0].first, 0);
  EXPECT_EQ(collector.matches[0].second, 3);
  EXPECT_EQ(collector.matches[1].first, 4);
  EXPECT_EQ(collector.matches[1].second, 7);
}

TEST(DfaExec, Digits) {
  auto data = BuildDigitsDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_string_view_t text = IREE_SVL("abc123xyz456");
  IREE_EXPECT_OK(iree_tokenizer_regex_exec(&dfa, text, MatchCollector::Callback,
                                           &collector));

  ASSERT_EQ(collector.matches.size(), 2);
  EXPECT_EQ(collector.matches[0].first, 3);
  EXPECT_EQ(collector.matches[0].second, 6);
  EXPECT_EQ(collector.matches[1].first, 9);
  EXPECT_EQ(collector.matches[1].second, 12);
}

TEST(DfaExec, NoMatch) {
  auto data = BuildAbcDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_string_view_t text = IREE_SVL("xyz");
  IREE_EXPECT_OK(iree_tokenizer_regex_exec(&dfa, text, MatchCollector::Callback,
                                           &collector));

  EXPECT_EQ(collector.matches.size(), 0);
}

TEST(DfaExec, EmptyInput) {
  auto data = BuildAbcDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_string_view_t text = IREE_SVL("");
  IREE_EXPECT_OK(iree_tokenizer_regex_exec(&dfa, text, MatchCollector::Callback,
                                           &collector));

  EXPECT_EQ(collector.matches.size(), 0);
}

TEST(DfaExec, PartialMatch) {
  auto data = BuildAbcDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  // "ab" is a partial match for "abc" - should not match.
  iree_string_view_t text = IREE_SVL("ab");
  IREE_EXPECT_OK(iree_tokenizer_regex_exec(&dfa, text, MatchCollector::Callback,
                                           &collector));

  EXPECT_EQ(collector.matches.size(), 0);
}

TEST(DfaExec, LeftmostLongestMatching) {
  auto data = BuildLowerAlphaDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_string_view_t text = IREE_SVL("hello world");
  IREE_EXPECT_OK(iree_tokenizer_regex_exec(&dfa, text, MatchCollector::Callback,
                                           &collector));

  // Should match "hello" and "world", not individual letters.
  ASSERT_EQ(collector.matches.size(), 2);
  EXPECT_EQ(collector.matches[0].first, 0);
  EXPECT_EQ(collector.matches[0].second, 5);
  EXPECT_EQ(collector.matches[1].first, 6);
  EXPECT_EQ(collector.matches[1].second, 11);
}

TEST(DfaExec, Alternation) {
  auto data = BuildAltDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_string_view_t text = IREE_SVL("aXbYc");
  IREE_EXPECT_OK(iree_tokenizer_regex_exec(&dfa, text, MatchCollector::Callback,
                                           &collector));

  ASSERT_EQ(collector.matches.size(), 3);
  EXPECT_EQ(collector.matches[0].first, 0);
  EXPECT_EQ(collector.matches[0].second, 1);
  EXPECT_EQ(collector.matches[1].first, 2);
  EXPECT_EQ(collector.matches[1].second, 3);
  EXPECT_EQ(collector.matches[2].first, 4);
  EXPECT_EQ(collector.matches[2].second, 5);
}

TEST(DfaExec, ResumeAfterEmitAtCorrectPosition) {
  // After emitting a match due to a failed longer path, resume scanning from
  // the end of the emitted match, not from the failure position. This ensures
  // characters between last_accept and the failure point are checked for new
  // matches.
  //
  // Pattern: a|abc|b
  // Input: "abd"
  // Execution:
  //   - 'a' at 0: match state 1 (accept), last_accept = 1
  //   - 'b' at 1: state 2 (not accepting)
  //   - 'd' at 2: NO_TRANSITION, emit [0,1)="a"
  //   - Resume at position 1 (not 2!)
  //   - 'b' at 1: match state 4 (accept), last_accept = 2
  //   - 'd' at 2: NO_TRANSITION, emit [1,2)="b"
  //   - Resume at position 2
  //   - 'd' at 2: no match
  // Expected: matches "a" at [0,1) and "b" at [1,2)
  auto data = BuildAOrAbcOrBDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_string_view_t text = IREE_SVL("abd");
  IREE_EXPECT_OK(iree_tokenizer_regex_exec(&dfa, text, MatchCollector::Callback,
                                           &collector));

  // Without the fix, only "a" is found (skips "b" at position 1).
  // With the fix, both "a" and "b" are found.
  ASSERT_EQ(collector.matches.size(), 2);
  EXPECT_EQ(collector.matches[0].first, 0);
  EXPECT_EQ(collector.matches[0].second, 1);  // "a"
  EXPECT_EQ(collector.matches[1].first, 1);
  EXPECT_EQ(collector.matches[1].second, 2);  // "b"
}

//===----------------------------------------------------------------------===//
// Streaming Tests
//===----------------------------------------------------------------------===//

TEST(DfaStreaming, ChunkedInput) {
  auto data = BuildLowerAlphaDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  // Feed "hello world" in two chunks: "hello " and "world".
  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  const char* chunk1 = "hello ";
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view(chunk1, strlen(chunk1)), 0,
      MatchCollector::Callback, &collector));

  // "hello" should be emitted after processing the space.
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 0);
  EXPECT_EQ(collector.matches[0].second, 5);

  const char* chunk2 = "world";
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view(chunk2, strlen(chunk2)),
      strlen(chunk1), MatchCollector::Callback, &collector));

  // "world" hasn't been emitted yet (no terminator seen).
  EXPECT_EQ(collector.matches.size(), 1);

  // Finalize to flush pending match.
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, strlen(chunk1) + strlen(chunk2), iree_string_view_empty(),
      MatchCollector::Callback, &collector));

  ASSERT_EQ(collector.matches.size(), 2);
  EXPECT_EQ(collector.matches[1].first, 6);
  EXPECT_EQ(collector.matches[1].second, 11);
}

TEST(DfaStreaming, MatchAcrossChunks) {
  auto data = BuildAbcDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  // Feed "abc" as "a", "b", "c".
  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view("a", 1), 0, MatchCollector::Callback,
      &collector));
  EXPECT_EQ(collector.matches.size(), 0);

  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view("b", 1), 1, MatchCollector::Callback,
      &collector));
  EXPECT_EQ(collector.matches.size(), 0);

  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view("c", 1), 2, MatchCollector::Callback,
      &collector));
  // Still no match emitted - we're in accepting state but waiting for more.
  EXPECT_EQ(collector.matches.size(), 0);

  // Finalize emits the match.
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, 3, iree_string_view_empty(), MatchCollector::Callback,
      &collector));

  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 0);
  EXPECT_EQ(collector.matches[0].second, 3);
}

//===----------------------------------------------------------------------===//
// Convenience Wrapper Tests
//===----------------------------------------------------------------------===//

TEST(DfaCountMatches, Basic) {
  auto data = BuildLowerAlphaDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  iree_host_size_t count = 0;
  iree_string_view_t text = IREE_SVL("one two three");
  IREE_EXPECT_OK(iree_tokenizer_regex_count_matches(&dfa, text, &count));
  EXPECT_EQ(count, 3);
}

TEST(DfaHasMatch, Found) {
  auto data = BuildAbcDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  bool has_match = false;
  iree_string_view_t text = IREE_SVL("XXXabcYYY");
  IREE_EXPECT_OK(iree_tokenizer_regex_has_match(&dfa, text, &has_match));
  EXPECT_TRUE(has_match);
}

TEST(DfaHasMatch, NotFound) {
  auto data = BuildAbcDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  bool has_match = false;
  iree_string_view_t text = IREE_SVL("XXXYYY");
  IREE_EXPECT_OK(iree_tokenizer_regex_has_match(&dfa, text, &has_match));
  EXPECT_FALSE(has_match);
}

//===----------------------------------------------------------------------===//
// Lookahead at Chunk Boundaries Tests
//===----------------------------------------------------------------------===//

// Build a DFA that matches "a(?!b)" - 'a' NOT followed by 'b'.
// States: 0 (start) --'a'--> 1 (accept with neg lookahead for 'b')
std::vector<uint8_t> BuildANotFollowedByBDfa() {
  TestDfaBuilder builder;
  builder.SetNumStates(2);
  builder.SetStartState(0);
  builder.AddTransition(0, 'a', 1);
  builder.SetAccepting(1);
  builder.SetLookaheadNegChar(1, 'b');
  return builder.Build();
}

TEST(Streaming, LookaheadAcrossChunk_Reject) {
  // Pattern: a(?!b) - match 'a' NOT followed by 'b'
  // Input: "ab" split as "a" + "b"
  // Expected: NO match (b follows a)
  auto data = BuildANotFollowedByBDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  // Feed "a".
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view("a", 1), 0, MatchCollector::Callback,
      &collector));

  // Feed "b".
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view("b", 1), 1, MatchCollector::Callback,
      &collector));

  // Finalize.
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, 2, iree_string_view_empty(), MatchCollector::Callback,
      &collector));

  // Should NOT match - 'b' follows 'a'.
  EXPECT_EQ(collector.matches.size(), 0);
}

TEST(Streaming, LookaheadAcrossChunk_Accept) {
  // Pattern: a(?!b) - match 'a' NOT followed by 'b'
  // Input: "ac" split as "a" + "c"
  // Expected: match "a" at [0,1)
  auto data = BuildANotFollowedByBDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  // Feed "a".
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view("a", 1), 0, MatchCollector::Callback,
      &collector));

  // Feed "c".
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view("c", 1), 1, MatchCollector::Callback,
      &collector));

  // Finalize.
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, 2, iree_string_view_empty(), MatchCollector::Callback,
      &collector));

  // Should match "a" - 'c' doesn't reject the lookahead.
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 0);
  EXPECT_EQ(collector.matches[0].second, 1);
}

TEST(Streaming, LookaheadAtRealEOS) {
  // Pattern: a(?!b) - match 'a' NOT followed by 'b'
  // Input: "a" (nothing follows)
  // Expected: match "a" at [0,1) - EOS means no 'b' follows.
  auto data = BuildANotFollowedByBDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  // Feed "a".
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view("a", 1), 0, MatchCollector::Callback,
      &collector));

  // Finalize (no more input).
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, 1, iree_string_view_empty(), MatchCollector::Callback,
      &collector));

  // Should match "a" - at EOS, negative lookahead passes.
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 0);
  EXPECT_EQ(collector.matches[0].second, 1);
}

// \s+(?!\S) with an optional unconditional |\s+ alternative. Both
// branches consume the same bytes and share the accepting self-loop.
std::vector<uint8_t> BuildWhitespaceDfa(bool fallback) {
  TestDfaBuilder builder;
  builder.SetNumStates(2);
  builder.SetStartState(0);
  for (uint8_t byte : {' ', '\t', '\n', '\r'}) {
    builder.AddTransition(0, byte, 1);
    builder.AddTransition(1, byte, 1);
  }
  builder.SetAccepting(1);
  builder.SetLookaheadNegShorthand(1, IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_S);
  if (fallback) {
    builder.SetFallback(1);
  }
  return builder.Build();
}

// Check absolute spans using the caller-retained input, the indicated
// transient chunks, and fixed chunk sizes down to a single byte.
void CheckAsciiMatches(const std::vector<uint8_t>& data,
                       std::initializer_list<const char*> chunks,
                       const std::vector<std::pair<size_t, size_t>>& expected) {
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));
  std::string input;
  for (const char* chunk : chunks) {
    input += chunk;
  }
  SCOPED_TRACE(::testing::PrintToString(input));

  MatchCollector collector;
  IREE_ASSERT_OK(iree_tokenizer_regex_exec(
      &dfa, iree_make_string_view(input.data(), input.size()),
      MatchCollector::Callback, &collector));
  EXPECT_EQ(collector.matches, expected);

  for (size_t width = 0; width <= input.size(); ++width) {
    SCOPED_TRACE(width);
    collector.matches.clear();
    iree_tokenizer_regex_exec_state_t state;
    iree_tokenizer_regex_exec_initialize(&state, &dfa);
    auto chunk = chunks.begin();
    for (size_t offset = 0; offset < input.size();) {
      size_t length =
          width ? iree_min(width, input.size() - offset) : strlen(*chunk++);
      IREE_ASSERT_OK(iree_tokenizer_regex_exec_feed(
          &dfa, &state, iree_make_string_view(input.data() + offset, length),
          offset, MatchCollector::Callback, &collector));
      offset += length;
    }
    IREE_ASSERT_OK(iree_tokenizer_regex_exec_finalize(
        &dfa, &state, input.size(), iree_string_view_empty(),
        MatchCollector::Callback, &collector));
    EXPECT_EQ(collector.matches, expected);
  }
}

TEST(Streaming, WhitespaceLookaheadChoosesLastPassingEndpoint) {
  auto data = BuildWhitespaceDfa(/*fallback=*/false);
  // In "   x" the lookahead passes before the last space and fails
  // before 'x'. The third space cannot start another match.
  CheckAsciiMatches(data, {" ", "x"}, {});
  CheckAsciiMatches(data, {"  ", "x"}, {{0, 1}});
  CheckAsciiMatches(data, {" ", "  x"}, {{0, 2}});
  CheckAsciiMatches(data, {"     x"}, {{0, 4}});
  // At EOF the negative lookahead passes for the whole trailing run.
  CheckAsciiMatches(data, {"  "}, {{0, 2}});
  CheckAsciiMatches(data, {"a  b  "}, {{1, 2}, {4, 6}});
}

TEST(Streaming, WhitespaceFallbackReplaysLastByteBeforeText) {
  auto data = BuildWhitespaceDfa(/*fallback=*/true);
  // The preferred branch consumes all but the last space before 'x'.
  // Replay must reach that space even if it belongs to an earlier chunk.
  // On this second match only the fallback accepts.
  CheckAsciiMatches(data, {" ", "x"}, {{0, 1}});
  CheckAsciiMatches(data, {"  x"}, {{0, 1}, {1, 2}});
  CheckAsciiMatches(data, {"  ", " x"}, {{0, 2}, {2, 3}});
  CheckAsciiMatches(data, {"\t\n", "x"}, {{0, 1}, {1, 2}});
  CheckAsciiMatches(data, {"\n", "\nA"}, {{0, 1}, {1, 2}});
  CheckAsciiMatches(data, {"\n\n\nA"}, {{0, 2}, {2, 3}});
  CheckAsciiMatches(data, {"a  b"}, {{1, 2}, {2, 3}});
}

TEST(Streaming, WhitespaceFallbackExpiresAtNextMatch) {
  auto data = BuildWhitespaceDfa(/*fallback=*/true);
  // Consecutive failed lookaheads must use their own fallback endpoints.
  CheckAsciiMatches(data, {" ", "x ", "y"}, {{0, 1}, {2, 3}});
  CheckAsciiMatches(data, {"a ", " b", "  ", "c"},
                    {{1, 2}, {2, 3}, {4, 5}, {5, 6}});
  // At EOF the preferred branch extends even after a fallback and rewind.
  CheckAsciiMatches(data, {" ", " "}, {{0, 2}});
  CheckAsciiMatches(data, {"A  "}, {{1, 3}});
  CheckAsciiMatches(data, {"A\n\n"}, {{1, 3}});
  CheckAsciiMatches(data, {"  x  "}, {{0, 1}, {1, 2}, {3, 5}});
  CheckAsciiMatches(data, {"  ", "xy  "}, {{0, 1}, {1, 2}, {4, 6}});
  CheckAsciiMatches(data, {"a  b  "}, {{1, 2}, {2, 3}, {4, 6}});
}

//===----------------------------------------------------------------------===//
// Overlapping Partial Match Tests
//===----------------------------------------------------------------------===//

// Build a DFA that matches exactly "ab".
std::vector<uint8_t> BuildAbDfa() {
  TestDfaBuilder builder;
  builder.SetNumStates(3);
  builder.SetStartState(0);
  builder.AddTransition(0, 'a', 1);
  builder.AddTransition(1, 'b', 2);
  builder.SetAccepting(2);
  return builder.Build();
}

TEST(Matching, OverlappingPartialMatch) {
  // Pattern: ab
  // Input: "aab"
  // Expected: match at [1,3) = "ab"
  // The first 'a' starts a partial match, second 'a' fails it,
  // but the second 'a' starts a new match that succeeds.
  auto data = BuildAbDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_string_view_t text = IREE_SVL("aab");
  IREE_EXPECT_OK(iree_tokenizer_regex_exec(&dfa, text, MatchCollector::Callback,
                                           &collector));

  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 1);
  EXPECT_EQ(collector.matches[0].second, 3);
}

// Build a DFA that matches exactly "abc".
std::vector<uint8_t> BuildAbcOnlyDfa() {
  TestDfaBuilder builder;
  builder.SetNumStates(4);
  builder.SetStartState(0);
  builder.AddTransition(0, 'a', 1);
  builder.AddTransition(1, 'b', 2);
  builder.AddTransition(2, 'c', 3);
  builder.SetAccepting(3);
  return builder.Build();
}

TEST(Matching, RepeatedPrefixFailure) {
  // Pattern: abc
  // Input: "ababc"
  // Expected: match at [2,5) = "abc"
  auto data = BuildAbcOnlyDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_string_view_t text = IREE_SVL("ababc");
  IREE_EXPECT_OK(iree_tokenizer_regex_exec(&dfa, text, MatchCollector::Callback,
                                           &collector));

  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 2);
  EXPECT_EQ(collector.matches[0].second, 5);
}

// Build a DFA that matches exactly "aab".
std::vector<uint8_t> BuildAabDfa() {
  TestDfaBuilder builder;
  builder.SetNumStates(4);
  builder.SetStartState(0);
  builder.AddTransition(0, 'a', 1);
  builder.AddTransition(1, 'a', 2);
  builder.AddTransition(2, 'b', 3);
  builder.SetAccepting(3);
  return builder.Build();
}

TEST(Matching, MultipleFalseStarts) {
  // Pattern: aab
  // Input: "aaaab"
  // Expected: match at [2,5) = "aab"
  auto data = BuildAabDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_string_view_t text = IREE_SVL("aaaab");
  IREE_EXPECT_OK(iree_tokenizer_regex_exec(&dfa, text, MatchCollector::Callback,
                                           &collector));

  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 2);
  EXPECT_EQ(collector.matches[0].second, 5);
}

//===----------------------------------------------------------------------===//
// Review Round 2 Test Cases (Codex + Gemini 3 Pro)
//===----------------------------------------------------------------------===//

// Test "aaab" overlap - requires proper backtracking to match_start + 1.
TEST(Matching, OverlappingPrefixBacktrack) {
  // Pattern: aab
  // Input: "aaab"
  // Expected: match at [1,4) = "aab"
  // This tests the case where we have "aa" then fail on third 'a'.
  // We must restart from position 1 (not position 2) to find the match.
  auto data = BuildAabDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_string_view_t text = IREE_SVL("aaab");
  IREE_EXPECT_OK(iree_tokenizer_regex_exec(&dfa, text, MatchCollector::Callback,
                                           &collector));

  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 1);
  EXPECT_EQ(collector.matches[0].second, 4);
}

// Test accept-then-fail-later scenario.
TEST(Matching, AcceptThenFailLater) {
  // Build DFA: matches "a" or "ab"
  // State 0 --'a'--> State 1 (accepting)
  // State 1 --'b'--> State 2 (accepting)
  // Input: "ac"
  // Expected: match "a" at [0,1), then nothing (c doesn't match)
  TestDfaBuilder builder;
  builder.SetNumStates(3);
  builder.SetStartState(0);
  builder.AddTransition(0, 'a', 1);
  builder.AddTransition(1, 'b', 2);
  builder.SetAccepting(1);
  builder.SetAccepting(2);
  auto data = builder.Build();

  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_string_view_t text = IREE_SVL("ac");
  IREE_EXPECT_OK(iree_tokenizer_regex_exec(&dfa, text, MatchCollector::Callback,
                                           &collector));

  // Should match "a" at [0,1). The 'c' causes transition failure from state 1,
  // but we had an accept at state 1, so we emit that match.
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 0);
  EXPECT_EQ(collector.matches[0].second, 1);
}

// Test streaming with accept-then-fail across chunk boundary.
TEST(Streaming, AcceptThenFailAcrossChunk) {
  // Same DFA as above: matches "a" or "ab"
  TestDfaBuilder builder;
  builder.SetNumStates(3);
  builder.SetStartState(0);
  builder.AddTransition(0, 'a', 1);
  builder.AddTransition(1, 'b', 2);
  builder.SetAccepting(1);
  builder.SetAccepting(2);
  auto data = builder.Build();

  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  // Chunk 1: "a" (in accepting state 1)
  const uint8_t chunk1[] = {'a'};
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)chunk1, sizeof(chunk1)),
      0, MatchCollector::Callback, &collector));

  // Chunk 2: "c" (fails transition from state 1)
  const uint8_t chunk2[] = {'c'};
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)chunk2, sizeof(chunk2)),
      sizeof(chunk1), MatchCollector::Callback, &collector));

  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, sizeof(chunk1) + sizeof(chunk2), iree_string_view_empty(),
      MatchCollector::Callback, &collector));

  // Should match "a" at [0,1).
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 0);
  EXPECT_EQ(collector.matches[0].second, 1);
}

//===----------------------------------------------------------------------===//
// Additional Edge Case Tests
//===----------------------------------------------------------------------===//

// Test NEG_CHAR lookahead with ASCII (should still work after pseudo-byte fix).
TEST(Lookahead, NegCharAscii) {
  // Pattern: a(?!b) - 'a' not followed by 'b'
  TestDfaBuilder builder;
  builder.SetNumStates(2);
  builder.SetStartState(0);
  builder.AddTransition(0, 'a', 1);
  builder.SetAccepting(1);
  builder.SetLookaheadNegChar(1, 'b');
  auto data = builder.Build();

  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  // "ab" - should NOT match (b follows a)
  {
    MatchCollector collector;
    iree_string_view_t text = IREE_SVL("ab");
    IREE_EXPECT_OK(iree_tokenizer_regex_exec(
        &dfa, text, MatchCollector::Callback, &collector));
    EXPECT_EQ(collector.matches.size(), 0);
  }

  // "ac" - should match 'a' at [0,1)
  {
    MatchCollector collector;
    iree_string_view_t text = IREE_SVL("ac");
    IREE_EXPECT_OK(iree_tokenizer_regex_exec(
        &dfa, text, MatchCollector::Callback, &collector));
    ASSERT_EQ(collector.matches.size(), 1);
    EXPECT_EQ(collector.matches[0].first, 0);
    EXPECT_EQ(collector.matches[0].second, 1);
  }
}

// Test Unicode backtracking - does it handle codepoint boundaries correctly?
TEST(Matching, UnicodeBacktrack) {
  // Build DFA: matches two Unicode letters in a row
  TestDfaBuilder builder;
  builder.SetNumStates(3);
  builder.SetStartState(0);
  builder.SetFlags(IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_UNICODE);
  builder.AddTransition(0, IREE_TOKENIZER_UTIL_REGEX_PSEUDO_LETTER, 1);
  builder.AddTransition(1, IREE_TOKENIZER_UTIL_REGEX_PSEUDO_LETTER, 2);
  builder.SetAccepting(2);
  auto data = builder.Build();

  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  // Input: "1é2éé" - should match "éé" at end
  // '1' = 1 byte, 'é' = 2 bytes, '2' = 1 byte, 'é' = 2 bytes, 'é' = 2 bytes
  // Byte positions: 1[0], é[1-2], 2[3], é[4-5], é[6-7]
  // Match should be at [4, 8)
  MatchCollector collector;
  const uint8_t input[] = {'1', 0xC3, 0xA9, '2', 0xC3, 0xA9, 0xC3, 0xA9};
  iree_string_view_t text = {(const char*)input, sizeof(input)};
  IREE_EXPECT_OK(iree_tokenizer_regex_exec(&dfa, text, MatchCollector::Callback,
                                           &collector));

  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 4);
  EXPECT_EQ(collector.matches[0].second, 8);
}

// Test empty chunk handling.
TEST(Streaming, EmptyChunk) {
  auto data = BuildLowerAlphaDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  // Feed: "ab" then empty then "cd"
  const uint8_t chunk1[] = {'a', 'b'};
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)chunk1, sizeof(chunk1)),
      0, MatchCollector::Callback, &collector));

  // Empty chunk (pass nullptr with 0 length)
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)chunk1, 0),
      sizeof(chunk1), MatchCollector::Callback, &collector));

  const uint8_t chunk2[] = {'c', 'd'};
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)chunk2, sizeof(chunk2)),
      sizeof(chunk1), MatchCollector::Callback, &collector));

  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, sizeof(chunk1) + sizeof(chunk2), iree_string_view_empty(),
      MatchCollector::Callback, &collector));

  // Should match "abcd" at [0,4)
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 0);
  EXPECT_EQ(collector.matches[0].second, 4);
}

// Test multiple consecutive lookahead deferrals.
TEST(Streaming, MultipleLookaheadDefers) {
  // Pattern: a(?!b) - 'a' not followed by 'b'
  // Input: "a" in tiny 1-byte chunks, followed by "c"
  TestDfaBuilder builder;
  builder.SetNumStates(2);
  builder.SetStartState(0);
  builder.AddTransition(0, 'a', 1);
  builder.SetAccepting(1);
  builder.SetLookaheadNegChar(1, 'b');
  auto data = builder.Build();

  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  // Feed 'a' alone - should defer lookahead
  const uint8_t a[] = {'a'};
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)a, 1), 0,
      MatchCollector::Callback, &collector));
  EXPECT_EQ(collector.matches.size(), 0);  // Not emitted yet

  // Feed 'c' - lookahead passes (c != b), should emit match
  const uint8_t c[] = {'c'};
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)c, 1), 1,
      MatchCollector::Callback, &collector));

  // Finalize
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, 2, iree_string_view_empty(), MatchCollector::Callback,
      &collector));

  // Should have match "a" at [0,1)
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 0);
  EXPECT_EQ(collector.matches[0].second, 1);
}

//===----------------------------------------------------------------------===//
// UTF-8 Validation Tests
//===----------------------------------------------------------------------===//

// Invalid continuation byte: 2-byte sequence with non-continuation second byte.
TEST(Utf8Validation, InvalidContinuationByte) {
  auto data = BuildLowerAlphaUnicodeDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  // 0xC3 expects continuation (0x80-0xBF), but we give 0x40 ('@').
  // Should decode as replacement char (doesn't match), then '@' (doesn't
  // match).
  const uint8_t input[] = {0xC3, 0x40, 'b', 'c'};

  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)input, sizeof(input)), 0,
      MatchCollector::Callback, &collector));
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, sizeof(input), iree_string_view_empty(),
      MatchCollector::Callback, &collector));

  // 0xC3 becomes replacement char (no match), 0x40='@' (no match), "bc"
  // matches.
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 2);
  EXPECT_EQ(collector.matches[0].second, 4);
}

// Overlong encoding: 2-byte encoding of ASCII (should be 1 byte).
TEST(Utf8Validation, OverlongTwoByte) {
  auto data = BuildLowerAlphaUnicodeDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  // 0xC0 0x80 is overlong encoding of U+0000 (NUL).
  // 0xC1 0xBF is overlong encoding of U+007F (DEL).
  // Both should become replacement char.
  const uint8_t input[] = {0xC0, 0x80, 'a', 'b'};

  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)input, sizeof(input)), 0,
      MatchCollector::Callback, &collector));
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, sizeof(input), iree_string_view_empty(),
      MatchCollector::Callback, &collector));

  // Overlong sequence becomes replacement char (no match), then "ab" matches.
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 2);
  EXPECT_EQ(collector.matches[0].second, 4);
}

// Overlong encoding: 3-byte encoding of 2-byte range.
TEST(Utf8Validation, OverlongThreeByte) {
  auto data = BuildLowerAlphaUnicodeDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  // 0xE0 0x80 0x80 is overlong encoding of U+0000.
  // Valid 3-byte sequences start at U+0800, so 0xE0 must have 2nd byte >= 0xA0.
  const uint8_t input[] = {0xE0, 0x80, 0x80, 'x', 'y'};

  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)input, sizeof(input)), 0,
      MatchCollector::Callback, &collector));
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, sizeof(input), iree_string_view_empty(),
      MatchCollector::Callback, &collector));

  // Overlong becomes replacement char, then "xy" matches.
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 3);
  EXPECT_EQ(collector.matches[0].second, 5);
}

// UTF-16 surrogate codepoints (U+D800-U+DFFF) are invalid in UTF-8.
TEST(Utf8Validation, SurrogateCodepoint) {
  auto data = BuildLowerAlphaUnicodeDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  // 0xED 0xA0 0x80 encodes U+D800 (high surrogate start).
  // 0xED 0xBF 0xBF encodes U+DFFF (low surrogate end).
  // Both are invalid and should become replacement char.
  const uint8_t input[] = {0xED, 0xA0, 0x80, 'z'};

  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)input, sizeof(input)), 0,
      MatchCollector::Callback, &collector));
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, sizeof(input), iree_string_view_empty(),
      MatchCollector::Callback, &collector));

  // Surrogate becomes replacement char, then "z" matches.
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 3);
  EXPECT_EQ(collector.matches[0].second, 4);
}

// Invalid leading byte (0xFF is never valid in UTF-8).
TEST(Utf8Validation, InvalidLeadingByte) {
  auto data = BuildLowerAlphaUnicodeDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  // 0xFF and 0xFE are never valid UTF-8 leading bytes.
  const uint8_t input[] = {0xFF, 0xFE, 'a', 'b'};

  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)input, sizeof(input)), 0,
      MatchCollector::Callback, &collector));
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, sizeof(input), iree_string_view_empty(),
      MatchCollector::Callback, &collector));

  // 0xFF and 0xFE become replacement chars, then "ab" matches.
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 2);
  EXPECT_EQ(collector.matches[0].second, 4);
}

// Continuation byte without leading byte (0x80-0xBF alone).
TEST(Utf8Validation, StrayContinuationByte) {
  auto data = BuildLowerAlphaUnicodeDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  // 0x80 alone is invalid (continuation byte without leader).
  const uint8_t input[] = {0x80, 0x85, 'c', 'd'};

  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)input, sizeof(input)), 0,
      MatchCollector::Callback, &collector));
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, sizeof(input), iree_string_view_empty(),
      MatchCollector::Callback, &collector));

  // Each stray continuation byte becomes replacement char, then "cd" matches.
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 2);
  EXPECT_EQ(collector.matches[0].second, 4);
}

TEST(Utf8Validation, MalformedSequenceRetryUsesDecodedLength) {
  auto data = BuildInvalidAtDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  // The overlong lead byte decodes as one replacement character, so the
  // second malformed byte remains a valid match start for "OTHER @".
  const uint8_t input[] = {0xC0, 0x80, '@'};
  MatchCollector collector;
  IREE_EXPECT_OK(iree_tokenizer_regex_exec(
      &dfa, iree_make_string_view((const char*)input, sizeof(input)),
      MatchCollector::Callback, &collector));

  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 1);
  EXPECT_EQ(collector.matches[0].second, 3);
}

TEST(Utf8Validation, MalformedSequenceAtEndFinalizes) {
  auto data = BuildInvalidAtDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  // This invalid four-byte lead enters a partial match at the final byte. EOF
  // retry must consume the decoded replacement character without advancing
  // beyond the available tail.
  const uint8_t input[] = {0xF6};
  MatchCollector collector;
  IREE_EXPECT_OK(iree_tokenizer_regex_exec(
      &dfa, iree_make_string_view((const char*)input, sizeof(input)),
      MatchCollector::Callback, &collector));
  EXPECT_TRUE(collector.matches.empty());
}

//===----------------------------------------------------------------------===//
// Cross-Chunk Backtracking Tests
//===----------------------------------------------------------------------===//

// Tests for the rewind buffer that enables proper backtracking when a partial
// match starts in chunk A and fails in chunk B.

TEST(CrossChunkBacktrack, AabPatternCrossChunk) {
  // Pattern: "aab"
  // Input: "aa" + "ab" (split so match_start=0 is in chunk 1)
  // When we process "ab" in chunk 2:
  //   - 'a' transitions from state 2 to... NO_TRANSITION (pattern expects 'b')
  //   - We need to backtrack to match_start + 1 = 1
  //   - Position 1 is in chunk 1, so we use the rewind buffer
  // Expected: match "aab" at [1,4)
  auto data = BuildAabDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  // Chunk 1: "aa"
  const uint8_t chunk1[] = {'a', 'a'};
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)chunk1, sizeof(chunk1)),
      0, MatchCollector::Callback, &collector));

  // Chunk 2: "ab"
  const uint8_t chunk2[] = {'a', 'b'};
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)chunk2, sizeof(chunk2)),
      sizeof(chunk1), MatchCollector::Callback, &collector));

  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, sizeof(chunk1) + sizeof(chunk2), iree_string_view_empty(),
      MatchCollector::Callback, &collector));

  // Should match "aab" at [1,4).
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 1);
  EXPECT_EQ(collector.matches[0].second, 4);
}

TEST(CrossChunkBacktrack, AbaPatternCrossChunk) {
  // Pattern: "aba"
  // Input: "ab" + "aba" (split chunks)
  // Chunk 1 processing:
  //   - 'a' starts match at position 0
  //   - 'b' continues match
  // Chunk 2 processing:
  //   - 'a' completes match, emit [0,3)
  //   - Continue from position 3, see 'b' (can't start "aba")
  //   - Position 4 is 'a' but input ends before pattern completes
  // Expected: one match "aba" at [0,3) from "ab" + "a"

  // Build a DFA that matches "aba".
  TestDfaBuilder builder;
  builder.SetNumStates(4);
  builder.SetStartState(0);
  builder.AddTransition(0, 'a', 1);
  builder.AddTransition(1, 'b', 2);
  builder.AddTransition(2, 'a', 3);
  builder.SetAccepting(3);
  auto data = builder.Build();

  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  // Chunk 1: "ab"
  const uint8_t chunk1[] = {'a', 'b'};
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)chunk1, sizeof(chunk1)),
      0, MatchCollector::Callback, &collector));

  // Chunk 2: "aba"
  const uint8_t chunk2[] = {'a', 'b', 'a'};
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)chunk2, sizeof(chunk2)),
      sizeof(chunk1), MatchCollector::Callback, &collector));

  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, sizeof(chunk1) + sizeof(chunk2), iree_string_view_empty(),
      MatchCollector::Callback, &collector));

  // Should match "aba" at [0,3) from chunk1 "ab" + chunk2 first 'a'.
  // After emitting this match, we continue from position 3.
  // Position 3 is 'b' which can't start "aba", position 4 is 'a' but there's
  // no more input to complete the pattern. So only one match.
  // (Non-overlapping semantics - tokenization resumes from match end.)
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 0);
  EXPECT_EQ(collector.matches[0].second, 3);
}

TEST(CrossChunkBacktrack, SingleByteChunks) {
  // Pattern: "aab"
  // Input: "a" + "a" + "a" + "b" (extreme fragmentation)
  // Tests that the rewind buffer correctly accumulates across many chunks.
  auto data = BuildAabDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  // Feed "aaab" one byte at a time.
  size_t offset = 0;
  const uint8_t bytes[] = {'a', 'a', 'a', 'b'};
  for (size_t i = 0; i < sizeof(bytes); ++i) {
    IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
        &dfa, &state, iree_make_string_view((const char*)&bytes[i], 1), offset,
        MatchCollector::Callback, &collector));
    offset += 1;
  }

  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, offset, iree_string_view_empty(), MatchCollector::Callback,
      &collector));

  // Should match "aab" at [1,4).
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 1);
  EXPECT_EQ(collector.matches[0].second, 4);
}

TEST(CrossChunkBacktrack, BacktrackMultipleTimes) {
  // Pattern: "aab"
  // Input: "aaaab" split as "aaa" + "ab"
  // This requires multiple backtracks to find the match.
  auto data = BuildAabDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  // Chunk 1: "aaa"
  const uint8_t chunk1[] = {'a', 'a', 'a'};
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)chunk1, sizeof(chunk1)),
      0, MatchCollector::Callback, &collector));

  // Chunk 2: "ab"
  const uint8_t chunk2[] = {'a', 'b'};
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view((const char*)chunk2, sizeof(chunk2)),
      sizeof(chunk1), MatchCollector::Callback, &collector));

  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, sizeof(chunk1) + sizeof(chunk2), iree_string_view_empty(),
      MatchCollector::Callback, &collector));

  // Should match "aab" at [2,5).
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 2);
  EXPECT_EQ(collector.matches[0].second, 5);
}

//===----------------------------------------------------------------------===//
// Backtrack State Reset Tests
//===----------------------------------------------------------------------===//

// These tests verify that executor state is properly reset on backtrack.
// A winning branch and endpoint belong to exactly one match attempt,
// whether replay starts in the current chunk or in the retained tail.

// Build a DFA that matches a+(?!X)|a+ (one or more 'a' with lookahead and
// fallback).
// States: 0 (start) --'a'--> 1 (accept, self-loop with lookahead (?!X) and
// fallback)
std::vector<uint8_t> BuildOnePlusAWithFallbackDfa() {
  TestDfaBuilder builder;
  builder.SetNumStates(2);
  builder.SetStartState(0);
  builder.AddTransition(0, 'a', 1);
  builder.AddTransition(1, 'a', 1);  // Self-loop for a+.
  builder.SetAccepting(1);
  builder.SetLookaheadNegChar(1, 'X');
  builder.SetFallback(1);
  return builder.Build();
}

TEST(BacktrackStateReset, LiteralLookaheadWithFallback) {
  auto data = BuildOnePlusAWithFallbackDfa();
  // 'X' rejects the second 'a' after the chunk boundary. The preferred
  // branch matches the first 'a', then replay finds the second 'a' via
  // fallback. At EOF the preferred branch wins again.
  CheckAsciiMatches(data, {"aa", "Xa"}, {{0, 1}, {1, 2}, {3, 4}});
  CheckAsciiMatches(data, {"aXab"}, {{0, 1}, {2, 3}});
  CheckAsciiMatches(data, {"aXaXab"}, {{0, 1}, {2, 3}, {4, 5}});
}

//===----------------------------------------------------------------------===//
// Anchor State Tests
//===----------------------------------------------------------------------===//

// Build a DFA that matches "^Hello" - "Hello" only at start of input.
// States: 0 (start at pos 0) --H-e-l-l-o--> 5 (accept)
//         6 (dead state for pos > 0, no transitions)
//
// The key is start_state=0 but unanchored_start_state=6 (dead state).
// This ensures ^ anchor semantics: only matches at position 0.
std::vector<uint8_t> BuildStartAnchoredHelloDfa() {
  TestDfaBuilder builder;
  builder.SetNumStates(7);  // 0-5 for path, 6 for dead state.
  builder.SetStartState(0);
  builder.SetUnanchoredStartState(6);  // Dead state for pos > 0.
  // Distinct entry points are sufficient even without the anchored flag.

  // Path: 0 --'H'--> 1 --'e'--> 2 --'l'--> 3 --'l'--> 4 --'o'--> 5 (accept)
  builder.AddTransition(0, 'H', 1);
  builder.AddTransition(1, 'e', 2);
  builder.AddTransition(2, 'l', 3);
  builder.AddTransition(3, 'l', 4);
  builder.AddTransition(4, 'o', 5);
  builder.SetAccepting(5);

  // State 6 is the dead state: no transitions, not accepting.
  // Any character from state 6 leads to NO_TRANSITION.

  return builder.Build();
}

TEST(AnchorState, StartAnchorResetsInMatch) {
  // After matching a start-anchored pattern (^), the executor must reset
  // pending=false so callers don't incorrectly believe they're mid-match
  // when processing subsequent input.
  auto data = BuildStartAnchoredHelloDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  // Feed "Hello World" - should match "Hello" at position 0.
  const char* text = "Hello World";
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view(text, strlen(text)), 0,
      MatchCollector::Callback, &collector));

  // Critical assertion: After processing, pending must be false.
  // The match at [0,5) was emitted; there's no ongoing partial match.
  EXPECT_FALSE(iree_tokenizer_regex_exec_has_pending(&state))
      << "pending should be false after anchored "
         "match completes";

  // Verify the match was found correctly.
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 0);
  EXPECT_EQ(collector.matches[0].second, 5);  // "Hello"

  // Finalize should not produce additional matches.
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_finalize(
      &dfa, &state, strlen(text), iree_string_view_empty(),
      MatchCollector::Callback, &collector));
  EXPECT_EQ(collector.matches.size(), 1);  // Still just one match.
}

TEST(AnchorState, StartAnchorStreamingResetsInMatch) {
  // Streaming variant: Feed input in chunks, verify state is correct.
  // Pattern: ^Hello
  // Input: "He" + "llo World"
  auto data = BuildStartAnchoredHelloDfa();
  iree_tokenizer_regex_dfa_t dfa;
  IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(data.data(), data.size()), &dfa));

  MatchCollector collector;
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, &dfa);

  // Chunk 1: "He" - partial match, pending should be true.
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view("He", 2), 0, MatchCollector::Callback,
      &collector));
  EXPECT_TRUE(iree_tokenizer_regex_exec_has_pending(&state))
      << "Should be mid-match after 'He'";
  EXPECT_EQ(collector.matches.size(), 0) << "No match emitted yet";

  // Chunk 2: "llo World" - completes match, pending should become false.
  IREE_EXPECT_OK(iree_tokenizer_regex_exec_feed(
      &dfa, &state, iree_make_string_view("llo World", 9), 2,
      MatchCollector::Callback, &collector));

  // Critical: After match completes, pending must be false.
  EXPECT_FALSE(iree_tokenizer_regex_exec_has_pending(&state))
      << "pending should be false after anchored "
         "match completes (streaming)";

  // Verify match.
  ASSERT_EQ(collector.matches.size(), 1);
  EXPECT_EQ(collector.matches[0].first, 0);
  EXPECT_EQ(collector.matches[0].second, 5);  // "Hello"
}

}  // namespace
