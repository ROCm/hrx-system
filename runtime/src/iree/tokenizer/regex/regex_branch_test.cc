// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/base/internal/unicode.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/regex/compile.h"

namespace {

class RegexBranches : public ::testing::Test {
 protected:
  void Compile(const char* pattern) {
    iree_tokenizer_regex_compile_error_t error = {0};
    IREE_ASSERT_OK(iree_tokenizer_regex_compile_and_load(
        iree_make_cstring_view(pattern), 0, iree_allocator_system(), &dfa_,
        &storage_, &error));
  }

  ~RegexBranches() override {
    iree_allocator_free(iree_allocator_system(), storage_);
  }

  void Check(const std::string& text, const std::vector<std::string>& expected,
             size_t chunk_size) {
    SCOPED_TRACE(::testing::Message()
                 << "text=" << ::testing::PrintToString(text)
                 << " chunk=" << chunk_size);
    Capture capture = {text, {}};
    if (chunk_size == 0) {
      IREE_ASSERT_OK(iree_tokenizer_regex_exec(
          &dfa_, iree_make_string_view(text.data(), text.size()), Collect,
          &capture));
      IREE_ASSERT_OK(iree_tokenizer_regex_exec(
          &dfa_, iree_make_string_view(text.data(), text.size()), nullptr,
          nullptr));
    } else {
      iree_tokenizer_regex_exec_state_t state;
      iree_tokenizer_regex_exec_initialize(&state, &dfa_);
      for (size_t offset = 0; offset < text.size();) {
        size_t count = std::min(chunk_size, text.size() - offset);
        count -= iree_unicode_utf8_incomplete_tail_length(text.data() + offset,
                                                          count);
        if (count == 0) {
          count = std::min<size_t>(text.size() - offset,
                                   iree_unicode_utf8_sequence_length(
                                       static_cast<uint8_t>(text[offset])));
        }
        IREE_ASSERT_OK(iree_tokenizer_regex_exec_feed(
            &dfa_, &state, iree_make_string_view(text.data() + offset, count),
            offset, Collect, &capture));
        offset += count;
      }
      IREE_ASSERT_OK(iree_tokenizer_regex_exec_finalize(
          &dfa_, &state, text.size(), iree_string_view_empty(), Collect,
          &capture));
    }
    EXPECT_EQ(capture.matches, expected);
  }

  void CheckAllBoundaries(const std::string& text,
                          const std::vector<std::string>& expected) {
    for (size_t chunk = 0; chunk <= text.size(); ++chunk) {
      Check(text, expected, chunk);
    }
  }

 private:
  struct Capture {
    // Original text indexed by the executor's absolute match offsets.
    const std::string& text;
    // Complete match sequence in callback order.
    std::vector<std::string> matches;
  };

  static iree_status_t Collect(void* user_data,
                               iree_tokenizer_regex_match_t match) {
    auto& capture = *static_cast<Capture*>(user_data);
    capture.matches.push_back(
        capture.text.substr(match.start, match.end - match.start));
    return iree_ok_status();
  }

  // Loaded views into the owned serialized DFA.
  iree_tokenizer_regex_dfa_t dfa_ = {};
  // Serialized DFA storage owned by this test instance.
  uint8_t* storage_ = nullptr;
};

TEST_F(RegexBranches, GreedyContinuationThroughNonAcceptingStates) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(\s*[\r\n]+|\s+(?!\S)|\s+)"));
  CheckAllBoundaries(" \n    \n    x", {" \n    \n", "   ", " "});
  CheckAllBoundaries("\n    x", {"\n", "   ", " "});
  CheckAllBoundaries("\n   ", {"\n", "   "});
  CheckAllBoundaries("\u00a0\n\u2003\n  x", {"\u00a0\n\u2003\n", " ", " "});
}

TEST_F(RegexBranches, LookaheadOnSpaceCanPreemptAnAdjacentWord) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"( (?!A)| ?\p{L}+)"));
  CheckAllBoundaries("one Alpha beta Another",
                     {"one", " Alpha", " ", "beta", " Another"});
}

TEST_F(RegexBranches, LastSuccessfulLookaheadPreemptsLongerFallback) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"([a!]+(?!\w)|[a!]+)"));
  CheckAllBoundaries("a!a!aaab", {"a!a", "!aaa"});
  CheckAllBoundaries("a!a!aaa", {"a!a!aaa"});
}

TEST_F(RegexBranches, GapsBeforeCategoryAndExactStarts) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(^a|\p{N}+|[一-丁]+)"));
  CheckAllBoundaries("a long gap with another a Ωé٢3ø丁一!",
                     {"a", "٢3", "丁一"});
}

TEST_F(RegexBranches, CommitsWhenTheWinningBranchDies) {
  // All 64 branches are alive at the start. After 'ab', only the lower
  // priority branch ab+c can continue. Skipping that state would delay the
  // match of 'a' until its endpoint is no longer available for replay.
  std::string pattern = "a(?!x)|ab+c";
  for (int i = 2; i < 64; ++i) {
    pattern += "|z" + std::to_string(i) + "!";
  }
  ASSERT_NO_FATAL_FAILURE(Compile(pattern.c_str()));
  std::string text =
      "a" + std::string(2 * IREE_TOKENIZER_UTIL_REGEX_REWIND_BUFFER_SIZE, 'b') +
      "z63!";
  Check(text, {"a", "z63!"}, 0);
  Check(text, {"a", "z63!"}, 1);
}

TEST_F(RegexBranches, StartAnchorWithLookahead) {
  ASSERT_NO_FATAL_FAILURE(Compile("^a(?!x)"));
  CheckAllBoundaries("a a", {"a"});
  CheckAllBoundaries("ax a", {});
  CheckAllBoundaries("ba", {});
}

TEST_F(RegexBranches, EarlierLookaheadWinsWhenItPasses) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(\s+(?!\S)|\s*[\r\n]+|\s+)"));
  CheckAllBoundaries(" \n    \n    x", {" \n    \n   ", " "});
  CheckAllBoundaries("\n   ", {"\n   "});
}

TEST_F(RegexBranches, EarlierUnconditionalBranchWins) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(\s+|\s+(?!\S)|\s*[\r\n]+)"));
  CheckAllBoundaries(" \n    \n    x", {" \n    \n    "});
  CheckAllBoundaries("\n   ", {"\n   "});
}

TEST_F(RegexBranches, BoundedGreedyContinuation) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(a(?:ba){1,3}|a+(?!b)|a+)"));
  CheckAllBoundaries("ababababa", {"abababa", "a"});
}

TEST_F(RegexBranches, ReplaysSuffixAfterAcceptedPrefix) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"((?:ab)+|a+(?!b)|a+)"));
  CheckAllBoundaries("ababa", {"abab", "a"});
}

TEST_F(RegexBranches, ReplaysSuffixAfterUnfinishedPrefix) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(abx|b(?!q)|b)"));
  CheckAllBoundaries("ab", {"b"});
}

TEST_F(RegexBranches, EmitsMatchesInsideRewindBuffer) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(a[bc]*z|a(?!x)|b)"));
  CheckAllBoundaries("abbbcX", {"a", "b", "b", "b"});
}

TEST_F(RegexBranches, EndAnchorCanSupersedeEarlierAcceptance) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(a*b$|a+(?!c)|a+)"));
  CheckAllBoundaries("aaab", {"aaab"});
  CheckAllBoundaries("abab", {"a", "ab"});
}

TEST_F(RegexBranches, DuplicateLiteralsKeepBothContinuations) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"([\u00E9]x|\u00E9y)"));
  CheckAllBoundaries("\u00E9x\u00E9y\u00E9z", {"\u00E9x", "\u00E9y"});
}

TEST_F(RegexBranches, PartialAndNestedRangesSplitAtBothEndpoints) {
  ASSERT_NO_FATAL_FAILURE(
      Compile(R"([\u03B1-\u03B4]x|[\u03B2-\u03B3]y|[\u03B3-\u03B5]z)"));
  CheckAllBoundaries(
      "\u03B1y\u03B2x\u03B2y\u03B3x\u03B3y\u03B3z\u03B4z\u03B5x\u03B5z",
      {"\u03B2x", "\u03B2y", "\u03B3x", "\u03B3y", "\u03B3z", "\u03B4z",
       "\u03B5z"});
}

TEST_F(RegexBranches, RangeAndCategoryKeepBothContinuations) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(\p{L}y|[\u0080-\u00FF]x)"));
  CheckAllBoundaries("\u00E9x\u00E9y\u00B1x\u00B1y\u0100x\u0100y",
                     {"\u00E9x", "\u00E9y", "\u00B1x", "\u0100y"});
}

TEST_F(RegexBranches, NegationComplementsTheEntireFoldedClass) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"((?i:[^a\u00E9\p{N}])+|[\u00E9]x)"));
  CheckAllBoundaries("baAC\u00C9\u00E9\u00E9x6\u0662\u03B2!!",
                     {"b", "C\u00C9", "\u00E9x", "\u03B2!!"});
}

TEST_F(RegexBranches, LookaheadUsesTheSameAsciiFoldAsTheConsumingClass) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"((?i:\u00E9(?!X))|[\u00E9-\u00EA][xX])"));
  CheckAllBoundaries("\u00E9x\u00E9X\u00E9!\u00E9",
                     {"\u00E9x", "\u00E9X", "\u00E9", "\u00E9"});
}

TEST_F(RegexBranches, SeparatorsAndNextLineAreBothWhitespace) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(\p{Z}z|\p{C}c|\ss)"));
  CheckAllBoundaries("\u00A0z\u2028s\u2029c\u0085z\u0085c\u0085s\u0084s",
                     {"\u00A0z", "\u2028s", "\u0085c", "\u0085s"});
}

TEST_F(RegexBranches, ReplacementLiteralAndMalformedByteDifferInCategory) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(\uFFFDx|\p{S}y|\p{C}z)"));
  CheckAllBoundaries("\uFFFDx\uFFFDy\uFFFDz\xFFx\xFFy\xFFz",
                     {"\uFFFDx", "\uFFFDy", "\xFFx", "\xFFz"});
}

TEST_F(RegexBranches, TruncatedSequenceAtEndCountsAsMalformedBytes) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(\uFFFDx|\p{C}$)"));
  CheckAllBoundaries("!\xE2\x82", {"\x82"});
}

TEST_F(RegexBranches, ExactAndCategoryPathsPreserveLookaheadPriority) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(\u00E9+(?!x)|\p{L}+)"));
  CheckAllBoundaries("\u00E9\u00E9x \u00E9\u00E9y",
                     {"\u00E9", "\u00E9x", "\u00E9\u00E9", "y"});
}

TEST_F(RegexBranches, OnlyOneOfTwoOverlappingPathsRequiresEndOfInput) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"([\u03B1-\u03B3]|[\u03B2-\u03B4]$)"));
  CheckAllBoundaries("\u03B4\u03B2\u03B1\u03B4",
                     {"\u03B2", "\u03B1", "\u03B4"});
}

TEST_F(RegexBranches, EndAnchorCannotEnableAnotherConsumingEdge) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(\u00E9$x|\p{L}y)"));
  CheckAllBoundaries("\u00E9x\u00E9y", {"\u00E9y"});
}

TEST_F(RegexBranches, LookaheadCannotSatisfyAnEndAnchor) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(\u00E9(?!x)$)"));
  CheckAllBoundaries("\u00E9y\u00E9", {"\u00E9"});
}

TEST_F(RegexBranches, EndAnchorCannotBypassAnotherPathsLookahead) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(\u00E9$|\p{L}(?!x))"));
  CheckAllBoundaries("\u00E9x\u00E9", {"x", "\u00E9"});
}

TEST_F(RegexBranches, EndOfInputSelectsItsOwnHighestPriorityBranch) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(\u00E9x$|\u00E9(?!q)|\p{L}x)"));
  CheckAllBoundaries("\u00E9x!\u00E9x", {"\u00E9", "\u00E9x"});
}

TEST_F(RegexBranches, GroupedAlternativesShareTheirEndAnchor) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"((\u00E9x(?!z)|\u00E9)$)"));
  CheckAllBoundaries("\u00E9q \u00E9x! \u00E9x", {"\u00E9x"});
  CheckAllBoundaries("\u00E9x \u00E9", {"\u00E9"});
}

TEST_F(RegexBranches, NestedPrioritiesPrecedeTheNextSibling) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"((\u00E9x$|\u00E9(?!q))|\p{L}x)"));
  CheckAllBoundaries("\u00E9x!\u00E9x", {"\u00E9", "\u00E9x"});
}

TEST_F(RegexBranches, NestedPrioritiesFollowThePreviousSibling) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(\u00E9x$|(\u00E9(?!q)|\p{L}x))"));
  CheckAllBoundaries("\u00E9x!\u00E9x", {"\u00E9", "\u00E9x"});
}

// Each term can match empty, but each also has a real path or assertion.
TEST_F(RegexBranches, OptionalAndConditionalPathsArePreserved) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(a(?:x{0}|é)b?c|q(?:$))"));
  CheckAllBoundaries("ac aéc abc aébc q!q", {"ac", "aéc", "abc", "aébc", "q"});
}

TEST_F(RegexBranches, RepeatedLookaheadGuardsTheNextIteration) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"((?i:(\p{L}(?!x))+))"));
  CheckAllBoundaries("\u00E9aXb\u00E9x", {"\u00E9", "Xb", "x"});
}

TEST_F(RegexBranches, RepeatedLookaheadIntersectsExactRangesAndCategories) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(([\u0080-\u00FF](?!\s))+)"));
  CheckAllBoundaries("\u00E9\u00E9\u0085\u00E9\u00A0\u00E9",
                     {"\u00E9", "\u0085", "\u00A0\u00E9"});
}

TEST_F(RegexBranches, GroupedLookaheadCannotBypassAConsumingSuffix) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"((\u00E9(?!q)|\p{N})[xq])"));
  CheckAllBoundaries("\u00E9q!\u00E9x!7q!", {"\u00E9x", "7q"});
}

TEST_F(RegexBranches, ConditionalStartAnchorRequiresAbsolutePositionZero) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(((?!x))^\u00E9b|\u00E9)"));
  CheckAllBoundaries("\u00E9b \u00E9b", {"\u00E9b", "\u00E9"});
  CheckAllBoundaries("!\u00E9b", {"\u00E9"});
}

TEST_F(RegexBranches, InitialMismatchDisablesAnchoredContinuations) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(^\u00E9x|\p{L}y)"));
  CheckAllBoundaries("\u00E9x\u00E9x\u00E9y", {"\u00E9x", "\u00E9y"});
  CheckAllBoundaries("!\u00E9x\u00E9y", {"\u00E9y"});
}

TEST_F(RegexBranches, SearchAcrossAsciiGapsResumesInsideRejectedMatches) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(^a|b[0-9]+!|\p{N}+)"));
  CheckAllBoundaries("a----ab12...ab3!--\u0664..9",
                     {"a", "12", "b3!", "\u0664", "9"});
}

TEST_F(RegexBranches, RepeatingRunsStopAtLookaheadAndNonAsciiInput) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"([a\u00E9]+(?!z)|[a-z]+)"));
  CheckAllBoundaries("aaaaaaaz \u00E9aaa\u00E9z",
                     {"aaaaaa", "az", "\u00E9aaa", "z"});
}

TEST_F(RegexBranches, DifferentBytesLoopInTheSameRowButChangeLookahead) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"([@a]+(?!\w)|[@a]+|z)"));
  // Only '@' satisfies the lookahead. The first branch takes everything
  // before the last '@', leaving the fallback to consume that '@' and 'aaa'.
  CheckAllBoundaries("@@@aaa@@@aaaz", {"@@@aaa@@", "@aaa", "z"});
  CheckAllBoundaries("@@@aaa@@@aaa", {"@@@aaa@@@aaa"});
}

TEST_F(RegexBranches, OneShotRetainsItsCompleteInput) {
  ASSERT_NO_FATAL_FAILURE(Compile(R"(\s*[\r\n]+|\s+(?!\S)|\s+)"));
  std::string spaces(IREE_TOKENIZER_UTIL_REGEX_REWIND_BUFFER_SIZE * 2, ' ');
  Check("\n" + spaces, {"\n", spaces}, 0);
}

}  // namespace
