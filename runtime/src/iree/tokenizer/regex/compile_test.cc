// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Regex compiler tests focused on compilation behavior:
// - Error detection and reporting (syntax errors, unsupported features)
// - DFA structure verification (state count, flags, validation)
//
// For end-to-end matching tests, see regex_test.cc.
// For executor-only tests with hand-built DFAs, see exec_test.cc.

#include "iree/tokenizer/regex/compile.h"

#include <cstring>
#include <string>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/regex/internal/parser.h"

namespace {

//===----------------------------------------------------------------------===//
// Test Utilities
//===----------------------------------------------------------------------===//

// Helper to compile a pattern and check for errors.
class CompiledPattern {
 public:
  explicit CompiledPattern(const char* pattern,
                           iree_tokenizer_regex_compile_flags_t flags = 0) {
    iree_tokenizer_regex_compile_error_t error = {0};
    status_ = iree_tokenizer_regex_compile_and_load(IREE_SV(pattern), flags,
                                                    iree_allocator_system(),
                                                    &dfa_, &storage_, &error);
    if (!iree_status_is_ok(status_) && error.message) {
      error_message_ = error.message;
      error_position_ = error.position;
    }
  }

  ~CompiledPattern() {
    iree_status_ignore(status_);
    if (storage_) {
      iree_allocator_free(iree_allocator_system(), storage_);
    }
  }

  bool ok() const { return iree_status_is_ok(status_); }
  iree_status_code_t status_code() const { return iree_status_code(status_); }
  const char* error_message() const { return error_message_.c_str(); }
  iree_host_size_t error_position() const { return error_position_; }

  const iree_tokenizer_regex_dfa_t* dfa() const {
    return ok() ? &dfa_ : nullptr;
  }

 private:
  iree_status_t status_;
  iree_tokenizer_regex_dfa_t dfa_ = {};
  uint8_t* storage_ = nullptr;
  std::string error_message_;
  iree_host_size_t error_position_ = 0;
};

//===----------------------------------------------------------------------===//
// Compilation Error Tests
//===----------------------------------------------------------------------===//

TEST(Compile, EmptyPatternFails) {
  CompiledPattern pat("");
  EXPECT_FALSE(pat.ok());
  EXPECT_EQ(pat.status_code(), IREE_STATUS_INVALID_ARGUMENT);
}

TEST(Compile, AllocationFailureHasDiagnosticAndNoStorage) {
  IREE_ALLOCATOR_INLINE_STORAGE(storage, 64);
  iree_tokenizer_regex_dfa_t dfa;
  uint8_t* data = nullptr;
  iree_tokenizer_regex_compile_error_t error;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_tokenizer_regex_compile_and_load(
          IREE_SV("x+"), IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_NONE,
          iree_allocator_inline_arena(&storage.header), &dfa, &data, &error));
  EXPECT_EQ(data, nullptr);
  EXPECT_EQ(dfa.header, nullptr);
  ASSERT_NE(error.message, nullptr);
  EXPECT_STRNE(error.message, "");
}

TEST(Compile, UnbalancedParenthesis) {
  CompiledPattern pat("(abc");
  EXPECT_FALSE(pat.ok());
  EXPECT_EQ(pat.status_code(), IREE_STATUS_INVALID_ARGUMENT);
}

TEST(Compile, UnbalancedBracket) {
  CompiledPattern pat("[abc");
  EXPECT_FALSE(pat.ok());
  EXPECT_EQ(pat.status_code(), IREE_STATUS_INVALID_ARGUMENT);
}

TEST(Compile, InvalidEscape) {
  CompiledPattern pat("\\q");  // \q is not a valid escape.
  EXPECT_FALSE(pat.ok());
}

TEST(Compile, InvalidEscapeInCharClass) {
  CompiledPattern pat("[\\q]");  // \q is not valid inside char class either.
  EXPECT_FALSE(pat.ok());
}

TEST(Compile, InvalidUnicodeProperty) {
  CompiledPattern pat("\\p{X}");  // X is not a valid property.
  EXPECT_FALSE(pat.ok());
}

TEST(Compile, UnicodeSubcategoriesNotSupported) {
  // Unicode subcategories (Lu, Ll, Nd, etc.) are not supported.
  // Only general categories (L, N, P, M, S, Z, C) are available.
  CompiledPattern lu("\\p{Lu}");  // Uppercase Letter - not supported.
  EXPECT_FALSE(lu.ok());
  EXPECT_EQ(lu.status_code(), IREE_STATUS_INVALID_ARGUMENT);

  CompiledPattern nd("\\p{Nd}");  // Decimal Number - not supported.
  EXPECT_FALSE(nd.ok());

  // General categories should work.
  CompiledPattern l("\\p{L}");  // All Letters - supported.
  EXPECT_TRUE(l.ok()) << l.error_message();

  CompiledPattern n("\\p{N}");  // All Numbers - supported.
  EXPECT_TRUE(n.ok()) << n.error_message();
}

TEST(Compile, SurrogateCodepointsRejected) {
  // Surrogate codepoints (U+D800-U+DFFF) are reserved for UTF-16 encoding
  // and are not valid Unicode scalar values.
  CompiledPattern low("\\uD800");  // Start of the surrogate range.
  EXPECT_FALSE(low.ok());
  EXPECT_EQ(low.status_code(), IREE_STATUS_INVALID_ARGUMENT);
  EXPECT_NE(strstr(low.error_message(), "surrogate"), nullptr)
      << "Expected 'surrogate' in error, got: " << low.error_message();

  CompiledPattern high("\\uDFFF");  // End of the surrogate range.
  EXPECT_FALSE(high.ok());
  EXPECT_EQ(high.status_code(), IREE_STATUS_INVALID_ARGUMENT);

  CompiledPattern mid("\\uD9AB");  // Middle of surrogate range.
  EXPECT_FALSE(mid.ok());
  EXPECT_EQ(mid.status_code(), IREE_STATUS_INVALID_ARGUMENT);

  // Valid codepoints just outside the surrogate range should work.
  CompiledPattern before("\\uD7FF");  // Just before surrogates.
  EXPECT_TRUE(before.ok()) << before.error_message();

  CompiledPattern after("\\uE000");  // Just after surrogates.
  EXPECT_TRUE(after.ok()) << after.error_message();
}

TEST(Compile, RejectsMalformedUtf8AndNonScalarEscapes) {
  for (const char* scalar :
       {"\xFF", "\x80", "\xE2\x82", "\xC0\x80", "\xED\xA0\x80",
        "\xF4\x90\x80\x80", R"(\uD800)", R"(\uDFFF)"}) {
    for (const std::string& pattern :
         {std::string("a") + scalar, std::string("[") + scalar + "]"}) {
      CompiledPattern pat(pattern.c_str());
      EXPECT_EQ(pat.status_code(), IREE_STATUS_INVALID_ARGUMENT);
      EXPECT_EQ(pat.error_position(), 1u);
    }
  }
}

TEST(Compile, QuantifierBoundsRequireAsciiDigits) {
  for (const char* pattern :
       {"a{１}", "a{1,٣}", "a{\xFF}", "a{1,\xFF}", "a{65535}", "a{1,65535}"}) {
    CompiledPattern pat(pattern);
    EXPECT_EQ(pat.status_code(), IREE_STATUS_INVALID_ARGUMENT);
  }
  CompiledPattern decimal("a{0002,0003}");
  EXPECT_TRUE(decimal.ok()) << decimal.error_message();
}

TEST(Compile, BracketedPropertiesRequireRecognizedNames) {
  for (const char* property : {"Lu", "Ll", "Lt", "Lm", "Lo", "LC", "Nd", "Pc",
                               "Mc", "Sc", "Zl", "Cn"}) {
    const std::string pattern = std::string("[\\p{") + property + "}]";
    CompiledPattern pat(pattern.c_str());
    EXPECT_TRUE(pat.ok()) << property << ": " << pat.error_message();
  }
  for (const char* property : {"Lx", "NdL", "Pq", "S!", "M\xFF", ""}) {
    const std::string pattern = std::string("[\\p{") + property + "}]";
    CompiledPattern pat(pattern.c_str());
    EXPECT_EQ(pat.status_code(), IREE_STATUS_INVALID_ARGUMENT);
  }
}

TEST(Compile, MalformedEscapesAndSetEndpointsAreErrors) {
  for (const char* pattern :
       {R"(\u000)", R"(\u0x20)", R"(\u 100)", R"([\uFF-0])", R"([α-\uDFFF])",
        R"([\u03B4-α])", R"([a-\d])", R"([\d-a])", R"([a-\p{L}])",
        R"([\p{L}-a])"}) {
    CompiledPattern pat(pattern);
    EXPECT_EQ(pat.status_code(), IREE_STATUS_INVALID_ARGUMENT) << pattern;
  }
}

TEST(Compile, TruncatedCountReportsEndOfInput) {
  for (const char* pattern : {"a{", "é{2,"}) {
    uint8_t* data = nullptr;
    iree_host_size_t size = 0;
    iree_tokenizer_regex_compile_error_t error;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          iree_tokenizer_regex_compile(IREE_SV(pattern), 0,
                                                       iree_allocator_system(),
                                                       &data, &size, &error));
    EXPECT_EQ(error.position, strlen(pattern));
    EXPECT_EQ(error.length, 0u);
    EXPECT_EQ(size, 0u);
    EXPECT_EQ(data, nullptr);
    iree_allocator_free(iree_allocator_system(), data);
  }
}

TEST(Compile, QuantifierWithoutPrecedingElement) {
  CompiledPattern pat("*abc");
  EXPECT_FALSE(pat.ok());
}

TEST(Compile, InvalidQuantifierRange) {
  CompiledPattern pat("a{5,2}");  // min > max.
  EXPECT_FALSE(pat.ok());
}

TEST(Compile, InvalidQuantifierEmpty) {
  CompiledPattern pat("a{}");  // Empty braces.
  EXPECT_FALSE(pat.ok());
}

TEST(Compile, InvalidQuantifierMissingMin) {
  CompiledPattern pat("a{,3}");  // Missing min before comma.
  EXPECT_FALSE(pat.ok());
}

TEST(Compile, UnterminatedEscape) {
  // Pattern ending with backslash.
  CompiledPattern pat("abc\\");
  EXPECT_FALSE(pat.ok());
  EXPECT_EQ(pat.status_code(), IREE_STATUS_INVALID_ARGUMENT);
}

TEST(Compile, ExcessiveNestingDepthFails) {
  // Build a pattern with 101 nested groups: (((((...(a)...)))))
  // The parser has a limit of 100 levels to prevent stack overflow.
  std::string pattern;
  for (int i = 0; i < 101; ++i) {
    pattern += "(";
  }
  pattern += "a";
  for (int i = 0; i < 101; ++i) {
    pattern += ")";
  }

  CompiledPattern pat(pattern.c_str());
  EXPECT_FALSE(pat.ok());
  EXPECT_EQ(pat.status_code(), IREE_STATUS_INVALID_ARGUMENT);
  EXPECT_NE(strstr(pat.error_message(), "nesting depth"), nullptr)
      << "Expected error message to mention nesting depth, got: "
      << pat.error_message();
}

TEST(Compile, ExcessiveAlternationBranchesFails) {
  // Build a pattern with 256 alternation branches: a0|a1|a2|...|a255.
  // The NFA has a limit of 255 branches because branch_index is uint8_t.
  std::string pattern;
  for (int i = 0; i < 256; ++i) {
    if (i > 0) {
      pattern += "|";
    }
    pattern += "a" + std::to_string(i);
  }

  CompiledPattern pat(pattern.c_str());
  EXPECT_FALSE(pat.ok());
  EXPECT_EQ(pat.status_code(), IREE_STATUS_RESOURCE_EXHAUSTED);
}

TEST(Compile, MaxAlternationBranchesSucceeds) {
  // Build a pattern with exactly 255 alternation branches - should succeed.
  std::string pattern;
  for (int i = 0; i < 255; ++i) {
    if (i > 0) {
      pattern += "|";
    }
    pattern += "a" + std::to_string(i);
  }

  CompiledPattern pat(pattern.c_str());
  EXPECT_TRUE(pat.ok()) << pat.error_message();
}

TEST(Compile, TrackedAlternationCapacity) {
  for (size_t count : {64u, 65u}) {
    SCOPED_TRACE(count);
    std::string pattern = "a(?!x)";
    for (size_t i = 1; i < count; ++i) {
      pattern += "|a" + std::to_string(i);
    }
    CompiledPattern compiled(pattern.c_str());
    if (count == 64) {
      ASSERT_TRUE(compiled.ok()) << compiled.error_message();
      const auto* dfa = compiled.dfa();
      EXPECT_EQ(iree_tokenizer_regex_branch_mask(dfa->alive_branches,
                                                 dfa->header->start_state),
                UINT64_MAX);
    } else {
      EXPECT_EQ(compiled.status_code(), IREE_STATUS_RESOURCE_EXHAUSTED);
    }
  }
}

TEST(Compile, PackedV2TablesAfterLookahead) {
  // Exercise both parities and the second bitmap word. The final range
  // transition enters the state that requires the end anchor.
  for (size_t length : {1u, 2u, 62u, 63u}) {
    SCOPED_TRACE(length);
    std::string pattern = "b(?!x)|" + std::string(length, 'a') + "[一-龥]$";
    CompiledPattern compiled(pattern.c_str());
    ASSERT_TRUE(compiled.ok()) << compiled.error_message();
    const auto* dfa = compiled.dfa();
    ASSERT_EQ(dfa->header->version, 2);
    size_t states = dfa->header->num_states;
    ASSERT_EQ(states, length + 3);
    ASSERT_EQ(dfa->num_ranges, 1);

    const auto* bytes = reinterpret_cast<const uint8_t*>(dfa->header);
    size_t bitmap_size = 8 * ((states + 63) / 64);
    size_t anchors = 16 + 512 * states + bitmap_size + 4 * states;
    size_t branches = anchors + 2 * bitmap_size;
    size_t ranges = branches + 16 * states;
    EXPECT_EQ(dfa->start_anchor_bitmap, bytes + anchors);
    EXPECT_EQ(dfa->end_anchor_bitmap, bytes + anchors + bitmap_size);
    EXPECT_EQ(reinterpret_cast<const uint8_t*>(dfa->alive_branches),
              bytes + branches);
    ASSERT_EQ(reinterpret_cast<const uint8_t*>(dfa->accepting_branches),
              bytes + branches + 8 * states);
    ASSERT_EQ(reinterpret_cast<const uint8_t*>(dfa->ranges),
              bytes + ranges + 4);

    uint16_t accept = dfa->ranges[0].target_state;
    ASSERT_EQ(accept, states - 1);
    EXPECT_TRUE(
        iree_tokenizer_regex_requires_anchor(dfa->end_anchor_bitmap, accept));
    EXPECT_EQ(iree_tokenizer_regex_branch_mask(dfa->accepting_branches, accept),
              2u);
  }
}

TEST(Compile, RetainsUnconditionalBranchIdentity) {
  const char* patterns[] = {"a+|a+(?!c)", "a+(?!c)|a+", "a*b|a+(?!c)|a+"};
  for (uint8_t branch = 0; branch < 3; ++branch) {
    SCOPED_TRACE(patterns[branch]);
    CompiledPattern compiled(patterns[branch]);
    ASSERT_TRUE(compiled.ok()) << compiled.error_message();
    const auto* dfa = compiled.dfa();
    auto state =
        iree_tokenizer_regex_dfa_step(dfa, dfa->header->start_state, 'a', 'a');
    ASSERT_NE(state, IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION);
    ASSERT_NE(dfa->lookahead, nullptr);
    EXPECT_EQ(dfa->lookahead[state].fallback_branch, branch);
  }
}

TEST(Compile, SerializedFallbackBranchValidation) {
  CompiledPattern compiled("a(?!x)|a");
  ASSERT_TRUE(compiled.ok()) << compiled.error_message();
  const auto* dfa = compiled.dfa();
  auto state =
      iree_tokenizer_regex_dfa_step(dfa, dfa->header->start_state, 'a', 'a');
  ASSERT_NE(state, IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION);
  auto* lookahead =
      const_cast<iree_tokenizer_regex_lookahead_t*>(dfa->lookahead);
  for (uint8_t branch : {3, 64}) {
    SCOPED_TRACE(branch);
    lookahead[state].fallback_branch = branch;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                          iree_tokenizer_regex_dfa_validate(dfa));
  }
}

TEST(Compile, MaxNestingDepthSucceeds) {
  // Build a pattern with exactly 100 nested groups - should succeed.
  std::string pattern;
  for (int i = 0; i < 100; ++i) {
    pattern += "(";
  }
  pattern += "a";
  for (int i = 0; i < 100; ++i) {
    pattern += ")";
  }

  CompiledPattern pat(pattern.c_str());
  EXPECT_TRUE(pat.ok()) << pat.error_message();
}

TEST(Compile, InvalidUnicodePropertyEmpty) {
  // Empty unicode property.
  CompiledPattern pat("\\p{}");
  EXPECT_FALSE(pat.ok());
}

TEST(Compile, InvalidUnicodePropertyUnclosed) {
  // Unclosed unicode property.
  CompiledPattern pat("\\p{L");
  EXPECT_FALSE(pat.ok());
}

TEST(Compile, PossessivePlusValid) {
  // a++ is a valid possessive quantifier (one or more, possessive).
  CompiledPattern pat("a++");
  EXPECT_TRUE(pat.ok()) << pat.error_message();
}

TEST(Compile, PossessiveStarValid) {
  // a*+ is a valid possessive quantifier (zero or more, possessive).
  // Prefix with 'b' to avoid empty-match validation error.
  CompiledPattern pat("ba*+");
  EXPECT_TRUE(pat.ok()) << pat.error_message();
}

TEST(Compile, LazyStarValid) {
  // a*? is a lazy quantifier (zero or more, non-greedy).
  // DFA engines are inherently greedy, so lazy modifiers are accepted but
  // have no effect on matching behavior.
  // Prefix with 'b' to avoid empty-match validation error.
  CompiledPattern pat("ba*?c");
  EXPECT_TRUE(pat.ok()) << pat.error_message();
}

TEST(Compile, LazyPlusValid) {
  // a+? is a lazy quantifier (one or more, non-greedy).
  CompiledPattern pat("a+?");
  EXPECT_TRUE(pat.ok()) << pat.error_message();
}

TEST(Compile, LazyQuestionValid) {
  // a?? is a lazy quantifier (zero or one, non-greedy).
  // Prefix with 'b' to avoid empty-match validation error.
  CompiledPattern pat("ba??c");
  EXPECT_TRUE(pat.ok()) << pat.error_message();
}

TEST(Compile, LazyBraceQuantifierValid) {
  // a{1,3}? is a lazy quantifier with explicit bounds.
  CompiledPattern pat("a{1,3}?");
  EXPECT_TRUE(pat.ok()) << pat.error_message();
}

TEST(Compile, EmptyAlternativeBranch) {
  // Empty branch in alternation - "|b" means "" or "b".
  CompiledPattern pat("|b");
  // This might be valid (matching empty string or b).
  // If valid, it should compile.
  if (pat.ok()) {
    // Just ensure it compiles without crashing.
    EXPECT_NE(pat.dfa(), nullptr);
  }
}

TEST(Compile, TrailingAlternation) {
  // "a|" means "a" or "".
  CompiledPattern pat("a|");
  // This might be valid depending on implementation.
  // Just ensure it doesn't crash.
  (void)pat.ok();
}

//===----------------------------------------------------------------------===//
// Negative Lookahead Tests
//===----------------------------------------------------------------------===//

TEST(Compile, MaximalLiteralRunProducesIdenticalDfa) {
  struct {
    // User pattern with an explicit maximality check.
    const char* asserted;
    // Equivalent greedy pattern with no runtime lookahead.
    const char* run;
  } cases[] = {
      {R"((?:\r?\n)+(?!\r?\n))", R"((?:\r?\n)+)"},
      {R"((?:ab){2,}(?!ab))", R"((?:ab){2,})"},
      {R"((?i:(?:ab?ac{1,3}a)+(?!ab?ac{1,3}a)))", R"((?i:(?:ab?ac{1,3}a)+))"},
      {R"(((?:x?y)+(?!((x){0,1}y))))", R"((?:x?y)+)"},
  };
  for (const auto& test : cases) {
    SCOPED_TRACE(test.asserted);
    CompiledPattern asserted(test.asserted);
    CompiledPattern run(test.run);
    ASSERT_TRUE(asserted.ok()) << asserted.error_message();
    ASSERT_TRUE(run.ok()) << run.error_message();
    EXPECT_EQ(asserted.dfa()->lookahead, nullptr);
    auto size = [](const iree_tokenizer_regex_dfa_t* dfa) {
      return iree_tokenizer_regex_dfa_binary_size(
          dfa->header->num_states, dfa->header->flags, dfa->num_ranges);
    };
    ASSERT_EQ(size(asserted.dfa()), size(run.dfa()));
    EXPECT_EQ(0, std::memcmp(asserted.dfa()->header, run.dfa()->header,
                             size(run.dfa())));
  }
}

TEST(Compile, UnprovenCompoundLookaheadReportsAssertionPosition) {
  for (const char* pattern : {
           "a(?!bc)",
           "(?:ab)+(?!ac)",
           "(?:a?b)+(?!ab)",
           "(?:a{1,3}b)+(?!a{1,2}b)",
           "(?:a?b?)+(?!a?b?)",
           "(?:a?a)+(?!a?a)",
           "(?i:a?A)+(?!a?A)",
           "(?i:ab)+(?!ab)",
           "(?:ab|ba)+(?!ab|ba)",
           "(?:ab)*(?!ab)",
           "(?:ab){1,3}(?!ab)",
           "(?:ab)+?(?!ab)",
           "(?:ab){1,}?(?!ab)",
           "(?:a?+b)+(?!a?b)",
           "(?:ab)+(?!ab)|a",
           "(?:(?:ab)+(?!ab))b",
           "((?:ab)+(?!ab))+",
       }) {
    SCOPED_TRACE(pattern);
    CompiledPattern pat(pattern);
    EXPECT_EQ(pat.status_code(), IREE_STATUS_UNIMPLEMENTED);
    EXPECT_EQ(pat.error_position(), std::string(pattern).find("(?!"));
    EXPECT_NE(std::strstr(pat.error_message(), "lookahead"), nullptr);
  }
}

TEST(Compile, MalformedCompoundLookaheadStillReportsSyntaxError) {
  CompiledPattern pat(R"((?:\r?\n)+(?!\r?\n)");
  EXPECT_EQ(pat.status_code(), IREE_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(pat.error_position(), 10u);
  EXPECT_NE(std::strstr(pat.error_message(), "unbalanced"), nullptr);

  std::string nested;
  for (size_t i = 0; i < 101; ++i) {
    nested += "(?!";
  }
  nested += "a" + std::string(101, ')');
  CompiledPattern too_deep(nested.c_str());
  EXPECT_EQ(too_deep.status_code(), IREE_STATUS_INVALID_ARGUMENT);
  EXPECT_NE(std::strstr(too_deep.error_message(), "nesting"), nullptr);
}

TEST(Compile, NegativeLookaheadCharClassRejectsAtCompileTime) {
  // Explicit character class in lookahead is not yet supported.
  CompiledPattern pat("a(?![abc])");
  EXPECT_FALSE(pat.ok());
  EXPECT_EQ(pat.status_code(), IREE_STATUS_UNIMPLEMENTED);
}

TEST(Compile, NegativeLookaheadCharRangeRejectsAtCompileTime) {
  // Character range in lookahead should fail at compile time.
  CompiledPattern pat("a(?![a-z])");
  EXPECT_FALSE(pat.ok());
  EXPECT_EQ(pat.status_code(), IREE_STATUS_UNIMPLEMENTED);
}

TEST(Compile, NegativeLookaheadNegatedClassRejectsAtCompileTime) {
  // Negated character class in lookahead should also fail at compile time.
  CompiledPattern pat("a(?![^abc])");
  EXPECT_FALSE(pat.ok());
  EXPECT_EQ(pat.status_code(), IREE_STATUS_UNIMPLEMENTED);
}

TEST(Compile, NegativeLookaheadDotRejectsAtCompileTime) {
  // Dot lookahead is not supported - only makes sense at end-of-string.
  CompiledPattern pat("a(?!.)");
  EXPECT_FALSE(pat.ok());
  EXPECT_EQ(pat.status_code(), IREE_STATUS_UNIMPLEMENTED);
}

TEST(Compile, NegativeLookaheadUnicodePropRejectsAtCompileTime) {
  // Unicode property lookahead is not supported.
  CompiledPattern pat(R"(a(?!\p{L}))");
  EXPECT_FALSE(pat.ok());
  EXPECT_EQ(pat.status_code(), IREE_STATUS_UNIMPLEMENTED);
}

// Mid-pattern lookahead is not supported - must be at end of branch.
TEST(Compile, NegativeLookaheadMidPatternRejects) {
  // Lookahead followed by more pattern elements is invalid.
  CompiledPattern pat("a(?!b)c");
  EXPECT_FALSE(pat.ok());
  EXPECT_EQ(pat.status_code(), IREE_STATUS_INVALID_ARGUMENT);
}

TEST(Compile, NegativeLookaheadAtStartRejects) {
  // Lookahead at start followed by more pattern is invalid.
  CompiledPattern pat("(?!a)b");
  EXPECT_FALSE(pat.ok());
  EXPECT_EQ(pat.status_code(), IREE_STATUS_INVALID_ARGUMENT);
}

TEST(Compile, NegativeLookaheadMultipleRejects) {
  // Multiple lookaheads in sequence - first one is mid-pattern.
  CompiledPattern pat("x(?!y)(?!z)");
  EXPECT_FALSE(pat.ok());
  EXPECT_EQ(pat.status_code(), IREE_STATUS_INVALID_ARGUMENT);
}

// Verify that supported lookahead types still compile.
TEST(Compile, NegativeLookaheadSupportedTypesCompile) {
  // Single character lookahead.
  CompiledPattern pat1("a(?!b)");
  EXPECT_TRUE(pat1.ok()) << pat1.error_message();

  // Shorthand lookaheads.
  CompiledPattern pat2("a(?!\\d)");
  EXPECT_TRUE(pat2.ok()) << pat2.error_message();

  CompiledPattern pat3("a(?!\\s)");
  EXPECT_TRUE(pat3.ok()) << pat3.error_message();

  CompiledPattern pat4("a(?!\\S)");
  EXPECT_TRUE(pat4.ok()) << pat4.error_message();

  CompiledPattern pat5("a(?!\\w)");
  EXPECT_TRUE(pat5.ok()) << pat5.error_message();
}

TEST(Compile, NegativeLookaheadInAlternationBranchValid) {
  // Lookahead at end of each alternation branch is valid.
  CompiledPattern pat("a(?!b)|c(?!d)");
  EXPECT_TRUE(pat.ok()) << pat.error_message();
}

TEST(Compile, NegativeLookaheadInGroupEndValid) {
  // Lookahead at end of group is valid.
  CompiledPattern pat("(ab(?!c))+");
  EXPECT_TRUE(pat.ok()) << pat.error_message();
}

TEST(Compile, ConflictingLookaheadsReject) {
  // Same prefix with different lookahead constraints is not supported.
  // a(?!b)|a(?!c) - both branches match 'a' but have conflicting lookahead.
  CompiledPattern pat("a(?!b)|a(?!c)");
  EXPECT_FALSE(pat.ok());
  EXPECT_EQ(pat.status_code(), IREE_STATUS_INVALID_ARGUMENT);
}

//===----------------------------------------------------------------------===//
// Anchor Error Tests
//===----------------------------------------------------------------------===//

TEST(Compile, BothAnchorsEmptyPattern) {
  // ^$ would match empty string, but our engine rejects empty-string matches.
  // This should fail validation.
  CompiledPattern pat("^$");
  EXPECT_FALSE(pat.ok());
}

//===----------------------------------------------------------------------===//
// DFA Structure Verification Tests
//===----------------------------------------------------------------------===//

TEST(Compile, DfaHasCorrectStateCount) {
  CompiledPattern pat("abc");
  ASSERT_TRUE(pat.ok()) << pat.error_message();

  // abc needs at least 4 states: start, a, ab, abc(accept).
  EXPECT_GE(iree_tokenizer_regex_dfa_state_count(pat.dfa()), 4);
}

TEST(Compile, DfaValidates) {
  CompiledPattern pat("\\w+");
  ASSERT_TRUE(pat.ok()) << pat.error_message();

  iree_status_t validation = iree_tokenizer_regex_dfa_validate(pat.dfa());
  IREE_EXPECT_OK(validation);
}

TEST(Compile, ExactRangeCannotHideAnInvalidCategoryTransition) {
  CompiledPattern pattern(R"([\u0080-\u00FF])");
  ASSERT_TRUE(pattern.ok()) << pattern.error_message();
  const auto* dfa = pattern.dfa();
  const uint16_t start = dfa->header->start_state;
  auto* row = const_cast<uint16_t*>(dfa->transitions) + start * 256;
  // U+0080 takes the exact range, but other codepoints such as U+03B1
  // still use the letter category at byte 0x80.
  row[IREE_TOKENIZER_UTIL_REGEX_PSEUDO_LETTER] = dfa->header->num_states;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        iree_tokenizer_regex_dfa_validate(dfa));
}

TEST(Compile, DfaUnicodeFlag) {
  CompiledPattern pat("\\p{L}+");
  ASSERT_TRUE(pat.ok()) << pat.error_message();

  EXPECT_TRUE(iree_tokenizer_regex_dfa_uses_unicode(pat.dfa()));
}

TEST(Compile, DfaNoUnicodeFlag) {
  CompiledPattern pat("[a-z]+");
  ASSERT_TRUE(pat.ok()) << pat.error_message();

  EXPECT_FALSE(iree_tokenizer_regex_dfa_uses_unicode(pat.dfa()));
}

TEST(Compile, CaseInsensitiveCompiles) {
  // Case insensitive flag should be accepted by the compiler.
  // Note: The DFA flag is informational only - the compiler handles case
  // expansion in the transitions, not at runtime.
  CompiledPattern pat("abc",
                      IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_CASE_INSENSITIVE);
  ASSERT_TRUE(pat.ok()) << pat.error_message();
}

TEST(Compile, StartAnchorSetsDfaFlag) {
  // ^abc should set the anchor flag.
  CompiledPattern pat("^abc");
  ASSERT_TRUE(pat.ok()) << pat.error_message();

  // Verify the DFA has the anchor flag set.
  EXPECT_TRUE((pat.dfa()->header->flags &
               IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_HAS_ANCHORS) != 0)
      << "DFA should have HAS_ANCHORS flag set for ^abc";
  EXPECT_NE(pat.dfa()->start_anchor_bitmap, nullptr)
      << "start_anchor_bitmap should be non-null";

  // Check that start state requires start anchor.
  uint16_t start_state = pat.dfa()->header->start_state;
  EXPECT_TRUE(iree_tokenizer_regex_requires_anchor(
      pat.dfa()->start_anchor_bitmap, start_state))
      << "Start state should require start anchor for ^abc";
}

TEST(Compile, EndAnchorSetsDfaFlag) {
  CompiledPattern pat("abc$");
  ASSERT_TRUE(pat.ok()) << pat.error_message();

  EXPECT_TRUE((pat.dfa()->header->flags &
               IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_HAS_ANCHORS) != 0)
      << "DFA should have HAS_ANCHORS flag set for abc$";
  EXPECT_NE(pat.dfa()->end_anchor_bitmap, nullptr)
      << "end_anchor_bitmap should be non-null";
}

TEST(Compile, LookaheadSetsDfaFlag) {
  CompiledPattern pat("\\s+(?!\\S)");
  ASSERT_TRUE(pat.ok()) << pat.error_message();

  EXPECT_TRUE((pat.dfa()->header->flags &
               IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_HAS_LOOKAHEAD) != 0)
      << "DFA should have HAS_LOOKAHEAD flag set for \\s+(?!\\S)";
  EXPECT_NE(pat.dfa()->lookahead, nullptr)
      << "lookahead table should be non-null";
}

//===----------------------------------------------------------------------===//
// Compilation Success Tests (patterns that should compile)
//===----------------------------------------------------------------------===//

TEST(Compile, BasicPatternsCompile) {
  // Single literal.
  EXPECT_TRUE(CompiledPattern("a").ok());

  // Multiple literals.
  EXPECT_TRUE(CompiledPattern("abc").ok());

  // Character class.
  EXPECT_TRUE(CompiledPattern("[abc]").ok());

  // Character range.
  EXPECT_TRUE(CompiledPattern("[a-z]").ok());

  // Negated class.
  EXPECT_TRUE(CompiledPattern("[^abc]").ok());
}

TEST(Compile, ShorthandClassesCompile) {
  EXPECT_TRUE(CompiledPattern("\\d").ok());
  EXPECT_TRUE(CompiledPattern("\\D").ok());
  EXPECT_TRUE(CompiledPattern("\\w").ok());
  EXPECT_TRUE(CompiledPattern("\\W").ok());
  EXPECT_TRUE(CompiledPattern("\\s").ok());
  EXPECT_TRUE(CompiledPattern("\\S").ok());
}

TEST(Compile, QuantifiersCompile) {
  // Quantifiers that require at least one match.
  EXPECT_TRUE(CompiledPattern("a+").ok());
  EXPECT_TRUE(CompiledPattern("a{1}").ok());
  EXPECT_TRUE(CompiledPattern("a{2,4}").ok());
  EXPECT_TRUE(CompiledPattern("a{2,}").ok());

  // Quantifiers with context (can't match empty at start).
  EXPECT_TRUE(CompiledPattern("ba*c").ok());
  EXPECT_TRUE(CompiledPattern("ba?c").ok());
  EXPECT_TRUE(CompiledPattern("ba{0,2}c").ok());

  // Bounded quantifier.
  EXPECT_TRUE(CompiledPattern("a{3}").ok());
}

TEST(Compile, GroupsCompile) {
  EXPECT_TRUE(CompiledPattern("(abc)").ok());
  EXPECT_TRUE(CompiledPattern("(?:abc)").ok());
  EXPECT_TRUE(CompiledPattern("(?i:abc)").ok());
  EXPECT_TRUE(CompiledPattern("((ab)+c)+").ok());
}

TEST(Compile, AlternationCompiles) {
  EXPECT_TRUE(CompiledPattern("a|b").ok());
  EXPECT_TRUE(CompiledPattern("cat|dog").ok());
  EXPECT_TRUE(CompiledPattern("a|b|c|d|e").ok());
}

TEST(Compile, AnchorsCompile) {
  EXPECT_TRUE(CompiledPattern("^abc").ok());
  EXPECT_TRUE(CompiledPattern("abc$").ok());
  EXPECT_TRUE(CompiledPattern("^abc$").ok());
  EXPECT_TRUE(CompiledPattern("^a|b$").ok());
}

TEST(Compile, UnicodeCategoriesCompile) {
  EXPECT_TRUE(CompiledPattern("\\p{L}").ok());
  EXPECT_TRUE(CompiledPattern("\\p{N}").ok());
  EXPECT_TRUE(CompiledPattern("\\p{P}").ok());
  EXPECT_TRUE(CompiledPattern("\\p{M}").ok());
  EXPECT_TRUE(CompiledPattern("\\p{S}").ok());
  EXPECT_TRUE(CompiledPattern("\\p{Z}").ok());
  EXPECT_TRUE(CompiledPattern("\\p{C}").ok());
}

TEST(Compile, EscapeSequencesCompile) {
  EXPECT_TRUE(CompiledPattern("\\n").ok());
  EXPECT_TRUE(CompiledPattern("\\r").ok());
  EXPECT_TRUE(CompiledPattern("\\t").ok());
  EXPECT_TRUE(CompiledPattern("\\\\").ok());
  EXPECT_TRUE(CompiledPattern("\\.").ok());
  EXPECT_TRUE(CompiledPattern("\\[").ok());
  EXPECT_TRUE(CompiledPattern("\\]").ok());
  EXPECT_TRUE(CompiledPattern("\\(").ok());
  EXPECT_TRUE(CompiledPattern("\\)").ok());
  EXPECT_TRUE(CompiledPattern("\\{").ok());
  EXPECT_TRUE(CompiledPattern("\\}").ok());
  EXPECT_TRUE(CompiledPattern("\\|").ok());
  EXPECT_TRUE(CompiledPattern("\\*").ok());
  EXPECT_TRUE(CompiledPattern("\\+").ok());
  EXPECT_TRUE(CompiledPattern("\\?").ok());
  EXPECT_TRUE(CompiledPattern("\\^").ok());
  EXPECT_TRUE(CompiledPattern("\\$").ok());
}

//===----------------------------------------------------------------------===//
// Real-World Patterns Compile Test
//===----------------------------------------------------------------------===//

TEST(Compile, GPT2PatternCompiles) {
  CompiledPattern pat(
      "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| "
      "?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+");
  EXPECT_TRUE(pat.ok()) << pat.error_message();
}

TEST(Compile, Llama3PatternCompiles) {
  CompiledPattern pat(
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| "
      "?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+");
  EXPECT_TRUE(pat.ok()) << pat.error_message();
}

TEST(Compile, Qwen2PatternCompiles) {
  CompiledPattern pat(
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| "
      "?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+");
  EXPECT_TRUE(pat.ok()) << pat.error_message();
}

//===----------------------------------------------------------------------===//
// Parser API Tests
//===----------------------------------------------------------------------===//

TEST(Parse, NullArenaReturnsError) {
  iree_tokenizer_regex_ast_node_t* ast = nullptr;
  iree_tokenizer_regex_parse_error_t error = {};
  iree_status_t status =
      iree_tokenizer_regex_parse(IREE_SV("abc"), nullptr, &ast, &error);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
  EXPECT_EQ(ast, nullptr);
}

TEST(Parse, NullOutAstReturnsError) {
  iree_arena_block_pool_t block_pool;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &block_pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool, &arena);
  iree_tokenizer_regex_parse_error_t error = {};
  iree_status_t status =
      iree_tokenizer_regex_parse(IREE_SV("abc"), &arena, nullptr, &error);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&block_pool);
}

//===----------------------------------------------------------------------===//
// End Anchor Bitmap Tests
//
// These tests verify that end_anchor_bitmap is correctly computed when
// an accept state is reachable via both anchored ($) and unanchored paths.
//===----------------------------------------------------------------------===//

TEST(Compile, EndAnchorBitmapOptionalAnchor) {
  // Pattern: a$|a - accept state reachable via anchored and unanchored paths.
  // The accept state should NOT require end anchor (unanchored path exists).
  // Since no state requires anchors, HAS_ANCHORS flag should NOT be set.
  CompiledPattern pat("a$|a");
  ASSERT_TRUE(pat.ok()) << pat.error_message();

  // HAS_ANCHORS flag should NOT be set because no state requires anchors.
  // The pattern contains `$`, but the accept is reachable without it.
  EXPECT_FALSE((pat.dfa()->header->flags &
                IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_HAS_ANCHORS) != 0)
      << "DFA should NOT have HAS_ANCHORS flag (no state requires anchor)";

  // If HAS_ANCHORS is set for some reason, verify no accepts are in bitmap.
  if (pat.dfa()->end_anchor_bitmap) {
    for (uint16_t i = 0; i < pat.dfa()->header->num_states; ++i) {
      if (iree_tokenizer_regex_dfa_is_accepting(pat.dfa(), i)) {
        EXPECT_FALSE(iree_tokenizer_regex_requires_anchor(
            pat.dfa()->end_anchor_bitmap, i))
            << "Accepting state " << i
            << " should NOT require end anchor for pattern 'a$|a' "
            << "(reachable via unanchored path)";
      }
    }
  }
}

TEST(Compile, EndAnchorBitmapOptionalAnchorReversed) {
  // Pattern: a|a$ - order reversed, should behave the same as a$|a.
  // Since no state requires anchors, HAS_ANCHORS flag should NOT be set.
  CompiledPattern pat("a|a$");
  ASSERT_TRUE(pat.ok()) << pat.error_message();

  EXPECT_FALSE((pat.dfa()->header->flags &
                IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_HAS_ANCHORS) != 0)
      << "DFA should NOT have HAS_ANCHORS flag (no state requires anchor)";

  if (pat.dfa()->end_anchor_bitmap) {
    for (uint16_t i = 0; i < pat.dfa()->header->num_states; ++i) {
      if (iree_tokenizer_regex_dfa_is_accepting(pat.dfa(), i)) {
        EXPECT_FALSE(iree_tokenizer_regex_requires_anchor(
            pat.dfa()->end_anchor_bitmap, i))
            << "Accepting state " << i
            << " should NOT require end anchor for pattern 'a|a$'";
      }
    }
  }
}

TEST(Compile, EndAnchorBitmapAllAnchored) {
  // Pattern: a$|b$ - both branches require end anchor.
  // All accepting states SHOULD be in end_anchor_bitmap.
  CompiledPattern pat("a$|b$");
  ASSERT_TRUE(pat.ok()) << pat.error_message();

  EXPECT_TRUE((pat.dfa()->header->flags &
               IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_HAS_ANCHORS) != 0);

  // All accepting states should require end anchor.
  bool found_accepting = false;
  for (uint16_t i = 0; i < pat.dfa()->header->num_states; ++i) {
    if (iree_tokenizer_regex_dfa_is_accepting(pat.dfa(), i)) {
      found_accepting = true;
      EXPECT_TRUE(
          iree_tokenizer_regex_requires_anchor(pat.dfa()->end_anchor_bitmap, i))
          << "Accepting state " << i
          << " SHOULD require end anchor for pattern 'a$|b$' "
          << "(all paths go through $)";
    }
  }
  EXPECT_TRUE(found_accepting) << "Should have at least one accepting state";
}

TEST(Compile, EndAnchorBitmapTransitive) {
  // Pattern: ab$|ab - tests transitive propagation through intermediate states.
  // Since no state requires anchors (unanchored path exists), HAS_ANCHORS
  // should NOT be set.
  CompiledPattern pat("ab$|ab");
  ASSERT_TRUE(pat.ok()) << pat.error_message();

  EXPECT_FALSE((pat.dfa()->header->flags &
                IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_HAS_ANCHORS) != 0)
      << "DFA should NOT have HAS_ANCHORS flag (no state requires anchor)";

  if (pat.dfa()->end_anchor_bitmap) {
    for (uint16_t i = 0; i < pat.dfa()->header->num_states; ++i) {
      if (iree_tokenizer_regex_dfa_is_accepting(pat.dfa(), i)) {
        EXPECT_FALSE(iree_tokenizer_regex_requires_anchor(
            pat.dfa()->end_anchor_bitmap, i))
            << "Accepting state " << i
            << " should NOT require end anchor for pattern 'ab$|ab'";
      }
    }
  }
}

}  // namespace
