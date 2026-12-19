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
#include "iree/tokenizer/testing/build_allocator.h"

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

// Dense tables have no exact Unicode range directory or variable payload.
void ExpectSameDenseTable(const iree_tokenizer_regex_dfa_t* lhs,
                          const iree_tokenizer_regex_dfa_t* rhs) {
  ASSERT_EQ(lhs->ranges, nullptr);
  ASSERT_EQ(rhs->ranges, nullptr);
  ASSERT_EQ(lhs->header->num_states, rhs->header->num_states);
  ASSERT_EQ(lhs->header->flags, rhs->header->flags);
  const auto layout = iree_tokenizer_regex_dfa_layout(lhs->header->num_states,
                                                      lhs->header->flags);
  EXPECT_EQ(0, std::memcmp(lhs->header, rhs->header, layout.ranges));
}

//===----------------------------------------------------------------------===//
// Construction Budgets
//===----------------------------------------------------------------------===//

TEST(Compile, RejectsExcessiveCopiesBeforeBuildingTheGraph) {
  struct {
    // A live expression with an oversized expansion.
    const char* pattern;
    // Byte offset of the innermost expression that exceeds the budget.
    size_t position;
  } cases[] = {
      {"x(a{65534}b){65534}", 1},
      {"x(a{0,65534}b){1,65534}", 1},
      {"x(a{65534}b){65534,}", 1},
      {"é((((a{65534}b){65534}c){65534}d){65534}e){65534}", 5},
      {"a((?!x)|$){65534}((?!y)|$){65534}$", 0},
  };
  for (const auto& test : cases) {
    SCOPED_TRACE(test.pattern);
    iree::tokenizer::testing::BuildAllocator allocator;
    allocator.remaining_bytes = 64 * 1024;
    uint8_t sentinel = 0;
    uint8_t* data = &sentinel;
    iree_host_size_t size = 1;
    iree_tokenizer_regex_compile_error_t error;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                          iree_tokenizer_regex_compile(IREE_SV(test.pattern), 0,
                                                       allocator.allocator(),
                                                       &data, &size, &error));
    EXPECT_EQ(data, nullptr);
    EXPECT_EQ(size, 0u);
    EXPECT_EQ(allocator.live_count, 0u);
    EXPECT_EQ(error.position, test.position);
    EXPECT_EQ(error.length, 1u);
    ASSERT_NE(error.message, nullptr);
    EXPECT_NE(std::strstr(error.message, "expanded regex"), nullptr);
  }
}

TEST(Compile, RejectsProvablyExcessiveMatchLengthsBeforeExpansion) {
  // A shortest match or the longest match of a finite language needs a
  // distinct state for each prefix, including the empty one.
  for (const char* pattern : {
           "a{5000}",
           "é{5000}",
           "a{1,5000}",
           "(a{120}b){120,}",
           "x|(a{120}b){1,120}",
           "(a|bc){2500}",
           R"(\w{4999}.)",
       }) {
    SCOPED_TRACE(pattern);
    iree::tokenizer::testing::BuildAllocator allocator;
    allocator.remaining_bytes = 64 * 1024;
    iree_tokenizer_regex_dfa_t dfa;
    uint8_t* data;
    iree_tokenizer_regex_compile_error_t error;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        iree_tokenizer_regex_compile_and_load(
            IREE_SV(pattern), 0, allocator.allocator(), &dfa, &data, &error));
    EXPECT_EQ(data, nullptr);
    EXPECT_EQ(dfa.header, nullptr);
    EXPECT_EQ(allocator.live_count, 0u);
    ASSERT_NE(error.message, nullptr);
    EXPECT_NE(std::strstr(error.message, "DFA states"), nullptr);
  }
}

TEST(Compile, StateLimitCountsReachableDfaRows) {
  CompiledPattern disjoint("b");
  ASSERT_TRUE(disjoint.ok());
  // Optional copies require additional intermediate forks. Exact Unicode
  // symbols count once each irrespective of their UTF-8 length.
  for (const char* pattern : {"a{1,4999}", "é{4999}"}) {
    SCOPED_TRACE(pattern);
    CompiledPattern compiled(pattern);
    ASSERT_TRUE(compiled.ok()) << compiled.error_message();
    EXPECT_EQ(compiled.dfa()->header->num_states, 5000);
    // Both patterns are valid alone. One extra row would exceed the shared
    // budget, so composition must leave them separate without allocating.
    const iree_tokenizer_regex_dfa_t* patterns[] = {compiled.dfa(),
                                                    disjoint.dfa()};
    iree_host_size_t partner;
    iree_tokenizer_regex_dfa_t combined;
    uint8_t* data;
    IREE_ASSERT_OK(iree_tokenizer_regex_try_combine_isolated(
        patterns, 2, iree_allocator_null(), &partner, &combined, &data));
    EXPECT_EQ(partner, 0u);
    EXPECT_EQ(data, nullptr);
    EXPECT_EQ(combined.header, nullptr);
  }
  for (const char* pattern : {"a|b+$a{5200}", R"(a[^\s\S]b{5000}|x)"}) {
    SCOPED_TRACE(pattern);
    CompiledPattern compiled(pattern);
    ASSERT_TRUE(compiled.ok()) << compiled.error_message();
    EXPECT_EQ(compiled.dfa()->header->num_states, 3);
  }
  // A small graph can still generate too many distinct closures.
  CompiledPattern exponential("[ab]*a[ab]{12}");
  EXPECT_EQ(exponential.status_code(), IREE_STATUS_RESOURCE_EXHAUSTED);
}

TEST(Compile, ReductionsPreserveTheCompleteTable) {
  struct {
    // Pattern with redundant copies or equivalent single-byte paths.
    const char* pattern;
    // Equivalent form with those operations removed.
    const char* reduced;
  } cases[] = {
      {"(?:(?:a{65534}b){65534}){0}x", "x"},
      {"(^){65534}a($){65534}", "^a$"},
      {"a((?!z){1024}(?!z)){512}$", "a$"},
      {"a(?i:(?!z)){60000}|a", "a(?i:(?!z))|a"},
      {"(a|b|c|d|e|f|g|h){4370}", "[a-h]{4370}"},
      {"(?i:a|A|b|b){2,4}$", "(?i:[ab]){2,4}$"},
      {"((a(?!x)|ab)){1}", "a(?!x)|ab"},
      // The flags of one arm cannot leak into another, and optional
      // assertions must preserve the path that skips the test.
      {"(?i:a)|b", "[aAb]"},
      {"a($){0,2}b", "ab"},
  };
  for (const auto& test : cases) {
    SCOPED_TRACE(test.pattern);
    CompiledPattern compiled(test.pattern);
    CompiledPattern reduced(test.reduced);
    ASSERT_TRUE(compiled.ok()) << compiled.error_message();
    ASSERT_TRUE(reduced.ok()) << reduced.error_message();
    ExpectSameDenseTable(compiled.dfa(), reduced.dfa());
  }
}

TEST(Compile, NestedTerminalChoicesShareOnePrioritySpace) {
  std::string arms = "a(?!x)";
  for (size_t i = 1; i < 127; ++i) {
    arms += "|a";
  }
  std::string pattern = "(" + arms + ")|(" + arms + "|a)";
  CompiledPattern at_limit(pattern.c_str());
  ASSERT_TRUE(at_limit.ok()) << at_limit.error_message();
  EXPECT_EQ(at_limit.dfa()->header->num_branches, 255);
  pattern += "|a";
  CompiledPattern over_limit(pattern.c_str());
  EXPECT_EQ(over_limit.status_code(), IREE_STATUS_RESOURCE_EXHAUSTED);
}

TEST(Compile, AllocationBudgetIncludesScratchAndPublication) {
  // The last twelve a/b symbols distinguish 4096 states. Each state also
  // has 128 isolated Unicode transitions to the initial state. The arena
  // and final table each fit on their own but coexist during serialization.
  std::string intervals = "(?:[ab]";
  for (int group = 0; group < 16; ++group) {
    intervals += "|[";
    for (int i = 0; i < 8; ++i) {
      intervals += "\\u" + std::to_string(1000 + 2 * (group * 8 + i));
    }
    intervals += "]";
  }
  intervals += ")*a[ab]{11}";
  // The second pattern spends the budget on the syntax tree alone.
  for (const std::string& pattern : {intervals, std::string(350000, 'x')}) {
    SCOPED_TRACE(pattern.size());
    iree::tokenizer::testing::BuildAllocator allocator;
    allocator.remaining_bytes = 32 * 1024 * 1024;
    iree_tokenizer_regex_compile_error_t error;
    uint8_t* data;
    iree_host_size_t size;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        iree_tokenizer_regex_compile(
            iree_make_string_view(pattern.data(), pattern.size()), 0,
            allocator.allocator(), &data, &size, &error));
    EXPECT_EQ(data, nullptr);
    EXPECT_EQ(size, 0u);
    EXPECT_EQ(allocator.live_count, 0u);
    ASSERT_NE(error.message, nullptr);
    EXPECT_NE(std::strstr(error.message, "allocation budget"), nullptr);
  }
}

//===----------------------------------------------------------------------===//
// Compilation Error Tests
//===----------------------------------------------------------------------===//

TEST(Compile, EmptyPatternFails) {
  CompiledPattern pat("");
  EXPECT_FALSE(pat.ok());
  EXPECT_EQ(pat.status_code(), IREE_STATUS_INVALID_ARGUMENT);
}

TEST(Compile, StrictPatternsCannotApproximateClassesOrQuantifiers) {
  for (const char* pattern :
       {R"(\w+)", R"([\D])", R"([\p{Lu}])", "x+?", "x{2}+"}) {
    SCOPED_TRACE(pattern);
    CompiledPattern pat(pattern, IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_STRICT);
    EXPECT_EQ(pat.status_code(), IREE_STATUS_INVALID_ARGUMENT);
  }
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
  // Priorities occupy a byte and reserve the last value for absence.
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
  for (size_t count : {64u, 65u, 255u, 256u}) {
    SCOPED_TRACE(count);
    std::string pattern = "a(?!x)";
    for (size_t i = 1; i < count; ++i) {
      pattern += "|z" + std::to_string(i) + "!";
    }
    CompiledPattern compiled(pattern.c_str());
    if (count == 256) {
      EXPECT_EQ(compiled.status_code(), IREE_STATUS_RESOURCE_EXHAUSTED);
      continue;
    }
    ASSERT_TRUE(compiled.ok()) << compiled.error_message();
    const auto* dfa = compiled.dfa();
    EXPECT_EQ(dfa->header->num_branches, count);
    uint16_t state = dfa->header->start_state;
    for (uint8_t byte : "z" + std::to_string(count - 1) + "!") {
      state = iree_tokenizer_regex_dfa_step(dfa, state, byte, byte);
      ASSERT_NE(state, IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION);
    }
    EXPECT_EQ(dfa->rows[state].accept_branch, count - 1);
  }
}

TEST(Compile, AlignedDirectoryAfterOddAndEvenRowCounts) {
  for (size_t length : {1u, 2u, 62u, 63u}) {
    SCOPED_TRACE(length);
    std::string pattern = "b(?!x)|" + std::string(length, 'a') + "[一-龥]$";
    CompiledPattern compiled(pattern.c_str());
    ASSERT_TRUE(compiled.ok()) << compiled.error_message();
    const auto* dfa = compiled.dfa();
    const size_t states = dfa->header->num_states;
    ASSERT_EQ(states, length + 3);
    ASSERT_NE(dfa->range_indices, nullptr);
    ASSERT_EQ(dfa->range_indices[states], 1u);

    // Rows have 16-bit alignment. The directory and ranges need 32 bits.
    const auto* bytes = reinterpret_cast<const uint8_t*>(dfa->header);
    const size_t indices = (16 + 278 * states + 3) / 4 * 4;
    EXPECT_EQ(reinterpret_cast<const uint8_t*>(dfa->rows), bytes + 16);
    EXPECT_EQ(reinterpret_cast<const uint8_t*>(dfa->range_indices),
              bytes + indices);
    EXPECT_EQ(reinterpret_cast<const uint8_t*>(dfa->ranges),
              bytes + indices + (states + 1) * 4);

    const uint16_t accept =
        dfa->ranges[0].targets[IREE_TOKENIZER_UTIL_REGEX_PSEUDO_LETTER - 0x80];
    ASSERT_EQ(accept, states - 1);
    EXPECT_EQ(dfa->rows[accept].accept_branch,
              IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH);
    EXPECT_EQ(dfa->rows[accept].end_branch, 1);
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
    EXPECT_EQ(dfa->rows[state].fallback_branch, branch);
  }
}

TEST(Compile, SerializedFallbackBranchValidation) {
  CompiledPattern compiled("a(?!x)|a");
  ASSERT_TRUE(compiled.ok()) << compiled.error_message();
  const auto* dfa = compiled.dfa();
  auto state =
      iree_tokenizer_regex_dfa_step(dfa, dfa->header->start_state, 'a', 'a');
  ASSERT_NE(state, IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION);
  auto* rows = const_cast<iree_tokenizer_regex_dfa_row_t*>(dfa->rows);
  for (uint8_t branch : {0, 2, 64}) {
    SCOPED_TRACE(branch);
    rows[state].fallback_branch = branch;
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
      {R"((?:a{0}bc)+(?!a{0}bc))", R"((?:bc)+)"},
      {R"((?i:(?:ab?ac{1,3}a)+(?!ab?ac{1,3}a)))", R"((?i:(?:ab?ac{1,3}a)+))"},
      {R"(((?:x?y)+(?!((x){0,1}y))))", R"((?:x?y)+)"},
  };
  for (const auto& test : cases) {
    SCOPED_TRACE(test.asserted);
    CompiledPattern asserted(test.asserted);
    CompiledPattern run(test.run);
    ASSERT_TRUE(asserted.ok()) << asserted.error_message();
    ASSERT_TRUE(run.ok()) << run.error_message();
    for (uint16_t i = 0; i < asserted.dfa()->header->num_states; ++i) {
      EXPECT_EQ(asserted.dfa()->rows[i].lookahead_type,
                IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NONE);
    }
    ExpectSameDenseTable(asserted.dfa(), run.dfa());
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

TEST(Compile, ReturnedViewBorrowsTheSerializedTables) {
  // The second pattern also has a range directory and two start states.
  for (const char* pattern : {R"(\w+)", R"(^α|[一-龥]+$)"}) {
    SCOPED_TRACE(pattern);
    CompiledPattern compiled(pattern);
    ASSERT_TRUE(compiled.ok()) << compiled.error_message();
    const auto* view = compiled.dfa();
    uint8_t* data = nullptr;
    iree_host_size_t size = 0;
    IREE_ASSERT_OK(iree_tokenizer_regex_compile(
        IREE_SV(pattern), 0, iree_allocator_system(), &data, &size, nullptr));
    EXPECT_EQ(std::memcmp(data, view->header, size), 0);
    iree_allocator_free(iree_allocator_system(), data);

    iree_tokenizer_regex_dfa_t loaded;
    IREE_ASSERT_OK(iree_tokenizer_regex_dfa_load(
        iree_make_const_byte_span(view->header, size), &loaded));
    EXPECT_EQ(view->rows, loaded.rows);
    EXPECT_EQ(view->range_indices, loaded.range_indices);
    EXPECT_EQ(view->ranges, loaded.ranges);
  }
}

TEST(Compile, IsolatedCompositionSharesOneRow) {
  // The two sorted interval lists interleave in the shared row. The private
  // rows must retain their own intervals and distinct repetition bounds.
  CompiledPattern first("[é中]+"), second("[¡※]{1,2}");
  ASSERT_TRUE(first.ok());
  ASSERT_TRUE(second.ok());
  const iree_tokenizer_regex_dfa_t* patterns[] = {first.dfa(), second.dfa()};
  iree_host_size_t partner;
  iree_tokenizer_regex_dfa_t combined;
  uint8_t* data;
  IREE_ASSERT_OK(iree_tokenizer_regex_try_combine_isolated(
      patterns, 2, iree_allocator_system(), &partner, &combined, &data));
  ASSERT_NE(data, nullptr);
  EXPECT_EQ(partner, 1u);
  EXPECT_EQ(
      combined.header->num_states,
      first.dfa()->header->num_states + second.dfa()->header->num_states - 1);
  IREE_EXPECT_OK(iree_tokenizer_regex_dfa_validate(&combined));
  iree_host_size_t matches = 0;
  IREE_EXPECT_OK(iree_tokenizer_regex_count_matches(
      &combined, IREE_SV("中é中¡※¡é"), &matches));
  EXPECT_EQ(matches, 4u);
  iree_allocator_free(iree_allocator_system(), data);
}

TEST(Compile, OrderedSplitReservesStartsAndEndsAcrossExactIntervals) {
  CompiledPattern first(R"(\p{N}{1,2})"), middle("x+"), last("a$|a²b|²?b+");
  ASSERT_TRUE(first.ok());
  ASSERT_TRUE(middle.ok());
  ASSERT_TRUE(last.ok());
  const iree_tokenizer_regex_dfa_t* patterns[] = {first.dfa(), middle.dfa(),
                                                  last.dfa()};
  iree_host_size_t partner;
  iree_tokenizer_regex_dfa_t combined;
  uint8_t* data;
  IREE_ASSERT_OK(iree_tokenizer_regex_try_combine_isolated(
      patterns, 3, iree_allocator_system(), &partner, &combined, &data));
  ASSERT_NE(data, nullptr);
  EXPECT_EQ(partner, 2u);
  IREE_EXPECT_OK(iree_tokenizer_regex_dfa_validate(&combined));
  // U+00B2 has explicit edges both at the start and after 'a'. The number
  // split owns it in both cases, so '$' accepts 'a' and 'b' starts afresh.
  iree_host_size_t matches = 0;
  IREE_EXPECT_OK(
      iree_tokenizer_regex_count_matches(&combined, IREE_SV("a²b"), &matches));
  EXPECT_EQ(matches, 3u);
  iree_allocator_free(iree_allocator_system(), data);
}

TEST(Compile, UnsafeIsolatedCompositionKeepsTheOriginalMatchers) {
  const char* pairs[][2] = {
      // Interior symbols and lexical flags can make the patterns overlap.
      {"ab", "b"},
      {"ab", "xa"},
      {"(?i:a)", "A"},
      {R"(\p{L})", "中"},
      {R"(\p{C})", R"(\uFFFD)"},
      {R"(\s)", R"(\u0085)"},
      // A dead interval would override the other pattern's dense number edge.
      {R"([^\p{N}٩])", R"(\p{N})"},
      // A span may start anywhere. A lone 'a' can also belong to a gap.
      {"a", "^b|c"},
      {"a(?!b)", "a?b"},
      {"aa", "b$"},
      {"aa", "b(?!a)"},
      // A later split can subdivide a run even if its first step on a
      // digit is nonaccepting.
      {R"(\p{N}+)", "1²"},
      // The shared start row would let "ac" take the edge for "c" after "a".
      {"a*b", "c"},
  };
  for (const auto& pair : pairs) {
    SCOPED_TRACE(pair[0]);
    SCOPED_TRACE(pair[1]);
    CompiledPattern first(pair[0]), second(pair[1]);
    ASSERT_TRUE(first.ok()) << first.error_message();
    ASSERT_TRUE(second.ok()) << second.error_message();
    const iree_tokenizer_regex_dfa_t* patterns[] = {first.dfa(), second.dfa()};
    iree_host_size_t partner;
    iree_tokenizer_regex_dfa_t combined;
    uint8_t* data;
    IREE_ASSERT_OK(iree_tokenizer_regex_try_combine_isolated(
        patterns, 2, iree_allocator_null(), &partner, &combined, &data));
    EXPECT_EQ(partner, 0u);
    EXPECT_EQ(data, nullptr);
    EXPECT_EQ(combined.header, nullptr);
  }
}

TEST(Compile, ExactRangeCannotHideAnInvalidCategoryTransition) {
  CompiledPattern pattern(R"([\u0080-\u00FF])");
  ASSERT_TRUE(pattern.ok()) << pattern.error_message();
  const auto* dfa = pattern.dfa();
  const uint16_t start = dfa->header->start_state;
  auto* row = const_cast<uint16_t*>(dfa->rows[start].transitions);
  // U+0080 takes the exact range, but other codepoints such as U+03B1
  // still use the letter category at byte 0x80.
  row[IREE_TOKENIZER_UTIL_REGEX_PSEUDO_LETTER] = dfa->header->num_states;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        iree_tokenizer_regex_dfa_validate(dfa));
}

TEST(Compile, ReachableCategoriesDetermineLookaheadConflicts) {
  // Greek letters and numbers never take both edges, even within the same
  // interval. The opposite holds when both edges can accept a letter.
  for (const char* pattern : {R"([\u03B1-\u03B4](?!x)|\p{N}(?!y))",
                              R"([^\u0080-\uFFFF](?!x)|[\u00E9](?!y))",
                              R"(\u0085(?!x)|\p{Z}(?!y))"}) {
    SCOPED_TRACE(pattern);
    CompiledPattern compiled(pattern);
    EXPECT_TRUE(compiled.ok()) << compiled.error_message();
  }
  for (const char* pattern :
       {R"([\u03B1-\u03B4](?!x)|\p{L}(?!y))", R"(\u0085(?!x)|\p{C}(?!y))",
        R"(\uFFFD(?!x)|\p{S}(?!y))"}) {
    SCOPED_TRACE(pattern);
    CompiledPattern compiled(pattern);
    EXPECT_EQ(compiled.status_code(), IREE_STATUS_INVALID_ARGUMENT);
  }
}

TEST(Compile, WideMixedIntervalUsesOneRecord) {
  CompiledPattern compiled("[\\u0080-\U0010FFFF]x|\\p{L}y");
  ASSERT_TRUE(compiled.ok()) << compiled.error_message();
  const auto* dfa = compiled.dfa();
  ASSERT_NE(dfa->range_indices, nullptr);
  ASSERT_EQ(dfa->range_indices[dfa->header->num_states], 1u);
  const auto& range = dfa->ranges[0];
  EXPECT_EQ(range.start, 0x80u);
  EXPECT_EQ(range.end, 0x10FFFFu);
  EXPECT_NE(range.targets[IREE_TOKENIZER_UTIL_REGEX_PSEUDO_LETTER - 0x80],
            range.targets[IREE_TOKENIZER_UTIL_REGEX_PSEUDO_SYMBOL - 0x80]);
}

TEST(Compile, RowCombinesIntervalsFromManyClasses) {
  std::string pattern;
  for (int i = 0; i < 26; ++i) {
    if (i) {
      pattern += "|";
    }
    pattern += "[\\u" + std::to_string(4100 + i) + "]";
    pattern += 'a' + i;
  }
  CompiledPattern compiled(pattern.c_str());
  ASSERT_TRUE(compiled.ok()) << compiled.error_message();
  const auto* dfa = compiled.dfa();
  ASSERT_NE(dfa->range_indices, nullptr);
  EXPECT_EQ(dfa->range_indices[dfa->header->start_state + 1], 26u);
}

TEST(Compile, ExclusionsAloneCannotMakeAnEmptyMatchConsumable) {
  // The surrogate gap contains no valid UTF-8 scalar.
  CompiledPattern empty(
      "^[^\\u0000-\\u007F\\u0080-\\uD7FF\\uE000-\U0010FFFF]*$");
  EXPECT_EQ(empty.status_code(), IREE_STATUS_INVALID_ARGUMENT);
  CompiledPattern last(
      "^[^\\u0000-\\u007F\\u0080-\\uD7FF\\uE000-\U0010FFFE]*$");
  ASSERT_TRUE(last.ok()) << last.error_message();
  bool matched = false;
  IREE_ASSERT_OK(iree_tokenizer_regex_has_match(
      last.dfa(), IREE_SVL("\U0010FFFF"), &matched));
  EXPECT_TRUE(matched);
}

TEST(Compile, LoadRejectsCorruptedRangeDirectoriesAndRecords) {
  CompiledPattern compiled(R"([\u00E9\u03B1]x)");
  ASSERT_TRUE(compiled.ok()) << compiled.error_message();
  const auto* dfa = compiled.dfa();
  const uint16_t states = dfa->header->num_states;
  ASSERT_GE(states, 3);
  ASSERT_NE(dfa->range_indices, nullptr);
  ASSERT_EQ(dfa->range_indices[1], 2u);
  ASSERT_EQ(dfa->range_indices[states], 2u);
  const auto* bytes = reinterpret_cast<const uint8_t*>(dfa->header);
  const size_t size = reinterpret_cast<const uint8_t*>(dfa->ranges + 2) - bytes;
  auto check = [&](size_t length, iree_status_code_t code) {
    iree_tokenizer_regex_dfa_t loaded = *dfa;
    IREE_EXPECT_STATUS_IS(
        code, iree_tokenizer_regex_dfa_load(
                  iree_make_const_byte_span(bytes, length), &loaded));
    EXPECT_EQ(loaded.header, nullptr);
    EXPECT_EQ(loaded.ranges, nullptr);
  };
  check(size - 1, IREE_STATUS_INVALID_ARGUMENT);
  check(size - 2 * sizeof(*dfa->ranges) - 1, IREE_STATUS_INVALID_ARGUMENT);

  auto* indices = const_cast<uint32_t*>(dfa->range_indices);
  indices[states] = UINT32_MAX;
  check(size, IREE_STATUS_INVALID_ARGUMENT);
  indices[states] = 0;
  check(size, IREE_STATUS_DATA_LOSS);
  indices[states] = 2;
  indices[0] = 1;
  check(size, IREE_STATUS_DATA_LOSS);
  indices[0] = 0;
  for (uint32_t bad : {1u, 3u}) {
    indices[2] = bad;
    check(size, IREE_STATUS_DATA_LOSS);
  }
  indices[2] = 2;

  auto* ranges =
      const_cast<iree_tokenizer_regex_dfa_range_transition_t*>(dfa->ranges);
  // Reject ASCII, reversed bounds, overlap between neighboring records,
  // surrogate endpoints, and values beyond the scalar domain.
  for (uint32_t bad : {0x7Fu, 0xEAu}) {
    ranges[0].start = bad;
    check(size, IREE_STATUS_DATA_LOSS);
  }
  ranges[0].start = 0xE9;
  ranges[0].end = ranges[1].start;
  check(size, IREE_STATUS_DATA_LOSS);
  ranges[0].end = 0xE9;
  for (uint32_t bad : {0xD800u, 0x110000u}) {
    ranges[1].end = bad;
    check(size, IREE_STATUS_DATA_LOSS);
  }
  ranges[1].end = 0x3B1;
  // Check even a column that U+03B1 never selects.
  ranges[1].targets[IREE_TOKENIZER_UTIL_REGEX_PSEUDO_OTHER - 0x80] = states;
  check(size, IREE_STATUS_DATA_LOSS);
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

TEST(Compile, GlobalCaseFoldingAppliesToTheClassAndItsLookahead) {
  CompiledPattern pat("[^a](?!B)",
                      IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_CASE_INSENSITIVE);
  ASSERT_TRUE(pat.ok()) << pat.error_message();
  const auto* dfa = pat.dfa();
  const auto* columns = dfa->rows[dfa->header->start_state].transitions;
  EXPECT_EQ(columns['a'], IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION);
  EXPECT_EQ(columns['A'], IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION);
  ASSERT_NE(columns['C'], IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION);
  EXPECT_EQ(dfa->rows[columns['C']].lookahead_type,
            IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_FOLDED_CHAR);
  EXPECT_EQ(dfa->rows[columns['C']].lookahead_data, 'b');
}

TEST(Compile, AnchoredPatternHasADistinctDeadStartAfterByteZero) {
  CompiledPattern compiled("^abc");
  ASSERT_TRUE(compiled.ok()) << compiled.error_message();
  const auto* dfa = compiled.dfa();
  EXPECT_NE(dfa->header->flags & IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_ANCHORED,
            0);
  EXPECT_NE(dfa->header->start_state, dfa->header->unanchored_start_state);
  EXPECT_EQ(dfa->rows[dfa->header->unanchored_start_state].transitions['a'],
            IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION);
}

TEST(Compile, LookaheadDefersAcceptanceUntilItPassesOrInputEnds) {
  CompiledPattern compiled(R"(\s+(?!\S))");
  ASSERT_TRUE(compiled.ok()) << compiled.error_message();
  const auto* dfa = compiled.dfa();
  const auto next = dfa->rows[dfa->header->start_state].transitions[' '];
  ASSERT_NE(next, IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION);
  const auto& row = dfa->rows[next];
  EXPECT_EQ(row.lookahead_type,
            IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_SHORTHAND);
  EXPECT_EQ(row.lookahead_data, IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_S);
  EXPECT_EQ(row.accept_branch, 0);
  EXPECT_EQ(row.end_branch, 0);
  EXPECT_EQ(row.fallback_branch, IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH);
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

// A compound of unconditional no-ops must collapse before counted terms
// are expanded by the NFA builder. Exercise large counts in the parser only.
TEST(Parse, UnconditionalEmptyTermsReduceToOneEmptyExpression) {
  iree_arena_block_pool_t pool;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&pool, &arena);
  for (const char* pattern :
       {"()", "a{0}", "(?:b{0}c{0})+", "(?:b{0}|){1,4}",
        "(?:()|(?:a{0}b{0})*)?", "((a{0}b{0}){65534}c{0}){65534}"}) {
    SCOPED_TRACE(pattern);
    iree_tokenizer_regex_ast_node_t* ast = nullptr;
    IREE_EXPECT_OK(iree_tokenizer_regex_parse(
        IREE_SV(pattern), IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_NONE, &arena,
        &ast, nullptr));
    EXPECT_NE(ast, nullptr);
    if (ast) {
      EXPECT_EQ(ast->type, IREE_TOKENIZER_UTIL_REGEX_AST_EMPTY);
    }
  }
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&pool);
}

TEST(Parse, NullArenaReturnsError) {
  iree_tokenizer_regex_ast_node_t* ast = nullptr;
  iree_tokenizer_regex_parse_error_t error = {};
  iree_status_t status = iree_tokenizer_regex_parse(
      IREE_SV("abc"), IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_NONE, nullptr,
      &ast, &error);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
  EXPECT_EQ(ast, nullptr);
}

TEST(Parse, NullOutAstReturnsError) {
  iree_arena_block_pool_t block_pool;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &block_pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool, &arena);
  iree_tokenizer_regex_parse_error_t error = {};
  iree_status_t status = iree_tokenizer_regex_parse(
      IREE_SV("abc"), IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_NONE, &arena,
      nullptr, &error);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&block_pool);
}

//===----------------------------------------------------------------------===//
// End Anchor Decisions
//===----------------------------------------------------------------------===//

TEST(Compile, OptionalAndRequiredEndAnchors) {
  for (const char* pattern : {"a$|a", "a|a$", "ab$|ab", "a$|b$", "abc$"}) {
    SCOPED_TRACE(pattern);
    const bool requires_end =
        std::strcmp(pattern, "a$|b$") == 0 || std::strcmp(pattern, "abc$") == 0;
    CompiledPattern compiled(pattern);
    ASSERT_TRUE(compiled.ok()) << compiled.error_message();
    const auto* dfa = compiled.dfa();
    ASSERT_GT(dfa->header->num_accepting, 0);
    for (uint16_t i = 0; i < dfa->header->num_states; ++i) {
      if (!iree_tokenizer_regex_dfa_is_accepting(dfa, i)) {
        continue;
      }
      EXPECT_EQ(dfa->rows[i].end_branch, 0);
      EXPECT_EQ(dfa->rows[i].accept_branch,
                requires_end ? IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH : 0);
    }
  }
}

}  // namespace
