// Copyright 2021 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

using iree::StatusCode;
using iree::testing::status::IsOkAndHolds;
using iree::testing::status::StatusIs;
using testing::ElementsAre;
using testing::Eq;

static std::string ToString(iree_string_view_t value) {
  return std::string(value.data, value.size);
}

TEST(StringViewTest, CompareReadsPastEmbeddedZero) {
  const auto first = iree_make_string_view("a\0b", 3);
  const auto second = iree_make_string_view("a\0c", 3);
  EXPECT_LT(iree_string_view_compare(first, second), 0);
  EXPECT_GT(iree_string_view_compare(second, first), 0);
  EXPECT_EQ(iree_string_view_compare(first, first), 0);
}

static uint32_t FloatBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

static uint64_t DoubleBits(double value) {
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

TEST(StringViewTest, Empty) {
  const char storage[1] = {0};
  EXPECT_TRUE(iree_string_view_is_empty(iree_string_view_empty()));
  EXPECT_TRUE(iree_string_view_is_empty(iree_make_string_view(storage, 0)));
  EXPECT_FALSE(iree_string_view_is_empty(iree_make_string_view(NULL, 1)));
}

TEST(MutableStringViewTest, Empty) {
  char storage[1] = {0};
  EXPECT_TRUE(
      iree_mutable_string_view_is_empty(iree_mutable_string_view_empty()));
  EXPECT_TRUE(iree_mutable_string_view_is_empty(
      iree_make_mutable_string_view(storage, 0)));
  EXPECT_FALSE(iree_mutable_string_view_is_empty(
      iree_make_mutable_string_view(NULL, 1)));
}

TEST(StringViewTest, Equal) {
  auto equal = [](const char* lhs, const char* rhs) -> bool {
    return iree_string_view_equal(iree_make_cstring_view(lhs),
                                  iree_make_cstring_view(rhs));
  };
  EXPECT_TRUE(equal("", ""));
  EXPECT_FALSE(equal("a", ""));
  EXPECT_FALSE(equal("", "a"));
  EXPECT_TRUE(equal("a", "a"));
  EXPECT_FALSE(equal("a", "ab"));
  EXPECT_FALSE(equal("b", "ab"));
  EXPECT_TRUE(equal("abc", "abc"));
  EXPECT_FALSE(equal("abc", "aBc"));
  EXPECT_TRUE(equal("a_c", "a_c"));
}

TEST(StringViewTest, EqualCase) {
  auto equal_case = [](const char* lhs, const char* rhs) -> bool {
    return iree_string_view_equal_case(iree_make_cstring_view(lhs),
                                       iree_make_cstring_view(rhs));
  };
  EXPECT_TRUE(equal_case("", ""));
  EXPECT_FALSE(equal_case("a", ""));
  EXPECT_FALSE(equal_case("", "a"));
  EXPECT_TRUE(equal_case("a", "a"));
  EXPECT_TRUE(equal_case("A", "a"));
  EXPECT_TRUE(equal_case("a", "A"));
  EXPECT_FALSE(equal_case("a", "ab"));
  EXPECT_FALSE(equal_case("b", "ab"));
  EXPECT_TRUE(equal_case("abc", "abc"));
  EXPECT_TRUE(equal_case("abc", "aBc"));
  EXPECT_TRUE(equal_case("a_c", "a_C"));
}

TEST(StringViewTest, FindChar) {
  auto find_char = [](const char* value, char c, iree_host_size_t pos) {
    return iree_string_view_find_char(iree_make_cstring_view(value), c, pos);
  };
  EXPECT_EQ(find_char("", 'x', 0), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_char("", 'x', 1), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_char("", 'x', IREE_STRING_VIEW_NPOS), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_char("x", 'x', 0), 0);
  EXPECT_EQ(find_char("x", 'x', 1), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_char("x", 'x', IREE_STRING_VIEW_NPOS), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_char("abc", 'x', 0), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_char("abc", 'x', 1), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_char("abc", 'x', IREE_STRING_VIEW_NPOS),
            IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_char("axbxc", 'x', 0), 1);
  EXPECT_EQ(find_char("axbxc", 'x', 1), 1);
  EXPECT_EQ(find_char("axbxc", 'x', 2), 3);
  EXPECT_EQ(find_char("axbxc", 'x', 3), 3);
  EXPECT_EQ(find_char("axbxc", 'x', 4), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_char("axbxc", 'x', IREE_STRING_VIEW_NPOS),
            IREE_STRING_VIEW_NPOS);
}

TEST(StringViewTest, Find) {
  auto find = [](const char* value, const char* needle, iree_host_size_t pos) {
    return iree_string_view_find(iree_make_cstring_view(value),
                                 iree_make_cstring_view(needle), pos);
  };
  // Empty value.
  EXPECT_EQ(find("", "", 0), 0u);
  EXPECT_EQ(find("", "", 1), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find("", "x", 0), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find("", "x", IREE_STRING_VIEW_NPOS), IREE_STRING_VIEW_NPOS);
  // Empty needle.
  EXPECT_EQ(find("abc", "", 0), 0u);
  EXPECT_EQ(find("abc", "", 2), 2u);
  EXPECT_EQ(find("abc", "", 3), 3u);
  EXPECT_EQ(find("abc", "", 4), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find("abc", "", IREE_STRING_VIEW_NPOS), IREE_STRING_VIEW_NPOS);
  // Single character needle (delegates to find_char).
  EXPECT_EQ(find("abc", "b", 0), 1u);
  EXPECT_EQ(find("abc", "b", 1), 1u);
  EXPECT_EQ(find("abc", "b", 2), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find("abc", "x", 0), IREE_STRING_VIEW_NPOS);
  // Multi-character needle.
  EXPECT_EQ(find("abcdef", "cd", 0), 2u);
  EXPECT_EQ(find("abcdef", "cd", 2), 2u);
  EXPECT_EQ(find("abcdef", "cd", 3), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find("abcdef", "ef", 0), 4u);
  EXPECT_EQ(find("abcdef", "fg", 0), IREE_STRING_VIEW_NPOS);
  // Needle at very start and end.
  EXPECT_EQ(find("abcdef", "ab", 0), 0u);
  EXPECT_EQ(find("abcdef", "ef", 0), 4u);
  EXPECT_EQ(find("abcdef", "abcdef", 0), 0u);
  // Needle longer than value.
  EXPECT_EQ(find("abc", "abcd", 0), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find("abc", "abcde", 0), IREE_STRING_VIEW_NPOS);
  // Multiple occurrences.
  EXPECT_EQ(find("abcabc", "abc", 0), 0u);
  EXPECT_EQ(find("abcabc", "abc", 1), 3u);
  EXPECT_EQ(find("abcabc", "abc", 3), 3u);
  EXPECT_EQ(find("abcabc", "abc", 4), IREE_STRING_VIEW_NPOS);
  // Pos at boundary: needle would extend past value.size.
  EXPECT_EQ(find("abcdef", "ef", 5), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find("abcdef", "ef", 4), 4u);
  // Pos past end.
  EXPECT_EQ(find("abc", "a", 10), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find("abc", "a", IREE_STRING_VIEW_NPOS), IREE_STRING_VIEW_NPOS);
  // Partial match that doesn't complete.
  EXPECT_EQ(find("aab", "aac", 0), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find("ababac", "abac", 0), 2u);
  // Needle same as value.
  EXPECT_EQ(find("x", "x", 0), 0u);
  EXPECT_EQ(find("hello", "hello", 0), 0u);
  // Needle same size as value with pos > 0: exercises the
  // `pos > value.size - needle.size` guard when the difference is 0.
  EXPECT_EQ(find("abcdef", "abcdef", 1), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find("aa", "aa", 1), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find("aa", "aa", 2), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find("x", "x", 1), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find("x", "x", IREE_STRING_VIEW_NPOS), IREE_STRING_VIEW_NPOS);
  // Non-null-terminated safety: use raw string_view to test that we
  // respect .size and don't read past the end.
  {
    const char buffer[] = "abcXYZdef";
    iree_string_view_t value = iree_make_string_view(buffer, 3);       // "abc"
    iree_string_view_t needle = iree_make_string_view(buffer + 3, 3);  // "XYZ"
    EXPECT_EQ(iree_string_view_find(value, needle, 0), IREE_STRING_VIEW_NPOS);
  }
  {
    // Needle extends past value boundary if not checked.
    const char buffer[] = "abcde";
    iree_string_view_t value = iree_make_string_view(buffer, 3);   // "abc"
    iree_string_view_t needle = iree_make_string_view(buffer, 4);  // "abcd"
    EXPECT_EQ(iree_string_view_find(value, needle, 0), IREE_STRING_VIEW_NPOS);
  }
}

TEST(StringViewTest, FindFirstOf) {
  auto find_first_of = [](const char* value, const char* s,
                          iree_host_size_t pos) {
    return iree_string_view_find_first_of(iree_make_cstring_view(value),
                                          iree_make_cstring_view(s), pos);
  };
  EXPECT_EQ(find_first_of("", "", 0), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_first_of("", "", 1), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_first_of("", "", IREE_STRING_VIEW_NPOS),
            IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_first_of("", "x", 0), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_first_of("", "x", 1), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_first_of("", "x", IREE_STRING_VIEW_NPOS),
            IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_first_of("x", "x", 0), 0);
  EXPECT_EQ(find_first_of("x", "x", 1), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_first_of("x", "x", IREE_STRING_VIEW_NPOS),
            IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_first_of("x", "", 0), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_first_of("x", "", 1), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_first_of("x", "", IREE_STRING_VIEW_NPOS),
            IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_first_of("abc", "x", 0), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_first_of("abc", "x", 1), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_first_of("abc", "x", IREE_STRING_VIEW_NPOS),
            IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_first_of("axbxc", "xy", 0), 1);
  EXPECT_EQ(find_first_of("axbxc", "xy", 1), 1);
  EXPECT_EQ(find_first_of("axbxc", "xy", 2), 3);
  EXPECT_EQ(find_first_of("axbxc", "xy", 3), 3);
  EXPECT_EQ(find_first_of("axbxc", "xy", 4), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_first_of("axbxc", "xy", IREE_STRING_VIEW_NPOS),
            IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_first_of("aybxc", "xy", 0), 1);
  EXPECT_EQ(find_first_of("aybxc", "xy", 1), 1);
  EXPECT_EQ(find_first_of("aybxc", "xy", 2), 3);
  EXPECT_EQ(find_first_of("aybxc", "xy", 3), 3);
  EXPECT_EQ(find_first_of("aybxc", "xy", 4), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_first_of("aybxc", "xy", IREE_STRING_VIEW_NPOS),
            IREE_STRING_VIEW_NPOS);
}

TEST(StringViewTest, FindLastOf) {
  auto find_last_of = [](const char* value, const char* s,
                         iree_host_size_t pos) {
    return iree_string_view_find_last_of(iree_make_cstring_view(value),
                                         iree_make_cstring_view(s), pos);
  };
  EXPECT_EQ(find_last_of("", "", 0), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_last_of("", "", 1), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_last_of("", "", IREE_STRING_VIEW_NPOS), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_last_of("", "x", 0), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_last_of("", "x", 1), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_last_of("", "x", IREE_STRING_VIEW_NPOS),
            IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_last_of("x", "x", 0), 0);
  EXPECT_EQ(find_last_of("x", "x", 1), 0);
  EXPECT_EQ(find_last_of("x", "x", IREE_STRING_VIEW_NPOS), 0);
  EXPECT_EQ(find_last_of("x", "", 0), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_last_of("x", "", 1), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_last_of("x", "", IREE_STRING_VIEW_NPOS),
            IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_last_of("abc", "x", 0), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_last_of("abc", "x", 1), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_last_of("abc", "x", IREE_STRING_VIEW_NPOS),
            IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_last_of("axbxc", "xy", 0), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_last_of("axbxc", "xy", 1), 1);
  EXPECT_EQ(find_last_of("axbxc", "xy", 2), 1);
  EXPECT_EQ(find_last_of("axbxc", "xy", 3), 3);
  EXPECT_EQ(find_last_of("axbxc", "xy", 4), 3);
  EXPECT_EQ(find_last_of("axbxc", "xy", IREE_STRING_VIEW_NPOS), 3);
  EXPECT_EQ(find_last_of("aybxc", "xy", 0), IREE_STRING_VIEW_NPOS);
  EXPECT_EQ(find_last_of("aybxc", "xy", 1), 1);
  EXPECT_EQ(find_last_of("aybxc", "xy", 2), 1);
  EXPECT_EQ(find_last_of("aybxc", "xy", 3), 3);
  EXPECT_EQ(find_last_of("aybxc", "xy", 4), 3);
  EXPECT_EQ(find_last_of("aybxc", "xy", IREE_STRING_VIEW_NPOS), 3);
}

TEST(StringViewTest, StartsWith) {
  auto starts_with = [](const char* value, const char* prefix) -> bool {
    return iree_string_view_starts_with(iree_make_cstring_view(value),
                                        iree_make_cstring_view(prefix));
  };
  EXPECT_TRUE(starts_with("a", "a"));
  EXPECT_TRUE(starts_with("ab", "a"));
  EXPECT_TRUE(starts_with("ab", "ab"));
  EXPECT_TRUE(starts_with("abc", "ab"));
  EXPECT_TRUE(starts_with("abc", "abc"));
  EXPECT_FALSE(starts_with("abc", ""));
  EXPECT_FALSE(starts_with("", ""));
  EXPECT_FALSE(starts_with("", "a"));
  EXPECT_FALSE(starts_with("", "abc"));
  EXPECT_FALSE(starts_with("abc", "b"));
  EXPECT_FALSE(starts_with("abc", "bc"));
  EXPECT_FALSE(starts_with("a", "abc"));
}

TEST(StringViewTest, EndsWith) {
  auto ends_with = [](const char* value, const char* suffix) -> bool {
    return iree_string_view_ends_with(iree_make_cstring_view(value),
                                      iree_make_cstring_view(suffix));
  };
  EXPECT_TRUE(ends_with("a", "a"));
  EXPECT_TRUE(ends_with("ab", "b"));
  EXPECT_TRUE(ends_with("ab", "ab"));
  EXPECT_TRUE(ends_with("abc", "bc"));
  EXPECT_TRUE(ends_with("abc", "c"));
  EXPECT_FALSE(ends_with("abc", ""));
  EXPECT_FALSE(ends_with("", ""));
  EXPECT_FALSE(ends_with("", "a"));
  EXPECT_FALSE(ends_with("", "abc"));
  EXPECT_FALSE(ends_with("abc", "b"));
  EXPECT_FALSE(ends_with("abc", "ab"));
  EXPECT_FALSE(ends_with("a", "abc"));
}

TEST(StringViewTest, RemovePrefix) {
  auto remove_prefix = [](const char* value,
                          iree_host_size_t n) -> std::string {
    return ToString(
        iree_string_view_remove_prefix(iree_make_cstring_view(value), n));
  };
  EXPECT_EQ(remove_prefix("", 0), "");
  EXPECT_EQ(remove_prefix("", 1), "");
  EXPECT_EQ(remove_prefix("a", 10), "");
  EXPECT_EQ(remove_prefix("ab", 1), "b");
  EXPECT_EQ(remove_prefix("ab", 2), "");
  EXPECT_EQ(remove_prefix("abcdef", 2), "cdef");
}

TEST(StringViewTest, RemoveSuffix) {
  auto remove_suffix = [](const char* value,
                          iree_host_size_t n) -> std::string {
    return ToString(
        iree_string_view_remove_suffix(iree_make_cstring_view(value), n));
  };
  EXPECT_EQ(remove_suffix("", 0), "");
  EXPECT_EQ(remove_suffix("", 1), "");
  EXPECT_EQ(remove_suffix("a", 10), "");
  EXPECT_EQ(remove_suffix("ab", 1), "a");
  EXPECT_EQ(remove_suffix("ab", 2), "");
  EXPECT_EQ(remove_suffix("abcdef", 2), "abcd");
}

TEST(StringViewTest, StripPrefix) {
  auto strip_prefix = [](const char* value, const char* prefix) -> std::string {
    return ToString(iree_string_view_strip_prefix(
        iree_make_cstring_view(value), iree_make_cstring_view(prefix)));
  };
  EXPECT_EQ(strip_prefix("", ""), "");
  EXPECT_EQ(strip_prefix("", "a"), "");
  EXPECT_EQ(strip_prefix("a", ""), "a");
  EXPECT_EQ(strip_prefix("a", "a"), "");
  EXPECT_EQ(strip_prefix("ab", "a"), "b");
  EXPECT_EQ(strip_prefix("ab", "b"), "ab");
  EXPECT_EQ(strip_prefix("ab", "ab"), "");
  EXPECT_EQ(strip_prefix("ab", "abc"), "ab");
  EXPECT_EQ(strip_prefix("abcdef", "ab"), "cdef");
  EXPECT_EQ(strip_prefix("abcdef", "bc"), "abcdef");
}

TEST(StringViewTest, StripSuffix) {
  auto strip_suffix = [](const char* value, const char* suffix) -> std::string {
    return ToString(iree_string_view_strip_suffix(
        iree_make_cstring_view(value), iree_make_cstring_view(suffix)));
  };
  EXPECT_EQ(strip_suffix("", ""), "");
  EXPECT_EQ(strip_suffix("", "a"), "");
  EXPECT_EQ(strip_suffix("a", ""), "a");
  EXPECT_EQ(strip_suffix("a", "a"), "");
  EXPECT_EQ(strip_suffix("ab", "a"), "ab");
  EXPECT_EQ(strip_suffix("ab", "b"), "a");
  EXPECT_EQ(strip_suffix("ab", "ab"), "");
  EXPECT_EQ(strip_suffix("ab", "abc"), "ab");
  EXPECT_EQ(strip_suffix("abcdef", "ef"), "abcd");
  EXPECT_EQ(strip_suffix("abcdef", "de"), "abcdef");
}

TEST(StringViewTest, ConsumePrefix) {
  auto consume_prefix = [](const char* value,
                           const char* prefix) -> std::string {
    iree_string_view_t value_sv = iree_make_cstring_view(value);
    if (iree_string_view_consume_prefix(&value_sv,
                                        iree_make_cstring_view(prefix))) {
      return ToString(value_sv);
    } else {
      return "FAILED";
    }
  };
  EXPECT_EQ(consume_prefix("", ""), "FAILED");
  EXPECT_EQ(consume_prefix("", "a"), "FAILED");
  EXPECT_EQ(consume_prefix("a", ""), "FAILED");
  EXPECT_EQ(consume_prefix("a", "a"), "");
  EXPECT_EQ(consume_prefix("ab", "a"), "b");
  EXPECT_EQ(consume_prefix("ab", "b"), "FAILED");
  EXPECT_EQ(consume_prefix("ab", "ab"), "");
  EXPECT_EQ(consume_prefix("ab", "abc"), "FAILED");
  EXPECT_EQ(consume_prefix("abcdef", "ab"), "cdef");
  EXPECT_EQ(consume_prefix("abcdef", "bc"), "FAILED");
}

TEST(StringViewTest, ConsumePrefixChar) {
  auto consume_prefix_char = [](const char* value, char c) -> std::string {
    iree_string_view_t value_sv = iree_make_cstring_view(value);
    if (iree_string_view_consume_prefix_char(&value_sv, c)) {
      return ToString(value_sv);
    } else {
      return "FAILED";
    }
  };
  EXPECT_EQ(consume_prefix_char("", 'a'), "FAILED");
  EXPECT_EQ(consume_prefix_char("a", 'a'), "");
  EXPECT_EQ(consume_prefix_char("a", 'b'), "FAILED");
  EXPECT_EQ(consume_prefix_char("ab", 'a'), "b");
  EXPECT_EQ(consume_prefix_char("ab", 'b'), "FAILED");
  EXPECT_EQ(consume_prefix_char("{foo}", '{'), "foo}");
  EXPECT_EQ(consume_prefix_char("[1,2]", '['), "1,2]");
  EXPECT_EQ(consume_prefix_char(":", ':'), "");
  EXPECT_EQ(consume_prefix_char(",next", ','), "next");
}

TEST(StringViewTest, StartsWithChar) {
  auto starts_with_char = [](const char* value, char c) -> bool {
    return iree_string_view_starts_with_char(iree_make_cstring_view(value), c);
  };
  EXPECT_FALSE(starts_with_char("", 'a'));
  EXPECT_TRUE(starts_with_char("a", 'a'));
  EXPECT_FALSE(starts_with_char("a", 'b'));
  EXPECT_TRUE(starts_with_char("abc", 'a'));
  EXPECT_FALSE(starts_with_char("abc", 'b'));
  EXPECT_TRUE(starts_with_char("{", '{'));
  EXPECT_TRUE(starts_with_char("[1,2]", '['));
}

TEST(StringViewTest, ConsumeSuffix) {
  auto consume_suffix = [](const char* value,
                           const char* suffix) -> std::string {
    iree_string_view_t value_sv = iree_make_cstring_view(value);
    if (iree_string_view_consume_suffix(&value_sv,
                                        iree_make_cstring_view(suffix))) {
      return ToString(value_sv);
    } else {
      return "FAILED";
    }
  };
  EXPECT_EQ(consume_suffix("", ""), "FAILED");
  EXPECT_EQ(consume_suffix("", "a"), "FAILED");
  EXPECT_EQ(consume_suffix("a", ""), "FAILED");
  EXPECT_EQ(consume_suffix("a", "a"), "");
  EXPECT_EQ(consume_suffix("ab", "a"), "FAILED");
  EXPECT_EQ(consume_suffix("ab", "b"), "a");
  EXPECT_EQ(consume_suffix("ab", "ab"), "");
  EXPECT_EQ(consume_suffix("ab", "abc"), "FAILED");
  EXPECT_EQ(consume_suffix("abcdef", "ef"), "abcd");
  EXPECT_EQ(consume_suffix("abcdef", "de"), "FAILED");
}

TEST(StringViewTest, Trim) {
  auto trim = [](const char* value) -> std::string {
    return ToString(iree_string_view_trim(iree_make_cstring_view(value)));
  };
  EXPECT_EQ(trim(""), "");
  EXPECT_EQ(trim("a"), "a");
  EXPECT_EQ(trim(" a"), "a");
  EXPECT_EQ(trim("a "), "a");
  EXPECT_EQ(trim("a b"), "a b");
  EXPECT_EQ(trim(" a b "), "a b");
  EXPECT_EQ(trim("\t\t\na b\n \t "), "a b");
  EXPECT_EQ(trim("\n"), "");
  EXPECT_EQ(trim("\r\n"), "");
  EXPECT_EQ(trim(" \v\xA0\f "), "\xA0");
}

TEST(StringViewTest, Substr) {
  auto substr = [](const char* value, iree_host_size_t pos,
                   iree_host_size_t n) {
    return ToString(
        iree_string_view_substr(iree_make_cstring_view(value), pos, n));
  };
  EXPECT_EQ(substr(nullptr, 0, 0), "");
  EXPECT_EQ(substr(nullptr, 0, 1), "");
  EXPECT_EQ(substr(nullptr, 1, IREE_STRING_VIEW_NPOS), "");
  EXPECT_EQ(substr("", 0, 0), "");
  EXPECT_EQ(substr("", 0, 1), "");
  EXPECT_EQ(substr("", 0, IREE_STRING_VIEW_NPOS), "");
  EXPECT_EQ(substr("", 1, 0), "");
  EXPECT_EQ(substr("", 1, 1), "");
  EXPECT_EQ(substr("", 1, IREE_STRING_VIEW_NPOS), "");

  EXPECT_EQ(substr("a", 0, 0), "");
  EXPECT_EQ(substr("a", 0, 1), "a");
  EXPECT_EQ(substr("a", 0, 2), "a");
  EXPECT_EQ(substr("a", 0, IREE_STRING_VIEW_NPOS), "a");
  EXPECT_EQ(substr("a", 1, 0), "");
  EXPECT_EQ(substr("a", 1, 1), "");
  EXPECT_EQ(substr("a", 1, IREE_STRING_VIEW_NPOS), "");

  EXPECT_EQ(substr("abc", 0, 1), "a");
  EXPECT_EQ(substr("abc", 1, 1), "b");
  EXPECT_EQ(substr("abc", 2, 1), "c");
  EXPECT_EQ(substr("abc", 0, 2), "ab");
  EXPECT_EQ(substr("abc", 1, 2), "bc");
  EXPECT_EQ(substr("abc", 1, IREE_STRING_VIEW_NPOS), "bc");
  EXPECT_EQ(substr("abc", 0, 3), "abc");
  EXPECT_EQ(substr("abc", 0, IREE_STRING_VIEW_NPOS), "abc");
}

TEST(StringViewTest, Split) {
  auto split =
      [](const char* value,
         char split_char) -> std::tuple<intptr_t, std::string, std::string> {
    iree_string_view_t lhs = iree_string_view_empty();
    iree_string_view_t rhs = iree_string_view_empty();
    intptr_t index = iree_string_view_split(iree_make_cstring_view(value),
                                            split_char, &lhs, &rhs);
    return std::make_tuple(index, ToString(lhs), ToString(rhs));
  };
  EXPECT_EQ(split("", 'x'), std::make_tuple(-1, "", ""));
  EXPECT_EQ(split(" ", 'x'), std::make_tuple(-1, " ", ""));
  EXPECT_EQ(split("x", 'x'), std::make_tuple(0, "", ""));
  EXPECT_EQ(split(" x ", 'x'), std::make_tuple(1, " ", " "));
  EXPECT_EQ(split("axb", 'x'), std::make_tuple(1, "a", "b"));
  EXPECT_EQ(split("axxxb", 'x'), std::make_tuple(1, "a", "xxb"));
  EXPECT_EQ(split("ax", 'x'), std::make_tuple(1, "a", ""));
  EXPECT_EQ(split("xb", 'x'), std::make_tuple(0, "", "b"));
  EXPECT_EQ(split("axbxc", 'x'), std::make_tuple(1, "a", "bxc"));
}

// Tests that partial returns from iree_string_view_split (only LHS or RHS) work
// as expected even when no storage is provided.
TEST(StringViewTest, SplitLHSOnly) {
  auto split_lhs = [](const char* value,
                      char split_char) -> std::tuple<intptr_t, std::string> {
    iree_string_view_t lhs = iree_string_view_empty();
    intptr_t index = iree_string_view_split(iree_make_cstring_view(value),
                                            split_char, &lhs, nullptr);
    return std::make_tuple(index, ToString(lhs));
  };
  EXPECT_EQ(split_lhs("", 'x'), std::make_tuple(-1, ""));
  EXPECT_EQ(split_lhs(" ", 'x'), std::make_tuple(-1, " "));
  EXPECT_EQ(split_lhs("x", 'x'), std::make_tuple(0, ""));
  EXPECT_EQ(split_lhs(" x ", 'x'), std::make_tuple(1, " "));
  EXPECT_EQ(split_lhs("axb", 'x'), std::make_tuple(1, "a"));
  EXPECT_EQ(split_lhs("axxxb", 'x'), std::make_tuple(1, "a"));
  EXPECT_EQ(split_lhs("ax", 'x'), std::make_tuple(1, "a"));
  EXPECT_EQ(split_lhs("xb", 'x'), std::make_tuple(0, ""));
  EXPECT_EQ(split_lhs("axbxc", 'x'), std::make_tuple(1, "a"));
}
TEST(StringViewTest, SplitRHSOnly) {
  auto split_rhs = [](const char* value,
                      char split_char) -> std::tuple<intptr_t, std::string> {
    iree_string_view_t rhs = iree_string_view_empty();
    intptr_t index = iree_string_view_split(iree_make_cstring_view(value),
                                            split_char, nullptr, &rhs);
    return std::make_tuple(index, ToString(rhs));
  };
  EXPECT_EQ(split_rhs("", 'x'), std::make_tuple(-1, ""));
  EXPECT_EQ(split_rhs(" ", 'x'), std::make_tuple(-1, ""));
  EXPECT_EQ(split_rhs("x", 'x'), std::make_tuple(0, ""));
  EXPECT_EQ(split_rhs(" x ", 'x'), std::make_tuple(1, " "));
  EXPECT_EQ(split_rhs("axb", 'x'), std::make_tuple(1, "b"));
  EXPECT_EQ(split_rhs("axxxb", 'x'), std::make_tuple(1, "xxb"));
  EXPECT_EQ(split_rhs("ax", 'x'), std::make_tuple(1, ""));
  EXPECT_EQ(split_rhs("xb", 'x'), std::make_tuple(0, "b"));
  EXPECT_EQ(split_rhs("axbxc", 'x'), std::make_tuple(1, "bxc"));
}
TEST(StringViewTest, SplitReturnOnly) {
  // This is effectively a find but with extra steps.
  auto split_return = [](const char* value, char split_char) -> intptr_t {
    return iree_string_view_split(iree_make_cstring_view(value), split_char,
                                  nullptr, nullptr);
  };
  EXPECT_EQ(split_return("", 'x'), -1);
  EXPECT_EQ(split_return(" ", 'x'), -1);
  EXPECT_EQ(split_return("x", 'x'), 0);
  EXPECT_EQ(split_return(" x ", 'x'), 1);
  EXPECT_EQ(split_return("axb", 'x'), 1);
  EXPECT_EQ(split_return("axxxb", 'x'), 1);
  EXPECT_EQ(split_return("ax", 'x'), 1);
  EXPECT_EQ(split_return("xb", 'x'), 0);
  EXPECT_EQ(split_return("axbxc", 'x'), 1);
}

TEST(StringViewTest, ReplaceChar) {
  auto replace_char = [](const char* value, char old_char, char new_char) {
    std::string value_clone(value);
    iree_string_view_replace_char(
        iree_make_string_view(value_clone.data(), value_clone.size()), old_char,
        new_char);
    return value_clone;
  };
  EXPECT_EQ(replace_char("", 'x', 'y'), "");
  EXPECT_EQ(replace_char(" ", 'x', 'y'), " ");
  EXPECT_EQ(replace_char("a", 'x', 'y'), "a");
  EXPECT_EQ(replace_char("x", 'x', 'y'), "y");
  EXPECT_EQ(replace_char("xx", 'x', 'y'), "yy");
  EXPECT_EQ(replace_char("axbxc", 'x', 'y'), "aybyc");
}

TEST(StringViewTest, ToCStringEmpty) {
  char buffer[3] = {0x7F, 0x7F, 0x7F};
  iree_string_view_to_cstring(IREE_SV(""), buffer, sizeof(buffer));
  EXPECT_EQ(buffer[0], 0);     // NUL
  EXPECT_EQ(buffer[1], 0x7F);  // unchanged
}

TEST(StringViewTest, ToCStringNoBuffer) {
  // Nothing to test but ASAN ensuring we don't null deref.
  iree_string_view_to_cstring(IREE_SV("abc"), NULL, 0);
}

TEST(StringViewTest, ToCString) {
  char buffer[6] = {0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F};
  iree_string_view_to_cstring(IREE_SV("abc"), buffer, sizeof(buffer));
  EXPECT_THAT(buffer, ElementsAre('a', 'b', 'c', 0, 0x7F, 0x7F));
}

TEST(StringViewTest, ToCStringTruncate) {
  char buffer[3] = {0x7F, 0x7F, 0x7F};
  iree_string_view_to_cstring(IREE_SV("abcdef"), buffer, sizeof(buffer));
  EXPECT_THAT(buffer, ElementsAre('a', 'b', 0));
}

TEST(StringViewTest, AppendToBuffer) {
  char buffer[6] = {0, 1, 2, 3, 4, 5};
  iree_string_view_t source = iree_make_cstring_view("test");
  iree_string_view_t target = iree_string_view_empty();
  const iree_host_size_t size =
      iree_string_view_append_to_buffer(source, &target, buffer);
  EXPECT_EQ(size, source.size);
  EXPECT_EQ(target.size, source.size);
  EXPECT_EQ(target.data, buffer);
  // Make sure we did not write past the source size.
  EXPECT_THAT(buffer, ElementsAre('t', 'e', 's', 't', 4, 5));
}

TEST(StringViewTest, AppendToBufferEmptySource) {
  char buffer[4] = {0, 1, 2, 3};
  iree_string_view_t source = iree_make_string_view(nullptr, 0);
  iree_string_view_t target = iree_string_view_empty();
  const iree_host_size_t size =
      iree_string_view_append_to_buffer(source, &target, buffer);
  EXPECT_EQ(size, 0u);
  EXPECT_EQ(target.size, 0u);
  EXPECT_EQ(target.data, buffer);
  // Make sure we did not write to the buffer.
  EXPECT_THAT(buffer, ElementsAre(0, 1, 2, 3));
}

TEST(StringViewTest, AppendToBufferEmptySourceAndBuffer) {
  iree_string_view_t source = iree_make_string_view(nullptr, 0);
  iree_string_view_t target = iree_string_view_empty();
  const iree_host_size_t size =
      iree_string_view_append_to_buffer(source, &target, nullptr);
  EXPECT_EQ(size, 0u);
  EXPECT_EQ(target.size, 0u);
  EXPECT_EQ(target.data, nullptr);
}

template <size_t N>
static iree::StatusOr<std::array<uint8_t, N>> ParseHex(const char* value) {
  std::array<uint8_t, N> buffer;
  if (!iree_string_view_parse_hex_bytes(iree_make_cstring_view(value),
                                        buffer.size(), buffer.data())) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT);
  }
  return {buffer};
}

TEST(StringViewTest, ParseHex0) {
  EXPECT_THAT(ParseHex<0>(""), IsOkAndHolds(ElementsAre()));
  EXPECT_THAT(ParseHex<0>(" "), IsOkAndHolds(ElementsAre()));
  EXPECT_THAT(ParseHex<0>("  "), IsOkAndHolds(ElementsAre()));
}

TEST(StringViewTest, ParseHex1) {
  EXPECT_THAT(ParseHex<1>("EF"), IsOkAndHolds(ElementsAre(0xEF)));
  EXPECT_THAT(ParseHex<1>("Ef"), IsOkAndHolds(ElementsAre(0xEF)));
  EXPECT_THAT(ParseHex<1>("00"), IsOkAndHolds(ElementsAre(0x00)));
  EXPECT_THAT(ParseHex<1>("FF"), IsOkAndHolds(ElementsAre(0xFF)));
  EXPECT_THAT(ParseHex<1>(" EF "), IsOkAndHolds(ElementsAre(0xEF)));
}

TEST(StringViewTest, ParseHex2) {
  // No separators:
  EXPECT_THAT(ParseHex<2>("ABEF"), IsOkAndHolds(ElementsAre(0xAB, 0xEF)));
  // Mixed-case with separators:
  EXPECT_THAT(ParseHex<2>("Ab-eF"), IsOkAndHolds(ElementsAre(0xAB, 0xEF)));
  // Upper-case with separators:
  EXPECT_THAT(ParseHex<2>("AB-EF"), IsOkAndHolds(ElementsAre(0xAB, 0xEF)));
  // Lower-case with separators:
  EXPECT_THAT(ParseHex<2>("ab-ef"), IsOkAndHolds(ElementsAre(0xAB, 0xEF)));
  // Min:
  EXPECT_THAT(ParseHex<2>("00-00"), IsOkAndHolds(ElementsAre(0x00, 0x00)));
  // Max:
  EXPECT_THAT(ParseHex<2>("FF-FF"), IsOkAndHolds(ElementsAre(0xFF, 0xFF)));
}

TEST(StringViewTest, ParseHex16) {
  // No separators:
  EXPECT_THAT(ParseHex<16>("000102030405060708090A0B0C0D0E0F"),
              IsOkAndHolds(ElementsAre(0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
                                       0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D,
                                       0x0E, 0x0F)));
  // Mixed-case with separators:
  EXPECT_THAT(ParseHex<16>("00010203-0405-0607-0809-0a0B0c0D0e0F"),
              IsOkAndHolds(ElementsAre(0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
                                       0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D,
                                       0x0E, 0x0F)));
  // Upper-case with separators:
  EXPECT_THAT(ParseHex<16>("00010203-0405-0607-0809-0A0B0C0D0E0F"),
              IsOkAndHolds(ElementsAre(0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
                                       0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D,
                                       0x0E, 0x0F)));
  // Lower-case with separators:
  EXPECT_THAT(ParseHex<16>("00010203-0405-0607-0809-0a0b0c0d0e0f"),
              IsOkAndHolds(ElementsAre(0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
                                       0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D,
                                       0x0E, 0x0F)));
  // Min:
  EXPECT_THAT(ParseHex<16>("00000000-0000-0000-0000-000000000000"),
              IsOkAndHolds(ElementsAre(0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                                       0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                                       0x00, 0x00)));
  // Max:
  EXPECT_THAT(ParseHex<16>("FFFFFFFF-FFFF-FFFF-FFFF-FFFFFFFFFFFF"),
              IsOkAndHolds(ElementsAre(0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                                       0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                                       0xFF, 0xFF)));
  // Morse code:
  EXPECT_THAT(ParseHex<16>("00-01-02-03-04-05-06-07-08-09-0a-0b-0c-0d-0e-0f"),
              IsOkAndHolds(ElementsAre(0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
                                       0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D,
                                       0x0E, 0x0F)));
}

TEST(StringViewTest, InvalidParseHex) {
  // Leading/trailing -'s:
  EXPECT_THAT(ParseHex<1>("-"), StatusIs(StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseHex<1>("-ab"), StatusIs(StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseHex<1>("ab-"), StatusIs(StatusCode::kInvalidArgument));

  // Too little data:
  EXPECT_THAT(ParseHex<1>(""), StatusIs(StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseHex<1>("a"), StatusIs(StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseHex<2>("abc"), StatusIs(StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseHex<2>("ab-a"), StatusIs(StatusCode::kInvalidArgument));

  // Too much data:
  EXPECT_THAT(ParseHex<0>("ab"), StatusIs(StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseHex<1>("abc"), StatusIs(StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseHex<1>("abcd"), StatusIs(StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseHex<1>("ab-"), StatusIs(StatusCode::kInvalidArgument));

  // Invalid characters:
  EXPECT_THAT(ParseHex<1>("ZF"), StatusIs(StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseHex<2>("AB-C?"), StatusIs(StatusCode::kInvalidArgument));
}

iree::StatusOr<iree_device_size_t> ParseDeviceSize(std::string_view value) {
  iree_device_size_t size = 0;
  IREE_RETURN_IF_ERROR(iree::Status(iree_string_view_parse_device_size(
      iree_string_view_t{value.data(), (iree_host_size_t)value.size()},
      &size)));
  return size;
}

TEST(StringViewTest, ParseDeviceSize) {
  EXPECT_THAT(ParseDeviceSize("0"), IsOkAndHolds(Eq(0u)));
  EXPECT_THAT(ParseDeviceSize("1"), IsOkAndHolds(Eq(1u)));
  EXPECT_THAT(ParseDeviceSize("10000"), IsOkAndHolds(Eq(10000u)));
  EXPECT_THAT(ParseDeviceSize("0b"), IsOkAndHolds(Eq(0u)));
  EXPECT_THAT(ParseDeviceSize("0kb"), IsOkAndHolds(Eq(0u)));
  EXPECT_THAT(ParseDeviceSize("0gib"), IsOkAndHolds(Eq(0u)));
  EXPECT_THAT(ParseDeviceSize("1b"), IsOkAndHolds(Eq(1)));
  EXPECT_THAT(ParseDeviceSize("1kb"), IsOkAndHolds(Eq(1 * 1000u)));
  EXPECT_THAT(ParseDeviceSize("1kib"), IsOkAndHolds(Eq(1 * 1024u)));
  EXPECT_THAT(ParseDeviceSize("1000b"), IsOkAndHolds(Eq(1000 * 1u)));
  EXPECT_THAT(ParseDeviceSize("1000kb"), IsOkAndHolds(Eq(1000 * 1000u)));
  EXPECT_THAT(ParseDeviceSize("1000kib"), IsOkAndHolds(Eq(1000 * 1024u)));

  EXPECT_THAT(ParseDeviceSize("0010"), IsOkAndHolds(Eq(10u)));
  EXPECT_THAT(ParseDeviceSize(std::string(64, '0') + "10kib"),
              IsOkAndHolds(Eq(10240u)));
}

TEST(StringViewTest, ParseDeviceSizeInvalid) {
  const std::string_view invalid[] = {
      "",    "abc",  "b",     "gib",  "-1",
      "+1",  " 1",   "1 ",    "1 gb", "1.5",
      "1e3", "0x10", "123fb", "64GB", "64GiB",
      "1k",  "1bb",  "1gibb", "1/2",  std::string_view("1\0gb", 4),
  };
  for (auto value : invalid) {
    SCOPED_TRACE(value);
    iree_device_size_t output = 42;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_string_view_parse_device_size(
            iree_make_string_view(value.data(), value.size()), &output));
    EXPECT_EQ(output, 42u);
  }
}

TEST(StringViewTest, ParseDeviceSizeUnitBoundaries) {
  struct Unit {
    // Supported suffix, including omission for bytes.
    const char* suffix;
    // Number of bytes in one unit.
    uint64_t scale;
  };
  const Unit units[] = {{"", 1},
                        {"b", 1},
                        {"kb", 1000},
                        {"kib", 1024},
                        {"mb", 1000000},
                        {"mib", 1048576},
                        {"gb", 1000000000},
                        {"gib", 1073741824}};
  for (const auto& unit : units) {
    SCOPED_TRACE(unit.suffix);
    EXPECT_THAT(ParseDeviceSize(std::string("0") + unit.suffix),
                IsOkAndHolds(Eq(0u)));
    EXPECT_THAT(ParseDeviceSize(std::string("1") + unit.suffix),
                IsOkAndHolds(Eq(unit.scale)));
    const uint64_t maximum = IREE_DEVICE_SIZE_MAX / unit.scale;
    EXPECT_THAT(ParseDeviceSize(std::to_string(maximum) + unit.suffix),
                IsOkAndHolds(Eq(maximum * unit.scale)));
    const std::string overflow =
        (maximum == UINT64_MAX ? "18446744073709551616"
                               : std::to_string(maximum + 1)) +
        unit.suffix;
    iree_device_size_t output = 42;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_OUT_OF_RANGE,
        iree_string_view_parse_device_size(
            iree_make_string_view(overflow.data(), overflow.size()), &output));
    EXPECT_EQ(output, 42u);
  }
  EXPECT_THAT(ParseDeviceSize("18446744073709551616gib"),
              StatusIs(StatusCode::kOutOfRange));
}

TEST(StringViewTest, ParseEmptyNumber) {
  const iree_string_view_t empty = iree_string_view_empty();
  int32_t i32 = 0;
  uint32_t u32 = 0;
  int64_t i64 = 0;
  uint64_t u64 = 0;
  float f32 = 0.0f;
  double f64 = 0.0;
  EXPECT_FALSE(iree_string_view_atoi_int32(empty, &i32));
  EXPECT_FALSE(iree_string_view_atoi_uint32(empty, &u32));
  EXPECT_FALSE(iree_string_view_atoi_int64(empty, &i64));
  EXPECT_FALSE(iree_string_view_atoi_uint64(empty, &u64));
  EXPECT_FALSE(iree_string_view_atof(empty, &f32));
  EXPECT_FALSE(iree_string_view_atod(empty, &f64));
}

// Generate exact boundary spellings independently in every supported radix.
template <typename T>
void CheckIntegerBounds(bool (*parse)(iree_string_view_t, int, T*),
                        const char* below_minimum, const char* above_maximum) {
  for (int base = 2; base <= 36; ++base) {
    SCOPED_TRACE(base);
    for (T expected :
         {std::numeric_limits<T>::min(), std::numeric_limits<T>::max()}) {
      char digits[65];
      auto result =
          std::to_chars(digits, digits + sizeof(digits), expected, base);
      ASSERT_EQ(result.ec, std::errc());
      T actual = 42;
      ASSERT_TRUE(parse(iree_make_string_view(digits, result.ptr - digits),
                        base, &actual));
      EXPECT_EQ(actual, expected);
    }
  }
  for (const char* invalid : {below_minimum, above_maximum, "1.5", "2MiB", "0x",
                              "1:2", " 3", "3 ", "--2", "+", "-"}) {
    SCOPED_TRACE(invalid);
    T actual = 42;
    EXPECT_FALSE(parse(iree_make_cstring_view(invalid), 0, &actual));
    EXPECT_EQ(actual, 42);
  }
  T actual = 42;
  EXPECT_FALSE(parse(iree_make_string_view("1\0x", 3), 10, &actual));
  EXPECT_EQ(actual, 42);
  EXPECT_TRUE(parse(iree_make_string_view("42more", 2), 10, &actual));
  EXPECT_EQ(actual, 42);
}

TEST(StringViewTest, IntegerBounds) {
  CheckIntegerBounds(iree_string_view_atoi_int32_base, "-2147483649",
                     "2147483648");
  CheckIntegerBounds(iree_string_view_atoi_uint32_base, "-1", "4294967296");
  CheckIntegerBounds(iree_string_view_atoi_int64_base, "-9223372036854775809",
                     "9223372036854775808");
  CheckIntegerBounds(iree_string_view_atoi_uint64_base, "-1",
                     "18446744073709551616");
}

TEST(StringViewTest, IntegerSyntax) {
  int32_t signed_value = 0;
  EXPECT_TRUE(iree_string_view_atoi_int32(IREE_SV("+010"), &signed_value));
  EXPECT_EQ(signed_value, 10);
  EXPECT_TRUE(
      iree_string_view_atoi_int32(IREE_SV("-0X80000000"), &signed_value));
  EXPECT_EQ(signed_value, INT32_MIN);
  int64_t wide_value = 0;
  EXPECT_TRUE(
      iree_string_view_atoi_int64(IREE_SV("-0x8000000000000000"), &wide_value));
  EXPECT_EQ(wide_value, INT64_MIN);
  uint32_t unsigned_value = 0;
  EXPECT_TRUE(iree_string_view_atoi_uint32(IREE_SV("09"), &unsigned_value));
  EXPECT_EQ(unsigned_value, 9u);
  EXPECT_TRUE(
      iree_string_view_atoi_uint32_base(IREE_SV("010"), 8, &unsigned_value));
  EXPECT_EQ(unsigned_value, 8u);
  EXPECT_TRUE(
      iree_string_view_atoi_uint32_base(IREE_SV("0xfF"), 16, &unsigned_value));
  EXPECT_EQ(unsigned_value, 255u);
  EXPECT_TRUE(
      iree_string_view_atoi_uint32_base(IREE_SV("zZ"), 36, &unsigned_value));
  EXPECT_EQ(unsigned_value, 1295u);
  for (int base : {-1, 1, 37}) {
    EXPECT_FALSE(
        iree_string_view_atoi_uint32_base(IREE_SV("0"), base, &unsigned_value));
  }
  for (const char* invalid : {"-0", "+1", "0b1", "0Xg", "0x-1", "\xFF"}) {
    EXPECT_FALSE(
        iree_string_view_atoi_uint32(IREE_SV(invalid), &unsigned_value));
  }
  EXPECT_FALSE(
      iree_string_view_atoi_uint32_base(IREE_SV("0x12"), 10, &unsigned_value));
  EXPECT_FALSE(
      iree_string_view_atoi_uint32_base(IREE_SV("109"), 8, &unsigned_value));
  EXPECT_EQ(unsigned_value, 1295u);

  std::string padded(4096, '0');
  padded += "18446744073709551615";
  uint64_t result = 0;
  EXPECT_TRUE(iree_string_view_atoi_uint64(
      iree_make_string_view(padded.data(), padded.size()), &result));
  EXPECT_EQ(result, UINT64_MAX);
}

TEST(StringViewTest, ParseHexFloat32) {
  struct TestCase {
    const char* text;
    uint32_t expected_bits;
  };
  const TestCase test_cases[] = {
      {"0x0p+0", UINT32_C(0x00000000)},
      {"-0X0P-100000", UINT32_C(0x80000000)},
      {"+0x1p0", UINT32_C(0x3F800000)},
      {"0x1.fffffep+127", UINT32_C(0x7F7FFFFF)},
      {"0x1p-126", UINT32_C(0x00800000)},
      {"0x1p-148", UINT32_C(0x00000002)},
      {"0x1p-149", UINT32_C(0x00000001)},
      {"-0x10.ff0110p-134", UINT32_C(0x80087F81)},
      // Round-to-nearest-even at an ordinary, subnormal, and overflow edge.
      {"0x1.000001p0", UINT32_C(0x3F800000)},
      {"0x1.000001000001p0", UINT32_C(0x3F800001)},
      {"0x1.000003p0", UINT32_C(0x3F800002)},
      {"0x1p-150", UINT32_C(0x00000000)},
      {"0x1.000001p-150", UINT32_C(0x00000001)},
      {"0x1.ffffffp+127", UINT32_C(0x7F800000)},
  };
  for (const TestCase& test_case : test_cases) {
    float value = -42.0f;
    EXPECT_TRUE(
        iree_string_view_atof(iree_make_cstring_view(test_case.text), &value))
        << test_case.text;
    EXPECT_EQ(test_case.expected_bits, FloatBits(value)) << test_case.text;
  }
}

TEST(StringViewTest, ParseHexFloat64) {
  struct TestCase {
    const char* text;
    uint64_t expected_bits;
  };
  const TestCase test_cases[] = {
      {"0x0p0", UINT64_C(0x0000000000000000)},
      {"-0x0p0", UINT64_C(0x8000000000000000)},
      {"0x1p0", UINT64_C(0x3FF0000000000000)},
      {"0x1.fffffffffffffp+1023", UINT64_C(0x7FEFFFFFFFFFFFFF)},
      {"0x1p-1022", UINT64_C(0x0010000000000000)},
      {"0x1p-1073", UINT64_C(0x0000000000000002)},
      {"0x1p-1074", UINT64_C(0x0000000000000001)},
      {"-0x10.ff0110p-134", UINT64_C(0xB7D0FF0110000000)},
      {"0x1.00000000000008p0", UINT64_C(0x3FF0000000000000)},
      {"0x1.0000000000000800000000001p0", UINT64_C(0x3FF0000000000001)},
      {"0x1.00000000000018p0", UINT64_C(0x3FF0000000000002)},
      {"0x1p-1075", UINT64_C(0x0000000000000000)},
      {"0x1.0000000000001p-1075", UINT64_C(0x0000000000000001)},
      {"0x1.fffffffffffff8p+1023", UINT64_C(0x7FF0000000000000)},
      // Retain sticky information beyond the 64-bit parser prefix.
      {"0x1.000000000000080000000000000000000000000000000000000000000001p0",
       UINT64_C(0x3FF0000000000001)},
  };
  for (const TestCase& test_case : test_cases) {
    double value = -42.0;
    EXPECT_TRUE(
        iree_string_view_atod(iree_make_cstring_view(test_case.text), &value))
        << test_case.text;
    EXPECT_EQ(test_case.expected_bits, DoubleBits(value)) << test_case.text;
  }
}

static void ExpectFloat32Bits(std::string_view text, uint32_t bits) {
  float value;
  ASSERT_TRUE(iree_string_view_atof(
      iree_make_string_view(text.data(), text.size()), &value))
      << text;
  EXPECT_EQ(FloatBits(value), bits) << text;
}

static void ExpectFloat64Bits(std::string_view text, uint64_t bits) {
  double value;
  ASSERT_TRUE(iree_string_view_atod(
      iree_make_string_view(text.data(), text.size()), &value))
      << text;
  EXPECT_EQ(DoubleBits(value), bits) << text;
}

TEST(StringViewTest, ParseDecimalAndSpecialSpellings) {
  for (const char* text : {"1.25", "+.125e+1", "00125.E-2", "\v1.25\f"}) {
    ExpectFloat32Bits(text, FloatBits(1.25f));
    ExpectFloat64Bits(text, DoubleBits(1.25));
  }
  ExpectFloat32Bits("-INFINITY", 0xFF800000);
  ExpectFloat64Bits("+iNf", UINT64_C(0x7FF0000000000000));
  ExpectFloat32Bits("-NaN", 0xFFC00000);
  ExpectFloat64Bits("nan()", UINT64_C(0x7FF8000000000000));
  ExpectFloat64Bits("-nAN(Tag_42)", UINT64_C(0xFFF8000000000000));
  ExpectFloat32Bits("nan(123)", 0x7FC0007B);
  ExpectFloat32Bits("nan(0173)", 0x7FC0007B);
  ExpectFloat64Bits("-nan(0x7b)", UINT64_C(0xFFF800000000007B));
  ExpectFloat32Bits("nan(0x800007)", 0x7FC00007);
  ExpectFloat64Bits("nan(18446744073709551616)", UINT64_C(0x7FFFFFFFFFFFFFFF));
  ExpectFloat32Bits("1.000000059604644775390625", 0x3F800000);
  // Going through binary64 rounds this to the exact binary32 midpoint,
  // causing a second rounding to select the wrong neighbor.
  ExpectFloat32Bits("1.0000000596046448", 0x3F800001);
  ExpectFloat32Bits("1.0000001788139343", 0x3F800001);
  ExpectFloat64Bits("9007199254740993", DoubleBits(9007199254740992.0));
  ExpectFloat64Bits("9007199254740995", DoubleBits(9007199254740996.0));
}

TEST(StringViewTest, ParseDecimalCancelsUnboundedPowers) {
  const std::string zeros(4096, '0');
  for (const std::string& text :
       {"125" + zeros + "e-4098", "0." + zeros + "125e4097",
        "1.25" + zeros + "e-" + zeros}) {
    ExpectFloat32Bits(text, FloatBits(1.25f));
    ExpectFloat64Bits(text, DoubleBits(1.25));
  }
  const std::string large(4096, '9');
  ExpectFloat32Bits("0e" + large, 0);
  ExpectFloat64Bits("-0.000e" + large, UINT64_C(0x8000000000000000));
  ExpectFloat32Bits("-1e" + large, 0xFF800000);
  ExpectFloat64Bits("1e" + large, UINT64_C(0x7FF0000000000000));
  ExpectFloat32Bits("-1e-" + large, 0x80000000);
  ExpectFloat64Bits("-1e-" + large, UINT64_C(0x8000000000000000));
}

// Construct decimal midpoint spellings independently, one digit and one
// power of two (or five for a negative exponent) at a time.
static std::string MidpointDigits(uint64_t integer, int exponent) {
  std::string digits = std::to_string(integer);
  const int factor = exponent < 0 ? 5 : 2;
  for (int i = 0; i < std::abs(exponent); ++i) {
    int carry = 0;
    for (auto digit = digits.rbegin(); digit != digits.rend(); ++digit) {
      const int product = (*digit - '0') * factor + carry;
      *digit = '0' + product % 10;
      carry = product / 10;
    }
    if (carry) {
      digits.insert(digits.begin(), '0' + carry);
    }
  }
  return digits;
}

TEST(StringViewTest, ParseDecimalMidpointsAndDistantNeighbors) {
  for (int fraction_bits : {23, 52}) {
    const int bias = fraction_bits == 23 ? 127 : 1023;
    const uint64_t normal = UINT64_C(1) << fraction_bits;
    const uint64_t one = normal * bias;
    const uint64_t infinity = normal * (2 * bias + 1);
    // Both parities, the subnormal/normal boundary, the longest midpoint,
    // a change of spacing at 1, and the finite/infinity boundary.
    for (uint64_t lower :
         std::array<uint64_t, 9>{0, 1, normal - 1, normal, 2 * normal - 1,
                                 one - 1, one, one + 1, infinity - 1}) {
      SCOPED_TRACE(lower);
      const int field = static_cast<int>(lower >> fraction_bits);
      const uint64_t mantissa = (lower % normal) + (field ? normal : 0);
      const int exponent = (field ? field : 1) - bias - fraction_bits - 1;
      const std::string digits = MidpointDigits(2 * mantissa + 1, exponent);
      const int scale = exponent < 0 ? -exponent : 0;
      const std::string suffix = "e-" + std::to_string(scale + 1024);
      auto check = [&](std::string text, uint64_t expected) {
        if (fraction_bits == 23) {
          ExpectFloat32Bits(text, static_cast<uint32_t>(expected));
          ExpectFloat32Bits("-" + text,
                            static_cast<uint32_t>(expected) | 0x80000000);
        } else {
          ExpectFloat64Bits(text, expected);
          ExpectFloat64Bits("-" + text,
                            expected | UINT64_C(0x8000000000000000));
        }
      };
      check(digits + std::string(1024, '0') + suffix, lower + (lower & 1));
      check(digits + std::string(1023, '0') + "1" + suffix, lower + 1);
      std::string previous = digits;
      ASSERT_NE(previous.back(), '0');
      --previous.back();
      check(previous + std::string(1024, '9') + suffix, lower);
    }
  }
}

TEST(StringViewTest, ParseDecimalRoundTripsEveryExponent) {
  // Nine and seventeen significant digits uniquely identify binary32 and
  // binary64, respectively. Use an independent formatter to vary the decimal
  // powers and test that the original bits survive.
  char text[32];
  for (uint32_t field = 0; field < 255; ++field) {
    const uint32_t bits = (field << 23) | 0x562C1B;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    std::snprintf(text, sizeof(text), "%.8e", static_cast<double>(value));
    ExpectFloat32Bits(text, bits);
  }
  for (uint64_t field = 0; field < 2047; ++field) {
    const uint64_t bits = (field << 52) | UINT64_C(0x34C567890ABCD);
    double value;
    std::memcpy(&value, &bits, sizeof(value));
    std::snprintf(text, sizeof(text), "%.16e", value);
    ExpectFloat64Bits(text, bits);
  }
}

TEST(StringViewTest, ParseFloatInRangeChecksRoundedMagnitude) {
  auto check = [](const char* text, bool fits_f32, bool fits_f64) {
    SCOPED_TRACE(text);
    const iree_string_view_t input = iree_make_cstring_view(text);
    float f32, checked_f32 = 42.0f;
    double f64, checked_f64 = 42.0;
    ASSERT_TRUE(iree_string_view_atof(input, &f32));
    ASSERT_TRUE(iree_string_view_atod(input, &f64));
    EXPECT_EQ(iree_string_view_atof_in_range(input, &checked_f32), fits_f32);
    EXPECT_EQ(iree_string_view_atod_in_range(input, &checked_f64), fits_f64);
    EXPECT_EQ(FloatBits(checked_f32), FloatBits(fits_f32 ? f32 : 42.0f));
    EXPECT_EQ(DoubleBits(checked_f64), DoubleBits(fits_f64 ? f64 : 42.0));
  };
  // Explicit zero and nonfinite values have no rounding range error.
  for (const char* text : {"-0e9999", "-0x0p-9999", " \t+inf\n", "-nan(42)",
                           "1.4e-45", "0x1.000001p-150", "0x1.fffffeffp127"}) {
    check(text, /*fits_f32=*/true, /*fits_f64=*/true);
  }
  // The same literal can be out of range at only the narrower width.
  for (const char* text :
       {"-1e39", "1e-46", "-0x1p-150", "0x1.ffffffp127", "-5e-324",
        "0x1.0000000000001p-1075", "0x1.fffffffffffff7p1023"}) {
    check(text, /*fits_f32=*/false, /*fits_f64=*/true);
  }
  for (const char* text :
       {"1e309", "-1e-324", "0x1p-1075", "-0x1.fffffffffffff8p1023"}) {
    check(text, /*fits_f32=*/false, /*fits_f64=*/false);
  }
}

TEST(StringViewTest, ParseFloatRequiresCompleteValidSpelling) {
  const char* invalid_values[] = {
      "0x",    "0xp0",   "0x.p0",      "0x1",     "0x1.",     "0x1p", "0x1p+",
      "0x1p-", "0x1p0x", "1.25suffix", "--1.0",   "   ",      "+",    "-",
      ".",     ".e1",    "1e",         "99.9.9",  "1e999+",   "0,7",  "inf.",
      "infin", "nan(",   "nan(a-b)",   "nan(1)2", "nan(a b)",
  };
  auto expect_invalid = [](iree_string_view_t text) {
    float f32 = 42;
    double f64 = 42;
    EXPECT_FALSE(iree_string_view_atof(text, &f32));
    EXPECT_FALSE(iree_string_view_atod(text, &f64));
    EXPECT_EQ(f32, 42);
    EXPECT_EQ(f64, 42);
    EXPECT_FALSE(iree_string_view_atof_in_range(text, &f32));
    EXPECT_FALSE(iree_string_view_atod_in_range(text, &f64));
    EXPECT_EQ(f32, 42);
    EXPECT_EQ(f64, 42);
  };
  const std::string enormous = "0e-" + std::string(1000, '9') + "x";
  expect_invalid(iree_make_string_view("1\0.0", 4));
  expect_invalid(iree_make_string_view(nullptr, 1));
  expect_invalid(iree_make_cstring_view(enormous.c_str()));
  for (const char* text : invalid_values) {
    SCOPED_TRACE(text);
    expect_invalid(iree_make_cstring_view(text));
  }
}

TEST(StringViewTest, ParseFloatTrimsWhitespace) {
  float f32 = 0.0f;
  double f64 = 0.0;
  EXPECT_TRUE(iree_string_view_atof(IREE_SV(" \t0x1.8p+2\n"), &f32));
  EXPECT_EQ(6.0f, f32);
  EXPECT_TRUE(iree_string_view_atod(IREE_SV(" \t-1.25e+2\n"), &f64));
  EXPECT_EQ(-125.0, f64);
}

TEST(StringViewTest, MatchPattern) {
  auto match = [](const char* value, const char* pattern) -> bool {
    return iree_string_view_match_pattern(iree_make_cstring_view(value),
                                          iree_make_cstring_view(pattern));
  };

  // Empty patterns and values.
  EXPECT_TRUE(match("", ""));
  EXPECT_FALSE(match("a", ""));
  EXPECT_FALSE(match("", "a"));

  // Exact matches.
  EXPECT_TRUE(match("abc", "abc"));
  EXPECT_FALSE(match("abc", "and"));
  EXPECT_FALSE(match("abc", "ab"));
  EXPECT_FALSE(match("ab", "abc"));

  // Single character wildcard (?).
  EXPECT_TRUE(match("a", "?"));
  EXPECT_TRUE(match("abc", "a?c"));
  EXPECT_TRUE(match("abc", "???"));
  EXPECT_FALSE(match("ab", "???"));
  EXPECT_FALSE(match("abcd", "???"));

  // Multi-character wildcard (*).
  EXPECT_TRUE(match("", "*"));
  EXPECT_TRUE(match("a", "*"));
  EXPECT_TRUE(match("abc", "*"));
  EXPECT_TRUE(match("abc", "a*"));
  EXPECT_TRUE(match("abc", "*c"));
  EXPECT_TRUE(match("abc", "a*c"));
  EXPECT_TRUE(match("abxyzc", "a*c"));
  EXPECT_FALSE(match("abc", "a*d"));

  // Combined wildcards.
  EXPECT_TRUE(match("abc", "?*"));
  EXPECT_TRUE(match("abc", "*?"));
  EXPECT_TRUE(match("abc", "?*?"));
  EXPECT_TRUE(match("abcdef", "a?c*f"));

  // Consecutive stars share the same match semantics as one star.
  EXPECT_TRUE(match("abc", "**"));
  EXPECT_TRUE(match("abc", "***"));
  EXPECT_TRUE(match("abc", "a**c"));
  EXPECT_TRUE(match("abc", "**c"));
  EXPECT_TRUE(match("abc", "a**"));
  EXPECT_TRUE(match("*ba", "*a"));

  // Repeated stars do not multiply suffix retries.
  EXPECT_FALSE(match("aaaaaaaaaaaaaaaaaaaab", "**************c"));
  EXPECT_TRUE(match("aaaaaaaaaaaaaaaaaaaab", "**************b"));

  // ?* means "1 or more chars", ?*?* means "2 or more chars", etc.
  EXPECT_TRUE(match("ab", "?*"));
  EXPECT_TRUE(match("abc", "?*?"));
  EXPECT_TRUE(match("abc", "?*?*"));
  EXPECT_TRUE(match("abcd", "?*?*"));
  EXPECT_FALSE(match("a", "?*?*"));  // Need at least 2 chars.

  // Alternating patterns retry both matching and non-matching suffixes.
  EXPECT_FALSE(match("aaaaaaaaaaaaaaaaaaaab", "?*?*?*?*?*?*?*c"));
  EXPECT_TRUE(match("aaaaaaaaaaaaaaaaaaaab", "?*?*?*?*?*?*?*b"));
  EXPECT_FALSE(match("aaaaaaaaaaaaaaaaaaaab", "*?*?*?*?*?*?*?c"));
  EXPECT_TRUE(match("aaaaaaaaaaaaaaaaaaaab", "*?*?*?*?*?*?*?b"));

  // Separated stars retry the remaining suffix without recursive
  // combinatorial backtracking.
  EXPECT_TRUE(match("aaaaaaaaaaaaaaaaab", "*a*a*a*a*a*a*a*a*b"));
  EXPECT_FALSE(match("aaaaaaaaaaaaaaaaac", "*a*a*a*a*a*a*a*a*b"));

  // Wildcard count does not change matching semantics.
  EXPECT_TRUE(match("abcdefghijklmnop", "????????????????"));  // 16 - ok
  EXPECT_TRUE(match("abcdefghijklmnopq", "?????????????????"));
  EXPECT_FALSE(match("abcdefghijklmnop", "?????????????????"));
  EXPECT_TRUE(match("abcdefghijklmnopq", "*****************"));
  EXPECT_TRUE(match("abcdefghijklmnopq", "?*?*?*?*?*?*?*?*?*?*?*?*?*?*?*?*"));
}

}  // namespace
