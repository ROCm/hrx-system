// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string>

#include "iree/base/internal/json.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

#define EXPECT_SV_EQ(actual, expected) \
  EXPECT_TRUE(iree_string_view_equal(actual, expected))

//===----------------------------------------------------------------------===//
// Consume String Tests
//===----------------------------------------------------------------------===//

TEST(JsonConsumeStringTest, Simple) {
  iree_string_view_t str = IREE_SV("\"hello\"");
  iree_string_view_t value;
  IREE_ASSERT_OK(iree_json_consume_string(&str, &value));
  EXPECT_SV_EQ(value, IREE_SV("hello"));
  EXPECT_EQ(str.size, 0);
}

TEST(JsonConsumeStringTest, Empty) {
  iree_string_view_t str = IREE_SV("\"\"");
  iree_string_view_t value;
  IREE_ASSERT_OK(iree_json_consume_string(&str, &value));
  EXPECT_SV_EQ(value, IREE_SV(""));
  EXPECT_EQ(str.size, 0);
}

TEST(JsonConsumeStringTest, WithEscapes) {
  iree_string_view_t str = IREE_SV("\"hello\\nworld\"");
  iree_string_view_t value;
  IREE_ASSERT_OK(iree_json_consume_string(&str, &value));
  EXPECT_SV_EQ(value, IREE_SV("hello\\nworld"));  // Raw, not unescaped.
}

TEST(JsonConsumeStringTest, WithAllEscapes) {
  iree_string_view_t str = IREE_SV(R"("\"\\\/\b\f\n\r\t")");
  iree_string_view_t value;
  IREE_ASSERT_OK(iree_json_consume_string(&str, &value));
  EXPECT_SV_EQ(value, IREE_SV(R"(\"\\\/\b\f\n\r\t)"));
}

TEST(JsonConsumeStringTest, WithUnicodeEscape) {
  iree_string_view_t str = IREE_SV("\"\\u0041\"");
  iree_string_view_t value;
  IREE_ASSERT_OK(iree_json_consume_string(&str, &value));
  EXPECT_SV_EQ(value, IREE_SV("\\u0041"));  // Raw.
}

TEST(JsonConsumeStringTest, Unterminated) {
  iree_string_view_t str = IREE_SV("\"hello");
  iree_string_view_t value;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_json_consume_string(&str, &value));
}

TEST(JsonConsumeStringTest, MissingPrefix) {
  iree_string_view_t str = IREE_SV("hello\"");
  iree_string_view_t value;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_json_consume_string(&str, &value));
}

TEST(JsonConsumeStringTest, ControlCharacter) {
  // Control characters (0x00-0x1F) must be escaped per RFC 8259.
  iree_string_view_t str = IREE_SV("\"hello\tworld\"");  // Tab is 0x09.
  iree_string_view_t value;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_json_consume_string(&str, &value));
}

TEST(JsonConsumeStringTest, ControlCharacterNewline) {
  // Unescaped newline is invalid.
  iree_string_view_t str = IREE_SV("\"hello\nworld\"");
  iree_string_view_t value;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_json_consume_string(&str, &value));
}

TEST(JsonConsumeStringTest, InvalidHexDigitInUnicode) {
  // \uNNNN requires valid hex digits.
  iree_string_view_t str = IREE_SV("\"\\u00GX\"");
  iree_string_view_t value;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_json_consume_string(&str, &value));
}

TEST(JsonConsumeStringTest, TrailingContent) {
  iree_string_view_t str = IREE_SV("\"hello\", more");
  iree_string_view_t value;
  IREE_ASSERT_OK(iree_json_consume_string(&str, &value));
  EXPECT_SV_EQ(value, IREE_SV("hello"));
  EXPECT_SV_EQ(str, IREE_SV(", more"));
}

TEST(JsonConsumeStringTest, EscapesAndQuotesAcrossPlainRuns) {
  // Move each escape and the closing quote across block boundaries. Raw high
  // bytes belong to the caller's UTF-8 check and cannot terminate a string.
  for (size_t length = 0; length < 64; ++length) {
    SCOPED_TRACE(length);
    const std::string raw =
        std::string(length, 'a') + R"(\"\\\u0000)" + std::string(32, '\xFF');
    const std::string text = "\"" + raw + R"(", "another string")";
    auto cursor = iree_make_string_view(text.data(), text.size());
    iree_string_view_t value;
    IREE_ASSERT_OK(iree_json_consume_string(&cursor, &value));
    EXPECT_EQ(value.data, text.data() + 1);
    EXPECT_EQ(value.size, raw.size());
    EXPECT_SV_EQ(cursor, IREE_SV(R"(, "another string")"));
  }
}

TEST(JsonConsumeStringTest, InvalidSyntaxAfterPlainRuns) {
  for (int byte = 0; byte < 0x20; ++byte) {
    SCOPED_TRACE(byte);
    const std::string prefix = "\"" + std::string(32 + byte, 'a');
    const std::string suffix = std::string(32, 'b') + "\"";
    for (const auto& text : {
             prefix + static_cast<char>(byte) + suffix,
             prefix + R"(\u00x1)" + suffix,
             prefix + "\\\xFF" + suffix,
             prefix + "\\",
             prefix + R"(\u001)",
             prefix,
         }) {
      auto cursor = iree_make_string_view(text.data(), text.size());
      iree_string_view_t value;
      IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                            iree_json_consume_string(&cursor, &value));
      EXPECT_EQ(cursor.data, text.data());
      EXPECT_EQ(cursor.size, text.size());
      EXPECT_EQ(value.size, 0u);
    }
  }
}

//===----------------------------------------------------------------------===//
// Unescape String Tests
//===----------------------------------------------------------------------===//

TEST(JsonUnescapeStringTest, NoEscapes) {
  char buf[64];
  iree_host_size_t len;
  IREE_ASSERT_OK(
      iree_json_unescape_string(IREE_SV("hello"), sizeof(buf), buf, &len));
  EXPECT_EQ(len, 5);
  EXPECT_EQ(std::string(buf, len), "hello");
}

TEST(JsonUnescapeStringTest, Empty) {
  char buf[64];
  iree_host_size_t len;
  IREE_ASSERT_OK(
      iree_json_unescape_string(IREE_SV(""), sizeof(buf), buf, &len));
  EXPECT_EQ(len, 0);
}

TEST(JsonUnescapeStringTest, SimpleEscapes) {
  char buf[64];
  iree_host_size_t len;
  IREE_ASSERT_OK(
      iree_json_unescape_string(IREE_SV("\\n\\t\\r"), sizeof(buf), buf, &len));
  EXPECT_EQ(len, 3);
  EXPECT_EQ(buf[0], '\n');
  EXPECT_EQ(buf[1], '\t');
  EXPECT_EQ(buf[2], '\r');
}

TEST(JsonUnescapeStringTest, AllSimpleEscapes) {
  char buf[64];
  iree_host_size_t len;
  IREE_ASSERT_OK(iree_json_unescape_string(
      IREE_SV("\\\"\\\\\\b\\f\\n\\r\\t\\/"), sizeof(buf), buf, &len));
  EXPECT_EQ(len, 8);
  EXPECT_EQ(buf[0], '"');
  EXPECT_EQ(buf[1], '\\');
  EXPECT_EQ(buf[2], '\b');
  EXPECT_EQ(buf[3], '\f');
  EXPECT_EQ(buf[4], '\n');
  EXPECT_EQ(buf[5], '\r');
  EXPECT_EQ(buf[6], '\t');
  EXPECT_EQ(buf[7], '/');
}

TEST(JsonUnescapeStringTest, UnicodeBasic) {
  char buf[64];
  iree_host_size_t len;
  // \u0041 = 'A' (ASCII 65)
  IREE_ASSERT_OK(
      iree_json_unescape_string(IREE_SV("\\u0041"), sizeof(buf), buf, &len));
  EXPECT_EQ(len, 1);
  EXPECT_EQ(buf[0], 'A');
}

TEST(JsonUnescapeStringTest, UnicodeTwoByte) {
  char buf[64];
  iree_host_size_t len;
  // \u00E9 = 'é' (U+00E9) -> UTF-8: 0xC3 0xA9
  IREE_ASSERT_OK(
      iree_json_unescape_string(IREE_SV("\\u00E9"), sizeof(buf), buf, &len));
  EXPECT_EQ(len, 2);
  EXPECT_EQ((unsigned char)buf[0], 0xC3);
  EXPECT_EQ((unsigned char)buf[1], 0xA9);
}

TEST(JsonUnescapeStringTest, UnicodeThreeByte) {
  char buf[64];
  iree_host_size_t len;
  // \u4E2D = '中' (U+4E2D) -> UTF-8: 0xE4 0xB8 0xAD
  IREE_ASSERT_OK(
      iree_json_unescape_string(IREE_SV("\\u4E2D"), sizeof(buf), buf, &len));
  EXPECT_EQ(len, 3);
  EXPECT_EQ((unsigned char)buf[0], 0xE4);
  EXPECT_EQ((unsigned char)buf[1], 0xB8);
  EXPECT_EQ((unsigned char)buf[2], 0xAD);
}

TEST(JsonUnescapeStringTest, UnicodeSurrogate) {
  char buf[64];
  iree_host_size_t len;
  // \uD83D\uDE00 = 😀 (U+1F600) -> UTF-8: 0xF0 0x9F 0x98 0x80
  IREE_ASSERT_OK(iree_json_unescape_string(IREE_SV("\\uD83D\\uDE00"),
                                           sizeof(buf), buf, &len));
  EXPECT_EQ(len, 4);
  EXPECT_EQ((unsigned char)buf[0], 0xF0);
  EXPECT_EQ((unsigned char)buf[1], 0x9F);
  EXPECT_EQ((unsigned char)buf[2], 0x98);
  EXPECT_EQ((unsigned char)buf[3], 0x80);
}

TEST(JsonUnescapeStringTest, MixedContent) {
  char buf[64];
  iree_host_size_t len;
  IREE_ASSERT_OK(iree_json_unescape_string(IREE_SV("hello\\nworld"),
                                           sizeof(buf), buf, &len));
  EXPECT_EQ(len, 11);
  EXPECT_EQ(std::string(buf, len), "hello\nworld");
}

TEST(JsonUnescapeStringTest, BufferTooSmall) {
  char buf[4];
  iree_host_size_t len;
  iree_status_t status =
      iree_json_unescape_string(IREE_SV("hello"), sizeof(buf), buf, &len);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
  EXPECT_EQ(len, 5);  // Required size.
}

TEST(JsonUnescapeStringTest, LengthOnly) {
  iree_host_size_t len;
  IREE_ASSERT_OK(
      iree_json_unescape_string(IREE_SV("hello\\nworld"), 0, NULL, &len));
  EXPECT_EQ(len, 11);
}

TEST(JsonUnescapeStringTest, EscapedNulNeedsOneByte) {
  char byte = 'x';
  iree_host_size_t length;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_json_unescape_string(IREE_SV(R"(\u0000)"), 0, &byte, &length));
  EXPECT_EQ(length, 1u);
  EXPECT_EQ(byte, 'x');
  IREE_ASSERT_OK(
      iree_json_unescape_string(IREE_SV(R"(\u0000)"), 1, &byte, &length));
  EXPECT_EQ(length, 1u);
  EXPECT_EQ(byte, '\0');
}

TEST(JsonUnescapeStringTest, InvalidEscape) {
  for (char escape : {'x', '\0', '\xFF'}) {
    const char input[] = {'\\', escape};
    iree_host_size_t length;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_json_unescape_string(iree_make_string_view(input, sizeof(input)),
                                  0, nullptr, &length));
  }
}

TEST(JsonUnescapeStringTest, TruncatedUnicode) {
  char buf[64];
  iree_host_size_t len;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_json_unescape_string(IREE_SV("\\u00"), sizeof(buf), buf, &len));
}

TEST(JsonUnescapeStringTest, LoneSurrogate) {
  char buf[64];
  iree_host_size_t len;
  // High surrogate without low surrogate.
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_json_unescape_string(IREE_SV("\\uD83D"), sizeof(buf), buf, &len));
}

TEST(JsonUnescapeStringTest, InvalidHexDigit) {
  char buf[64];
  iree_host_size_t len;
  // 'G' is not a valid hex digit.
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_json_unescape_string(IREE_SV("\\u00GX"), sizeof(buf), buf, &len));
}

//===----------------------------------------------------------------------===//
// String Lookup Tests
//===----------------------------------------------------------------------===//

TEST(JsonLookupStringTest, SimpleString) {
  char buffer[32];
  iree_host_size_t length = 0;
  IREE_ASSERT_OK(iree_json_lookup_string(
      IREE_SV("{\"key\": \"hello\"}"), IREE_SV("key"),
      iree_make_mutable_string_view(buffer, sizeof(buffer)), &length));
  EXPECT_EQ(length, 5);
  EXPECT_EQ(std::string(buffer, length), "hello");
}

TEST(JsonLookupStringTest, StringWithEscapes) {
  char buffer[32];
  iree_host_size_t length = 0;
  IREE_ASSERT_OK(iree_json_lookup_string(
      IREE_SV("{\"key\": \"hello\\nworld\"}"), IREE_SV("key"),
      iree_make_mutable_string_view(buffer, sizeof(buffer)), &length));
  EXPECT_EQ(length, 11);
  EXPECT_EQ(std::string(buffer, length), "hello\nworld");
}

TEST(JsonLookupStringTest, NullValueReturnsError) {
  char buffer[32];
  iree_host_size_t length = 0;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_json_lookup_string(
          IREE_SV("{\"key\": null}"), IREE_SV("key"),
          iree_make_mutable_string_view(buffer, sizeof(buffer)), &length));
}

TEST(JsonLookupStringTest, MissingKeyReturnsError) {
  char buffer[32];
  iree_host_size_t length = 0;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      iree_json_lookup_string(
          IREE_SV("{\"other\": \"value\"}"), IREE_SV("key"),
          iree_make_mutable_string_view(buffer, sizeof(buffer)), &length));
}

TEST(JsonLookupStringTest, BufferTooSmall) {
  char buffer[3];
  iree_host_size_t length = 0;
  iree_status_t status = iree_json_lookup_string(
      IREE_SV("{\"key\": \"hello\"}"), IREE_SV("key"),
      iree_make_mutable_string_view(buffer, sizeof(buffer)), &length);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
  EXPECT_EQ(length, 5);
}

TEST(JsonLookupStringTest, EmptyString) {
  char buffer[32];
  iree_host_size_t length = 0;
  IREE_ASSERT_OK(iree_json_lookup_string(
      IREE_SV("{\"key\": \"\"}"), IREE_SV("key"),
      iree_make_mutable_string_view(buffer, sizeof(buffer)), &length));
  EXPECT_EQ(length, 0);
}

TEST(JsonTryLookupStringTest, SimpleString) {
  char buffer[32];
  iree_host_size_t length = 0;
  IREE_ASSERT_OK(iree_json_try_lookup_string(
      IREE_SV("{\"key\": \"hello\"}"), IREE_SV("key"), iree_string_view_empty(),
      iree_make_mutable_string_view(buffer, sizeof(buffer)), &length));
  EXPECT_EQ(length, 5);
  EXPECT_EQ(std::string(buffer, length), "hello");
}

TEST(JsonTryLookupStringTest, StringWithEscapes) {
  char buffer[32];
  iree_host_size_t length = 0;
  IREE_ASSERT_OK(iree_json_try_lookup_string(
      IREE_SV("{\"key\": \"hello\\nworld\"}"), IREE_SV("key"),
      iree_string_view_empty(),
      iree_make_mutable_string_view(buffer, sizeof(buffer)), &length));
  EXPECT_EQ(length, 11);
  EXPECT_EQ(std::string(buffer, length), "hello\nworld");
}

TEST(JsonTryLookupStringTest, NullValueUsesDefault) {
  char buffer[32];
  iree_host_size_t length = 0;
  IREE_ASSERT_OK(iree_json_try_lookup_string(
      IREE_SV("{\"key\": null}"), IREE_SV("key"), IREE_SV("default"),
      iree_make_mutable_string_view(buffer, sizeof(buffer)), &length));
  EXPECT_EQ(length, 7);
  EXPECT_EQ(std::string(buffer, length), "default");
}

TEST(JsonTryLookupStringTest, MissingKeyUsesDefault) {
  char buffer[32];
  iree_host_size_t length = 0;
  IREE_ASSERT_OK(iree_json_try_lookup_string(
      IREE_SV("{\"other\": \"value\"}"), IREE_SV("key"), IREE_SV("default"),
      iree_make_mutable_string_view(buffer, sizeof(buffer)), &length));
  EXPECT_EQ(length, 7);
  EXPECT_EQ(std::string(buffer, length), "default");
}

TEST(JsonTryLookupStringTest, EmptyObjectUsesDefault) {
  char buffer[32];
  iree_host_size_t length = 0;
  IREE_ASSERT_OK(iree_json_try_lookup_string(
      IREE_SV("{}"), IREE_SV("key"), IREE_SV("default"),
      iree_make_mutable_string_view(buffer, sizeof(buffer)), &length));
  EXPECT_EQ(length, 7);
  EXPECT_EQ(std::string(buffer, length), "default");
}

TEST(JsonTryLookupStringTest, StringLiteralNullIsNotJsonNull) {
  // String "null" is different from JSON null.
  char buffer[32];
  iree_host_size_t length = 0;
  IREE_ASSERT_OK(iree_json_try_lookup_string(
      IREE_SV("{\"key\": \"null\"}"), IREE_SV("key"), IREE_SV("default"),
      iree_make_mutable_string_view(buffer, sizeof(buffer)), &length));
  // Should get the string "null", not the default.
  EXPECT_EQ(length, 4);
  EXPECT_EQ(std::string(buffer, length), "null");
}

TEST(JsonTryLookupStringTest, EmptyString) {
  char buffer[32];
  iree_host_size_t length = 0;
  IREE_ASSERT_OK(iree_json_try_lookup_string(
      IREE_SV("{\"key\": \"\"}"), IREE_SV("key"), IREE_SV("default"),
      iree_make_mutable_string_view(buffer, sizeof(buffer)), &length));
  EXPECT_EQ(length, 0);
}

TEST(JsonTryLookupStringTest, NumberValueReturnsError) {
  char buffer[32];
  iree_host_size_t length = 0;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_json_try_lookup_string(
          IREE_SV("{\"key\": 123}"), IREE_SV("key"), iree_string_view_empty(),
          iree_make_mutable_string_view(buffer, sizeof(buffer)), &length));
}

TEST(JsonTryLookupStringTest, BufferTooSmall) {
  char buffer[3];
  iree_host_size_t length = 0;
  iree_status_t status = iree_json_try_lookup_string(
      IREE_SV("{\"key\": \"hello\"}"), IREE_SV("key"), iree_string_view_empty(),
      iree_make_mutable_string_view(buffer, sizeof(buffer)), &length);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
  // Length should still indicate required size.
  EXPECT_EQ(length, 5);
}

}  // namespace
