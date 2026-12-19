// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/internal/unicode.h"

#include <string>
#include <vector>

#include "iree/testing/gtest.h"

namespace {

//===----------------------------------------------------------------------===//
// UTF-8 Codec Tests
//===----------------------------------------------------------------------===//

TEST(UnicodeUtf8Test, DecodeAscii) {
  iree_string_view_t text = iree_make_cstring_view("Hello");
  iree_host_size_t position = 0;

  EXPECT_EQ(iree_unicode_utf8_decode(text, &position), 'H');
  EXPECT_EQ(position, 1u);
  EXPECT_EQ(iree_unicode_utf8_decode(text, &position), 'e');
  EXPECT_EQ(position, 2u);
  EXPECT_EQ(iree_unicode_utf8_decode(text, &position), 'l');
  EXPECT_EQ(position, 3u);
  EXPECT_EQ(iree_unicode_utf8_decode(text, &position), 'l');
  EXPECT_EQ(position, 4u);
  EXPECT_EQ(iree_unicode_utf8_decode(text, &position), 'o');
  EXPECT_EQ(position, 5u);
}

TEST(UnicodeUtf8Test, DecodeTwoByteSequence) {
  // "é" is U+00E9, encoded as 0xC3 0xA9
  const char data[] = "\xC3\xA9";
  iree_string_view_t text = iree_make_string_view(data, 2);
  iree_host_size_t position = 0;

  EXPECT_EQ(iree_unicode_utf8_decode(text, &position), 0x00E9u);
  EXPECT_EQ(position, 2u);
}

TEST(UnicodeUtf8Test, DecodeThreeByteSequence) {
  // "中" is U+4E2D, encoded as 0xE4 0xB8 0xAD
  const char data[] = "\xE4\xB8\xAD";
  iree_string_view_t text = iree_make_string_view(data, 3);
  iree_host_size_t position = 0;

  EXPECT_EQ(iree_unicode_utf8_decode(text, &position), 0x4E2Du);
  EXPECT_EQ(position, 3u);
}

TEST(UnicodeUtf8Test, DecodeFourByteSequence) {
  // U+1F600 (grinning face emoji), encoded as 0xF0 0x9F 0x98 0x80
  const char data[] = "\xF0\x9F\x98\x80";
  iree_string_view_t text = iree_make_string_view(data, 4);
  iree_host_size_t position = 0;

  EXPECT_EQ(iree_unicode_utf8_decode(text, &position), 0x1F600u);
  EXPECT_EQ(position, 4u);
}

TEST(UnicodeUtf8Test, DecodeInvalidSequence) {
  // Invalid continuation byte.
  const char data[] = "\xC3\x00";
  iree_string_view_t text = iree_make_string_view(data, 2);
  iree_host_size_t position = 0;

  // Should return replacement character and advance by 1.
  EXPECT_EQ(iree_unicode_utf8_decode(text, &position),
            IREE_UNICODE_REPLACEMENT_CHAR);
  EXPECT_EQ(position, 1u);
}

TEST(UnicodeUtf8Test, DecodeOverlongSequence) {
  // Overlong encoding of ASCII 'A' (0x41) as 2 bytes: 0xC1 0x81
  const char data[] = "\xC1\x81";
  iree_string_view_t text = iree_make_string_view(data, 2);
  iree_host_size_t position = 0;

  EXPECT_EQ(iree_unicode_utf8_decode(text, &position),
            IREE_UNICODE_REPLACEMENT_CHAR);
}

TEST(UnicodeUtf8Test, DecodeSurrogateHalf) {
  // U+D800 (surrogate) encoded as 0xED 0xA0 0x80 - invalid in UTF-8.
  const char data[] = "\xED\xA0\x80";
  iree_string_view_t text = iree_make_string_view(data, 3);
  iree_host_size_t position = 0;

  EXPECT_EQ(iree_unicode_utf8_decode(text, &position),
            IREE_UNICODE_REPLACEMENT_CHAR);
}

TEST(UnicodeUtf8Test, DecodeSingleScalarFromBoundedPrefix) {
  const uint8_t input[] = {0xEF, 0xBF, 0xBD, 'x'};
  uint32_t codepoint;
  EXPECT_EQ(iree_unicode_utf8_decode_sequence(input, 4, &codepoint), 3u);
  EXPECT_EQ(codepoint, 0xFFFDu);
  EXPECT_FALSE(iree_unicode_utf8_is_valid_sequence(input, 4));
  EXPECT_EQ(iree_unicode_utf8_decode_sequence(input, 2, &codepoint), 0u);
  EXPECT_EQ(codepoint, IREE_UNICODE_REPLACEMENT_CHAR);
  EXPECT_EQ(iree_unicode_utf8_decode_sequence(nullptr, 0, &codepoint), 0u);
}

TEST(UnicodeUtf8Test, MalformedByteLeavesNextScalarIntact) {
  const auto input = iree_make_cstring_view("\xF0\x90\xC2\x85");
  iree_host_size_t position = 0;
  EXPECT_EQ(iree_unicode_utf8_decode(input, &position), 0xFFFDu);
  EXPECT_EQ(position, 1u);
  EXPECT_EQ(iree_unicode_utf8_decode(input, &position), 0xFFFDu);
  EXPECT_EQ(position, 2u);
  EXPECT_EQ(iree_unicode_utf8_decode(input, &position), 0x85u);
  EXPECT_EQ(position, input.size);
}

TEST(UnicodeUtf8Test, EncodeAscii) {
  char buffer[4];
  EXPECT_EQ(iree_unicode_utf8_encode('A', buffer), 1);
  EXPECT_EQ(buffer[0], 'A');
}

TEST(UnicodeUtf8Test, EncodeTwoByteSequence) {
  char buffer[4];
  EXPECT_EQ(iree_unicode_utf8_encode(0x00E9, buffer), 2);
  EXPECT_EQ((uint8_t)buffer[0], 0xC3);
  EXPECT_EQ((uint8_t)buffer[1], 0xA9);
}

TEST(UnicodeUtf8Test, EncodeThreeByteSequence) {
  char buffer[4];
  EXPECT_EQ(iree_unicode_utf8_encode(0x4E2D, buffer), 3);
  EXPECT_EQ((uint8_t)buffer[0], 0xE4);
  EXPECT_EQ((uint8_t)buffer[1], 0xB8);
  EXPECT_EQ((uint8_t)buffer[2], 0xAD);
}

TEST(UnicodeUtf8Test, EncodeFourByteSequence) {
  char buffer[4];
  EXPECT_EQ(iree_unicode_utf8_encode(0x1F600, buffer), 4);
  EXPECT_EQ((uint8_t)buffer[0], 0xF0);
  EXPECT_EQ((uint8_t)buffer[1], 0x9F);
  EXPECT_EQ((uint8_t)buffer[2], 0x98);
  EXPECT_EQ((uint8_t)buffer[3], 0x80);
}

TEST(UnicodeUtf8Test, EncodeInvalidCodepoint) {
  char buffer[4];
  // Beyond max codepoint.
  EXPECT_EQ(iree_unicode_utf8_encode(0x110000, buffer), 0);
  // Surrogate half.
  EXPECT_EQ(iree_unicode_utf8_encode(0xD800, buffer), 0);
}

TEST(UnicodeUtf8Test, RoundTrip) {
  std::vector<uint32_t> codepoints = {'A', 0x00E9, 0x4E2D, 0x1F600};
  for (uint32_t codepoint : codepoints) {
    char buffer[4];
    int length = iree_unicode_utf8_encode(codepoint, buffer);
    ASSERT_GT(length, 0);

    iree_string_view_t text = iree_make_string_view(buffer, length);
    iree_host_size_t position = 0;
    EXPECT_EQ(iree_unicode_utf8_decode(text, &position), codepoint);
    EXPECT_EQ(position, (iree_host_size_t)length);
  }
}

TEST(UnicodeUtf8Test, CodepointCount) {
  // ASCII only.
  EXPECT_EQ(iree_unicode_utf8_codepoint_count(iree_make_cstring_view("Hello")),
            5u);

  // Mixed: "Héllo中" - H, é (2 bytes), l, l, o, 中 (3 bytes)
  const char mixed[] = "H\xC3\xA9llo\xE4\xB8\xAD";
  EXPECT_EQ(iree_unicode_utf8_codepoint_count(
                iree_make_string_view(mixed, sizeof(mixed) - 1)),
            6u);
}

TEST(UnicodeUtf8Test, Validate) {
  EXPECT_TRUE(iree_unicode_utf8_validate(iree_make_cstring_view("Hello")));
  EXPECT_TRUE(iree_unicode_utf8_validate(iree_make_cstring_view("")));

  // Valid UTF-8 with multi-byte sequences.
  const char valid[] = "\xC3\xA9\xE4\xB8\xAD\xF0\x9F\x98\x80";
  EXPECT_TRUE(iree_unicode_utf8_validate(
      iree_make_string_view(valid, sizeof(valid) - 1)));

  // Invalid: truncated sequence.
  const char invalid[] = "\xC3";
  EXPECT_FALSE(iree_unicode_utf8_validate(
      iree_make_string_view(invalid, sizeof(invalid) - 1)));
}

TEST(UnicodeUtf8Test, ValidateMultibyteSequencesWithinAsciiRuns) {
  // Exercise every byte of a mixed word and both sides of a block boundary.
  for (size_t offset : {0, 1, 7, 8, 9, 63, 64, 65, 66, 67, 68, 69, 70, 71, 127,
                        128, 129, 191}) {
    SCOPED_TRACE(offset);
    const std::string prefix(offset, '\0');
    const std::string suffix(64, '\x7F');
    for (const char* sequence :
         {"\xC2\x80", "\xE4\xB8\xAD", "\xEF\xBF\xBD", "\xF4\x8F\xBF\xBF"}) {
      const std::string text = prefix + sequence + suffix;
      const size_t end = text.size() - suffix.size();
      EXPECT_EQ(iree_unicode_ascii_prefix_length(text.data(), text.size()),
                offset);
      EXPECT_TRUE(iree_unicode_utf8_validate(
          iree_make_string_view(text.data(), text.size())));
      EXPECT_TRUE(
          iree_unicode_utf8_validate(iree_make_string_view(text.data(), end)));
      // Truncating inside a sequence fails even when the missing bytes are
      // readable just beyond the end of the view.
      for (size_t length = offset + 1; length < end; ++length) {
        EXPECT_FALSE(iree_unicode_utf8_validate(
            iree_make_string_view(text.data(), length)));
      }
    }
    for (const char* sequence : {"\x80", "\xC0\x80", "\xE4\x7F\xAD",
                                 "\xED\xA0\x80", "\xF4\x90\x80\x80"}) {
      const std::string text = prefix + sequence + suffix;
      EXPECT_FALSE(iree_unicode_utf8_validate(
          iree_make_string_view(text.data(), text.size())));
    }
  }
}

TEST(UnicodeUtf8Test, EncodedLength) {
  EXPECT_EQ(iree_unicode_utf8_encoded_length('A'), 1);
  EXPECT_EQ(iree_unicode_utf8_encoded_length(0x00E9), 2);
  EXPECT_EQ(iree_unicode_utf8_encoded_length(0x4E2D), 3);
  EXPECT_EQ(iree_unicode_utf8_encoded_length(0x1F600), 4);
  EXPECT_EQ(iree_unicode_utf8_encoded_length(0x110000), 0);  // Invalid
}

TEST(UnicodeUtf8Test, SequenceLength) {
  // ASCII (0x00-0x7F): 1 byte.
  EXPECT_EQ(iree_unicode_utf8_sequence_length(0x00), 1u);  // Null byte.
  EXPECT_EQ(iree_unicode_utf8_sequence_length('A'), 1u);
  EXPECT_EQ(iree_unicode_utf8_sequence_length(0x7F), 1u);

  // 2-byte lead (0xC0-0xDF): 2 bytes.
  EXPECT_EQ(iree_unicode_utf8_sequence_length(0xC3), 2u);  // Start of é.
  EXPECT_EQ(iree_unicode_utf8_sequence_length(0xDF), 2u);

  // 3-byte lead (0xE0-0xEF): 3 bytes.
  EXPECT_EQ(iree_unicode_utf8_sequence_length(0xE4), 3u);  // Start of 中.
  EXPECT_EQ(iree_unicode_utf8_sequence_length(0xEF), 3u);

  // 4-byte lead (0xF0-0xF7): 4 bytes.
  EXPECT_EQ(iree_unicode_utf8_sequence_length(0xF0), 4u);  // Start of emoji.
  EXPECT_EQ(iree_unicode_utf8_sequence_length(0xF4), 4u);

  // Continuation bytes (0x80-0xBF): return 1 (advance past invalid).
  EXPECT_EQ(iree_unicode_utf8_sequence_length(0x80), 1u);
  EXPECT_EQ(iree_unicode_utf8_sequence_length(0xBF), 1u);
  EXPECT_EQ(iree_unicode_utf8_sequence_length(0xA9), 1u);  // Part of é.

  // Invalid lead bytes (0xF8+): return 1.
  EXPECT_EQ(iree_unicode_utf8_sequence_length(0xF8), 1u);
  EXPECT_EQ(iree_unicode_utf8_sequence_length(0xFF), 1u);
}

TEST(UnicodeUtf8Test, IncompleteTailLengthEmpty) {
  // Empty buffer has no incomplete tail.
  EXPECT_EQ(iree_unicode_utf8_incomplete_tail_length("", 0), 0u);
}

TEST(UnicodeUtf8Test, IncompleteTailLengthCompleteAscii) {
  // Complete ASCII strings have no incomplete tail.
  EXPECT_EQ(iree_unicode_utf8_incomplete_tail_length("Hello", 5), 0u);
  EXPECT_EQ(iree_unicode_utf8_incomplete_tail_length("x", 1), 0u);
}

TEST(UnicodeUtf8Test, IncompleteTailLengthCompleteTwoByte) {
  // Complete 2-byte UTF-8 sequence "é" (U+00E9 = 0xC3 0xA9).
  const char complete[] = "\xC3\xA9";
  EXPECT_EQ(iree_unicode_utf8_incomplete_tail_length(complete, 2), 0u);
}

TEST(UnicodeUtf8Test, IncompleteTailLengthCompleteThreeByte) {
  // Complete 3-byte UTF-8 sequence "中" (U+4E2D = 0xE4 0xB8 0xAD).
  const char complete[] = "\xE4\xB8\xAD";
  EXPECT_EQ(iree_unicode_utf8_incomplete_tail_length(complete, 3), 0u);
}

TEST(UnicodeUtf8Test, IncompleteTailLengthCompleteFourByte) {
  // Complete 4-byte UTF-8 sequence U+1F600 (grinning face emoji).
  const char complete[] = "\xF0\x9F\x98\x80";
  EXPECT_EQ(iree_unicode_utf8_incomplete_tail_length(complete, 4), 0u);
}

TEST(UnicodeUtf8Test, IncompleteTailLengthIncompleteTwoByte) {
  // Incomplete 2-byte sequence: only lead byte present (0xC3).
  const char incomplete[] = "abc\xC3";
  EXPECT_EQ(iree_unicode_utf8_incomplete_tail_length(incomplete, 4), 1u);
}

TEST(UnicodeUtf8Test, IncompleteTailLengthIncompleteThreeByte) {
  // Incomplete 3-byte sequence: lead + 1 continuation (0xE4 0xB8).
  const char incomplete1[] = "abc\xE4\xB8";
  EXPECT_EQ(iree_unicode_utf8_incomplete_tail_length(incomplete1, 5), 2u);

  // Incomplete 3-byte sequence: only lead byte (0xE4).
  const char incomplete2[] = "abc\xE4";
  EXPECT_EQ(iree_unicode_utf8_incomplete_tail_length(incomplete2, 4), 1u);
}

TEST(UnicodeUtf8Test, IncompleteTailLengthIncompleteFourByte) {
  // Incomplete 4-byte sequence: lead + 2 continuations (0xF0 0x9F 0x98).
  const char incomplete1[] = "abc\xF0\x9F\x98";
  EXPECT_EQ(iree_unicode_utf8_incomplete_tail_length(incomplete1, 6), 3u);

  // Incomplete 4-byte sequence: lead + 1 continuation (0xF0 0x9F).
  const char incomplete2[] = "abc\xF0\x9F";
  EXPECT_EQ(iree_unicode_utf8_incomplete_tail_length(incomplete2, 5), 2u);

  // Incomplete 4-byte sequence: only lead byte (0xF0).
  const char incomplete3[] = "abc\xF0";
  EXPECT_EQ(iree_unicode_utf8_incomplete_tail_length(incomplete3, 4), 1u);
}

TEST(UnicodeUtf8Test, IncompleteTailLengthOrphanContinuations) {
  // Four continuation bytes with no lead byte - malformed, treated as complete.
  const char orphans[] = "\x80\x80\x80\x80";
  EXPECT_EQ(iree_unicode_utf8_incomplete_tail_length(orphans, 4), 0u);
}

TEST(UnicodeUtf8Test, IncompleteTailLengthInvalidLeadByte) {
  // Invalid lead byte 0xFF followed by nothing - treated as complete.
  const char invalid[] = "abc\xFF";
  EXPECT_EQ(iree_unicode_utf8_incomplete_tail_length(invalid, 4), 0u);
}

//===----------------------------------------------------------------------===//
// Category Tests
//===----------------------------------------------------------------------===//

TEST(UnicodeCategoryTest, AsciiLetters) {
  for (uint32_t codepoint = 'A'; codepoint <= 'Z'; ++codepoint) {
    EXPECT_TRUE(iree_unicode_is_letter(codepoint))
        << "U+" << std::hex << codepoint;
  }
  for (uint32_t codepoint = 'a'; codepoint <= 'z'; ++codepoint) {
    EXPECT_TRUE(iree_unicode_is_letter(codepoint))
        << "U+" << std::hex << codepoint;
  }
}

TEST(UnicodeCategoryTest, AsciiNumbers) {
  for (uint32_t codepoint = '0'; codepoint <= '9'; ++codepoint) {
    EXPECT_TRUE(iree_unicode_is_number(codepoint))
        << "U+" << std::hex << codepoint;
  }
}

TEST(UnicodeCategoryTest, AsciiPunctuation) {
  EXPECT_TRUE(iree_unicode_is_punctuation('.'));
  EXPECT_TRUE(iree_unicode_is_punctuation(','));
  EXPECT_TRUE(iree_unicode_is_punctuation('!'));
  EXPECT_TRUE(iree_unicode_is_punctuation('?'));
  EXPECT_TRUE(iree_unicode_is_punctuation(';'));
  EXPECT_TRUE(iree_unicode_is_punctuation(':'));
  EXPECT_TRUE(iree_unicode_is_punctuation('\''));
  EXPECT_TRUE(iree_unicode_is_punctuation('"'));
  EXPECT_TRUE(iree_unicode_is_punctuation('('));
  EXPECT_TRUE(iree_unicode_is_punctuation(')'));
  EXPECT_TRUE(iree_unicode_is_punctuation('['));
  EXPECT_TRUE(iree_unicode_is_punctuation(']'));
  EXPECT_TRUE(iree_unicode_is_punctuation('{'));
  EXPECT_TRUE(iree_unicode_is_punctuation('}'));
}

TEST(UnicodeCategoryTest, AsciiSymbols) {
  EXPECT_TRUE(iree_unicode_is_symbol('$'));
  EXPECT_TRUE(iree_unicode_is_symbol('+'));
  EXPECT_TRUE(iree_unicode_is_symbol('<'));
  EXPECT_TRUE(iree_unicode_is_symbol('='));
  EXPECT_TRUE(iree_unicode_is_symbol('>'));
  EXPECT_TRUE(iree_unicode_is_symbol('|'));
  EXPECT_TRUE(iree_unicode_is_symbol('~'));
}

TEST(UnicodeCategoryTest, AsciiControl) {
  EXPECT_TRUE(iree_unicode_is_control(0x00));  // NUL
  EXPECT_TRUE(iree_unicode_is_control(0x1F));  // US
  EXPECT_TRUE(iree_unicode_is_control(0x7F));  // DEL
  EXPECT_FALSE(iree_unicode_is_control(' '));
  EXPECT_FALSE(iree_unicode_is_control('A'));
}

TEST(UnicodeCategoryTest, AsciiWhitespace) {
  EXPECT_TRUE(iree_unicode_is_whitespace(' '));
  EXPECT_TRUE(iree_unicode_is_whitespace('\t'));
  EXPECT_TRUE(iree_unicode_is_whitespace('\n'));
  EXPECT_TRUE(iree_unicode_is_whitespace('\r'));
  EXPECT_TRUE(iree_unicode_is_whitespace('\f'));
  EXPECT_TRUE(iree_unicode_is_whitespace('\v'));
  EXPECT_FALSE(iree_unicode_is_whitespace('A'));
  EXPECT_FALSE(iree_unicode_is_whitespace('0'));
}

TEST(UnicodeCategoryTest, NonAsciiWhitespace) {
  EXPECT_TRUE(iree_unicode_is_whitespace(0x00A0));  // No-Break Space
  EXPECT_TRUE(iree_unicode_is_whitespace(0x2000));  // En Quad
  EXPECT_TRUE(iree_unicode_is_whitespace(0x2003));  // Em Space
  EXPECT_TRUE(iree_unicode_is_whitespace(0x3000));  // Ideographic Space
}

TEST(UnicodeCategoryTest, NonAsciiCategoryIntervals) {
  // A clipped word excludes adjacent symbols. A complete word of nonspacing
  // marks contributes only the major category.
  EXPECT_EQ(iree_unicode_non_ascii_categories(0xB5, 0xB7),
            IREE_UNICODE_CATEGORY_LETTER | IREE_UNICODE_CATEGORY_PUNCTUATION);
  EXPECT_EQ(iree_unicode_non_ascii_categories(0x0300, 0x030F),
            IREE_UNICODE_CATEGORY_MARK);
  EXPECT_EQ(iree_unicode_non_ascii_categories(0x0FFF, 0x1000),
            IREE_UNICODE_CATEGORY_OTHER | IREE_UNICODE_CATEGORY_LETTER);
  // Check the point lookup's three letter shortcuts against the table.
  EXPECT_EQ(iree_unicode_non_ascii_categories(0x3041, 0x3096),
            IREE_UNICODE_CATEGORY_LETTER);
  EXPECT_EQ(iree_unicode_non_ascii_categories(0x30A1, 0x30FA),
            IREE_UNICODE_CATEGORY_LETTER);
  EXPECT_EQ(iree_unicode_non_ascii_categories(0x4E00, 0x9FFF),
            IREE_UNICODE_CATEGORY_LETTER);
  // The high planes contain variation selectors among unassigned and
  // private scalars.
  EXPECT_EQ(iree_unicode_non_ascii_categories(0x323B0, 0x10FFFF),
            IREE_UNICODE_CATEGORY_OTHER | IREE_UNICODE_CATEGORY_MARK);
  // Only non-ASCII scalars contribute, even at partially covered boundaries.
  EXPECT_EQ(iree_unicode_non_ascii_categories('a', 0x80),
            IREE_UNICODE_CATEGORY_OTHER);
  EXPECT_EQ(iree_unicode_non_ascii_categories(0xDA00, 0xDA00), 0);
  EXPECT_EQ(iree_unicode_non_ascii_categories(0xD800, 0xDFFF), 0);
  EXPECT_EQ(iree_unicode_non_ascii_categories(0x80, 0x7F), 0);
  EXPECT_EQ(iree_unicode_non_ascii_categories(0x110000, UINT32_MAX), 0);
  EXPECT_EQ(iree_unicode_non_ascii_categories(0x80, IREE_UNICODE_MAX_CODEPOINT),
            IREE_UNICODE_CATEGORY_MARK_NONSPACING - 1);
}

TEST(UnicodeCategoryTest, CjkLetters) {
  EXPECT_TRUE(iree_unicode_is_letter(0x4E00));  // 一 (first CJK)
  EXPECT_TRUE(iree_unicode_is_letter(0x4E2D));  // 中
  EXPECT_TRUE(iree_unicode_is_letter(0x9FFF));  // Last CJK in basic block
}

TEST(UnicodeCategoryTest, GreekLetters) {
  EXPECT_TRUE(iree_unicode_is_letter(0x0391));  // Α (Alpha)
  EXPECT_TRUE(iree_unicode_is_letter(0x03B1));  // α (alpha)
  EXPECT_TRUE(iree_unicode_is_letter(0x03A9));  // Ω (Omega)
  EXPECT_TRUE(iree_unicode_is_letter(0x03C9));  // ω (omega)
}

TEST(UnicodeCategoryTest, CombiningMarks) {
  EXPECT_TRUE(iree_unicode_is_mark(0x0300));  // Combining Grave Accent
  EXPECT_TRUE(iree_unicode_is_mark(0x0301));  // Combining Acute Accent
  EXPECT_TRUE(iree_unicode_is_mark(0x0302));  // Combining Circumflex Accent
}

TEST(UnicodeCategoryTest, MarkNonspacing) {
  // iree_unicode_is_mark_nonspacing() returns true for Mn (Mark, Nonspacing)
  // category, and false for Mc (Spacing Combining) and Me (Enclosing).

  // Combining Diacritical Marks (U+0300-U+036F) - all Mn.
  EXPECT_TRUE(iree_unicode_is_mark_nonspacing(0x0300));  // Grave accent
  EXPECT_TRUE(iree_unicode_is_mark_nonspacing(0x0301));  // Acute accent
  EXPECT_TRUE(iree_unicode_is_mark_nonspacing(0x0308));  // Diaeresis
  EXPECT_TRUE(iree_unicode_is_mark_nonspacing(0x036F));  // Last in block

  // Hebrew cantillation marks (Mn).
  EXPECT_TRUE(iree_unicode_is_mark_nonspacing(0x0591));  // Etnahta
  EXPECT_TRUE(iree_unicode_is_mark_nonspacing(0x05B0));  // Sheva

  // Arabic marks (Mn).
  EXPECT_TRUE(iree_unicode_is_mark_nonspacing(0x0610));  // Sallallahou
  EXPECT_TRUE(iree_unicode_is_mark_nonspacing(0x064B));  // Fathatan

  // Khmer combining marks (Mn).
  EXPECT_TRUE(iree_unicode_is_mark_nonspacing(0x17D2));  // Coeng (virama)

  // Combining Diacritical Marks Supplement (U+1DC0-U+1DFF) - Mn.
  EXPECT_TRUE(iree_unicode_is_mark_nonspacing(0x1DC0));
  EXPECT_TRUE(iree_unicode_is_mark_nonspacing(0x1DFF));

  // Combining Half Marks (U+FE20-U+FE2F) - Mn.
  EXPECT_TRUE(iree_unicode_is_mark_nonspacing(0xFE20));
  EXPECT_TRUE(iree_unicode_is_mark_nonspacing(0xFE2F));

  // Sharada Sign Virama (U+111B6) - Mn.
  EXPECT_TRUE(iree_unicode_is_mark_nonspacing(0x111B6));
  // U+111C9 became Mn after Unicode 8.0. Regex sees a mark but BERT keeps it.
  EXPECT_EQ(iree_unicode_category(0x111C9), IREE_UNICODE_CATEGORY_MARK);

  // Musical Symbol Combining Stem (U+1D165) - Mc (NOT Mn).
  EXPECT_FALSE(iree_unicode_is_mark_nonspacing(0x1D165));

  // Grantha Vowel Sign AU (U+1134C) - Mc (NOT Mn) - the original bug case.
  EXPECT_FALSE(iree_unicode_is_mark_nonspacing(0x1134C));

  // Devanagari vowel signs: some are Mn, some are Mc.
  EXPECT_TRUE(iree_unicode_is_mark_nonspacing(0x0941));   // Mn: Vowel Sign U
  EXPECT_FALSE(iree_unicode_is_mark_nonspacing(0x093E));  // Mc: Vowel Sign AA

  // Bengali: some Mn, some Mc.
  EXPECT_TRUE(iree_unicode_is_mark_nonspacing(0x09C1));   // Mn: Vowel Sign U
  EXPECT_FALSE(iree_unicode_is_mark_nonspacing(0x09BE));  // Mc: Vowel Sign AA

  // Non-marks should return false.
  EXPECT_FALSE(iree_unicode_is_mark_nonspacing('A'));
  EXPECT_FALSE(iree_unicode_is_mark_nonspacing(0x4E2D));  // CJK
  EXPECT_FALSE(iree_unicode_is_mark_nonspacing(' '));
}

TEST(UnicodeCategoryTest, C1ControlCharacters) {
  // C1 controls (0x80-0x9F) should be detected as control characters.
  EXPECT_TRUE(iree_unicode_is_control(0x80));
  EXPECT_TRUE(iree_unicode_is_control(0x85));  // NEL (Next Line)
  EXPECT_TRUE(iree_unicode_is_control(0x9F));
  EXPECT_FALSE(iree_unicode_is_control(0xA0));  // NBSP is not a control
}

TEST(UnicodeCategoryTest, InvisibleFormatCharacters) {
  // Zero-width characters (U+200B-U+200F).
  EXPECT_TRUE(iree_unicode_is_invisible_format(0x200B));  // ZWSP
  EXPECT_TRUE(iree_unicode_is_invisible_format(0x200C));  // ZWNJ
  EXPECT_TRUE(iree_unicode_is_invisible_format(0x200D));  // ZWJ
  EXPECT_TRUE(iree_unicode_is_invisible_format(0x200E));  // LRM
  EXPECT_TRUE(iree_unicode_is_invisible_format(0x200F));  // RLM

  // Directional formatting (U+202A-U+202E).
  EXPECT_TRUE(iree_unicode_is_invisible_format(0x202A));  // LRE
  EXPECT_TRUE(iree_unicode_is_invisible_format(0x202B));  // RLE
  EXPECT_TRUE(iree_unicode_is_invisible_format(0x202C));  // PDF
  EXPECT_TRUE(iree_unicode_is_invisible_format(0x202D));  // LRO
  EXPECT_TRUE(iree_unicode_is_invisible_format(0x202E));  // RLO

  // Word joiner and invisible operators (U+2060-U+2064).
  EXPECT_TRUE(iree_unicode_is_invisible_format(0x2060));  // Word Joiner
  EXPECT_TRUE(
      iree_unicode_is_invisible_format(0x2061));  // Function Application
  EXPECT_TRUE(iree_unicode_is_invisible_format(0x2062));  // Invisible Times
  EXPECT_TRUE(iree_unicode_is_invisible_format(0x2063));  // Invisible Separator
  EXPECT_TRUE(iree_unicode_is_invisible_format(0x2064));  // Invisible Plus

  // Byte Order Mark (U+FEFF).
  EXPECT_TRUE(iree_unicode_is_invisible_format(0xFEFF));  // BOM

  // Characters that should NOT be invisible format.
  EXPECT_FALSE(iree_unicode_is_invisible_format(' '));  // Regular space
  EXPECT_FALSE(iree_unicode_is_invisible_format('A'));  // ASCII letter
  EXPECT_FALSE(
      iree_unicode_is_invisible_format(0x00A0));  // NBSP (visible space)
  EXPECT_FALSE(iree_unicode_is_invisible_format(0x3000));  // Ideographic Space
  EXPECT_FALSE(
      iree_unicode_is_invisible_format(0x00));  // NUL (control, not format)
  EXPECT_FALSE(iree_unicode_is_invisible_format(0x1F));  // Control character
  EXPECT_FALSE(iree_unicode_is_invisible_format(0x7F));  // DEL (control)
  EXPECT_FALSE(
      iree_unicode_is_invisible_format(0x0301));  // Combining Acute (mark)
}

TEST(UnicodeCategoryTest, HanCharacters) {
  // Han characters: CJK Unified Ideographs (U+4E00-U+9FFF).
  EXPECT_TRUE(iree_unicode_is_han(0x4E00));  // First CJK Unified Ideograph
  EXPECT_TRUE(iree_unicode_is_han(0x4E2D));  // 中 (middle)
  EXPECT_TRUE(iree_unicode_is_han(0x6587));  // 文 (text)
  EXPECT_TRUE(iree_unicode_is_han(0x9FFF));  // Last CJK Unified Ideograph

  // CJK Extension A (U+3400-U+4DBF).
  EXPECT_TRUE(iree_unicode_is_han(0x3400));
  EXPECT_TRUE(iree_unicode_is_han(0x4DBF));

  // CJK Extension B (U+20000-U+2A6DF).
  EXPECT_TRUE(iree_unicode_is_han(0x20000));
  EXPECT_TRUE(iree_unicode_is_han(0x2A6DF));

  // CJK Compatibility Ideographs (U+F900-U+FAFF).
  EXPECT_TRUE(iree_unicode_is_han(0xF900));
  EXPECT_TRUE(iree_unicode_is_han(0xFAFF));

  // Non-CJK characters.
  EXPECT_FALSE(iree_unicode_is_han('A'));     // ASCII
  EXPECT_FALSE(iree_unicode_is_han(0x3041));  // Hiragana あ
  EXPECT_FALSE(iree_unicode_is_han(0x30A1));  // Katakana ア
  EXPECT_FALSE(iree_unicode_is_han(0xAC00));  // Hangul 가
}

TEST(UnicodeCategoryTest, NonAsciiPunctuation) {
  EXPECT_TRUE(iree_unicode_is_punctuation(0x00A1));  // ¡ Inverted Exclamation
  EXPECT_TRUE(iree_unicode_is_punctuation(0x00BF));  // ¿ Inverted Question
  EXPECT_TRUE(iree_unicode_is_punctuation(0x2010));  // ‐ Hyphen
  EXPECT_TRUE(iree_unicode_is_punctuation(0x2014));  // — Em Dash
  EXPECT_TRUE(iree_unicode_is_punctuation(0x2018));  // ' Left Single Quote
  EXPECT_TRUE(iree_unicode_is_punctuation(0x201C));  // " Left Double Quote
}

TEST(UnicodeCategoryTest, NonAsciiSymbols) {
  EXPECT_TRUE(iree_unicode_is_symbol(0x00A2));  // ¢ Cent Sign
  EXPECT_TRUE(iree_unicode_is_symbol(0x00A3));  // £ Pound Sign
  EXPECT_TRUE(iree_unicode_is_symbol(0x00A5));  // ¥ Yen Sign
  EXPECT_TRUE(iree_unicode_is_symbol(0x00A9));  // © Copyright
  EXPECT_TRUE(iree_unicode_is_symbol(0x00AE));  // ® Registered
  EXPECT_TRUE(iree_unicode_is_symbol(0x2122));  // ™ Trade Mark
}

TEST(UnicodeCategoryTest, Separators) {
  EXPECT_TRUE(iree_unicode_is_separator(0x00A0));  // No-Break Space
  EXPECT_TRUE(iree_unicode_is_separator(0x2028));  // Line Separator
  EXPECT_TRUE(iree_unicode_is_separator(0x2029));  // Paragraph Separator
  EXPECT_TRUE(iree_unicode_is_separator(0x202F));  // Narrow No-Break Space
  EXPECT_TRUE(iree_unicode_is_separator(0x3000));  // Ideographic Space
}

TEST(UnicodeCategoryTest, OtherCategory) {
  // Format characters (Cf) are in the Other category.
  EXPECT_TRUE(iree_unicode_is_other(0x200B));  // Zero Width Space
  EXPECT_TRUE(iree_unicode_is_other(0x200C));  // Zero Width Non-Joiner
  EXPECT_TRUE(iree_unicode_is_other(0x200D));  // Zero Width Joiner
  EXPECT_TRUE(iree_unicode_is_other(0xFEFF));  // BOM / ZWNBSP
}

TEST(UnicodeCategoryTest, TableBoundaries) {
  // Latin Extended-A block (0x0100-0x017F) - all letters.
  EXPECT_TRUE(iree_unicode_is_letter(0x0100));  // First
  EXPECT_TRUE(iree_unicode_is_letter(0x017F));  // Last

  // Latin Extended-B block (0x0180-0x024F) - all letters.
  EXPECT_TRUE(iree_unicode_is_letter(0x0180));  // First
  EXPECT_TRUE(iree_unicode_is_letter(0x024F));  // Last

  // Combining Diacritical Marks (0x0300-0x036F) - all marks.
  EXPECT_TRUE(iree_unicode_is_mark(0x0300));  // First
  EXPECT_TRUE(iree_unicode_is_mark(0x036F));  // Last

  // General Punctuation (0x2000-0x206F) - mixed categories.
  EXPECT_TRUE(iree_unicode_is_separator(0x2000));    // En Quad (space)
  EXPECT_TRUE(iree_unicode_is_punctuation(0x2010));  // Hyphen
}

TEST(UnicodeCategoryTest, HighCodepoints) {
  // Emoji are symbols (So category) in the Supplementary Multilingual Plane.
  EXPECT_TRUE(iree_unicode_is_symbol(0x1F600));  // 😀 Grinning Face
  EXPECT_TRUE(iree_unicode_is_symbol(0x1F4A9));  // 💩 Pile of Poo
  EXPECT_TRUE(iree_unicode_is_symbol(0x2764));   // ❤ Heavy Black Heart

  // Mathematical Alphanumeric Symbols (1D400-1D7FF) are letters.
  EXPECT_TRUE(
      iree_unicode_is_letter(0x1D400));  // 𝐀 Mathematical Bold Capital A
  EXPECT_TRUE(iree_unicode_is_letter(0x1D41A));  // 𝐚 Mathematical Bold Small A

  // Musical Symbols (1D100-1D1FF) are symbols.
  EXPECT_TRUE(iree_unicode_is_symbol(0x1D11E));  // 𝄞 Musical Symbol G Clef
}

TEST(UnicodeCategoryTest, UnassignedCodepoints) {
  // Unassigned codepoints (Cn) should return OTHER category.
  // These are gaps in the Unicode assignment that may be filled in future
  // versions.
  EXPECT_TRUE(iree_unicode_is_other(0x0378));    // Unassigned in Greek block
  EXPECT_TRUE(iree_unicode_is_other(0x0530));    // Unassigned in Armenian block
  EXPECT_TRUE(iree_unicode_is_other(0xFFFF));    // Noncharacter (still OTHER)
  EXPECT_TRUE(iree_unicode_is_other(0x10FFFF));  // Max codepoint (unassigned)
  EXPECT_TRUE(iree_unicode_is_other(0xD800));    // Surrogate
  EXPECT_TRUE(iree_unicode_is_other(UINT32_MAX));
}

TEST(UnicodeCategoryTest, Latin1SupplementCategories) {
  EXPECT_TRUE(iree_unicode_is_other(0x85));      // NEL
  EXPECT_TRUE(iree_unicode_is_separator(0xA0));  // No-break space
  EXPECT_TRUE(iree_unicode_is_symbol(0xD7));     // Multiplication sign
  EXPECT_TRUE(iree_unicode_is_letter(0xD8));     // Ø
  // U+00B6 PILCROW SIGN (Po) splits words in punctuation pre-tokenizers.
  EXPECT_TRUE(iree_unicode_is_punctuation(0x00B6));
}

//===----------------------------------------------------------------------===//
// UTF-8 Sequence Validation Tests
//===----------------------------------------------------------------------===//

TEST(UnicodeUtf8Test, IsValidSequenceAscii) {
  // Valid ASCII (single byte).
  uint8_t bytes[] = {'A'};
  EXPECT_TRUE(iree_unicode_utf8_is_valid_sequence(bytes, 1));

  bytes[0] = 0x00;  // Null byte is valid ASCII.
  EXPECT_TRUE(iree_unicode_utf8_is_valid_sequence(bytes, 1));

  bytes[0] = 0x7F;  // DEL is valid ASCII.
  EXPECT_TRUE(iree_unicode_utf8_is_valid_sequence(bytes, 1));
}

TEST(UnicodeUtf8Test, IsValidSequenceTwoByte) {
  // Valid 2-byte: é (U+00E9) = C3 A9
  uint8_t bytes[] = {0xC3, 0xA9};
  EXPECT_TRUE(iree_unicode_utf8_is_valid_sequence(bytes, 2));

  // Valid 2-byte: U+0080 (first 2-byte codepoint) = C2 80
  bytes[0] = 0xC2;
  bytes[1] = 0x80;
  EXPECT_TRUE(iree_unicode_utf8_is_valid_sequence(bytes, 2));
}

TEST(UnicodeUtf8Test, IsValidSequenceThreeByte) {
  // Valid 3-byte: 中 (U+4E2D) = E4 B8 AD
  uint8_t bytes[] = {0xE4, 0xB8, 0xAD};
  EXPECT_TRUE(iree_unicode_utf8_is_valid_sequence(bytes, 3));

  // Valid 3-byte: U+FFFD (replacement char) = EF BF BD
  bytes[0] = 0xEF;
  bytes[1] = 0xBF;
  bytes[2] = 0xBD;
  EXPECT_TRUE(iree_unicode_utf8_is_valid_sequence(bytes, 3));
}

TEST(UnicodeUtf8Test, IsValidSequenceFourByte) {
  // Valid 4-byte: 😀 (U+1F600) = F0 9F 98 80
  uint8_t bytes[] = {0xF0, 0x9F, 0x98, 0x80};
  EXPECT_TRUE(iree_unicode_utf8_is_valid_sequence(bytes, 4));

  // Valid 4-byte: U+10FFFF (max codepoint) = F4 8F BF BF
  bytes[0] = 0xF4;
  bytes[1] = 0x8F;
  bytes[2] = 0xBF;
  bytes[3] = 0xBF;
  EXPECT_TRUE(iree_unicode_utf8_is_valid_sequence(bytes, 4));
}

TEST(UnicodeUtf8Test, IsValidSequenceInvalidContinuation) {
  // Invalid: continuation byte in 2-byte sequence.
  uint8_t bytes[] = {0xC3, 0x00};  // 0x00 is not 10xxxxxx
  EXPECT_FALSE(iree_unicode_utf8_is_valid_sequence(bytes, 2));

  bytes[1] = 0xC0;  // 0xC0 is a lead byte, not continuation
  EXPECT_FALSE(iree_unicode_utf8_is_valid_sequence(bytes, 2));
}

TEST(UnicodeUtf8Test, IsValidSequenceOverlong) {
  uint8_t bytes[] = {0xC0, 0x80};  // Overlong NUL
  EXPECT_FALSE(iree_unicode_utf8_is_valid_sequence(bytes, 2));

  const uint8_t overlong[] = {0xE0, 0x9F, 0xBF};  // U+07FF
  const uint8_t shortest[] = {0xE0, 0xA0, 0x80};  // U+0800
  EXPECT_FALSE(iree_unicode_utf8_is_valid_sequence(overlong, 3));
  EXPECT_TRUE(iree_unicode_utf8_is_valid_sequence(shortest, 3));

  const uint8_t four_byte[] = {0xF0, 0x8F, 0xBF, 0xBF};  // Overlong U+FFFF
  EXPECT_FALSE(iree_unicode_utf8_is_valid_sequence(four_byte, 4));
}

TEST(UnicodeUtf8Test, IsValidSequenceSurrogate) {
  const uint8_t before[] = {0xED, 0x9F, 0xBF};  // U+D7FF
  EXPECT_TRUE(iree_unicode_utf8_is_valid_sequence(before, 3));

  // Invalid: UTF-16 surrogate half U+D800 = ED A0 80
  uint8_t bytes[] = {0xED, 0xA0, 0x80};
  EXPECT_FALSE(iree_unicode_utf8_is_valid_sequence(bytes, 3));

  // Invalid: UTF-16 surrogate half U+DFFF = ED BF BF
  bytes[0] = 0xED;
  bytes[1] = 0xBF;
  bytes[2] = 0xBF;
  EXPECT_FALSE(iree_unicode_utf8_is_valid_sequence(bytes, 3));
}

TEST(UnicodeUtf8Test, IsValidSequenceOutOfRange) {
  // Invalid: codepoint > U+10FFFF = F4 90 80 80 (U+110000)
  uint8_t bytes[] = {0xF4, 0x90, 0x80, 0x80};
  EXPECT_FALSE(iree_unicode_utf8_is_valid_sequence(bytes, 4));

  // Masking the lead to three bits would alias F0 90 80 80 (U+10000).
  bytes[0] = 0xF0;
  EXPECT_TRUE(iree_unicode_utf8_is_valid_sequence(bytes, 4));
  bytes[0] = 0xF8;
  EXPECT_FALSE(iree_unicode_utf8_is_valid_sequence(bytes, 4));
}

TEST(UnicodeUtf8Test, IsValidSequenceZeroLength) {
  uint8_t bytes[] = {0x00};
  EXPECT_FALSE(iree_unicode_utf8_is_valid_sequence(bytes, 0));
}

TEST(UnicodeUtf8Test, IsValidSequenceInvalidLength) {
  uint8_t bytes[] = {0x00};
  EXPECT_FALSE(iree_unicode_utf8_is_valid_sequence(bytes, 5));  // Max is 4
}

TEST(UnicodeUtf8Test, IsValidSequenceHighBitAscii) {
  // High bit set in "ASCII" position is invalid.
  uint8_t bytes[] = {0x80};  // Continuation byte alone
  EXPECT_FALSE(iree_unicode_utf8_is_valid_sequence(bytes, 1));

  bytes[0] = 0xFF;  // Invalid lead byte
  EXPECT_FALSE(iree_unicode_utf8_is_valid_sequence(bytes, 1));
}

}  // namespace
