// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/internal/unicode_normalization.h"

#include <string>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

void Expect(iree_unicode_normalization_form_t form, const std::string& input,
            const std::string& expected) {
  SCOPED_TRACE(input);
  SCOPED_TRACE(form);
  iree_unicode_normalization_state_t state = {};
  std::string output(expected.size(), '\0');
  iree_host_size_t consumed = 0, written = 0;
  IREE_ASSERT_OK(iree_unicode_normalize(&state, form,
                                        {input.data(), input.size()},
                                        {output.data(), output.size()},
                                        /*final=*/true, &consumed, &written));
  EXPECT_EQ(consumed, input.size());
  EXPECT_EQ(written, expected.size());
  EXPECT_FALSE(iree_unicode_normalization_has_pending(&state));
  EXPECT_EQ(output, expected);
}

TEST(UnicodeNormalizationTest, CanonicalOrderingAcrossInputScalars) {
  // The dot above inside Ḋ (class 230) follows the dot below (220).
  for (auto spelling : {"Ḋ\u0323", "Ḍ\u0307", "D\u0307\u0323"}) {
    Expect(IREE_UNICODE_NFC, spelling, "Ḍ\u0307");
    Expect(IREE_UNICODE_NFD, spelling, "D\u0323\u0307");
  }
  // Ordering also applies before the first starter and preserves ties.
  Expect(IREE_UNICODE_NFC, "\u0315\u0327\u0340\u0341a",
         "\u0327\u0300\u0301\u0315a");
  Expect(IREE_UNICODE_NFD, "a\u0301\u0303", "a\u0301\u0303");
}

TEST(UnicodeNormalizationTest, OnlyRetainedMarksBlockComposition) {
  // The ring composes and leaves the acute unblocked (both class 230).
  Expect(IREE_UNICODE_NFC, "A\u030A\u0301", "Ǻ");
  // The retained overline blocks the acute of the same class. The
  // retained cedilla (202) allows the higher-class grave (230) through.
  Expect(IREE_UNICODE_NFC, "e\u0305\u0301 a\u0327\u0340",
         "e\u0305\u0301 à\u0327");
  Expect(IREE_UNICODE_NFC, "α\u0343 a\u0344 e\u0301\u0301",
         "ἀ ä\u0301 é\u0301");
}

TEST(UnicodeNormalizationTest, CompositionExclusions) {
  // Nonstarters, singleton mappings, and excluded script-specific pairs
  // stay decomposed even in NFC. The eighth note expands recursively.
  Expect(IREE_UNICODE_NFC, "\u0344", "\u0308\u0301");
  Expect(IREE_UNICODE_NFC, "\u0958 \u09DC \uFB2A",
         "\u0915\u093C \u09A1\u09BC \u05E9\u05C1");
  Expect(IREE_UNICODE_NFC, "\u0F40\u0F73 \u0F43",
         "\u0F40\u0F71\u0F72 \u0F42\u0FB7");
  Expect(IREE_UNICODE_NFC, "\U0001D160", "\U0001D158\U0001D165\U0001D16E");
  // These CJK compatibility ideographs have canonical mappings.
  Expect(IREE_UNICODE_NFC, "\uF900中\U0002F800\U0002F9BA", "豈中丽蛢");
}

TEST(UnicodeNormalizationTest, AdjacentStarters) {
  Expect(IREE_UNICODE_NFC, "\u1100\u1161\u11A8 가\u11A8", "각 각");
  Expect(IREE_UNICODE_NFD, "가뮨", "\u1100\u1161\u1106\u1172\u11AB");
  // A retained mark blocks composition with a starter.
  Expect(IREE_UNICODE_NFC, "가\u0301\u11A8", "가\u0301\u11A8");
  // Tulu-Tigalari OO decomposes into two starters. The first composes
  // backwards with EE. See Part 5 of Unicode 17 NormalizationTest.txt.
  Expect(IREE_UNICODE_NFC, "\U0001138B\U000113C7", "\U0001138E\U000113B8");
}

TEST(UnicodeNormalizationTest, CompatibilityInsideCanonicalDecomposition) {
  // Long s with dot above has four different normalized forms.
  Expect(IREE_UNICODE_NFD, "\u1E9B", "\u017F\u0307");
  Expect(IREE_UNICODE_NFC, "\u1E9B", "\u1E9B");
  Expect(IREE_UNICODE_NFKD, "\u1E9B", "s\u0307");
  Expect(IREE_UNICODE_NFKC, "\u1E9B", "\u1E61");
  // U+A7F1 was added in Unicode 17. The final mark composes with S.
  Expect(IREE_UNICODE_NFKC, "\uA7F1\u0301", "Ś");
  Expect(IREE_UNICODE_NFKD, "ﬁﬂ ①½ Ⅲⅳ ²₃ ㎢", "fifl 11⁄2 IIIiv 23 km2");
}

TEST(UnicodeNormalizationTest, NonstarterLimitCountsDecomposedScalars) {
  std::string marks;
  for (int i = 0; i < IREE_UNICODE_MAX_NONSTARTERS - 2; ++i) {
    marks += "\u0315";
  }
  // U+0344 contributes two marks. Both move ahead of the entire run.
  for (auto form : {IREE_UNICODE_NFC, IREE_UNICODE_NFD, IREE_UNICODE_NFKC,
                    IREE_UNICODE_NFKD}) {
    Expect(form, "#" + marks + "\u0344", "#\u0308\u0301" + marks);
    std::string input = marks + "\u0315\u0344";
    iree_unicode_normalization_state_t state = {};
    char output;
    iree_host_size_t consumed = 0, written = 0;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        iree_unicode_normalize(&state, form, {input.data(), input.size()},
                               {&output, 1}, true, &consumed, &written));
    EXPECT_EQ(written, 0u);
  }
}

TEST(UnicodeNormalizationTest, CanonicalScalarExpansion) {
  auto decompose = [](uint32_t scalar) {
    auto expansion = iree_unicode_decompose(scalar);
    std::vector<uint32_t> scalars(expansion.starters,
                                  expansion.starters + expansion.starter_count);
    for (uint8_t i = 0; i < expansion.mark_count; ++i) {
      scalars.push_back(iree_unicode_mark_scalar(expansion.first_mark + i));
    }
    return scalars;
  };
  EXPECT_THAT(decompose(0), ::testing::ElementsAre(0u));
  EXPECT_THAT(decompose(0xFB01), ::testing::ElementsAre(0xFB01u));
  EXPECT_THAT(decompose(0x1EED), ::testing::ElementsAre('u', 0x31B, 0x309));
  EXPECT_THAT(decompose(0x1F82),
              ::testing::ElementsAre(0x3B1, 0x313, 0x300, 0x345));
  EXPECT_THAT(decompose(0xAC00), ::testing::ElementsAre(0x1100, 0x1161));
  EXPECT_THAT(decompose(0xD7A3),
              ::testing::ElementsAre(0x1112, 0x1175, 0x11C2));
}

}  // namespace
