// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/internal/unicode_grapheme.h"

#include <initializer_list>
#include <string_view>

#include "iree/testing/gtest.h"

namespace {

void ExpectClusters(std::initializer_list<std::u32string_view> clusters) {
  iree_unicode_grapheme_state_t state = {};
  for (auto cluster : clusters) {
    for (size_t i = 0; i < cluster.size(); ++i) {
      EXPECT_EQ(iree_unicode_grapheme_advance(&state, cluster[i]), i == 0)
          << "at scalar " << static_cast<uint32_t>(cluster[i]);
    }
  }
}

TEST(UnicodeGraphemeTest, ControlsOverridePrependAndExtend) {
  ExpectClusters(
      {U"\u0300", U"\u0600a\u0903", U"\u0600", U"\r\n", U"\u0301", U"b"});
}

TEST(UnicodeGraphemeTest, Hangul) {
  ExpectClusters(
      {U"\u1100\u1161\u11A8", U"\uAC00\u1161", U"\uAC01\u11A8", U"\u1161"});
}

TEST(UnicodeGraphemeTest, IndicLinkers) {
  // ZWJ keeps the conjunct open. ZWNJ stays in the cluster but breaks
  // the link to the next consonant.
  ExpectClusters({U"\u0915\u094D\u200D\u0924\u094D\u200C", U"\u0924"});
}

TEST(UnicodeGraphemeTest, EmojiAndRegionalIndicators) {
  ExpectClusters({U"\U0001F469\U0001F3FD\u200D\U0001F680", U"x\u200D",
                  U"\U0001F680", U"\U0001F1E6\U0001F1E7", U"\U0001F1E8"});
}

}  // namespace
