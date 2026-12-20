// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/word.h"

#include "iree/base/internal/unicode.h"

typedef struct iree_tokenizer_word_range_t {
  // First scalar in this run.
  uint32_t start : 18;
  // Number of consecutive scalars.
  uint32_t length : 14;
} iree_tokenizer_word_range_t;

// Unicode 16.0 word characters are Alphabetic, M, Nd, Pc and Join_Control.
// The shared Unicode 15.1 tables already cover L, M and Nd. These disjoint
// ranges add the other Alphabetic characters (including letter numbers),
// connectors, join controls and newly assigned letters, marks and digits.
// DerivedCoreProperties.txt, UnicodeData.txt and PropList.txt define the
// union. ASCII underscore is handled with the other ASCII word characters.
static const iree_tokenizer_word_range_t iree_tokenizer_word_ranges[] = {
    {0x0897, 1},   {0x16EE, 3},   {0x1C89, 2},    {0x200C, 2},
    {0x203F, 2},   {0x2054, 1},   {0x2160, 35},   {0x2185, 4},
    {0x24B6, 52},  {0x3007, 1},   {0x3021, 9},    {0x3038, 3},
    {0xA6E6, 10},  {0xA7CB, 3},   {0xA7DA, 3},    {0xFE33, 2},
    {0xFE4D, 3},   {0xFF3F, 1},   {0x10140, 53},  {0x10341, 1},
    {0x1034A, 1},  {0x103D1, 5},  {0x105C0, 52},  {0x10D40, 38},
    {0x10D69, 5},  {0x10D6F, 23}, {0x10EC2, 3},   {0x10EFC, 1},
    {0x11380, 10}, {0x1138B, 1},  {0x1138E, 1},   {0x11390, 38},
    {0x113B7, 10}, {0x113C2, 1},  {0x113C5, 1},   {0x113C7, 4},
    {0x113CC, 8},  {0x113E1, 2},  {0x116D0, 20},  {0x11BC0, 33},
    {0x11BF0, 10}, {0x11F5A, 1},  {0x12400, 111}, {0x13460, 3995},
    {0x16100, 58}, {0x16D40, 45}, {0x16D70, 10},  {0x18CFF, 1},
    {0x1CCF0, 10}, {0x1E5D0, 43}, {0x1F130, 26},  {0x1F150, 26},
    {0x1F170, 26},
};

// In schema 2.0 added tokens use Unicode 18 Alphabetic and Unicode 8 M,
// Nd and Pc, plus Join_Control. These sorted ranges are the symmetric
// difference from the Unicode 16 class above. They include both newly
// assigned letters and marks or digits absent from the older categories.
static const iree_tokenizer_word_range_t iree_tokenizer_added_word_changes[] = {
    {0x0558, 1},    {0x058B, 2},     {0x05C8, 2},      {0x07FD, 1},
    {0x088F, 1},    {0x0898, 8},     {0x08CA, 10},     {0x08E0, 2},
    {0x09FE, 1},    {0x0AFD, 3},     {0x0B55, 1},      {0x0C3C, 1},
    {0x0C5C, 1},    {0x0CDC, 1},     {0x0D3B, 2},      {0x0EBA, 1},
    {0x0ECE, 1},    {0x1715, 1},     {0x180F, 1},      {0x1AC1, 11},
    {0x1CF7, 1},    {0x1DF6, 6},     {0x208F, 1},      {0x209D, 3},
    {0xA7CE, 2},    {0xA7D2, 1},     {0xA7D4, 1},      {0xA7DD, 1},
    {0xA7E2, 1},    {0xA7F1, 1},     {0xA82C, 1},      {0xAB6C, 2},
    {0x107BB, 5},   {0x10940, 26},   {0x10D30, 10},    {0x10D40, 10},
    {0x10D6A, 4},   {0x10EC5, 3},    {0x10ECB, 3},     {0x10ED9, 22},
    {0x10EF3, 1},   {0x10EF5, 1},    {0x10EF7, 2},     {0x10EFA, 2},
    {0x10EFD, 3},   {0x10F46, 11},   {0x10F82, 4},     {0x11070, 1},
    {0x111C9, 1},   {0x1133B, 1},    {0x113CE, 3},     {0x113D2, 1},
    {0x113E1, 2},   {0x11442, 1},    {0x11446, 1},     {0x11450, 10},
    {0x1145E, 1},   {0x116D0, 20},   {0x11839, 2},     {0x1193D, 2},
    {0x11943, 1},   {0x11950, 10},   {0x119E0, 1},     {0x11A33, 2},
    {0x11A47, 1},   {0x11A98, 2},    {0x11B0A, 1},     {0x11B60, 8},
    {0x11BF0, 10},  {0x11C3F, 1},    {0x11C50, 10},    {0x11D42, 1},
    {0x11D44, 2},   {0x11D50, 10},   {0x11D97, 1},     {0x11DA0, 10},
    {0x11DB0, 44},  {0x11DF0, 2},    {0x11F41, 2},     {0x11F50, 11},
    {0x1246F, 1},   {0x12475, 11},   {0x12550, 311},   {0x13440, 1},
    {0x13447, 15},  {0x1612F, 11},   {0x16AC0, 10},    {0x16D70, 10},
    {0x16EA0, 25},  {0x16EBB, 25},   {0x16FE4, 1},     {0x16FF2, 5},
    {0x187F8, 8},   {0x18CD6, 5},    {0x18D09, 24},    {0x18D80, 115},
    {0x18E00, 914}, {0x191A0, 51},   {0x1B123, 6},     {0x1B168, 1},
    {0x1CCF0, 10},  {0x1CF00, 46},   {0x1CF30, 23},    {0x1D6A6, 1},
    {0x1DF1F, 6},   {0x1DF2B, 87},   {0x1DF90, 7},     {0x1DFCD, 51},
    {0x1E130, 7},   {0x1E140, 10},   {0x1E2AE, 1},     {0x1E2EC, 14},
    {0x1E4EC, 14},  {0x1E5EE, 2},    {0x1E5F1, 10},    {0x1E6C0, 31},
    {0x1E6E0, 22},  {0x1E6FE, 2},    {0x1E944, 3},     {0x1E948, 3},
    {0x1E950, 10},  {0x1FBF0, 10},   {0x2B73A, 6},     {0x2B81E, 1},
    {0x2CEA2, 12},  {0x323B0, 4298}, {0x3D000, 11328},
};

static bool iree_tokenizer_word_ranges_contain(
    const iree_tokenizer_word_range_t* ranges, iree_host_size_t count,
    uint32_t codepoint) {
  iree_host_size_t low = 0;
  iree_host_size_t high = count;
  while (low < high) {
    iree_host_size_t middle = (low + high) / 2;
    const iree_tokenizer_word_range_t* range = &ranges[middle];
    if (codepoint < range->start) {
      high = middle;
    } else if (codepoint - range->start < range->length) {
      return true;
    } else {
      low = middle + 1;
    }
  }
  return false;
}

static bool iree_tokenizer_is_unicode_16_word(uint32_t codepoint) {
  iree_unicode_category_t category = iree_unicode_category(codepoint);
  if (category & (IREE_UNICODE_CATEGORY_LETTER | IREE_UNICODE_CATEGORY_MARK)) {
    return true;
  }
  if ((category & IREE_UNICODE_CATEGORY_NUMBER) &&
      iree_unicode_is_decimal(codepoint)) {
    return true;
  }
  return iree_tokenizer_word_ranges_contain(
      iree_tokenizer_word_ranges, IREE_ARRAYSIZE(iree_tokenizer_word_ranges),
      codepoint);
}

bool iree_tokenizer_is_non_ascii_word(uint32_t codepoint,
                                      iree_tokenizer_word_class_t word_class) {
  bool word = iree_tokenizer_is_unicode_16_word(codepoint);
  if (word_class == IREE_TOKENIZER_WORD_ADDED_V2 &&
      iree_tokenizer_word_ranges_contain(
          iree_tokenizer_added_word_changes,
          IREE_ARRAYSIZE(iree_tokenizer_added_word_changes), codepoint)) {
    return !word;
  }
  return word;
}
