// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/segmenter/punctuation_class.h"

// Sorted runs of General_Category P* in UnicodeData.txt 8.0.0, excluding
// Latin-1 and U+3040..U+9FFF. The general regex categories use newer Unicode
// data, which has both added and reclassified punctuation.
typedef struct iree_tokenizer_punctuation_range_t {
  // First codepoint in the run.
  uint32_t start : 24;
  // Number of consecutive punctuation characters (at most 47).
  uint32_t length : 8;
} iree_tokenizer_punctuation_range_t;

static const iree_tokenizer_punctuation_range_t
    iree_tokenizer_punctuation_ranges[] = {
        {0x037E, 1},  {0x0387, 1},  {0x055A, 6},  {0x0589, 2},  {0x05BE, 1},
        {0x05C0, 1},  {0x05C3, 1},  {0x05C6, 1},  {0x05F3, 2},  {0x0609, 2},
        {0x060C, 2},  {0x061B, 1},  {0x061E, 2},  {0x066A, 4},  {0x06D4, 1},
        {0x0700, 14}, {0x07F7, 3},  {0x0830, 15}, {0x085E, 1},  {0x0964, 2},
        {0x0970, 1},  {0x0AF0, 1},  {0x0DF4, 1},  {0x0E4F, 1},  {0x0E5A, 2},
        {0x0F04, 15}, {0x0F14, 1},  {0x0F3A, 4},  {0x0F85, 1},  {0x0FD0, 5},
        {0x0FD9, 2},  {0x104A, 6},  {0x10FB, 1},  {0x1360, 9},  {0x1400, 1},
        {0x166D, 2},  {0x169B, 2},  {0x16EB, 3},  {0x1735, 2},  {0x17D4, 3},
        {0x17D8, 3},  {0x1800, 11}, {0x1944, 2},  {0x1A1E, 2},  {0x1AA0, 7},
        {0x1AA8, 6},  {0x1B5A, 7},  {0x1BFC, 4},  {0x1C3B, 5},  {0x1C7E, 2},
        {0x1CC0, 8},  {0x1CD3, 1},  {0x2010, 24}, {0x2030, 20}, {0x2045, 13},
        {0x2053, 12}, {0x207D, 2},  {0x208D, 2},  {0x2308, 4},  {0x2329, 2},
        {0x2768, 14}, {0x27C5, 2},  {0x27E6, 10}, {0x2983, 22}, {0x29D8, 4},
        {0x29FC, 2},  {0x2CF9, 4},  {0x2CFE, 2},  {0x2D70, 1},  {0x2E00, 47},
        {0x2E30, 19}, {0x3001, 3},  {0x3008, 10}, {0x3014, 12}, {0x3030, 1},
        {0x303D, 1},  {0xA4FE, 2},  {0xA60D, 3},  {0xA673, 1},  {0xA67E, 1},
        {0xA6F2, 6},  {0xA874, 4},  {0xA8CE, 2},  {0xA8F8, 3},  {0xA8FC, 1},
        {0xA92E, 2},  {0xA95F, 1},  {0xA9C1, 13}, {0xA9DE, 2},  {0xAA5C, 4},
        {0xAADE, 2},  {0xAAF0, 2},  {0xABEB, 1},  {0xFD3E, 2},  {0xFE10, 10},
        {0xFE30, 35}, {0xFE54, 14}, {0xFE63, 1},  {0xFE68, 1},  {0xFE6A, 2},
        {0xFF01, 3},  {0xFF05, 6},  {0xFF0C, 4},  {0xFF1A, 2},  {0xFF1F, 2},
        {0xFF3B, 3},  {0xFF3F, 1},  {0xFF5B, 1},  {0xFF5D, 1},  {0xFF5F, 7},
        {0x10100, 3}, {0x1039F, 1}, {0x103D0, 1}, {0x1056F, 1}, {0x10857, 1},
        {0x1091F, 1}, {0x1093F, 1}, {0x10A50, 9}, {0x10A7F, 1}, {0x10AF0, 7},
        {0x10B39, 7}, {0x10B99, 4}, {0x11047, 7}, {0x110BB, 2}, {0x110BE, 4},
        {0x11140, 4}, {0x11174, 2}, {0x111C5, 5}, {0x111CD, 1}, {0x111DB, 1},
        {0x111DD, 3}, {0x11238, 6}, {0x112A9, 1}, {0x114C6, 1}, {0x115C1, 23},
        {0x11641, 3}, {0x1173C, 3}, {0x12470, 5}, {0x16A6E, 2}, {0x16AF5, 1},
        {0x16B37, 5}, {0x16B44, 1}, {0x1BC9F, 1}, {0x1DA87, 5},
};

bool iree_tokenizer_lookup_punctuation(uint32_t codepoint) {
  iree_host_size_t low = 0;
  iree_host_size_t high = IREE_ARRAYSIZE(iree_tokenizer_punctuation_ranges);
  while (low < high) {
    iree_host_size_t mid = low + (high - low) / 2;
    iree_tokenizer_punctuation_range_t range =
        iree_tokenizer_punctuation_ranges[mid];
    if (codepoint < range.start) {
      high = mid;
    } else if (codepoint - range.start >= range.length) {
      low = mid + 1;
    } else {
      return true;
    }
  }
  return false;
}
