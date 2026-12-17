// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/internal/unicode_grapheme.h"

#include "iree/base/internal/unicode_grapheme_tables.h"

// The generated table covers the 16 combinations of grapheme, Indic, and
// emoji properties outside the Hangul syllable block. These additional values
// represent algorithmic syllables and context spanning multiple scalars.
enum {
  IREE_GRAPHEME_LV = 16,
  IREE_GRAPHEME_LVT,
  IREE_GRAPHEME_LINKED_CONSONANT,
  IREE_GRAPHEME_PICTOGRAPHIC_ZWJ,
};

static uint8_t iree_unicode_grapheme_class(uint32_t codepoint) {
  if (codepoint >= 0xAC00 && codepoint <= 0xD7A3) {
    return (codepoint - 0xAC00) % 28 == 0 ? IREE_GRAPHEME_LV
                                          : IREE_GRAPHEME_LVT;
  }

  // Each run packs its inclusive end within the page and a four-bit class.
  // Search only this page. An absent suffix, often the whole page, is Other.
  uint32_t page = codepoint >> 12;
  uint32_t start = iree_grapheme_pages[page];
  uint32_t end = iree_grapheme_pages[page + 1];
  uint32_t key = (codepoint & 0xFFF) << 4;
  uint8_t result = IREE_GRAPHEME_OTHER;
  while (start < end) {
    uint32_t middle = (start + end) / 2;
    uint16_t run = iree_grapheme_runs[middle];
    if (run < key) {
      start = middle + 1;
    } else {
      result = run & 0xF;
      end = middle;
    }
  }
  return result;
}

bool iree_unicode_grapheme_advance(iree_unicode_grapheme_state_t* state,
                                   uint32_t codepoint) {
  uint8_t previous = state->suffix;
  if (codepoint >= 0x20 && codepoint < 0x7F) {
    state->suffix = IREE_GRAPHEME_OTHER;
    return previous != IREE_GRAPHEME_PREPEND;
  }
  uint8_t current = iree_unicode_grapheme_class(codepoint);
  state->suffix = current;

  // GB1, GB3-5. Zero initialization acts like a preceding control.
  if (previous <= IREE_GRAPHEME_LF || current <= IREE_GRAPHEME_LF) {
    return previous != IREE_GRAPHEME_CR || current != IREE_GRAPHEME_LF;
  }

  // GB6-8. A Hangul syllable may be spelled with conjoining jamo.
  if (previous == IREE_GRAPHEME_L &&
      (current == IREE_GRAPHEME_L || current == IREE_GRAPHEME_V ||
       current == IREE_GRAPHEME_LV || current == IREE_GRAPHEME_LVT)) {
    return false;
  }
  if ((previous == IREE_GRAPHEME_V || previous == IREE_GRAPHEME_LV) &&
      (current == IREE_GRAPHEME_V || current == IREE_GRAPHEME_T)) {
    return false;
  }
  if ((previous == IREE_GRAPHEME_T || previous == IREE_GRAPHEME_LVT) &&
      current == IREE_GRAPHEME_T) {
    return false;
  }

  // GB9. Preserve just the suffixes needed by GB9c and GB11 across arbitrarily
  // many marks. ZWJ extends an Indic conjunct but ends the emoji lookbehind.
  // ZWNJ extends a grapheme but interrupts an Indic conjunct.
  if (current == IREE_GRAPHEME_EXTEND || current == IREE_GRAPHEME_LINKER ||
      current == IREE_GRAPHEME_EXTEND_NON_INDIC ||
      current == IREE_GRAPHEME_ZWJ) {
    if (previous == IREE_GRAPHEME_PICTOGRAPHIC) {
      state->suffix = current == IREE_GRAPHEME_ZWJ
                          ? IREE_GRAPHEME_PICTOGRAPHIC_ZWJ
                          : IREE_GRAPHEME_PICTOGRAPHIC;
    } else if (current != IREE_GRAPHEME_EXTEND_NON_INDIC &&
               (previous == IREE_GRAPHEME_CONSONANT ||
                previous == IREE_GRAPHEME_LINKED_CONSONANT)) {
      state->suffix = current == IREE_GRAPHEME_LINKER
                          ? IREE_GRAPHEME_LINKED_CONSONANT
                          : previous;
    }
    return false;
  }

  // GB9a-c, GB11.
  if (current == IREE_GRAPHEME_SPACING_MARK ||
      previous == IREE_GRAPHEME_PREPEND ||
      (previous == IREE_GRAPHEME_LINKED_CONSONANT &&
       current == IREE_GRAPHEME_CONSONANT) ||
      (previous == IREE_GRAPHEME_PICTOGRAPHIC_ZWJ &&
       current == IREE_GRAPHEME_PICTOGRAPHIC)) {
    return false;
  }

  // GB12-13. A completed pair must not absorb another regional indicator.
  if (previous == IREE_GRAPHEME_REGIONAL_INDICATOR &&
      current == IREE_GRAPHEME_REGIONAL_INDICATOR) {
    state->suffix = IREE_GRAPHEME_OTHER;
    return false;
  }
  return true;
}
