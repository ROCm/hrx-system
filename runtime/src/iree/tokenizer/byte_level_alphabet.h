// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// GPT-2 ByteLevel represents every byte by a visible Unicode character.
// This makes vocabulary entries printable and allows BPE to merge arbitrary
// byte strings by concatenating their UTF-8 spellings.
//
// The 188 visible ASCII (0x21-0x7E) and Latin-1 (0xA1-0xAC, 0xAE-0xFF)
// bytes map to the code points with the same numeric value. Only the ASCII
// spellings occupy a single UTF-8 byte.
//
// GPT-2 assigns the remaining 68 bytes to consecutive code points in byte
// order. Three ranges therefore describe both directions of the mapping.
//
//   0x00-0x20 -> U+0100-U+0120  C0 controls and space
//   0x7F-0xA0 -> U+0121-U+0142  DEL, C1 controls, and non-breaking space
//        0xAD -> U+0143         Soft hyphen
//
// The most commonly seen mapped character is U+0120 (Ġ), which represents
// a space (0x20) and appears as a word-boundary marker in GPT-2 vocabularies.
// Similarly, U+010A (Ċ) represents newline (0x0A).
//
// See bytes_to_unicode in
// https://github.com/openai/gpt-2/blob/master/src/encoder.py and the Hugging
// Face ByteLevel pre-tokenizer and decoder.

#ifndef IREE_TOKENIZER_BYTE_LEVEL_ALPHABET_H_
#define IREE_TOKENIZER_BYTE_LEVEL_ALPHABET_H_

#include <stdbool.h>
#include <stdint.h>

// These characters contribute the same byte in literal and encoded text.
static inline bool iree_tokenizer_byte_level_is_ascii_identity(
    uint32_t codepoint) {
  return codepoint >= 0x21 && codepoint <= 0x7E;
}

// Returns the UTF-8 spelling length of one input byte.
static inline uint8_t iree_tokenizer_byte_level_width(uint8_t byte) {
  return iree_tokenizer_byte_level_is_ascii_identity(byte) ? 1 : 2;
}

// Writes exactly iree_tokenizer_byte_level_width(byte) bytes to |buffer|
// and returns that length. The caller may always reserve two bytes.
static inline uint8_t iree_tokenizer_byte_level_encode_byte(uint8_t byte,
                                                            char* buffer) {
  if (iree_tokenizer_byte_level_is_ascii_identity(byte)) {
    buffer[0] = (char)byte;
    return 1;
  }
  uint32_t codepoint = byte;
  if (byte <= 0x20) {
    codepoint = 0x100 + byte;
  } else if (byte <= 0xA0) {
    codepoint = 0x121 + (byte - 0x7F);
  } else if (byte == 0xAD) {
    codepoint = 0x143;
  }
  buffer[0] = (char)(0xC0 | (codepoint >> 6));
  buffer[1] = (char)(0x80 | (codepoint & 0x3F));
  return 2;
}

// Returns the original byte, or -1 for a codepoint outside the alphabet.
static inline int32_t iree_tokenizer_byte_level_decode_byte(
    uint32_t codepoint) {
  if (codepoint >= 0x100 && codepoint <= 0x143) {
    if (codepoint <= 0x120) {
      return (int32_t)codepoint - 0x100;
    }
    return codepoint == 0x143 ? 0xAD : 0x7F + ((int32_t)codepoint - 0x121);
  }
  if (iree_tokenizer_byte_level_is_ascii_identity(codepoint) ||
      (codepoint >= 0xA1 && codepoint <= 0xFF && codepoint != 0xAD)) {
    return (int32_t)codepoint;
  }
  return -1;
}

#endif  // IREE_TOKENIZER_BYTE_LEVEL_ALPHABET_H_
