// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_NORMALIZER_PRECOMPILED_TEST_UTIL_H_
#define IREE_TOKENIZER_NORMALIZER_PRECOMPILED_TEST_UTIL_H_

#include <initializer_list>
#include <string_view>
#include <utility>
#include <vector>

#include "iree/base/api.h"

namespace iree::tokenizer::testing {

// Builds a small SentencePiece double-array trie. Each node gets a fresh
// aligned block with a leaf at slot zero and edges at slots 1 through 255.
// A shared prefix can have both its own replacement and longer descendants.
inline std::vector<uint8_t> MakeCharsmap(
    std::initializer_list<std::pair<std::string_view, std::string_view>>
        mappings) {
  std::vector<uint32_t> trie(512);
  std::vector<uint8_t> pool;
  // Encode the root's offset of 256 using the shifted form.
  trie[0] = (1u << 10) | (1u << 9);
  for (const auto& [key, replacement] : mappings) {
    uint32_t base = 256;
    uint32_t node = 0;
    for (uint8_t byte : key) {
      node = base ^ byte;
      if (!trie[node]) {
        uint32_t child = static_cast<uint32_t>(trie.size());
        trie.resize(child + 256);
        trie[node] = byte | ((node ^ child) << 10);
      }
      base = node ^ (trie[node] >> 10);
    }
    trie[node] |= 1u << 8;
    trie[base] = 0x80000000u | static_cast<uint32_t>(pool.size());
    pool.insert(pool.end(), replacement.begin(), replacement.end());
    pool.push_back(0);
  }

  uint32_t trie_bytes = static_cast<uint32_t>(trie.size() * sizeof(uint32_t));
  std::vector<uint8_t> result(sizeof(uint32_t) + trie_bytes);
  iree_unaligned_store_le_u32(result.data(), trie_bytes);
  for (size_t i = 0; i < trie.size(); ++i) {
    iree_unaligned_store_le_u32(result.data() + (1 + i) * sizeof(uint32_t),
                                trie[i]);
  }
  result.insert(result.end(), pool.begin(), pool.end());
  return result;
}

}  // namespace iree::tokenizer::testing

#endif  // IREE_TOKENIZER_NORMALIZER_PRECOMPILED_TEST_UTIL_H_
