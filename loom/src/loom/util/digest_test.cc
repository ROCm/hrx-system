// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/util/digest.h"

#include <string>

#include "iree/testing/gtest.h"

namespace {

std::string Hex(const loom_sha256_t& digest) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string value(sizeof(digest.bytes) * 2, '0');
  for (iree_host_size_t i = 0; i < sizeof(digest.bytes); ++i) {
    value[i * 2] = kDigits[digest.bytes[i] >> 4];
    value[i * 2 + 1] = kDigits[digest.bytes[i] & 0x0f];
  }
  return value;
}

loom_sha256_t Digest(iree_string_view_t value) {
  loom_sha256_t digest;
  loom_sha256_compute(iree_make_const_byte_span(value.data, value.size),
                      &digest);
  return digest;
}

TEST(DigestTest, StandardVectors) {
  EXPECT_EQ(Hex(Digest(IREE_SV(""))),
            "e3b0c44298fc1c149afbf4c8996fb924"
            "27ae41e4649b934ca495991b7852b855");
  EXPECT_EQ(Hex(Digest(IREE_SV("abc"))),
            "ba7816bf8f01cfea414140de5dae2223"
            "b00361a396177a9cb410ff61f20015ad");
  EXPECT_EQ(Hex(Digest(IREE_SV("abcdbcdecdefdefgefghfghighijhijk"
                               "ijkljklmklmnlmnomnopnopq"))),
            "248d6a61d20638b8e5c026930c3e6039"
            "a33ce45964ff2167f6ecedd419db06c1");
  EXPECT_EQ(Hex(Digest(IREE_SV("abcdefghbcdefghicdefghijdefghijkefghijkl"
                               "fghijklmghijklmnhijklmnoijklmnopjklmnopq"
                               "klmnopqrlmnopqrsmnopqrstnopqrstu"))),
            "cf5b16a778af8380036ce59e7b049237"
            "0b249b11e8f07a51afac45037afee9d1");
  const std::string million(1'000'000, 'a');
  EXPECT_EQ(Hex(Digest(iree_make_string_view(million.data(), million.size()))),
            "cdc76e5c9914fb9281a1c7e284d73e67"
            "f1809a48a497200e046d39ccc7112cd0");
}

TEST(DigestTest, CompleteIdentityComparison) {
  const auto first = Digest(IREE_SV("first"));
  auto second = first;
  EXPECT_TRUE(loom_sha256_equal(&first, &second));
  second.bytes[31] ^= 1;
  EXPECT_FALSE(loom_sha256_equal(&first, &second));
}

TEST(DigestTest, SplitInputWithDistinctBlocks) {
  // SHA-256 of bytes 0..246 and 0..247. After three distinct blocks the
  // 55-byte tail fits the length field and the 56-byte tail spills it.
  constexpr const char* kExpected[] = {
      "4b96ec3b91e9f764ac0227ca7df451bd8294cd46298047b43b960ae1c0b0afc5",
      "c6fefe1bfbe6f5364bf0e40447ffca27fde55f1cd815e1fa3bafb46a41c91749",
  };
  alignas(16) uint8_t storage[248 + 15];
  for (iree_host_size_t offset = 0; offset < 16; ++offset) {
    uint8_t* data = storage + offset;
    for (iree_host_size_t i = 0; i < 248; ++i) {
      data[i] = static_cast<uint8_t>(i);
    }
    for (iree_host_size_t length = 247; length <= 248; ++length) {
      for (iree_host_size_t split = 0; split <= 64; ++split) {
        loom_sha256_state_t state;
        loom_sha256_initialize(&state);
        loom_sha256_update(&state, iree_make_const_byte_span(data, split));
        loom_sha256_update(&state, iree_const_byte_span_empty());
        loom_sha256_update(
            &state, iree_make_const_byte_span(data + split, length - split));
        loom_sha256_t actual;
        loom_sha256_finalize(&state, &actual);
        ASSERT_EQ(Hex(actual), kExpected[length - 247])
            << "offset=" << offset << " length=" << length
            << " split=" << split;
      }
    }
  }
}

TEST(DigestTest, SingleByteUpdatesMatchCompleteInput) {
  uint8_t bytes[257];
  for (iree_host_size_t i = 0; i < sizeof(bytes); ++i) {
    bytes[i] = static_cast<uint8_t>(i * 37u + 11u);
  }
  for (iree_host_size_t length = 0; length <= sizeof(bytes); ++length) {
    loom_sha256_t expected;
    loom_sha256_compute(iree_make_const_byte_span(bytes, length), &expected);

    loom_sha256_state_t state;
    loom_sha256_initialize(&state);
    for (iree_host_size_t i = 0; i < length; ++i) {
      loom_sha256_update(&state, iree_make_const_byte_span(bytes + i, 1));
    }
    loom_sha256_t actual;
    loom_sha256_finalize(&state, &actual);
    ASSERT_EQ(Hex(actual), Hex(expected)) << "length=" << length;
  }
}

}  // namespace
