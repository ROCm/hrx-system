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
}

TEST(DigestTest, CompleteIdentityComparison) {
  const auto first = Digest(IREE_SV("first"));
  auto second = first;
  EXPECT_TRUE(loom_sha256_equal(&first, &second));
  second.bytes[31] ^= 1;
  EXPECT_FALSE(loom_sha256_equal(&first, &second));
}

TEST(DigestTest, IncrementalInputMatchesCompleteBytes) {
  const auto expected = Digest(IREE_SV("split across digest blocks and calls"));
  loom_sha256_state_t state;
  loom_sha256_initialize(&state);
  for (const auto part : {IREE_SV("split "), IREE_SV("across digest "),
                          IREE_SV("blocks and calls")}) {
    loom_sha256_update(&state, iree_make_const_byte_span(part.data, part.size));
  }
  loom_sha256_t actual;
  loom_sha256_finalize(&state, &actual);
  EXPECT_TRUE(loom_sha256_equal(&expected, &actual));
}

TEST(DigestTest, MultiBlockDirectAndUnalignedChunksMatchStandardVector) {
  // NIST FIPS 180-4 2-block vector.
  EXPECT_EQ(Hex(Digest(IREE_SV(
                "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijkl"
                "mnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"))),
            "cf5b16a778af8380036ce59e7b049237"
            "0b249b11e8f07a51afac45037afee9d1");

  // NIST FIPS 180-4 long vector: 1,000,000 repetitions of 'a'.
  std::string million(1000000, 'a');
  const auto full =
      Digest(iree_make_string_view(million.data(), million.size()));
  EXPECT_EQ(Hex(full),
            "cdc76e5c9914fb9281a1c7e284d73e67"
            "f1809a48a497200e046d39ccc7112cd0");

  // Unaligned chunk sizes crossing partial and direct multi-block boundaries.
  loom_sha256_state_t state;
  loom_sha256_initialize(&state);
  const iree_host_size_t chunks[] = {13, 193, 51, 256, 7, 1024};
  iree_host_size_t offset = 0;
  for (iree_host_size_t step = 0; offset < million.size(); ++step) {
    const iree_host_size_t remaining = million.size() - offset;
    const iree_host_size_t length =
        iree_min(chunks[step % IREE_ARRAYSIZE(chunks)], remaining);
    loom_sha256_update(
        &state, iree_make_const_byte_span(million.data() + offset, length));
    offset += length;
  }
  loom_sha256_t chunked;
  loom_sha256_finalize(&state, &chunked);
  EXPECT_TRUE(loom_sha256_equal(&full, &chunked));
}

TEST(DigestTest, BlockBoundariesAndUnalignedInputsMatchByteWise) {
  std::string storage(280, '\0');
  for (iree_host_size_t i = 0; i < storage.size(); ++i) {
    storage[i] = static_cast<char>((i * 37u + 11u) & 0xffu);
  }
  for (iree_host_size_t length = 0; length <= 257; ++length) {
    const iree_host_size_t offset = length & 15u;
    const uint8_t* ptr =
        reinterpret_cast<const uint8_t*>(storage.data()) + offset;
    loom_sha256_t one_shot;
    loom_sha256_compute(iree_make_const_byte_span(ptr, length), &one_shot);

    loom_sha256_state_t state;
    loom_sha256_initialize(&state);
    for (iree_host_size_t i = 0; i < length; ++i) {
      loom_sha256_update(&state, iree_make_const_byte_span(ptr + i, 1));
    }
    loom_sha256_t byte_wise;
    loom_sha256_finalize(&state, &byte_wise);
    EXPECT_TRUE(loom_sha256_equal(&one_shot, &byte_wise))
        << "length=" << length << " offset=" << offset;
  }
}

}  // namespace
