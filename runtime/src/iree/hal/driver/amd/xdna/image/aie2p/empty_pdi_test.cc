// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/xdna/image/aie2p/empty_pdi.h"

#include <cstdint>
#include <cstring>

#include "iree/testing/gtest.h"

namespace {

uint32_t ReadU32(iree_const_byte_span_t pdi, size_t offset) {
  return (uint32_t)pdi.data[offset] | ((uint32_t)pdi.data[offset + 1] << 8) |
         ((uint32_t)pdi.data[offset + 2] << 16) |
         ((uint32_t)pdi.data[offset + 3] << 24);
}

// Each header ends with the complement of the sum of its preceding words.
void ExpectValidChecksum(iree_const_byte_span_t pdi, size_t offset,
                         size_t byte_length) {
  uint32_t sum = 0;
  for (size_t i = 0; i + 4 < byte_length; i += 4) {
    sum += ReadU32(pdi, offset + i);
  }
  EXPECT_EQ(ReadU32(pdi, offset + byte_length - 4), ~sum)
      << "header at byte " << offset;
}

TEST(EmptyPdiTest, Framing) {
  iree_const_byte_span_t pdi = iree_hal_amd_xdna_aie2p_empty_pdi();
  ASSERT_EQ(pdi.data_length, 368u);

  // SMAP identification.
  EXPECT_EQ(ReadU32(pdi, 0), 0xDDu);
  EXPECT_EQ(ReadU32(pdi, 4), 0x11223344u);
  EXPECT_EQ(ReadU32(pdi, 8), 0x55667788u);
  EXPECT_EQ(ReadU32(pdi, 12), 0x99AABBCCu);

  // Image-header table: one image and one partition at word offsets.
  EXPECT_EQ(ReadU32(pdi, 16 + 4), 1u);
  EXPECT_EQ(ReadU32(pdi, 16 + 8) * 4, 144u);
  EXPECT_EQ(ReadU32(pdi, 16 + 12), 1u);
  EXPECT_EQ(ReadU32(pdi, 16 + 16) * 4, 208u);
  EXPECT_EQ(ReadU32(pdi, 16 + 40), 0x50504449u);  // "IDPP"
  ExpectValidChecksum(pdi, 16, 128);

  // Image header naming its single partition.
  EXPECT_EQ(ReadU32(pdi, 144) * 4, 208u);
  EXPECT_EQ(ReadU32(pdi, 144 + 4), 1u);
  EXPECT_EQ(memcmp(pdi.data + 144 + 16, "aie_image", 10), 0);
  ExpectValidChecksum(pdi, 144, 64);

  // Partition header describing one CDO partition at the end of the image.
  const uint32_t storage_words = ReadU32(pdi, 208);
  EXPECT_EQ(ReadU32(pdi, 208 + 32) * 4, 336u);
  EXPECT_EQ(336u + storage_words * 4, pdi.data_length);
  EXPECT_EQ(ReadU32(pdi, 208 + 36) >> 24, 2u);  // CDO partition type.
  ExpectValidChecksum(pdi, 208, 128);
}

TEST(EmptyPdiTest, CdoHoldsOnlyNops) {
  iree_const_byte_span_t pdi = iree_hal_amd_xdna_aie2p_empty_pdi();
  ASSERT_EQ(pdi.data_length, 368u);
  const size_t cdo = 336;
  EXPECT_EQ(ReadU32(pdi, cdo + 0), 4u);           // Header words.
  EXPECT_EQ(ReadU32(pdi, cdo + 4), 0x004F4443u);  // "CDO"
  EXPECT_EQ(ReadU32(pdi, cdo + 8), 0x200u);       // CDO version 2.0.
  const uint32_t command_words = ReadU32(pdi, cdo + 12);
  EXPECT_EQ(command_words, 3u);
  ExpectValidChecksum(pdi, cdo, 20);
  // The partition length covers the header and every command word.
  EXPECT_EQ(ReadU32(pdi, 208 + 4), 5u + command_words);
  for (uint32_t i = 0; i < command_words; ++i) {
    EXPECT_EQ(ReadU32(pdi, cdo + 20 + i * 4), 0x111u) << "command " << i;
  }
}

}  // namespace
