// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/device/profile.h"

#include "iree/schemas/xdna_executable.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

TEST(XdnaDeviceProfileTest, ResolvesExactStrixHaloPciRevision) {
  const loom_xdna_device_profile_t* profile = nullptr;
  IREE_ASSERT_OK(
      loom_xdna_device_profile_resolve_pci(0x1022, 0x17F0, 0x11, &profile));
  ASSERT_NE(profile, nullptr);
  EXPECT_STREQ(profile->key, "amd.xdna.strix_halo.17f0_11");
  EXPECT_STREQ(profile->display_name, "NPU Strix Halo");
  EXPECT_EQ(profile->identity, UINT64_C(0x535848414C4F0001));
  EXPECT_EQ(profile->firmware_abi_identity, UINT64_C(0x4E5055320006000C));
  EXPECT_EQ(profile->firmware_protocol_major, 6u);
  EXPECT_EQ(profile->firmware_protocol_minor, 12u);

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      loom_xdna_device_profile_resolve_pci(0x1022, 0x17F0, 0x12, &profile));
  EXPECT_EQ(profile, nullptr);
}

TEST(XdnaDeviceProfileTest, ResolvesExactStrixPciRevision) {
  const loom_xdna_device_profile_t* profile = nullptr;
  IREE_ASSERT_OK(
      loom_xdna_device_profile_resolve_pci(0x1022, 0x17F0, 0x10, &profile));
  ASSERT_NE(profile, nullptr);
  EXPECT_STREQ(profile->key, "amd.xdna.strix.17f0_10");
  EXPECT_STREQ(profile->display_name, "NPU Strix");
  EXPECT_EQ(profile->identity, UINT64_C(0x5354524958000001));
  EXPECT_EQ(profile->firmware_abi_identity, UINT64_C(0x4E5055320006000C));
  EXPECT_EQ(profile->firmware_protocol_major, 6u);
  EXPECT_EQ(profile->firmware_protocol_minor, 12u);
  EXPECT_EQ(loom_xdna_device_profile_lookup(IREE_SV("amd.xdna.strix.17f0_10")),
            profile);
}

TEST(XdnaDeviceProfileTest, ResolvesExactPhoenixPciRevision) {
  const loom_xdna_device_profile_t* profile = nullptr;
  IREE_ASSERT_OK(
      loom_xdna_device_profile_resolve_pci(0x1022, 0x1502, 0x00, &profile));
  ASSERT_NE(profile, nullptr);
  EXPECT_STREQ(profile->key, "amd.xdna.phoenix.1502_00");
  EXPECT_STREQ(profile->display_name, "NPU Phoenix");
  EXPECT_EQ(profile->identity, IREE_XDNA_ELF_PROFILE_AIE2);
  EXPECT_EQ(profile->identity, UINT64_C(0x4149453200000001));
  EXPECT_EQ(profile->firmware_abi_identity,
            IREE_XDNA_ELF_ABI_NPU1_TRANSACTION_0_1);
  EXPECT_EQ(profile->firmware_abi_identity, UINT64_C(0x4E50553100050008));
  EXPECT_EQ(profile->firmware_protocol_major, 5u);
  EXPECT_EQ(profile->firmware_protocol_minor, 8u);
  EXPECT_EQ(profile->transaction_device_generation, 3u);
  EXPECT_EQ(profile->transaction_format_major, 0u);
  EXPECT_EQ(profile->transaction_format_minor, 1u);
  EXPECT_EQ(profile->execution_capability_bits,
            LOOM_XDNA_EXECUTION_CAPABILITY_TRANSACTION_INTERPRETER_V1);
  EXPECT_EQ(profile->execution_capability_bits &
                LOOM_XDNA_EXECUTION_CAPABILITY_ELF_INSTRUCTIONS,
            0u);
  EXPECT_EQ(profile->firmware_heap_byte_length, 64u * 1024u * 1024u);
  EXPECT_EQ(profile->dma_byte_offset, UINT32_C(0x80000000));
  EXPECT_EQ(profile->dma_address_bit_count, 48u);
  EXPECT_EQ(profile->array_family, loom_xdna_npu1_array_family());
  EXPECT_EQ(profile->physical_column_origin, 1u);
  EXPECT_EQ(profile->available_column_mask, UINT64_C(0xF));
  EXPECT_EQ(profile->minimum_partition_column_count, 1u);
  EXPECT_EQ(profile->raw_column_origin, 0u);
  EXPECT_EQ(profile->raw_column_count, 5u);
  EXPECT_EQ(profile->raw_column_mask, UINT64_C(0x1F));
  EXPECT_EQ(profile->raw_row_count, 6u);
  EXPECT_EQ(profile->raw_memory_row_count, 1u);
  EXPECT_EQ(profile->transaction_header_column_count, 5u);
  EXPECT_EQ(profile->limits.minimum_device_memory_alignment, 32u * 1024u);
  EXPECT_EQ(profile->limits.instruction_address_alignment, 32u * 1024u);
  EXPECT_EQ(profile->limits.instruction_byte_length_granularity, 4u);
  EXPECT_EQ(profile->limits.hardware_context_limit, 6u);
  EXPECT_EQ(profile->limits.context_limit, 32u);
  EXPECT_TRUE(profile->limits.temporal_contexts_only);
  EXPECT_EQ(
      loom_xdna_device_profile_lookup(IREE_SV("amd.xdna.phoenix.1502_00")),
      profile);

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      loom_xdna_device_profile_resolve_pci(0x1022, 0x1502, 0x01, &profile));
  EXPECT_EQ(profile, nullptr);
}

TEST(XdnaDeviceProfileTest, ResolvesSerializedIdentityWithoutFallback) {
  const loom_xdna_device_profile_t* profile = nullptr;
  IREE_ASSERT_OK(loom_xdna_device_profile_resolve_identity(
      UINT64_C(0x5354524958000001), 1, UINT64_C(0x4E5055320006000C), &profile));
  EXPECT_EQ(profile->array_family, loom_xdna_npu2_array_family());
  EXPECT_STREQ(profile->key, "amd.xdna.strix.17f0_10");

  IREE_ASSERT_OK(loom_xdna_device_profile_resolve_identity(
      UINT64_C(0x535848414C4F0001), 1, UINT64_C(0x4E5055320006000C), &profile));
  EXPECT_EQ(profile->array_family, loom_xdna_npu2_array_family());
  EXPECT_STREQ(profile->key, "amd.xdna.strix_halo.17f0_11");

  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        loom_xdna_device_profile_resolve_identity(
                            UINT64_C(0x535848414C4F0001), 2,
                            UINT64_C(0x4E5055320006000C), &profile));
}

TEST(XdnaDeviceProfileTest, AcceptsOnlyPlaceablePhoenixPartitions) {
  const loom_xdna_device_profile_t* profile = nullptr;
  IREE_ASSERT_OK(
      loom_xdna_device_profile_resolve_pci(0x1022, 0x1502, 0x00, &profile));
  for (uint16_t width = 1; width <= 4; ++width) {
    for (uint16_t origin = 1; origin + width <= 5; ++origin) {
      IREE_EXPECT_OK(
          loom_xdna_device_profile_validate_partition(profile, origin, width));
    }
  }
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      loom_xdna_device_profile_validate_partition(profile, 0, 1));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      loom_xdna_device_profile_validate_partition(profile, 4, 2));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      loom_xdna_device_profile_validate_partition(profile, 1, 0));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      loom_xdna_device_profile_validate_partition(profile, 1, 5));
}

TEST(XdnaDeviceProfileTest, AcceptsEveryContiguousPhysicalPartitionFit) {
  for (uint8_t revision : {0x10, 0x11, 0x20}) {
    const loom_xdna_device_profile_t* profile = nullptr;
    IREE_ASSERT_OK(loom_xdna_device_profile_resolve_pci(0x1022, 0x17F0,
                                                        revision, &profile));
    for (uint16_t width = 1; width <= 8; ++width) {
      for (uint16_t origin = 0; origin + width <= 8; ++origin) {
        IREE_EXPECT_OK(loom_xdna_device_profile_validate_partition(
            profile, origin, width));
      }
    }
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_OUT_OF_RANGE,
        loom_xdna_device_profile_validate_partition(profile, 7, 2));
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_OUT_OF_RANGE,
        loom_xdna_device_profile_validate_partition(profile, 0, 0));
  }
}

}  // namespace
