// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "binding/hip/device_properties.h"

#include <climits>
#include <cstring>
#include <string>

#include "iree/testing/gtest.h"

namespace {

TEST(HipDevicePropertiesTest, ParsesThreeAndFourDigitTargets) {
  int architecture = -1;
  EXPECT_TRUE(iree_hip_parse_gcn_arch_name("gfx942", &architecture));
  EXPECT_EQ(942, architecture);
  EXPECT_TRUE(
      iree_hip_parse_gcn_arch_name("gfx1100:sramecc+:xnack-", &architecture));
  EXPECT_EQ(1100, architecture);
  EXPECT_TRUE(iree_hip_parse_gcn_arch_name("gfx90a:xnack+", &architecture));
  EXPECT_EQ(910, architecture);
  EXPECT_TRUE(iree_hip_parse_gcn_arch_name("gfx1250-strict", &architecture));
  EXPECT_EQ(1250, architecture);
}

TEST(HipDevicePropertiesTest, RejectsMalformedAndOutOfRangeTargets) {
  int architecture = -1;
  EXPECT_FALSE(iree_hip_parse_gcn_arch_name(nullptr, &architecture));
  EXPECT_FALSE(iree_hip_parse_gcn_arch_name("", &architecture));
  EXPECT_FALSE(iree_hip_parse_gcn_arch_name("gfx", &architecture));
  EXPECT_FALSE(iree_hip_parse_gcn_arch_name("gfx11x0", &architecture));
  EXPECT_FALSE(iree_hip_parse_gcn_arch_name("gfx2147483648", &architecture));
  EXPECT_FALSE(iree_hip_parse_gcn_arch_name("gfx942:unknown+", &architecture));
  EXPECT_EQ(-1, architecture);
  EXPECT_FALSE(iree_hip_parse_gcn_arch_name("gfx942", nullptr));
}

TEST(HipDevicePropertiesTest, AmdUuidMatchesRocrHexCharacters) {
  iree_hal_physical_device_identity_t identity = {
      .uuid = {{0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10}},
      .flags = IREE_HAL_PHYSICAL_DEVICE_IDENTITY_FLAG_UUID,
  };
  uint8_t bytes[16] = {};
  iree_hip_format_device_uuid(IREE_SV("amd"), &identity, bytes);
  EXPECT_EQ(std::string(reinterpret_cast<const char*>(bytes), sizeof(bytes)),
            "fedcba9876543210");
  identity.uuid = {{0x01, 0x23}};
  iree_hip_format_device_uuid(IREE_SV("amd"), &identity, bytes);
  EXPECT_EQ(std::string(reinterpret_cast<const char*>(bytes), sizeof(bytes)),
            "0123000000000000");
}

TEST(HipDevicePropertiesTest, OtherProvidersPreserveOpaqueUuidBytes) {
  const iree_hal_physical_device_identity_t identity = {
      .uuid = {{0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc,
                0xba, 0x98, 0x76, 0x54, 0x32, 0x10}},
      .flags = IREE_HAL_PHYSICAL_DEVICE_IDENTITY_FLAG_UUID,
  };
  uint8_t bytes[16] = {};
  iree_hip_format_device_uuid(IREE_SV("vulkan"), &identity, bytes);
  EXPECT_EQ(std::memcmp(bytes, identity.uuid.bytes, sizeof(bytes)), 0);
}

TEST(HipDevicePropertiesTest, MissingUuidClearsEveryByte) {
  iree_hal_physical_device_identity_t identity = {
      .flags = IREE_HAL_PHYSICAL_DEVICE_IDENTITY_FLAG_PCI_ADDRESS,
  };
  std::memset(identity.uuid.bytes, 0xFF, sizeof(identity.uuid.bytes));
  uint8_t bytes[16];
  std::memset(bytes, 0xA5, sizeof(bytes));
  iree_hip_format_device_uuid(IREE_SV("amd"), &identity, bytes);
  for (uint8_t byte : bytes) {
    EXPECT_EQ(0, byte);
  }
}

}  // namespace
