// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/pci_product_ids.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include "gtest/gtest.h"

namespace {

// Representative libdrm parent/child records, deliberately out of key order.
// This is the database pci_product_names_test.ids feeds to the generator, so
// the embedded and runtime lookups are held to the same expectations.
// Returns a path for a scratch file in the test's temporary directory.
std::filesystem::path TempPath(const char* name) {
  const char* test_directory = std::getenv("TEST_TMPDIR");
  return (test_directory ? std::filesystem::path(test_directory)
                         : std::filesystem::temp_directory_path()) /
         name;
}

constexpr char kDatabase[] =
    "# Representative libdrm parent/child records, out of key order.\n"
    "1.0.0\n"
    "1586, C1, Shared GPU name\n"
    "\t1028, 0002, Board \"two\" \xCE\xBC\n"
    "\t1028, 0001, Shared GPU name\n"
    "\t1028, 0002, Shadowed board name\n"
    "1586, C2, Second revision\n"
    "\t1028, 0002, Other board\n"
    "1586, C1, Shadowed device name\n"
    "\t1028, 0003, Child of shadowed device\n"
    "0000, 00, First device\n"
    "FFFF, FF, Last device\n";

class PciProductIdsTest : public ::testing::Test {
 protected:
  void TearDown() override { amdf_pci_ids_release(&ids_); }

  void Parse(const std::string& text) {
    amdf_pci_ids_release(&ids_);
    ASSERT_TRUE(amdf_pci_ids_parse(text.data(), text.size(), &ids_));
  }

  const char* Lookup(uint32_t device, uint32_t revision,
                     uint32_t subsystem_vendor = 0,
                     uint32_t subsystem_device = 0) const {
    amdf_pci_info_t pci = {
        .vendor_id = 0x1002,
        .device_id = device,
        .subsystem_vendor_id = subsystem_vendor,
        .subsystem_device_id = subsystem_device,
        .revision_id = revision,
    };
    return amdf_pci_ids_lookup(&ids_, &pci);
  }

  amdf_pci_ids_t ids_ = {};
};

TEST_F(PciProductIdsTest, FirstBoardMatchOverridesOnlyItsParent) {
  Parse(kDatabase);
  EXPECT_STREQ(Lookup(0x1586, 0xC1, 0x1028, 2), "Board \"two\" \xCE\xBC");
  EXPECT_STREQ(Lookup(0x1586, 0xC2, 0x1028, 2), "Other board");
  EXPECT_STREQ(Lookup(0x1586, 0xC1, 0x1028, 3), "Shared GPU name");
  EXPECT_STREQ(Lookup(0x1586, 0xC1, 0x1029, 2), "Shared GPU name");
}

TEST_F(PciProductIdsTest, FirstRecordOfADeviceWinsWithItsBoards) {
  Parse(kDatabase);
  EXPECT_STREQ(Lookup(0x1586, 0xC1), "Shared GPU name");
  // The boards of the shadowed second record are never consulted.
  EXPECT_STREQ(Lookup(0x1586, 0xC1, 0x1028, 3), "Shared GPU name");
}

TEST_F(PciProductIdsTest, FindsEveryRecordAndRejectsMisses) {
  Parse(kDatabase);
  EXPECT_STREQ(Lookup(0xFFFF, 0xFF), "Last device");
  EXPECT_STREQ(Lookup(0, 0), "First device");
  EXPECT_EQ(Lookup(1, 0), nullptr);
  EXPECT_EQ(Lookup(0x1586, 0xC3), nullptr);
  EXPECT_EQ(Lookup(0x1586, 0x1C1), nullptr);
}

TEST_F(PciProductIdsTest, LookupsAgreeAfterRepeatedUse) {
  Parse(kDatabase);
  const char* name = Lookup(0x1586, 0xC1);
  ASSERT_STREQ(name, "Shared GPU name");
  EXPECT_EQ(Lookup(0x1586, 0xC1), name);
  EXPECT_STREQ(Lookup(0, 0), "First device");
  EXPECT_STREQ(name, "Shared GPU name");
}

TEST_F(PciProductIdsTest, AcceptsCarriageReturnsAndMissingFinalNewline) {
  Parse("1.0.0\r\n1114,\tC2,\tAMD Radeon 860M Graphics\r\n130A, 00, R6");
  EXPECT_STREQ(Lookup(0x1114, 0xC2), "AMD Radeon 860M Graphics");
  EXPECT_STREQ(Lookup(0x130A, 0), "R6");
}

TEST_F(PciProductIdsTest, SkipsMalformedRecordsAndComments) {
  Parse(
      "# comment\n"
      "\n"
      "1.0.0\n"
      "not a record\n"
      "1, 2\n"
      "10000, 00, Device identifier too wide\n"
      "1114, 100, Revision too wide\n"
      "1114, C2, Good name\n"
      "\t# indented comment\n"
      "\t   \n"
      "\t1028, 10000, Board device too wide\n"
      "\tbogus\n"
      "\t1028, 0007, Good board\n");
  EXPECT_STREQ(Lookup(0x1114, 0xC2), "Good name");
  EXPECT_STREQ(Lookup(0x1114, 0xC2, 0x1028, 7), "Good board");
  EXPECT_EQ(Lookup(0x1, 0x2), nullptr);
  EXPECT_EQ(Lookup(0x1114, 0x100), nullptr);
}

TEST_F(PciProductIdsTest, RequiresTheSupportedVersion) {
  Parse("2.0.0\n1114, C2, Name\n");
  EXPECT_EQ(Lookup(0x1114, 0xC2), nullptr);
  Parse("1114, C2, Name\n");
  EXPECT_EQ(Lookup(0x1114, 0xC2), nullptr);
  Parse("");
  EXPECT_EQ(Lookup(0x1114, 0xC2), nullptr);
}

TEST_F(PciProductIdsTest, RejectsNamesThatCannotBeEndpointNames) {
  Parse(std::string("1.0.0\n1114, C2, ") +
        std::string(AMDF_ENDPOINT_NAME_CAPACITY - 1, 'a') + "\n1114, C3, " +
        std::string(AMDF_ENDPOINT_NAME_CAPACITY, 'b') +
        "\n1114, C4, bell\a\n1114, C5,\n1114, C6, \t \n");
  const std::string longest_name(AMDF_ENDPOINT_NAME_CAPACITY - 1, 'a');
  ASSERT_NE(Lookup(0x1114, 0xC2), nullptr);
  EXPECT_STREQ(Lookup(0x1114, 0xC2), longest_name.c_str());
  EXPECT_EQ(Lookup(0x1114, 0xC3), nullptr);
  EXPECT_EQ(Lookup(0x1114, 0xC4), nullptr);
  EXPECT_EQ(Lookup(0x1114, 0xC5), nullptr);
  EXPECT_EQ(Lookup(0x1114, 0xC6), nullptr);
}

TEST_F(PciProductIdsTest, RejectsDatabasesContainingNul) {
  const std::string text("1.0.0\n1114, C2, Na\0me\n", 22);
  EXPECT_FALSE(amdf_pci_ids_parse(text.data(), text.size(), &ids_));
  EXPECT_EQ(ids_.lines, nullptr);
  EXPECT_EQ(ids_.length, 0u);
}

TEST_F(PciProductIdsTest, EmptyDatabaseNamesNothing) {
  EXPECT_EQ(Lookup(0x1114, 0xC2), nullptr);
}

TEST_F(PciProductIdsTest, LoadsFilesAndRejectsMissingOnes) {
  const std::filesystem::path path = TempPath("amdf_pci_ids_test.ids");
  {
    std::ofstream file(path, std::ios::binary);
    file << kDatabase;
  }
  ASSERT_TRUE(amdf_pci_ids_load_file(path.string().c_str(), &ids_));
  EXPECT_STREQ(Lookup(0xFFFF, 0xFF), "Last device");
  amdf_pci_ids_release(&ids_);
  std::filesystem::remove(path);

  EXPECT_FALSE(amdf_pci_ids_load_file(path.string().c_str(), &ids_));
  EXPECT_EQ(ids_.lines, nullptr);
}

TEST_F(PciProductIdsTest, LoadsDatabasesLargerThanTheInitialBuffer) {
  std::string text = "1.0.0\n";
  for (uint32_t device = 0; device < 8192; ++device) {
    char record[64];
    snprintf(record, sizeof(record), "%04X, 00, Generated device %u\n", device,
             device);
    text += record;
  }
  ASSERT_GT(text.size(), 64u * 1024u);
  const std::filesystem::path path = TempPath("amdf_pci_ids_large_test.ids");
  {
    std::ofstream file(path, std::ios::binary);
    file << text;
  }
  ASSERT_TRUE(amdf_pci_ids_load_file(path.string().c_str(), &ids_));
  std::filesystem::remove(path);
  EXPECT_STREQ(Lookup(8191, 0), "Generated device 8191");
  EXPECT_STREQ(Lookup(0, 0), "Generated device 0");
}

}  // namespace
