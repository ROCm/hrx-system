// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/spill_file.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

namespace fs = std::filesystem;

class SpillFileTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    directory_ = fs::path(::testing::TempDir()) /
                 (std::string("spill_file_") + info->name() + "_" +
                  std::to_string(loom_runtime_spill_process_id()));
    fs::remove_all(directory_);
    fs::create_directories(directory_);
  }

  void TearDown() override { fs::remove_all(directory_); }

  std::string Directory() const { return directory_.generic_string(); }

  std::string Path(const char* name, uint32_t shard,
                   uint64_t generation) const {
    iree_string_builder_t builder;
    iree_string_builder_initialize(iree_allocator_system(), &builder);
    const std::string directory = Directory();
    IREE_CHECK_OK(loom_runtime_spill_file_format_path(
        iree_make_string_view(directory.data(), directory.size()),
        iree_make_cstring_view(name), shard, generation, &builder));
    std::string path(iree_string_builder_buffer(&builder),
                     iree_string_builder_size(&builder));
    iree_string_builder_deinitialize(&builder);
    return path;
  }

  std::vector<uint8_t> Payload(size_t length) const {
    std::vector<uint8_t> data(length);
    for (size_t i = 0; i < length; ++i) {
      data[i] = static_cast<uint8_t>(i * 31 + 7);
    }
    return data;
  }

  static constexpr uint64_t kIdentity = 0x1234;
  static constexpr char kTag[] = "conversation";

  static iree_status_t Write(const std::string& path, uint64_t generation,
                             const uint8_t* data, size_t length) {
    return loom_runtime_spill_file_write(
        path.c_str(), generation, kIdentity,
        iree_make_const_byte_span(kTag, sizeof(kTag)), data, length);
  }

  static iree_status_t Read(const std::string& path, uint64_t generation,
                            size_t length, uint8_t* data) {
    return loom_runtime_spill_file_read(path.c_str(), generation, kIdentity,
                                        sizeof(kTag), length, data);
  }

  static std::vector<char> ReadAll(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    return std::vector<char>(std::istreambuf_iterator<char>(file), {});
  }

  static void WriteAll(const std::string& path, const std::vector<char>& data) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(data.data(), static_cast<std::streamsize>(data.size()));
  }

  fs::path directory_;
};

TEST_F(SpillFileTest, RoundTripRestoresExactBytes) {
  const std::string path = Path("model", 0, 1);
  const std::vector<uint8_t> data = Payload(4096);
  IREE_ASSERT_OK(
      Write(path, 1, data.data(), data.size()));
  std::vector<uint8_t> read(data.size());
  IREE_ASSERT_OK(
      Read(path, 1, read.size(), read.data()));
  EXPECT_EQ(read, data);
}

TEST_F(SpillFileTest, EmptyPayloadRoundTrips) {
  const std::string path = Path("model", 0, 1);
  IREE_ASSERT_OK(Write(path, 1, nullptr, 0));
  IREE_EXPECT_OK(Read(path, 1, 0, nullptr));
}

TEST_F(SpillFileTest, WriteLeavesNoPartialFile) {
  const std::string path = Path("model", 0, 1);
  const std::vector<uint8_t> data = Payload(64);
  IREE_ASSERT_OK(
      Write(path, 1, data.data(), data.size()));
  size_t files = 0;
  for (const auto& entry : fs::directory_iterator(directory_)) {
    (void)entry;
    ++files;
  }
  EXPECT_EQ(files, 1u);
}

TEST_F(SpillFileTest, CorruptPayloadFailsChecksum) {
  const std::string path = Path("model", 0, 1);
  const std::vector<uint8_t> data = Payload(1024);
  IREE_ASSERT_OK(
      Write(path, 1, data.data(), data.size()));
  std::vector<char> bytes = ReadAll(path);
  bytes[bytes.size() - 10] ^= 0x40;
  WriteAll(path, bytes);
  std::vector<uint8_t> read(data.size());
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      Read(path, 1, read.size(), read.data()));
}

TEST_F(SpillFileTest, CorruptMagicIsRejected) {
  const std::string path = Path("model", 0, 1);
  const std::vector<uint8_t> data = Payload(64);
  IREE_ASSERT_OK(
      Write(path, 1, data.data(), data.size()));
  std::vector<char> bytes = ReadAll(path);
  bytes[0] = 'X';
  WriteAll(path, bytes);
  std::vector<uint8_t> read(data.size());
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      Read(path, 1, read.size(), read.data()));
}

TEST_F(SpillFileTest, TruncatedPayloadIsRejected) {
  const std::string path = Path("model", 0, 1);
  const std::vector<uint8_t> data = Payload(1024);
  IREE_ASSERT_OK(
      Write(path, 1, data.data(), data.size()));
  fs::resize_file(path, fs::file_size(path) - 100);
  std::vector<uint8_t> read(data.size());
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      Read(path, 1, read.size(), read.data()));
}

TEST_F(SpillFileTest, TruncatedHeaderIsRejected) {
  const std::string path = Path("model", 0, 1);
  const std::vector<uint8_t> data = Payload(1024);
  IREE_ASSERT_OK(
      Write(path, 1, data.data(), data.size()));
  fs::resize_file(path, 12);
  std::vector<uint8_t> read(data.size());
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      Read(path, 1, read.size(), read.data()));
}

TEST_F(SpillFileTest, TrailingBytesAreRejected) {
  const std::string path = Path("model", 0, 1);
  const std::vector<uint8_t> data = Payload(256);
  IREE_ASSERT_OK(
      Write(path, 1, data.data(), data.size()));
  std::vector<char> bytes = ReadAll(path);
  bytes.push_back(0);
  WriteAll(path, bytes);
  std::vector<uint8_t> read(data.size());
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      Read(path, 1, read.size(), read.data()));
}

TEST_F(SpillFileTest, WrongGenerationOrLengthIsRejected) {
  const std::string path = Path("model", 0, 1);
  const std::vector<uint8_t> data = Payload(256);
  IREE_ASSERT_OK(
      Write(path, 1, data.data(), data.size()));
  std::vector<uint8_t> read(data.size());
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      Read(path, 2, read.size(), read.data()));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      Read(path, 1, 255, read.data()));
}

TEST_F(SpillFileTest, MissingFileIsNotFound) {
  std::vector<uint8_t> read(8);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        Read(Path("model", 0, 1), 1, read.size(), read.data()));
}

TEST_F(SpillFileTest, InfoReturnsTheTagAndAnotherIdentityIsRejected) {
  const std::string path = Path("model", 0, 7);
  const std::vector<uint8_t> data = Payload(128);
  IREE_ASSERT_OK(Write(path, 7, data.data(), data.size()));
  loom_runtime_spill_file_info_t info;
  IREE_ASSERT_OK(loom_runtime_spill_file_read_info(
      path.c_str(), iree_allocator_system(), &info));
  EXPECT_EQ(info.generation, 7u);
  EXPECT_EQ(info.identity, kIdentity);
  EXPECT_EQ(info.length, data.size());
  ASSERT_EQ(info.tag_length, sizeof(kTag));
  EXPECT_EQ(std::string(reinterpret_cast<char*>(info.tag)), kTag);
  iree_allocator_free(iree_allocator_system(), info.tag);
  std::vector<uint8_t> read(data.size());
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      loom_runtime_spill_file_read(path.c_str(), 7, kIdentity + 1,
                                   sizeof(kTag), read.size(), read.data()));
}

TEST_F(SpillFileTest, CorruptTagFailsInfo) {
  const std::string path = Path("model", 0, 1);
  const std::vector<uint8_t> data = Payload(64);
  IREE_ASSERT_OK(Write(path, 1, data.data(), data.size()));
  std::vector<char> bytes = ReadAll(path);
  bytes[bytes.size() - data.size() - 2] ^= 0x01;
  WriteAll(path, bytes);
  loom_runtime_spill_file_info_t info;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        loom_runtime_spill_file_read_info(
                            path.c_str(), iree_allocator_system(), &info));
}

TEST_F(SpillFileTest, PrefixesMustBeOneSafePathComponent) {
  for (const char* prefix : {"model", "bench0", "a.b-c_d", "x"}) {
    IREE_EXPECT_OK(
        loom_runtime_spill_prefix_validate(iree_make_cstring_view(prefix)));
  }
  for (const char* prefix : {"", ".", "..", "a/b", "../x", "a\\b", "a b"}) {
    SCOPED_TRACE(prefix);
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_runtime_spill_prefix_validate(iree_make_cstring_view(prefix)));
  }
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_runtime_spill_prefix_validate(
          iree_make_cstring_view(std::string(129, 'a').c_str())));
}

TEST_F(SpillFileTest, PrefixesShardsAndGenerationsNeverCollide) {
  const std::string base = Path("model", 0, 1);
  EXPECT_NE(base, Path("model", 1, 1));
  EXPECT_NE(base, Path("model", 0, 2));
  EXPECT_NE(base, Path("other", 0, 1));
}

TEST_F(SpillFileTest, EscapedNamesRemainDistinct) {
  EXPECT_NE(Path("a/b", 0, 1), Path("a_b", 0, 1));
  EXPECT_NE(Path("a/b", 0, 1), Path("a_2fb", 0, 1));
  EXPECT_EQ(Path("a/b", 0, 1).find("a/b"), std::string::npos);
}

TEST_F(SpillFileTest, RemoveDeletesFileAndToleratesMissing) {
  const std::string path = Path("model", 0, 1);
  const std::vector<uint8_t> data = Payload(16);
  IREE_ASSERT_OK(
      Write(path, 1, data.data(), data.size()));
  IREE_ASSERT_OK(loom_runtime_spill_file_remove(path.c_str()));
  EXPECT_FALSE(fs::exists(path));
  IREE_EXPECT_OK(loom_runtime_spill_file_remove(path.c_str()));
}

TEST_F(SpillFileTest, ValidateAcceptsWritableDirectoryAndLeavesNoProbe) {
  const std::string directory = Directory();
  IREE_ASSERT_OK(loom_runtime_spill_directory_validate(
      iree_make_string_view(directory.data(), directory.size())));
  EXPECT_TRUE(fs::is_empty(directory_));
}

TEST_F(SpillFileTest, ValidateRejectsMissingDirectory) {
  const std::string missing = (directory_ / "absent").generic_string();
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      loom_runtime_spill_directory_validate(
          iree_make_string_view(missing.data(), missing.size())));
}

#if !defined(_WIN32)
TEST_F(SpillFileTest, IndexVisitsOnlyItsPrefixAndShardAndDropsPartials) {
  const std::vector<uint8_t> data = Payload(8);
  const std::string own = Path("model", 0, 3);
  const std::string other_prefix = Path("modelx", 0, 4);
  const std::string other_shard = Path("model", 1, 5);
  for (const std::string& path : {own, other_prefix, other_shard}) {
    IREE_ASSERT_OK(Write(path, 1, data.data(), data.size()));
  }
  WriteAll(Path("model", 0, 9) + ".tmp", {'x'});
  WriteAll(Path("modelx", 0, 9) + ".tmp", {'x'});
  const std::string directory = Directory();
  std::vector<std::pair<std::string, uint64_t>> visited;
  IREE_ASSERT_OK(loom_runtime_spill_directory_index(
      iree_make_string_view(directory.data(), directory.size()),
      IREE_SV("model"), 0,
      [](void* user_data, const char* path, uint64_t generation) {
        static_cast<std::vector<std::pair<std::string, uint64_t>>*>(user_data)
            ->emplace_back(path, generation);
        return iree_ok_status();
      },
      &visited));
  ASSERT_EQ(visited.size(), 1u);
  EXPECT_EQ(visited[0].first, own);
  EXPECT_EQ(visited[0].second, 3u);
  EXPECT_FALSE(fs::exists(Path("model", 0, 9) + ".tmp"));
  EXPECT_TRUE(fs::exists(Path("modelx", 0, 9) + ".tmp"));
  EXPECT_TRUE(fs::exists(other_prefix));
  EXPECT_TRUE(fs::exists(other_shard));
}

TEST_F(SpillFileTest, OneProcessOwnsAPrefixAndShardAtATime) {
  const std::string directory = Directory();
  const iree_string_view_t view =
      iree_make_string_view(directory.data(), directory.size());
  int first = -1;
  IREE_ASSERT_OK(
      loom_runtime_spill_directory_lock(view, IREE_SV("model"), 0, &first));
  int other = -1;
  IREE_ASSERT_OK(
      loom_runtime_spill_directory_lock(view, IREE_SV("model"), 1, &other));
  int second = -1;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ALREADY_EXISTS,
      loom_runtime_spill_directory_lock(view, IREE_SV("model"), 0, &second));
  EXPECT_EQ(second, -1);
  loom_runtime_spill_directory_unlock(first);
  IREE_ASSERT_OK(
      loom_runtime_spill_directory_lock(view, IREE_SV("model"), 0, &second));
  loom_runtime_spill_directory_unlock(second);
  loom_runtime_spill_directory_unlock(other);
}
#endif  // !_WIN32

struct MeminfoCase {
  const char* name;
  const char* text;
  iree_status_code_t code;
  uint64_t bytes;
};

class HostMemoryParseTest : public ::testing::TestWithParam<MeminfoCase> {};

TEST_P(HostMemoryParseTest, ParsesMemTotal) {
  const MeminfoCase& test = GetParam();
  uint64_t bytes = 1;
  const iree_status_t status = loom_runtime_host_memory_parse_meminfo(
      iree_make_cstring_view(test.text), &bytes);
  EXPECT_EQ(iree_status_code(status), test.code);
  iree_status_ignore(status);
  EXPECT_EQ(bytes, test.bytes);
}

INSTANTIATE_TEST_SUITE_P(
    Meminfo, HostMemoryParseTest,
    ::testing::Values(
        MeminfoCase{"TypicalFile",
                    "MemTotal:       263921940 kB\nMemFree:  100 kB\n"
                    "MemAvailable:   200 kB\n",
                    IREE_STATUS_OK, 263921940ull * 1024},
        MeminfoCase{"NotFirstLine", "MemFree: 5 kB\nMemTotal: 2048 kB\n",
                    IREE_STATUS_OK, 2048ull * 1024},
        MeminfoCase{"MissingEntry", "MemFree: 5 kB\n", IREE_STATUS_NOT_FOUND,
                    0},
        MeminfoCase{"WrongUnit", "MemTotal: 5 MB\n",
                    IREE_STATUS_INVALID_ARGUMENT, 0},
        MeminfoCase{"NoDigits", "MemTotal: kB\n", IREE_STATUS_INVALID_ARGUMENT,
                    0},
        MeminfoCase{"Overflow", "MemTotal: 99999999999999999999 kB\n",
                    IREE_STATUS_OUT_OF_RANGE, 0}),
    [](const ::testing::TestParamInfo<MeminfoCase>& info) {
      return info.param.name;
    });

struct BudgetCase {
  const char* name;
  uint32_t percent;
  bool has_bytes;
  uint64_t bytes;
  uint64_t host_memory;
  uint64_t expected;
};

class SpillBudgetTest : public ::testing::TestWithParam<BudgetCase> {};

TEST_P(SpillBudgetTest, ResolvesAgainstInjectedHostMemory) {
  const BudgetCase& test = GetParam();
  uint64_t budget = 1;
  IREE_ASSERT_OK(loom_runtime_spill_resolve_ram_budget(
      test.percent, test.has_bytes, test.bytes, test.host_memory, &budget));
  EXPECT_EQ(budget, test.expected);
}

INSTANTIATE_TEST_SUITE_P(
    Budget, SpillBudgetTest,
    ::testing::Values(
        BudgetCase{"QuarterOfHost", 25, false, 0, 400000, 100000},
        BudgetCase{"AllOfHost", 100, false, 0, 123457, 123457},
        BudgetCase{"NoneOfHost", 0, false, 0, 123457, 0},
        BudgetCase{"RoundsDown", 25, false, 0, 1001, 250},
        BudgetCase{"HugeHostDoesNotOverflow", 100, false, 0, UINT64_MAX,
                   UINT64_MAX},
        BudgetCase{"BytesOverridePercent", 25, true, 777, 400000, 777},
        BudgetCase{"BytesOverrideWithoutHostMemory", 25, true, 5, 0, 5},
        BudgetCase{"ZeroBytesSpillsEverything", 25, true, 0, 400000, 0}),
    [](const ::testing::TestParamInfo<BudgetCase>& info) {
      return info.param.name;
    });

TEST(SpillBudgetErrorTest, PercentBeyondOneHundredIsRejected) {
  uint64_t budget = 0;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_runtime_spill_resolve_ram_budget(101, false, 0, 1000, &budget));
}

TEST(SpillBudgetErrorTest, UnknownHostMemoryRequiresBytes) {
  uint64_t budget = 0;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_FAILED_PRECONDITION,
      loom_runtime_spill_resolve_ram_budget(25, false, 0, 0, &budget));
}

}  // namespace
