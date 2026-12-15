// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include "common/fat_binary.h"

#include <stdint.h>
#include <string.h>
#if defined(IREE_HAVE_ZSTD)
#include <zstd.h>
#endif

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

using ::iree::testing::status::StatusIs;

struct BundleEntry {
  uint64_t offset;
  uint64_t size;
  uint64_t triple_size;
};

struct HipFatBinaryHeader {
  uint32_t magic;
  uint32_t version;
  void* binary;
  void* reserved;
};

static_assert(sizeof(HipFatBinaryHeader) == 24,
              "HIP fat-binary wrapper must be 24 bytes");

struct ProbedAllocator {
  // Backing allocator that performs the requested operation.
  iree_allocator_t delegate = iree_allocator_system();
  // Number of allocation commands forwarded to |delegate|.
  size_t allocation_count = 0;
  // Number of free commands forwarded to |delegate|.
  size_t free_count = 0;

  static iree_status_t Control(void* self, iree_allocator_command_t command,
                               const void* params, void** inout_ptr) {
    auto* allocator = static_cast<ProbedAllocator*>(self);
    if (command == IREE_ALLOCATOR_COMMAND_MALLOC ||
        command == IREE_ALLOCATOR_COMMAND_CALLOC ||
        command == IREE_ALLOCATOR_COMMAND_REALLOC) {
      ++allocator->allocation_count;
    } else if (command == IREE_ALLOCATOR_COMMAND_FREE) {
      ++allocator->free_count;
    }
    return allocator->delegate.ctl(allocator->delegate.self, command, params,
                                   inout_ptr);
  }

  iree_allocator_t AsAllocator() { return {this, &Control}; }
};

struct Elf64Header {
  uint8_t magic[4];
  uint8_t elf_class;
  uint8_t elf_data;
  uint8_t elf_version;
  uint8_t osabi;
  uint8_t abiversion;
  uint8_t padding[7];
  uint16_t type;
  uint16_t machine;
  uint32_t version;
  uint64_t entry;
  uint64_t phoff;
  uint64_t shoff;
  uint32_t flags;
  uint16_t ehsize;
  uint16_t phentsize;
  uint16_t phnum;
  uint16_t shentsize;
  uint16_t shnum;
  uint16_t shstrndx;
};

static_assert(sizeof(Elf64Header) == 64, "ELF64 header must be 64 bytes");

struct Elf64SectionHeader {
  uint32_t name;               // Section name offset.
  uint32_t type;               // Section type.
  uint64_t flags;              // Section flags.
  uint64_t address;            // Virtual address.
  uint64_t offset;             // File offset.
  uint64_t size;               // Section byte length.
  uint32_t link;               // Linked section index.
  uint32_t info;               // Section-specific information.
  uint64_t address_alignment;  // Required address alignment.
  uint64_t entry_size;         // Fixed entry byte length.
};

static_assert(sizeof(Elf64SectionHeader) == 64,
              "ELF64 section header must be 64 bytes");

struct Elf64ProgramHeader {
  uint32_t type;              // Segment type.
  uint32_t flags;             // Segment flags.
  uint64_t offset;            // File offset.
  uint64_t virtual_address;   // Virtual address.
  uint64_t physical_address;  // Physical address.
  uint64_t file_size;         // Bytes stored in the file.
  uint64_t memory_size;       // Bytes present in memory.
  uint64_t alignment;         // Required alignment.
};

static_assert(sizeof(Elf64ProgramHeader) == 56,
              "ELF64 program header must be 56 bytes");

struct Elf64Symbol {
  uint32_t name;           // Symbol name offset.
  uint8_t info;            // Symbol binding and type.
  uint8_t other;           // Symbol visibility.
  uint16_t section_index;  // Defining section index.
  uint64_t value;          // Symbol value.
  uint64_t size;           // Symbol byte length.
};

static_assert(sizeof(Elf64Symbol) == 24, "ELF64 symbol must be 24 bytes");

std::vector<uint8_t> MakeMinimalAmdgpuElf(uint32_t machine = 0x041,
                                          uint32_t generic_version = 0,
                                          uint32_t feature_flags = 0) {
  Elf64Header header = {};
  header.magic[0] = 0x7f;
  header.magic[1] = 'E';
  header.magic[2] = 'L';
  header.magic[3] = 'F';
  header.elf_class = 2;
  header.elf_data = 1;
  header.elf_version = 1;
  header.osabi = 64;
  header.abiversion = 4;
  header.machine = 224;
  header.version = 1;
  header.ehsize = sizeof(Elf64Header);
  header.flags = machine | (generic_version << 24) | feature_flags;
  std::vector<uint8_t> elf(sizeof(header), 0);
  memcpy(elf.data(), &header, sizeof(header));
  return elf;
}

std::vector<uint8_t> MakeMinimalGenericAmdgpuElf(uint32_t machine) {
  return MakeMinimalAmdgpuElf(machine, /*generic_version=*/1);
}

void AppendBytes(std::vector<uint8_t>& buffer, const void* data,
                 size_t length) {
  const auto* bytes = static_cast<const uint8_t*>(data);
  buffer.insert(buffer.end(), bytes, bytes + length);
}

std::vector<uint8_t> MakeAmdgpuElfWithGlobalSymbols() {
  std::vector<uint8_t> elf = MakeMinimalAmdgpuElf();

  const size_t string_offset = elf.size();
  constexpr char kStrings[] =
      "\0managed_value.managed\0ordinary_global\0ignored_descriptor.kd\0"
      "local_object\0undefined_object\0function\0";
  AppendBytes(elf, kStrings, sizeof(kStrings));
  const uint32_t managed_name = 1;
  const uint32_t ordinary_name = managed_name + sizeof("managed_value.managed");
  const uint32_t descriptor_name = ordinary_name + sizeof("ordinary_global");
  const uint32_t local_name = descriptor_name + sizeof("ignored_descriptor.kd");
  const uint32_t undefined_name = local_name + sizeof("local_object");
  const uint32_t function_name = undefined_name + sizeof("undefined_object");

  while (elf.size() % 8 != 0) {
    elf.push_back(0);
  }
  const size_t symbol_offset = elf.size();
  const Elf64Symbol symbols[] = {
      {},
      {
          .name = managed_name,
          .info = 0x11,
          .other = 0,
          .section_index = 1,
          .value = 0,
          .size = 64,
      },
      {
          .name = ordinary_name,
          .info = 0x21,
          .other = 0,
          .section_index = 1,
          .value = 0,
          .size = 32,
      },
      {
          .name = descriptor_name,
          .info = 0x11,
          .other = 0,
          .section_index = 1,
          .value = 0,
          .size = 16,
      },
      {
          .name = local_name,
          .info = 0x01,
          .other = 0,
          .section_index = 1,
          .value = 0,
          .size = 8,
      },
      {
          .name = undefined_name,
          .info = 0x11,
          .other = 0,
          .section_index = 0,
          .value = 0,
          .size = 8,
      },
      {
          .name = function_name,
          .info = 0x12,
          .other = 0,
          .section_index = 1,
          .value = 0,
          .size = 8,
      },
  };
  AppendBytes(elf, symbols, sizeof(symbols));

  while (elf.size() % 8 != 0) {
    elf.push_back(0);
  }
  const size_t section_offset = elf.size();
  const Elf64SectionHeader sections[] = {
      {},
      {
          .name = 0,
          .type = 3,
          .flags = 0,
          .address = 0,
          .offset = string_offset,
          .size = sizeof(kStrings),
          .link = 0,
          .info = 0,
          .address_alignment = 1,
          .entry_size = 0,
      },
      {
          .name = 0,
          .type = 2,
          .flags = 0,
          .address = 0,
          .offset = symbol_offset,
          .size = sizeof(symbols),
          .link = 1,
          .info = 0,
          .address_alignment = 8,
          .entry_size = sizeof(Elf64Symbol),
      },
  };
  AppendBytes(elf, sections, sizeof(sections));

  Elf64Header header;
  memcpy(&header, elf.data(), sizeof(header));
  header.shoff = section_offset;
  header.shentsize = sizeof(Elf64SectionHeader);
  header.shnum = IREE_ARRAYSIZE(sections);
  memcpy(elf.data(), &header, sizeof(header));
  return elf;
}

iree_status_t CollectGlobalName(void* user_data, iree_string_view_t name) {
  auto* names = static_cast<std::vector<std::string>*>(user_data);
  names->emplace_back(name.data, name.size);
  return iree_ok_status();
}

std::vector<uint8_t> MakeBundle(
    std::vector<std::pair<std::string, std::vector<uint8_t>>> entries) {
  constexpr char kMagic[] = "__CLANG_OFFLOAD_BUNDLE__";
  static_assert(sizeof(kMagic) - 1 == 24, "bundle magic length changed");

  uint64_t payload_offset = sizeof(kMagic) - 1 + sizeof(uint64_t);
  for (const auto& entry : entries) {
    payload_offset += sizeof(BundleEntry) + entry.first.size();
  }

  std::vector<uint8_t> bundle;
  bundle.reserve(payload_offset + entries.size() * sizeof(Elf64Header));
  AppendBytes(bundle, kMagic, sizeof(kMagic) - 1);

  const uint64_t entry_count = entries.size();
  AppendBytes(bundle, &entry_count, sizeof(entry_count));

  uint64_t next_payload_offset = payload_offset;
  for (const auto& entry : entries) {
    const BundleEntry bundle_entry = {
        .offset = next_payload_offset,
        .size = entry.second.size(),
        .triple_size = entry.first.size(),
    };
    AppendBytes(bundle, &bundle_entry, sizeof(bundle_entry));
    AppendBytes(bundle, entry.first.data(), entry.first.size());
    next_payload_offset += entry.second.size();
  }

  for (const auto& entry : entries) {
    AppendBytes(bundle, entry.second.data(), entry.second.size());
  }
  return bundle;
}

constexpr uint16_t kCcobMethodZlib = 0;
constexpr uint16_t kCcobMethodZstd = 1;

size_t CcobHeaderSize(uint16_t version) {
  switch (version) {
    case 1:
      return 20;
    case 2:
      return 24;
    case 3:
      return 32;
    default:
      return 0;
  }
}

#if defined(IREE_HAVE_ZSTD)
std::vector<uint8_t> CompressZstd(const std::vector<uint8_t>& data) {
  std::vector<uint8_t> compressed(ZSTD_compressBound(data.size()));
  const size_t compressed_size =
      ZSTD_compress(compressed.data(), compressed.size(), data.data(),
                    data.size(), /*compressionLevel=*/3);
  if (ZSTD_isError(compressed_size)) {
    ADD_FAILURE() << ZSTD_getErrorName(compressed_size);
    return {};
  }
  compressed.resize(compressed_size);
  return compressed;
}
#endif

std::vector<uint8_t> MakeCcob(uint16_t version, uint16_t method,
                              uint64_t uncompressed_size,
                              const std::vector<uint8_t>& encoded_payload) {
  const size_t header_size = CcobHeaderSize(version);
  if (header_size == 0) {
    ADD_FAILURE() << "unsupported fixture version " << version;
    return {};
  }
  std::vector<uint8_t> ccob(header_size + encoded_payload.size(), 0);
  memcpy(ccob.data(), "CCOB", 4);
  iree_unaligned_store_le_u16(ccob.data() + 4, version);
  iree_unaligned_store_le_u16(ccob.data() + 6, method);
  if (version == 1) {
    iree_unaligned_store_le_u32(ccob.data() + 8,
                                static_cast<uint32_t>(uncompressed_size));
    iree_unaligned_store_le_u64(ccob.data() + 12, UINT64_C(0x123456789abcdef0));
  } else if (version == 2) {
    iree_unaligned_store_le_u32(ccob.data() + 8,
                                static_cast<uint32_t>(ccob.size()));
    iree_unaligned_store_le_u32(ccob.data() + 12,
                                static_cast<uint32_t>(uncompressed_size));
    iree_unaligned_store_le_u64(ccob.data() + 16, UINT64_C(0x123456789abcdef0));
  } else {
    iree_unaligned_store_le_u64(ccob.data() + 8, ccob.size());
    iree_unaligned_store_le_u64(ccob.data() + 16, uncompressed_size);
    iree_unaligned_store_le_u64(ccob.data() + 24, UINT64_C(0x123456789abcdef0));
  }
  memcpy(ccob.data() + header_size, encoded_payload.data(),
         encoded_payload.size());
  return ccob;
}

#if defined(IREE_HAVE_ZSTD)
std::vector<uint8_t> MakeZstdCcob(uint16_t version,
                                  const std::vector<uint8_t>& payload) {
  return MakeCcob(version, kCcobMethodZstd, payload.size(),
                  CompressZstd(payload));
}
#endif

std::string TripleString(const iree_hal_streaming_fat_binary_elf_t& match) {
  return std::string(match.triple.data, match.triple.size);
}

iree_hal_streaming_fat_binary_target_t MakeExecutableTarget(
    iree_string_view_t target_key) {
  return {
      .target_key = target_key,
  };
}

TEST(FatBinaryTest, IdentifiesEverySupportedContainerSignature) {
  constexpr uint8_t kElfMagic[] = {0x7f, 'E', 'L', 'F'};
  constexpr char kBundleMagic[] = "__CLANG_OFFLOAD_BUNDLE__";
  static_assert(sizeof(kBundleMagic) - 1 == 24, "bundle magic length changed");
  constexpr char kCcobMagic[] = "CCOB";
  const HipFatBinaryHeader wrappers[] = {
      {.magic = 0x48495046u},
      {.magic = 0xBA55FACEu},
      {.magic = 0x4b504948u},
  };

  struct FormatCase {
    const char* name;
    const void* data;
    size_t data_length;
  };
  const FormatCase format_cases[] = {
      {"ELF", kElfMagic, sizeof(kElfMagic)},
      {"uncompressed bundle", kBundleMagic, sizeof(kBundleMagic) - 1},
      {"CCOB", kCcobMagic, sizeof(kCcobMagic) - 1},
      {"HIPF wrapper", &wrappers[0], sizeof(wrappers[0])},
      {"BA55FACE wrapper", &wrappers[1], sizeof(wrappers[1])},
      {"HIPK wrapper", &wrappers[2], sizeof(wrappers[2])},
  };

  for (const FormatCase& format_case : format_cases) {
    SCOPED_TRACE(format_case.name);
    EXPECT_TRUE(iree_hal_streaming_fat_binary_is_supported(
        iree_make_const_byte_span(format_case.data, format_case.data_length)));
    EXPECT_TRUE(iree_hal_streaming_fat_binary_is_supported(
        iree_make_const_byte_span(format_case.data, /*data_length=*/0)));
  }
}

#if defined(IREE_HAVE_ZSTD)
TEST(FatBinaryTest, ExtractsEveryCanonicalCcobVersion) {
  const auto elf = MakeMinimalAmdgpuElf(/*machine=*/0x041);
  const std::vector<uint8_t> bundle =
      MakeBundle({{"hipv4-amdgcn-amd-amdhsa--gfx1100", elf}});
  const iree_hal_streaming_fat_binary_target_t executable_target =
      MakeExecutableTarget(IREE_SV("gfx1100"));
  const iree_hal_streaming_fat_binary_target_t target = {
      .target_key = executable_target.target_key,
  };

  for (uint16_t version : {1, 2, 3}) {
    SCOPED_TRACE(version);
    const std::vector<uint8_t> ccob = MakeZstdCcob(version, bundle);
    iree_hal_streaming_fat_binary_extract_t extract = {};
    IREE_ASSERT_OK(iree_hal_streaming_fat_binary_extract_for_targets(
        iree_make_const_byte_span(ccob.data(), ccob.size()), 1, &target,
        iree_allocator_system(), &extract));
    ASSERT_NE(extract.owned_buffer, nullptr);
    EXPECT_EQ(extract.owned_buffer_size, bundle.size());
    ASSERT_EQ(extract.match_count, 1);
    EXPECT_EQ(TripleString(extract.matches[0]),
              "hipv4-amdgcn-amd-amdhsa--gfx1100");
    iree_hal_streaming_fat_binary_extract_reset(&extract);
  }
}

TEST(FatBinaryTest, ExtractsConcatenatedElvesFromCcob) {
  const auto elf = MakeMinimalAmdgpuElf(/*machine=*/0x041);
  std::vector<uint8_t> concatenated = elf;
  concatenated.insert(concatenated.end(), elf.begin(), elf.end());
  const std::vector<uint8_t> ccob = MakeZstdCcob(/*version=*/3, concatenated);
  const iree_hal_streaming_fat_binary_target_t executable_target =
      MakeExecutableTarget(IREE_SV("gfx1100"));
  const iree_hal_streaming_fat_binary_target_t target = {
      .target_key = executable_target.target_key,
  };
  iree_hal_streaming_fat_binary_extract_t extract = {};
  IREE_ASSERT_OK(iree_hal_streaming_fat_binary_extract_for_targets(
      iree_make_const_byte_span(ccob.data(), ccob.size()), 1, &target,
      iree_allocator_system(), &extract));
  ASSERT_EQ(extract.match_count, 2);
  EXPECT_EQ(extract.matches[0].data.data, extract.owned_buffer);
  EXPECT_EQ(extract.matches[1].data.data,
            static_cast<uint8_t*>(extract.owned_buffer) + elf.size());
  iree_hal_streaming_fat_binary_extract_reset(&extract);
}

TEST(FatBinaryTest, MeasuresPointerOnlyCcobVersionsWithEncodedFileSize) {
  const auto elf = MakeMinimalAmdgpuElf(/*machine=*/0x041);
  const std::vector<uint8_t> bundle =
      MakeBundle({{"hipv4-amdgcn-amd-amdhsa--gfx1100", elf}});
  const iree_hal_streaming_fat_binary_target_t executable_target =
      MakeExecutableTarget(IREE_SV("gfx1100"));
  const iree_hal_streaming_fat_binary_target_t target = {
      .target_key = executable_target.target_key,
  };

  for (uint16_t version : {2, 3}) {
    SCOPED_TRACE(version);
    const std::vector<uint8_t> ccob = MakeZstdCcob(version, bundle);
    iree_hal_streaming_fat_binary_extract_t extract = {};
    IREE_ASSERT_OK(iree_hal_streaming_fat_binary_extract_for_targets(
        iree_make_const_byte_span(ccob.data(), /*data_length=*/0), 1, &target,
        iree_allocator_system(), &extract));
    ASSERT_EQ(extract.match_count, 1);
    iree_hal_streaming_fat_binary_extract_reset(&extract);

    void* clone = nullptr;
    iree_host_size_t clone_length = 0;
    IREE_ASSERT_OK(iree_hal_streaming_fat_binary_clone(
        iree_make_const_byte_span(ccob.data(), /*data_length=*/0),
        iree_allocator_system(), &clone, &clone_length));
    EXPECT_EQ(clone_length, ccob.size());
    EXPECT_EQ(memcmp(clone, ccob.data(), ccob.size()), 0);
    iree_allocator_free(iree_allocator_system(), clone);
  }
}
#endif

TEST(FatBinaryTest, RejectsMalformedCcobHeaders) {
  const auto elf = MakeMinimalAmdgpuElf(/*machine=*/0x041);
  const iree_hal_streaming_fat_binary_target_t executable_target =
      MakeExecutableTarget(IREE_SV("gfx1100"));
  const iree_hal_streaming_fat_binary_target_t target = {
      .target_key = executable_target.target_key,
  };
  auto extract_status = [&](const std::vector<uint8_t>& ccob,
                            size_t data_length) {
    iree_hal_streaming_fat_binary_extract_t extract = {};
    iree::Status status(iree_hal_streaming_fat_binary_extract_for_targets(
        iree_make_const_byte_span(ccob.data(), data_length), 1, &target,
        iree_allocator_system(), &extract));
    iree_hal_streaming_fat_binary_extract_reset(&extract);
    return status;
  };

  for (uint16_t version : {1, 2, 3}) {
    SCOPED_TRACE(version);
    std::vector<uint8_t> ccob =
        MakeCcob(version, kCcobMethodZstd, elf.size(), {0x01});
    ccob.resize(CcobHeaderSize(version) - 1);
    EXPECT_THAT(extract_status(ccob, ccob.size()),
                StatusIs(iree::StatusCode::kInvalidArgument));
  }
  for (uint16_t version : {0, 4}) {
    SCOPED_TRACE(version);
    std::vector<uint8_t> ccob(8, 0);
    memcpy(ccob.data(), "CCOB", 4);
    iree_unaligned_store_le_u16(ccob.data() + 4, version);
    iree_unaligned_store_le_u16(ccob.data() + 6, kCcobMethodZstd);
    EXPECT_THAT(extract_status(ccob, ccob.size()),
                StatusIs(iree::StatusCode::kIncompatible));
  }

  std::vector<uint8_t> v1 =
      MakeCcob(/*version=*/1, kCcobMethodZstd, elf.size(), {0x01});
  EXPECT_THAT(extract_status(v1, /*data_length=*/0),
              StatusIs(iree::StatusCode::kInvalidArgument));

  std::vector<uint8_t> unknown_method =
      MakeCcob(/*version=*/3, kCcobMethodZstd, elf.size(), {0x01});
  iree_unaligned_store_le_u16(unknown_method.data() + 6, 7);
  EXPECT_THAT(extract_status(unknown_method, unknown_method.size()),
              StatusIs(iree::StatusCode::kInvalidArgument));

  for (uint16_t version : {2, 3}) {
    SCOPED_TRACE(version);
    std::vector<uint8_t> ccob =
        MakeCcob(version, kCcobMethodZstd, elf.size(), {0x01});
    if (version == 2) {
      iree_unaligned_store_le_u32(ccob.data() + 8, CcobHeaderSize(version) - 1);
    } else {
      iree_unaligned_store_le_u64(ccob.data() + 8, CcobHeaderSize(version) - 1);
    }
    EXPECT_THAT(extract_status(ccob, ccob.size()),
                StatusIs(iree::StatusCode::kInvalidArgument));

    if (version == 2) {
      iree_unaligned_store_le_u32(ccob.data() + 8, ccob.size() + 1);
    } else {
      iree_unaligned_store_le_u64(ccob.data() + 8, ccob.size() + 1);
    }
    EXPECT_THAT(extract_status(ccob, ccob.size()),
                StatusIs(iree::StatusCode::kInvalidArgument));
  }

  const std::vector<uint8_t> zlib =
      MakeCcob(/*version=*/3, kCcobMethodZlib, elf.size(), {0x01});
  EXPECT_THAT(extract_status(zlib, zlib.size()),
              StatusIs(iree::StatusCode::kUnimplemented));
}

#if defined(IREE_HAVE_ZSTD)
TEST(FatBinaryTest, BoundsAndValidatesCcobPayload) {
  const auto elf = MakeMinimalAmdgpuElf(/*machine=*/0x041);
  const iree_hal_streaming_fat_binary_target_t executable_target =
      MakeExecutableTarget(IREE_SV("gfx1100"));
  const iree_hal_streaming_fat_binary_target_t target = {
      .target_key = executable_target.target_key,
  };
  auto extract_status = [&](const std::vector<uint8_t>& ccob) {
    iree_hal_streaming_fat_binary_extract_t extract = {};
    iree::Status status(iree_hal_streaming_fat_binary_extract_for_targets(
        iree_make_const_byte_span(ccob.data(), ccob.size()), 1, &target,
        iree_allocator_system(), &extract));
    iree_hal_streaming_fat_binary_extract_reset(&extract);
    return status;
  };

  std::vector<uint8_t> with_trailing_bytes = MakeZstdCcob(/*version=*/3, elf);
  with_trailing_bytes.insert(with_trailing_bytes.end(), 16, 0xA5);
  EXPECT_TRUE(extract_status(with_trailing_bytes).ok());

  std::vector<uint8_t> corrupt = MakeZstdCcob(/*version=*/3, elf);
  corrupt[CcobHeaderSize(/*version=*/3)] ^= 0xFF;
  EXPECT_THAT(extract_status(corrupt), StatusIs(iree::StatusCode::kDataLoss));

  std::vector<uint8_t> wrong_size = MakeZstdCcob(/*version=*/3, elf);
  iree_unaligned_store_le_u64(wrong_size.data() + 16, elf.size() + 1);
  EXPECT_THAT(extract_status(wrong_size),
              StatusIs(iree::StatusCode::kDataLoss));

  const std::vector<uint8_t> invalid_payload = {1, 2, 3, 4};
  const std::vector<uint8_t> invalid =
      MakeZstdCcob(/*version=*/3, invalid_payload);
  EXPECT_THAT(extract_status(invalid),
              StatusIs(iree::StatusCode::kInvalidArgument));
}
#endif

TEST(FatBinaryTest, BoundsLongBundleSignatureAfterFormatDiscriminator) {
  constexpr char kBundleMagic[] = "__CLANG_OFFLOAD_BUNDLE__";
  static_assert(sizeof(kBundleMagic) - 1 == 24, "bundle magic length changed");
  for (size_t data_length = 1; data_length < sizeof(kBundleMagic) - 1;
       ++data_length) {
    SCOPED_TRACE(data_length);
    EXPECT_FALSE(iree_hal_streaming_fat_binary_is_supported(
        iree_make_const_byte_span(kBundleMagic, data_length)));
  }

  uint8_t unsupported_image[16];
  memset(unsupported_image, 0xFF, sizeof(unsupported_image));
  EXPECT_FALSE(iree_hal_streaming_fat_binary_is_supported(
      iree_make_const_byte_span(unsupported_image, sizeof(unsupported_image))));
  EXPECT_FALSE(iree_hal_streaming_fat_binary_is_supported(
      iree_make_const_byte_span(unsupported_image, /*data_length=*/0)));
}

TEST(FatBinaryTest, SelectsExactTargetBeforeGeneric) {
  const auto generic_elf = MakeMinimalGenericAmdgpuElf(/*machine=*/0x054);
  const auto exact_elf = MakeMinimalAmdgpuElf(/*machine=*/0x041);
  std::vector<uint8_t> bundle = MakeBundle({
      {"hipv4-amdgcn-amd-amdhsa--gfx11-generic", generic_elf},
      {"hipv4-amdgcn-amd-amdhsa--gfx1100", exact_elf},
  });

  const iree_hal_streaming_fat_binary_target_t executable_targets[] = {
      MakeExecutableTarget(IREE_SV("gfx1100:sramecc-:xnack-")),
      MakeExecutableTarget(IREE_SV("gfx11-generic")),
  };
  const iree_hal_streaming_fat_binary_target_t targets[] = {
      {.target_key = executable_targets[0].target_key},
      {.target_key = executable_targets[1].target_key},
  };
  iree_hal_streaming_fat_binary_extract_t extract = {};
  IREE_EXPECT_OK(iree_hal_streaming_fat_binary_extract_for_targets(
      iree_make_const_byte_span(bundle.data(), bundle.size()),
      IREE_ARRAYSIZE(targets), targets, iree_allocator_system(), &extract));

  EXPECT_EQ(extract.match_count, 1);
  EXPECT_EQ(TripleString(extract.matches[0]),
            "hipv4-amdgcn-amd-amdhsa--gfx1100");
  iree_hal_streaming_fat_binary_extract_reset(&extract);
}

TEST(FatBinaryTest, RetainsCommonMatchSetsInlineWithoutAllocating) {
  const auto elf = MakeMinimalAmdgpuElf(/*machine=*/0x041);
  const std::vector<uint8_t> bundle =
      MakeBundle({{"hipv4-amdgcn-amd-amdhsa--gfx1100", elf}});
  const iree_hal_streaming_fat_binary_target_t target =
      MakeExecutableTarget(IREE_SV("gfx1100"));
  ProbedAllocator allocator;

  for (const iree_const_byte_span_t image : {
           iree_make_const_byte_span(elf.data(), elf.size()),
           iree_make_const_byte_span(bundle.data(), bundle.size()),
       }) {
    iree_hal_streaming_fat_binary_extract_t extract = {};
    IREE_ASSERT_OK(iree_hal_streaming_fat_binary_extract_for_targets(
        image, 1, &target, allocator.AsAllocator(), &extract));
    ASSERT_EQ(1u, extract.match_count);
    EXPECT_EQ(extract.inline_matches, extract.matches);
    iree_hal_streaming_fat_binary_extract_reset(&extract);
  }

  EXPECT_EQ(0u, allocator.allocation_count);
  EXPECT_EQ(0u, allocator.free_count);
}

TEST(FatBinaryTest, GrowsMatchStorageOnlyPastInlineCapacity) {
  const auto elf = MakeMinimalAmdgpuElf(/*machine=*/0x041);
  std::vector<std::pair<std::string, std::vector<uint8_t>>> entries;
  for (size_t i = 0;
       i < IREE_HAL_STREAMING_FAT_BINARY_INLINE_MATCH_CAPACITY + 1; ++i) {
    entries.emplace_back("hipv4-amdgcn-amd-amdhsa--gfx1100", elf);
  }
  const std::vector<uint8_t> bundle = MakeBundle(std::move(entries));
  const iree_hal_streaming_fat_binary_target_t target =
      MakeExecutableTarget(IREE_SV("gfx1100"));
  ProbedAllocator allocator;

  iree_hal_streaming_fat_binary_extract_t extract = {};
  IREE_ASSERT_OK(iree_hal_streaming_fat_binary_extract_for_targets(
      iree_make_const_byte_span(bundle.data(), bundle.size()), 1, &target,
      allocator.AsAllocator(), &extract));
  EXPECT_EQ(IREE_HAL_STREAMING_FAT_BINARY_INLINE_MATCH_CAPACITY + 1,
            extract.match_count);
  EXPECT_NE(extract.inline_matches, extract.matches);
  EXPECT_EQ(1u, allocator.allocation_count);
  EXPECT_EQ(0u, allocator.free_count);

  iree_hal_streaming_fat_binary_extract_reset(&extract);
  EXPECT_EQ(1u, allocator.free_count);
}

TEST(FatBinaryTest, VisitsDefinedGlobalObjects) {
  const std::vector<uint8_t> elf = MakeAmdgpuElfWithGlobalSymbols();
  std::vector<std::string> names;
  IREE_EXPECT_OK(iree_hal_streaming_fat_binary_visit_elf_global_objects(
      iree_make_const_byte_span(elf.data(), elf.size()), CollectGlobalName,
      &names));

  EXPECT_EQ(names, (std::vector<std::string>{"managed_value.managed",
                                             "ordinary_global"}));
}

TEST(FatBinaryTest, VisitsGlobalObjectsWithExtendedSectionCount) {
  constexpr size_t kExtendedSectionCount = 0xff00;
  std::vector<uint8_t> elf = MakeAmdgpuElfWithGlobalSymbols();
  Elf64Header header;
  memcpy(&header, elf.data(), sizeof(header));
  Elf64SectionHeader section_zero;
  memcpy(&section_zero, elf.data() + header.shoff, sizeof(section_zero));
  section_zero.size = kExtendedSectionCount;
  elf.resize(header.shoff + kExtendedSectionCount * header.shentsize, 0);
  memcpy(elf.data() + header.shoff, &section_zero, sizeof(section_zero));
  header.shnum = 0;
  memcpy(elf.data(), &header, sizeof(header));

  char target_key[64] = {};
  size_t measured_size = 0;
  IREE_EXPECT_OK(iree_hal_streaming_fat_binary_describe_amdgpu_elf(
      iree_make_const_byte_span(elf.data(), elf.size()), sizeof(target_key),
      target_key, &measured_size));
  EXPECT_EQ(elf.size(), measured_size);

  std::vector<std::string> names;
  IREE_EXPECT_OK(iree_hal_streaming_fat_binary_visit_elf_global_objects(
      iree_make_const_byte_span(elf.data(), elf.size()), CollectGlobalName,
      &names));
  EXPECT_EQ(names, (std::vector<std::string>{"managed_value.managed",
                                             "ordinary_global"}));
}

TEST(FatBinaryTest, RejectsExtendedSectionCountPastTable) {
  constexpr size_t kExtendedSectionCount = 0xff00;
  std::vector<uint8_t> elf = MakeAmdgpuElfWithGlobalSymbols();
  Elf64Header header;
  memcpy(&header, elf.data(), sizeof(header));
  Elf64SectionHeader section_zero;
  memcpy(&section_zero, elf.data() + header.shoff, sizeof(section_zero));
  section_zero.size = kExtendedSectionCount;
  memcpy(elf.data() + header.shoff, &section_zero, sizeof(section_zero));
  header.shnum = 0;
  memcpy(elf.data(), &header, sizeof(header));

  std::vector<std::string> names;
  EXPECT_THAT(
      iree::Status(iree_hal_streaming_fat_binary_visit_elf_global_objects(
          iree_make_const_byte_span(elf.data(), elf.size()), CollectGlobalName,
          &names)),
      StatusIs(iree::StatusCode::kInvalidArgument));
}

TEST(FatBinaryTest, RejectsTruncatedGlobalSymbolTable) {
  std::vector<uint8_t> elf = MakeAmdgpuElfWithGlobalSymbols();
  Elf64Header header;
  memcpy(&header, elf.data(), sizeof(header));
  Elf64SectionHeader symbol_section;
  memcpy(&symbol_section, elf.data() + header.shoff + 2 * header.shentsize,
         sizeof(symbol_section));
  symbol_section.size = elf.size();
  memcpy(elf.data() + header.shoff + 2 * header.shentsize, &symbol_section,
         sizeof(symbol_section));

  std::vector<std::string> names;
  EXPECT_THAT(
      iree::Status(iree_hal_streaming_fat_binary_visit_elf_global_objects(
          iree_make_const_byte_span(elf.data(), elf.size()), CollectGlobalName,
          &names)),
      StatusIs(iree::StatusCode::kOutOfRange));
}

TEST(FatBinaryTest, RejectsOutOfRangeGlobalName) {
  std::vector<uint8_t> elf = MakeAmdgpuElfWithGlobalSymbols();
  Elf64Header header;
  memcpy(&header, elf.data(), sizeof(header));
  Elf64SectionHeader symbol_section;
  memcpy(&symbol_section, elf.data() + header.shoff + 2 * header.shentsize,
         sizeof(symbol_section));
  Elf64Symbol symbol;
  memcpy(&symbol, elf.data() + symbol_section.offset + sizeof(Elf64Symbol),
         sizeof(symbol));
  symbol.name = UINT32_MAX;
  memcpy(elf.data() + symbol_section.offset + sizeof(Elf64Symbol), &symbol,
         sizeof(symbol));

  std::vector<std::string> names;
  EXPECT_THAT(
      iree::Status(iree_hal_streaming_fat_binary_visit_elf_global_objects(
          iree_make_const_byte_span(elf.data(), elf.size()), CollectGlobalName,
          &names)),
      StatusIs(iree::StatusCode::kInvalidArgument));
}

TEST(FatBinaryTest, FallsBackToGenericTarget) {
  const auto elf = MakeMinimalGenericAmdgpuElf(/*machine=*/0x054);
  std::vector<uint8_t> bundle =
      MakeBundle({{"hipv4-amdgcn-amd-amdhsa--gfx11-generic", elf}});

  const iree_hal_streaming_fat_binary_target_t executable_targets[] = {
      MakeExecutableTarget(IREE_SV("gfx1100:sramecc-:xnack-")),
      MakeExecutableTarget(IREE_SV("gfx11-generic")),
  };
  const iree_hal_streaming_fat_binary_target_t targets[] = {
      {.target_key = executable_targets[0].target_key},
      {.target_key = executable_targets[1].target_key},
  };
  iree_hal_streaming_fat_binary_extract_t extract = {};
  IREE_EXPECT_OK(iree_hal_streaming_fat_binary_extract_for_targets(
      iree_make_const_byte_span(bundle.data(), bundle.size()),
      IREE_ARRAYSIZE(targets), targets, iree_allocator_system(), &extract));

  EXPECT_EQ(extract.match_count, 1);
  EXPECT_EQ(TripleString(extract.matches[0]),
            "hipv4-amdgcn-amd-amdhsa--gfx11-generic");
  iree_hal_streaming_fat_binary_extract_reset(&extract);
}

TEST(FatBinaryTest, MatchesBareGenericTarget) {
  const auto elf = MakeMinimalGenericAmdgpuElf(/*machine=*/0x054);
  std::vector<uint8_t> bundle = MakeBundle({{"gfx11-generic", elf}});

  const iree_hal_streaming_fat_binary_target_t executable_targets[] = {
      MakeExecutableTarget(IREE_SV("gfx1100")),
      MakeExecutableTarget(IREE_SV("gfx11-generic")),
  };
  const iree_hal_streaming_fat_binary_target_t targets[] = {
      {.target_key = executable_targets[0].target_key},
      {.target_key = executable_targets[1].target_key},
  };
  iree_hal_streaming_fat_binary_extract_t extract = {};
  IREE_EXPECT_OK(iree_hal_streaming_fat_binary_extract_for_targets(
      iree_make_const_byte_span(bundle.data(), bundle.size()),
      IREE_ARRAYSIZE(targets), targets, iree_allocator_system(), &extract));

  EXPECT_EQ(extract.match_count, 1);
  EXPECT_EQ(TripleString(extract.matches[0]), "gfx11-generic");
  iree_hal_streaming_fat_binary_extract_reset(&extract);
}

TEST(FatBinaryTest, ReportsMissingRankedTargets) {
  const auto elf = MakeMinimalAmdgpuElf(/*machine=*/0x04c);
  std::vector<uint8_t> bundle =
      MakeBundle({{"hipv4-amdgcn-amd-amdhsa--gfx942", elf}});

  const iree_hal_streaming_fat_binary_target_t executable_targets[] = {
      MakeExecutableTarget(IREE_SV("gfx1100")),
      MakeExecutableTarget(IREE_SV("gfx11-generic")),
  };
  const iree_hal_streaming_fat_binary_target_t targets[] = {
      {.target_key = executable_targets[0].target_key},
      {.target_key = executable_targets[1].target_key},
  };
  iree_hal_streaming_fat_binary_extract_t extract = {};
  EXPECT_THAT(
      iree::Status(iree_hal_streaming_fat_binary_extract_for_targets(
          iree_make_const_byte_span(bundle.data(), bundle.size()),
          IREE_ARRAYSIZE(targets), targets, iree_allocator_system(), &extract)),
      StatusIs(iree::StatusCode::kNotFound));
  iree_hal_streaming_fat_binary_extract_reset(&extract);
}

TEST(FatBinaryTest, SelectsRawElfWithCompatibleFeatures) {
  constexpr uint32_t kSrameccOn = 0xC00;
  constexpr uint32_t kXnackOff = 0x200;
  const auto elf = MakeMinimalAmdgpuElf(
      /*machine=*/0x04c, /*generic_version=*/0, kSrameccOn | kXnackOff);
  const iree_hal_streaming_fat_binary_target_t executable_target =
      MakeExecutableTarget(IREE_SV("gfx942:sramecc+:xnack-"));
  const iree_hal_streaming_fat_binary_target_t target = {
      .target_key = executable_target.target_key,
  };

  iree_hal_streaming_fat_binary_extract_t extract = {};
  IREE_EXPECT_OK(iree_hal_streaming_fat_binary_extract_for_targets(
      iree_make_const_byte_span(elf.data(), elf.size()), 1, &target,
      iree_allocator_system(), &extract));

  ASSERT_EQ(extract.match_count, 1);
  iree_hal_streaming_fat_binary_extract_reset(&extract);
}

TEST(FatBinaryTest, MeasuresSectionDataAfterSectionTable) {
  std::vector<uint8_t> elf = MakeMinimalAmdgpuElf();
  Elf64SectionHeader section = {
      .name = 0,
      .type = 1,
      .flags = 0,
      .address = 0,
      .offset = sizeof(Elf64Header) + sizeof(Elf64SectionHeader),
      .size = 17,
      .link = 0,
      .info = 0,
      .address_alignment = 1,
      .entry_size = 0,
  };
  AppendBytes(elf, &section, sizeof(section));
  elf.resize(section.offset + section.size, uint8_t{0xA5});

  Elf64Header header;
  memcpy(&header, elf.data(), sizeof(header));
  header.shoff = sizeof(Elf64Header);
  header.shentsize = sizeof(Elf64SectionHeader);
  header.shnum = 1;
  memcpy(elf.data(), &header, sizeof(header));

  char target_key[64] = {};
  size_t measured_size = 0;
  IREE_EXPECT_OK(iree_hal_streaming_fat_binary_describe_amdgpu_elf(
      iree_make_const_byte_span(elf.data(), elf.size()), sizeof(target_key),
      target_key, &measured_size));
  EXPECT_EQ(elf.size(), measured_size);
}

TEST(FatBinaryTest, MeasuresProgramSegmentWithoutSectionTable) {
  std::vector<uint8_t> elf = MakeMinimalAmdgpuElf();
  Elf64ProgramHeader program = {
      .type = 1,
      .flags = 0,
      .offset = sizeof(Elf64Header) + sizeof(Elf64ProgramHeader) + 8,
      .virtual_address = 0,
      .physical_address = 0,
      .file_size = 29,
      .memory_size = 29,
      .alignment = 8,
  };
  AppendBytes(elf, &program, sizeof(program));
  elf.resize(program.offset + program.file_size, uint8_t{0x5A});

  Elf64Header header;
  memcpy(&header, elf.data(), sizeof(header));
  header.phoff = sizeof(Elf64Header);
  header.phentsize = sizeof(Elf64ProgramHeader);
  header.phnum = 1;
  header.shoff = 0;
  header.shentsize = 0;
  header.shnum = 0;
  memcpy(elf.data(), &header, sizeof(header));

  char target_key[64] = {};
  size_t measured_size = 0;
  IREE_EXPECT_OK(iree_hal_streaming_fat_binary_describe_amdgpu_elf(
      iree_make_const_byte_span(elf.data(), elf.size()), sizeof(target_key),
      target_key, &measured_size));
  EXPECT_EQ(elf.size(), measured_size);
}

TEST(FatBinaryTest, StrictTargetSelectsOnlyItsOwnMachine) {
  constexpr uint32_t kAnyFeatures = 0x500;
  auto images = MakeMinimalGenericAmdgpuElf(/*machine=*/0x05b);
  const auto base = MakeMinimalAmdgpuElf(/*machine=*/0x049, 0, kAnyFeatures);
  AppendBytes(images, base.data(), base.size());
  const auto strict = MakeMinimalAmdgpuElf(/*machine=*/0x0eb, 0, kAnyFeatures);
  AppendBytes(images, strict.data(), strict.size());

  const auto target = MakeExecutableTarget(IREE_SV("gfx1250-strict"));
  iree_hal_streaming_fat_binary_extract_t extract = {};
  IREE_ASSERT_OK(iree_hal_streaming_fat_binary_extract_for_targets(
      iree_make_const_byte_span(images.data(), images.size()), 1, &target,
      iree_allocator_system(), &extract));
  ASSERT_EQ(extract.match_count, 1);
  EXPECT_EQ(extract.matches[0].data.data,
            images.data() + images.size() - strict.size());
  iree_hal_streaming_fat_binary_extract_reset(&extract);
}

TEST(FatBinaryTest, FiltersIncompatibleConcatenatedElfFeatures) {
  constexpr uint32_t kSrameccOn = 0xC00;
  constexpr uint32_t kXnackOff = 0x200;
  constexpr uint32_t kXnackOn = 0x300;
  const auto xnack_on_elf = MakeMinimalAmdgpuElf(
      /*machine=*/0x04c, /*generic_version=*/0, kSrameccOn | kXnackOn);
  const auto xnack_off_elf = MakeMinimalAmdgpuElf(
      /*machine=*/0x04c, /*generic_version=*/0, kSrameccOn | kXnackOff);
  std::vector<uint8_t> concatenated = xnack_on_elf;
  concatenated.insert(concatenated.end(), xnack_off_elf.begin(),
                      xnack_off_elf.end());

  const iree_hal_streaming_fat_binary_target_t executable_target =
      MakeExecutableTarget(IREE_SV("gfx942:sramecc+:xnack-"));
  const iree_hal_streaming_fat_binary_target_t target = {
      .target_key = executable_target.target_key,
  };
  iree_hal_streaming_fat_binary_extract_t extract = {};
  IREE_EXPECT_OK(iree_hal_streaming_fat_binary_extract_for_targets(
      iree_make_const_byte_span(concatenated.data(), concatenated.size()), 1,
      &target, iree_allocator_system(), &extract));

  ASSERT_EQ(extract.match_count, 1);
  EXPECT_EQ(extract.matches[0].data.data,
            concatenated.data() + xnack_on_elf.size());
  iree_hal_streaming_fat_binary_extract_reset(&extract);
}

TEST(FatBinaryTest, ClonesSizeLessBundleIntoOwnedStorage) {
  const auto elf = MakeMinimalAmdgpuElf(/*machine=*/0x041);
  std::vector<uint8_t> bundle =
      MakeBundle({{"hipv4-amdgcn-amd-amdhsa--gfx1100", elf}});

  void* clone = nullptr;
  iree_host_size_t clone_length = 0;
  IREE_ASSERT_OK(iree_hal_streaming_fat_binary_clone(
      iree_make_const_byte_span(bundle.data(), /*data_length=*/0),
      iree_allocator_system(), &clone, &clone_length));
  ASSERT_EQ(bundle.size(), clone_length);
  ASSERT_NE(bundle.data(), clone);

  std::fill(bundle.begin(), bundle.end(), uint8_t{0xA5});
  const iree_hal_streaming_fat_binary_target_t executable_target =
      MakeExecutableTarget(IREE_SV("gfx1100"));
  const iree_hal_streaming_fat_binary_target_t target = {
      .target_key = executable_target.target_key,
  };
  iree_hal_streaming_fat_binary_extract_t extract = {};
  IREE_EXPECT_OK(iree_hal_streaming_fat_binary_extract_for_targets(
      iree_make_const_byte_span(clone, clone_length), 1, &target,
      iree_allocator_system(), &extract));
  ASSERT_EQ(1, extract.match_count);
  EXPECT_EQ(TripleString(extract.matches[0]),
            "hipv4-amdgcn-amd-amdhsa--gfx1100");

  iree_hal_streaming_fat_binary_extract_reset(&extract);
  iree_allocator_free(iree_allocator_system(), clone);
}

TEST(FatBinaryTest, ClonesWrapperAndRebasesPayloadPointer) {
  constexpr uint32_t kHipFatBinaryMagic = 0x48495046u;
  const auto elf = MakeMinimalAmdgpuElf(/*machine=*/0x041);
  std::vector<uint8_t> bundle =
      MakeBundle({{"hipv4-amdgcn-amd-amdhsa--gfx1100", elf}});
  HipFatBinaryHeader wrapper = {
      .magic = kHipFatBinaryMagic,
      .version = 1,
      .binary = bundle.data(),
      .reserved = nullptr,
  };

  void* clone = nullptr;
  iree_host_size_t clone_length = 0;
  IREE_ASSERT_OK(iree_hal_streaming_fat_binary_clone(
      iree_make_const_byte_span(&wrapper, /*data_length=*/0),
      iree_allocator_system(), &clone, &clone_length));
  ASSERT_EQ(sizeof(wrapper) + bundle.size(), clone_length);

  HipFatBinaryHeader cloned_wrapper = {};
  memcpy(&cloned_wrapper, clone, sizeof(cloned_wrapper));
  EXPECT_EQ(kHipFatBinaryMagic, cloned_wrapper.magic);
  EXPECT_EQ(static_cast<uint8_t*>(clone) + sizeof(cloned_wrapper),
            cloned_wrapper.binary);

  wrapper.binary = nullptr;
  std::fill(bundle.begin(), bundle.end(), uint8_t{0xA5});
  const iree_hal_streaming_fat_binary_target_t executable_target =
      MakeExecutableTarget(IREE_SV("gfx1100"));
  const iree_hal_streaming_fat_binary_target_t target = {
      .target_key = executable_target.target_key,
  };
  iree_hal_streaming_fat_binary_extract_t extract = {};
  IREE_EXPECT_OK(iree_hal_streaming_fat_binary_extract_for_targets(
      iree_make_const_byte_span(clone, clone_length), 1, &target,
      iree_allocator_system(), &extract));
  ASSERT_EQ(1, extract.match_count);
  EXPECT_EQ(TripleString(extract.matches[0]),
            "hipv4-amdgcn-amd-amdhsa--gfx1100");

  iree_hal_streaming_fat_binary_extract_reset(&extract);
  iree_allocator_free(iree_allocator_system(), clone);
}

}  // namespace
