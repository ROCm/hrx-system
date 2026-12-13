// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/native/amdgpu/metadata.h"

#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "iree/base/internal/arena.h"
#include "iree/hal/driver/amd/gpu/image/hsaco_metadata.h"
#include "iree/io/vec_stream.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/target/emit/native/elf.h"

namespace loom {
namespace {

std::string BuilderString(const iree_string_builder_t& builder) {
  iree_string_view_t view = iree_string_builder_view(&builder);
  return std::string(view.data, view.size);
}

bool Contains(const std::string& value, const char* substring) {
  return value.find(substring) != std::string::npos;
}

void ExpectOrderedSubstrings(
    const std::string& value,
    std::initializer_list<const char*> ordered_substrings) {
  size_t offset = 0;
  for (const char* substring : ordered_substrings) {
    const size_t position = value.find(substring, offset);
    ASSERT_NE(position, std::string::npos)
        << "missing ordered substring after byte " << offset << ": "
        << substring;
    offset = position + strlen(substring);
  }
}

using StreamPtr =
    std::unique_ptr<iree_io_stream_t, void (*)(iree_io_stream_t*)>;

class TestArena {
 public:
  TestArena() {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &block_pool_);
    iree_arena_initialize(&block_pool_, &arena_);
  }

  ~TestArena() {
    iree_arena_deinitialize(&arena_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  iree_arena_allocator_t* arena() { return &arena_; }

 private:
  // Block pool backing the test arena.
  iree_arena_block_pool_t block_pool_ = {0};
  // Arena receiving transient ELF writer storage.
  iree_arena_allocator_t arena_ = {0};
};

StreamPtr CreateStream() {
  iree_io_stream_t* stream = nullptr;
  IREE_CHECK_OK(iree_io_vec_stream_create(
      IREE_IO_STREAM_MODE_READABLE | IREE_IO_STREAM_MODE_WRITABLE |
          IREE_IO_STREAM_MODE_SEEKABLE | IREE_IO_STREAM_MODE_RESIZABLE,
      1024, iree_allocator_system(), &stream));
  return StreamPtr(stream, iree_io_stream_release);
}

std::string StreamBytes(iree_io_stream_t* stream) {
  const iree_io_stream_pos_t length = iree_io_stream_length(stream);
  IREE_ASSERT_GE(length, 0);
  std::string bytes((size_t)length, '\0');
  IREE_CHECK_OK(iree_io_stream_seek(stream, IREE_IO_STREAM_SEEK_SET, 0));
  IREE_CHECK_OK(iree_io_stream_read(stream, bytes.size(), bytes.data(), NULL));
  return bytes;
}

uint16_t LoadLeU16(const std::string& bytes, size_t offset) {
  return (uint16_t)(uint8_t)bytes[offset + 0] |
         ((uint16_t)(uint8_t)bytes[offset + 1] << 8);
}

uint32_t LoadLeU32(const std::string& bytes, size_t offset) {
  return ((uint32_t)(uint8_t)bytes[offset + 0]) |
         ((uint32_t)(uint8_t)bytes[offset + 1] << 8) |
         ((uint32_t)(uint8_t)bytes[offset + 2] << 16) |
         ((uint32_t)(uint8_t)bytes[offset + 3] << 24);
}

uint64_t LoadLeU64(const std::string& bytes, size_t offset) {
  uint64_t value = 0;
  for (size_t i = 0; i < 8; ++i) {
    value |= (uint64_t)(uint8_t)bytes[offset + i] << (8 * i);
  }
  return value;
}

size_t Align4(size_t value) { return (value + 3u) & ~3u; }

loom_amdgpu_metadata_kernel_t MinimalKernel() {
  return {
      .name = IREE_SV("loom_kernel"),
      .descriptor_symbol = IREE_SV("loom_kernel.kd"),
      .kernarg_segment_size = 0,
      .kernarg_segment_alignment = 8,
      .wavefront_size = 32,
      .group_segment_fixed_size = 0,
      .private_segment_fixed_size = 0,
      .sgpr_count = 3,
      .vgpr_count = 0,
      .max_flat_workgroup_size = 64,
      .required_workgroup_size = {.x = 64, .y = 1, .z = 1},
      .has_required_workgroup_size = true,
      .workgroup_cluster_size = {},
      .has_workgroup_cluster_size = false,
      .target_extensions = {},
      .arguments = nullptr,
      .argument_count = 0,
  };
}

loom_amdgpu_code_object_metadata_t MetadataForKernel(
    const loom_amdgpu_metadata_kernel_t* kernel) {
  return {
      .target = IREE_SV("amdgcn-amd-amdhsa--gfx1100"),
      .kernels = kernel,
      .kernel_count = 1,
  };
}

TEST(AmdgpuMetadataTest, AppendsAssemblyMetadataForNoArgumentKernel) {
  loom_amdgpu_metadata_kernel_t kernel = MinimalKernel();
  loom_amdgpu_code_object_metadata_t metadata = MetadataForKernel(&kernel);

  iree_string_builder_t builder;
  iree_string_builder_initialize(iree_allocator_system(), &builder);
  IREE_ASSERT_OK(loom_amdgpu_metadata_append_assembly(&metadata, &builder));
  std::string text = BuilderString(builder);
  iree_string_builder_deinitialize(&builder);

  EXPECT_TRUE(Contains(text, ".amdgpu_metadata\n")) << text;
  EXPECT_TRUE(Contains(text, "  amdhsa.version:\n")) << text;
  EXPECT_TRUE(Contains(text, "    - 1\n    - 2\n")) << text;
  EXPECT_TRUE(Contains(text, "  amdhsa.target: 'amdgcn-amd-amdhsa--gfx1100'\n"))
      << text;
  EXPECT_TRUE(Contains(text, "  amdhsa.kernels:\n")) << text;
  EXPECT_TRUE(Contains(text, "    - .name: 'loom_kernel'\n")) << text;
  EXPECT_TRUE(Contains(text, "      .symbol: 'loom_kernel.kd'\n")) << text;
  EXPECT_TRUE(Contains(text, "      .kernarg_segment_size: 0\n")) << text;
  EXPECT_TRUE(Contains(text, "      .kernarg_segment_align: 8\n")) << text;
  EXPECT_TRUE(Contains(text, "      .wavefront_size: 32\n")) << text;
  EXPECT_TRUE(Contains(text, "      .sgpr_count: 3\n")) << text;
  EXPECT_TRUE(Contains(text, "      .vgpr_count: 0\n")) << text;
  EXPECT_TRUE(Contains(text, "      .max_flat_workgroup_size: 64\n")) << text;
  EXPECT_TRUE(Contains(text, "      .reqd_workgroup_size:\n")) << text;
  EXPECT_FALSE(Contains(text, "      .cluster_dims:\n")) << text;
  EXPECT_TRUE(Contains(text, "      .args: []\n")) << text;
  EXPECT_TRUE(Contains(text, ".end_amdgpu_metadata\n")) << text;
}

TEST(AmdgpuMetadataTest, OmitsOptionalRequiredWorkgroupSize) {
  loom_amdgpu_metadata_kernel_t kernel = MinimalKernel();
  kernel.required_workgroup_size = {};
  kernel.has_required_workgroup_size = false;
  loom_amdgpu_code_object_metadata_t metadata = MetadataForKernel(&kernel);

  iree_string_builder_t text_builder;
  iree_string_builder_initialize(iree_allocator_system(), &text_builder);
  IREE_ASSERT_OK(
      loom_amdgpu_metadata_append_assembly(&metadata, &text_builder));
  std::string text = BuilderString(text_builder);
  iree_string_builder_deinitialize(&text_builder);

  EXPECT_TRUE(Contains(text, "      .max_flat_workgroup_size: 64\n")) << text;
  EXPECT_FALSE(Contains(text, "      .reqd_workgroup_size:\n")) << text;

  iree_string_builder_t msgpack_builder;
  iree_string_builder_initialize(iree_allocator_system(), &msgpack_builder);
  IREE_ASSERT_OK(
      loom_amdgpu_metadata_append_msgpack(&metadata, &msgpack_builder));
  std::string bytes = BuilderString(msgpack_builder);
  iree_string_builder_deinitialize(&msgpack_builder);

  EXPECT_TRUE(Contains(bytes, ".max_flat_workgroup_size"));
  EXPECT_FALSE(Contains(bytes, ".reqd_workgroup_size"));
  EXPECT_FALSE(Contains(bytes, ".cluster_dims"));
}

TEST(AmdgpuMetadataTest, AppendsWorkgroupClusterDimensions) {
  loom_amdgpu_metadata_kernel_t kernel = MinimalKernel();
  kernel.workgroup_cluster_size = {.x = 1, .y = 2, .z = 1};
  kernel.has_workgroup_cluster_size = true;
  loom_amdgpu_code_object_metadata_t metadata = MetadataForKernel(&kernel);

  iree_string_builder_t text_builder;
  iree_string_builder_initialize(iree_allocator_system(), &text_builder);
  IREE_ASSERT_OK(
      loom_amdgpu_metadata_append_assembly(&metadata, &text_builder));
  std::string text = BuilderString(text_builder);
  iree_string_builder_deinitialize(&text_builder);

  EXPECT_TRUE(Contains(text,
                       "      .cluster_dims:\n"
                       "        - 1\n"
                       "        - 2\n"
                       "        - 1\n"))
      << text;

  iree_string_builder_t msgpack_builder;
  iree_string_builder_initialize(iree_allocator_system(), &msgpack_builder);
  IREE_ASSERT_OK(
      loom_amdgpu_metadata_append_msgpack(&metadata, &msgpack_builder));
  std::string bytes = BuilderString(msgpack_builder);
  iree_string_builder_deinitialize(&msgpack_builder);

  std::string encoded_cluster_dims = ".cluster_dims";
  encoded_cluster_dims.append("\x93\x01\x02\x01", 4);
  EXPECT_NE(bytes.find(encoded_cluster_dims), std::string::npos);
}

TEST(AmdgpuMetadataTest, AppendsEveryGeneratedTargetMetadataProperty) {
  iree_host_size_t property_count = 0;
  for (iree_host_size_t target_ordinal = 0;
       target_ordinal < loom_amdgpu_target_info_target_count();
       ++target_ordinal) {
    const loom_amdgpu_target_info_t* target =
        loom_amdgpu_target_info_target_at(target_ordinal);
    ASSERT_NE(target, nullptr);
    loom_amdgpu_metadata_kernel_t kernel = MinimalKernel();
    kernel.target_extensions = target->kernel_metadata_extensions;
    loom_amdgpu_code_object_metadata_t metadata = MetadataForKernel(&kernel);

    iree_string_builder_t text_builder;
    iree_string_builder_initialize(iree_allocator_system(), &text_builder);
    IREE_ASSERT_OK(
        loom_amdgpu_metadata_append_assembly(&metadata, &text_builder));
    const std::string text = BuilderString(text_builder);
    iree_string_builder_deinitialize(&text_builder);

    iree_string_builder_t msgpack_builder;
    iree_string_builder_initialize(iree_allocator_system(), &msgpack_builder);
    IREE_ASSERT_OK(
        loom_amdgpu_metadata_append_msgpack(&metadata, &msgpack_builder));
    const std::string bytes = BuilderString(msgpack_builder);
    iree_string_builder_deinitialize(&msgpack_builder);

    for (uint16_t property_ordinal = 0;
         property_ordinal < target->kernel_metadata_extensions.count;
         ++property_ordinal) {
      const loom_amdgpu_metadata_string_property_t* property =
          &target->kernel_metadata_extensions.entries[property_ordinal];
      const std::string key(property->key.data, property->key.size);
      const std::string value(property->value.data, property->value.size);
      const std::string expected_text = "      " + key + ": " + value + "\n";
      EXPECT_NE(text.find(expected_text), std::string::npos) << text;
      EXPECT_NE(bytes.find(key), std::string::npos);
      EXPECT_NE(bytes.find(value), std::string::npos);
      ++property_count;
    }
  }
  EXPECT_GT(property_count, 0u);
}

TEST(AmdgpuMetadataTest, AppendsMsgpackMetadataForNoArgumentKernel) {
  loom_amdgpu_metadata_kernel_t kernel = MinimalKernel();
  kernel.workgroup_processor_mode = true;
  loom_amdgpu_code_object_metadata_t metadata = MetadataForKernel(&kernel);

  iree_string_builder_t builder;
  iree_string_builder_initialize(iree_allocator_system(), &builder);
  IREE_ASSERT_OK(loom_amdgpu_metadata_append_msgpack(&metadata, &builder));
  std::string bytes = BuilderString(builder);
  iree_string_builder_deinitialize(&builder);

  ASSERT_GT(bytes.size(), 0u);
  EXPECT_TRUE(Contains(bytes, "amdhsa.version"));
  EXPECT_TRUE(Contains(bytes, "amdhsa.target"));
  EXPECT_TRUE(Contains(bytes, "amdhsa.kernels"));
  EXPECT_TRUE(Contains(bytes, "amdgcn-amd-amdhsa--gfx1100"));
  EXPECT_TRUE(Contains(bytes, "loom_kernel"));
  EXPECT_TRUE(Contains(bytes, "loom_kernel.kd"));
  ExpectOrderedSubstrings(
      bytes,
      {".wavefront_size", ".workgroup_processor_mode\x01", "amdhsa.target"});
  EXPECT_TRUE(Contains(bytes, ".args"));
  EXPECT_FALSE(Contains(bytes, ".amdgpu_metadata"));
}

TEST(AmdgpuMetadataTest, AppendsCanonicalMsgpackMapOrder) {
  const loom_amdgpu_metadata_argument_t arguments[] = {{
      .name = IREE_SV("input"),
      .offset = 0,
      .size = 8,
      .alignment = 8,
      .kind = LOOM_AMDGPU_METADATA_ARGUMENT_GLOBAL_BUFFER,
      .address_space = IREE_SV("global"),
      .access = IREE_SV("read_write"),
      .actual_access = IREE_SV("read_only"),
  }};
  loom_amdgpu_metadata_kernel_t kernel = MinimalKernel();
  kernel.kernarg_segment_size = 8;
  kernel.workgroup_cluster_size = {.x = 1, .y = 2, .z = 1};
  kernel.has_workgroup_cluster_size = true;
  kernel.arguments = arguments;
  kernel.argument_count = IREE_ARRAYSIZE(arguments);
  loom_amdgpu_code_object_metadata_t metadata = MetadataForKernel(&kernel);
  const loom_amdgpu_target_info_t* target = nullptr;
  IREE_ASSERT_OK(
      loom_amdgpu_target_info_lookup_target(IREE_SV("gfx1250"), &target));
  ASSERT_NE(target, nullptr);
  kernel.target_extensions = target->kernel_metadata_extensions;
  metadata.target = IREE_SV("amdgcn-amd-amdhsa--gfx1250");

  iree_string_builder_t builder;
  iree_string_builder_initialize(iree_allocator_system(), &builder);
  IREE_ASSERT_OK(loom_amdgpu_metadata_append_msgpack(&metadata, &builder));
  std::string bytes = BuilderString(builder);
  iree_string_builder_deinitialize(&builder);

  // ROCr's loaded metadata uses this lexicographic map-key order. Matching it
  // keeps every string at the same ELF virtual address across loader
  // canonicalization so runtime metadata can safely borrow loaded bytes.
  ExpectOrderedSubstrings(bytes, {"amdhsa.kernels",
                                  ".args",
                                  ".access",
                                  ".actual_access",
                                  ".address_space",
                                  ".align",
                                  ".name",
                                  ".offset",
                                  ".size",
                                  ".value_kind",
                                  ".cluster_dims",
                                  ".gfx1250_revision",
                                  ".group_segment_fixed_size",
                                  ".kernarg_segment_align",
                                  ".kernarg_segment_size",
                                  ".max_flat_workgroup_size",
                                  ".name",
                                  ".private_segment_fixed_size",
                                  ".reqd_workgroup_size",
                                  ".sgpr_count",
                                  ".symbol",
                                  ".vgpr_count",
                                  ".wavefront_size",
                                  "amdhsa.target",
                                  "amdhsa.version"});
}

TEST(AmdgpuMetadataTest, RetainsAccumulatorCountIncludingZero) {
  for (uint32_t count : {0u, 4u, 256u}) {
    SCOPED_TRACE(count);
    auto kernel = MinimalKernel();
    kernel.wavefront_size = 64;
    kernel.vgpr_count = 12 + count;
    kernel.agpr_count = count;
    kernel.has_agpr_count = true;
    auto metadata = MetadataForKernel(&kernel);
    metadata.target = IREE_SV("amdgcn-amd-amdhsa--gfx90a");

    iree_string_builder_t builder;
    iree_string_builder_initialize(iree_allocator_system(), &builder);
    IREE_ASSERT_OK(loom_amdgpu_metadata_append_assembly(&metadata, &builder));
    EXPECT_NE(
        BuilderString(builder).find(".agpr_count: " + std::to_string(count)),
        std::string::npos);
    iree_string_builder_reset(&builder);
    IREE_ASSERT_OK(loom_amdgpu_metadata_append_msgpack(&metadata, &builder));
    const std::string bytes = BuilderString(builder);
    ExpectOrderedSubstrings(bytes, {"amdhsa.kernels", ".agpr_count", ".args",
                                    ".vgpr_count", "amdhsa.target"});
    const size_t value_offset =
        bytes.find(".agpr_count") + strlen(".agpr_count");
    if (count < 128) {
      EXPECT_EQ((uint8_t)bytes[value_offset], count);
    } else {
      // MessagePack encodes 256 as uint16, in network byte order.
      EXPECT_EQ(bytes.substr(value_offset, 3), std::string("\xcd\x01\x00", 3));
    }
    iree_string_builder_deinitialize(&builder);
  }
}

TEST(AmdgpuMetadataTest, BuildsElfNoteMetadata) {
  loom_amdgpu_metadata_kernel_t kernel = MinimalKernel();
  loom_amdgpu_code_object_metadata_t metadata = MetadataForKernel(&kernel);

  iree_string_builder_t payload_builder;
  iree_string_builder_initialize(iree_allocator_system(), &payload_builder);
  IREE_ASSERT_OK(
      loom_amdgpu_metadata_append_msgpack(&metadata, &payload_builder));
  std::string payload = BuilderString(payload_builder);
  iree_string_builder_deinitialize(&payload_builder);

  TestArena arena;
  iree_const_byte_span_t note_span = iree_const_byte_span_empty();
  bool accepted = false;
  IREE_ASSERT_OK(loom_amdgpu_metadata_build_elf_note(
      &metadata, arena.arena(), {}, &accepted, &note_span));
  ASSERT_TRUE(accepted);
  std::string note((const char*)note_span.data, note_span.data_length);

  const char note_name[] = {'A', 'M', 'D', 'G', 'P', 'U', '\0'};
  constexpr size_t kHeaderSize = 12;
  const size_t name_size = sizeof(note_name);
  const size_t desc_offset = Align4(kHeaderSize + name_size);
  const size_t note_size = Align4(desc_offset + payload.size());
  ASSERT_EQ(note.size(), note_size);
  ASSERT_GE(note.size(), desc_offset + payload.size());

  EXPECT_EQ(LoadLeU32(note, 0), name_size);
  EXPECT_EQ(LoadLeU32(note, 4), payload.size());
  EXPECT_EQ(LoadLeU32(note, 8), 32u);
  EXPECT_EQ(note.substr(kHeaderSize, name_size),
            std::string(note_name, name_size));
  for (size_t i = kHeaderSize + name_size; i < desc_offset; ++i) {
    EXPECT_EQ((uint8_t)note[i], 0u);
  }
  EXPECT_EQ(note.substr(desc_offset, payload.size()), payload);
  for (size_t i = desc_offset + payload.size(); i < note_size; ++i) {
    EXPECT_EQ((uint8_t)note[i], 0u);
  }
}

TEST(AmdgpuMetadataTest, WritesElfEnvelopeContainingMetadataNote) {
  loom_amdgpu_metadata_kernel_t kernel = MinimalKernel();
  loom_amdgpu_code_object_metadata_t metadata = MetadataForKernel(&kernel);

  TestArena note_arena;
  iree_const_byte_span_t note_span = iree_const_byte_span_empty();
  bool accepted = false;
  IREE_ASSERT_OK(loom_amdgpu_metadata_build_elf_note(
      &metadata, note_arena.arena(), {}, &accepted, &note_span));
  ASSERT_TRUE(accepted);
  std::string note((const char*)note_span.data, note_span.data_length);

  const loom_native_elf_section_t sections[] = {{
      .name = IREE_SV(".note"),
      .type = LOOM_NATIVE_ELF_SECTION_TYPE_NOTE,
      .flags = LOOM_NATIVE_ELF_SECTION_FLAG_ALLOC,
      .address = 0,
      .alignment = 4,
      .entry_size = 0,
      .link = 0,
      .info = 0,
      .contents = iree_make_const_byte_span(note.data(), note.size()),
  }};
  const loom_native_elf_segment_t segments[] = {{
      .type = LOOM_NATIVE_ELF_PROGRAM_TYPE_NOTE,
      .flags = LOOM_NATIVE_ELF_PROGRAM_FLAG_READ,
      .file_offset = {},
      .file_size = {},
      .memory_size = {},
      .first_section = 0,
      .section_count = 1,
      .virtual_address = 0,
      .physical_address = 0,
      .alignment = 4,
  }};
  const loom_native_elf64le_file_t file = {
      .type = LOOM_NATIVE_ELF_FILE_TYPE_DYN,
      .machine = LOOM_NATIVE_ELF_MACHINE_AMDGPU,
      .os_abi = LOOM_NATIVE_ELF_OS_ABI_AMDGPU_HSA,
      .abi_version = LOOM_NATIVE_ELF_ABI_VERSION_AMDGPU_HSA_V5,
      .flags = LOOM_NATIVE_ELF_AMDGPU_FLAG_MACH_GFX1100,
      .entry = 0,
      .sections = sections,
      .section_count = IREE_ARRAYSIZE(sections),
      .segments = segments,
      .segment_count = IREE_ARRAYSIZE(segments),
  };

  StreamPtr stream = CreateStream();
  TestArena arena;
  loom_native_elf_layout_t layout = {};
  IREE_ASSERT_OK(
      loom_native_elf64le_build_layout(&file, arena.arena(), &layout));
  IREE_ASSERT_OK(loom_native_elf64le_write_file(&file, &layout, stream.get()));
  std::string bytes = StreamBytes(stream.get());

  EXPECT_EQ(bytes.substr(0, 4), std::string("\x7f"
                                            "ELF",
                                            4));
  EXPECT_EQ((uint8_t)bytes[7], LOOM_NATIVE_ELF_OS_ABI_AMDGPU_HSA);
  EXPECT_EQ((uint8_t)bytes[8], LOOM_NATIVE_ELF_ABI_VERSION_AMDGPU_HSA_V5);
  EXPECT_EQ(LoadLeU16(bytes, 18), LOOM_NATIVE_ELF_MACHINE_AMDGPU);
  EXPECT_EQ(LoadLeU32(bytes, 48), LOOM_NATIVE_ELF_AMDGPU_FLAG_MACH_GFX1100);
  ASSERT_EQ(LoadLeU16(bytes, 56), 1u);
  const size_t program_header_offset = (size_t)LoadLeU64(bytes, 32);
  EXPECT_EQ(LoadLeU32(bytes, program_header_offset),
            LOOM_NATIVE_ELF_PROGRAM_TYPE_NOTE);
  const size_t note_offset =
      (size_t)LoadLeU64(bytes, program_header_offset + 8);
  const size_t note_size = (size_t)LoadLeU64(bytes, program_header_offset + 32);
  ASSERT_LE(note_offset + note_size, bytes.size());
  EXPECT_EQ(bytes.substr(note_offset, note_size), note);
}

TEST(AmdgpuMetadataTest, AppendsArgumentMetadata) {
  const loom_amdgpu_metadata_argument_t arguments[] = {
      {
          .name = IREE_SV("lhs"),
          .offset = 0,
          .size = 8,
          .alignment = 8,
          .kind = LOOM_AMDGPU_METADATA_ARGUMENT_GLOBAL_BUFFER,
          .address_space = IREE_SV("global"),
          .access = IREE_SV("read_write"),
          .actual_access = IREE_SV("read_only"),
      },
      {
          .name = IREE_SV("scale"),
          .offset = 8,
          .size = 4,
          .alignment = 4,
          .kind = LOOM_AMDGPU_METADATA_ARGUMENT_BY_VALUE,
      },
  };
  loom_amdgpu_metadata_kernel_t kernel = MinimalKernel();
  kernel.kernarg_segment_size = 12;
  kernel.arguments = arguments;
  kernel.argument_count = IREE_ARRAYSIZE(arguments);
  loom_amdgpu_code_object_metadata_t metadata = MetadataForKernel(&kernel);

  iree_string_builder_t text_builder;
  iree_string_builder_initialize(iree_allocator_system(), &text_builder);
  IREE_ASSERT_OK(
      loom_amdgpu_metadata_append_assembly(&metadata, &text_builder));
  std::string text = BuilderString(text_builder);
  iree_string_builder_deinitialize(&text_builder);

  EXPECT_TRUE(Contains(text, "      .args:\n")) << text;
  EXPECT_TRUE(Contains(text, "        - .name: 'lhs'\n")) << text;
  EXPECT_TRUE(Contains(text, "          .value_kind: global_buffer\n")) << text;
  EXPECT_TRUE(Contains(text, "          .address_space: global\n")) << text;
  EXPECT_TRUE(Contains(text, "          .access: read_write\n")) << text;
  EXPECT_TRUE(Contains(text, "          .actual_access: read_only\n")) << text;
  EXPECT_TRUE(Contains(text, "        - .name: 'scale'\n")) << text;
  EXPECT_TRUE(Contains(text, "          .value_kind: by_value\n")) << text;

  iree_string_builder_t msgpack_builder;
  iree_string_builder_initialize(iree_allocator_system(), &msgpack_builder);
  IREE_ASSERT_OK(
      loom_amdgpu_metadata_append_msgpack(&metadata, &msgpack_builder));
  std::string bytes = BuilderString(msgpack_builder);
  iree_string_builder_deinitialize(&msgpack_builder);

  EXPECT_TRUE(Contains(bytes, "lhs"));
  EXPECT_TRUE(Contains(bytes, "global_buffer"));
  EXPECT_TRUE(Contains(bytes, "read_write"));
  EXPECT_TRUE(Contains(bytes, "read_only"));
  EXPECT_TRUE(Contains(bytes, "scale"));
  EXPECT_TRUE(Contains(bytes, "by_value"));

  const auto payload = iree_make_const_byte_span(bytes.data(), bytes.size());
  iree_hal_amd_gpu_metadata_t decoded = {};
  IREE_ASSERT_OK(iree_hal_amd_gpu_hsaco_metadata_initialize(
      1, &payload, iree_allocator_system(), &decoded));
  EXPECT_EQ(decoded.kernel_count, 1u);
  EXPECT_EQ(decoded.argument_count, 2u);
  const auto& decoded_kernel = decoded.kernels[0];
  EXPECT_TRUE(iree_string_view_equal(decoded_kernel.name, kernel.name));
  EXPECT_TRUE(iree_string_view_equal(decoded_kernel.symbol_name,
                                     kernel.descriptor_symbol));
  EXPECT_EQ(decoded_kernel.kernarg_segment_size, kernel.kernarg_segment_size);
  EXPECT_EQ(decoded_kernel.wavefront_size, kernel.wavefront_size);
  EXPECT_EQ(decoded_kernel.sgpr_count, kernel.sgpr_count);
  EXPECT_EQ(decoded_kernel.vgpr_count, kernel.vgpr_count);
  EXPECT_EQ(decoded.arguments[0].kind,
            IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_GLOBAL_BUFFER);
  EXPECT_EQ(decoded.arguments[0].access,
            IREE_HAL_AMD_GPU_METADATA_ACCESS_READ_WRITE);
  EXPECT_EQ(decoded.arguments[0].actual_access,
            IREE_HAL_AMD_GPU_METADATA_ACCESS_READ_ONLY);
  EXPECT_EQ(decoded.arguments[0].effective_access,
            IREE_HAL_AMD_GPU_METADATA_ACCESS_READ_ONLY);
  EXPECT_EQ(decoded.arguments[1].offset, 8u);
  EXPECT_EQ(decoded.arguments[1].size, 4u);
  EXPECT_EQ(decoded.arguments[1].kind,
            IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_BY_VALUE);
  iree_hal_amd_gpu_metadata_deinitialize(&decoded);
}

TEST(AmdgpuMetadataTest, QuotesArgumentNamesWithoutChangingMessagePack) {
  struct NameCase {
    // Valid UTF-8 metadata name, including embedded control characters.
    iree_string_view_t name;
    // Exact YAML scalar spelling, including its quotes.
    const char* scalar;
  };
  const NameCase cases[] = {
      {IREE_SV("two words"), "'two words'"},
      {IREE_SV("a'b"), "\"a'b\""},
      {IREE_SV("a\"b\\c"), "'a\"b\\c'"},
      {iree_make_string_view("a\t\n\r\0b", 6),
       "\"a\\u0009\\u000A\\u000D\\u0000b\""},
      {IREE_SV("caf\xC3\xA9"), "\"caf\xC3\xA9\""},
      {IREE_SV("a\xC2\x85\xE2\x80\xA8\xE2\x80\xA9z"),
       "\"a\\u0085\\u2028\\u2029z\""},
  };
  for (const NameCase& test_case : cases) {
    const loom_amdgpu_metadata_argument_t argument = {
        .name = test_case.name,
        .offset = 0,
        .size = 4,
        .alignment = 4,
        .kind = LOOM_AMDGPU_METADATA_ARGUMENT_BY_VALUE,
    };
    auto kernel = MinimalKernel();
    kernel.kernarg_segment_size = 8;
    kernel.arguments = &argument;
    kernel.argument_count = 1;
    auto metadata = MetadataForKernel(&kernel);
    iree_string_builder_t builder;
    iree_string_builder_initialize(iree_allocator_system(), &builder);
    IREE_ASSERT_OK(loom_amdgpu_metadata_append_assembly(&metadata, &builder));
    const std::string text = BuilderString(builder);
    const size_t start = text.find("        - .name: ");
    ASSERT_NE(start, std::string::npos);
    EXPECT_EQ(text.substr(start, text.find('\n', start) - start),
              std::string("        - .name: ") + test_case.scalar);
    iree_string_builder_reset(&builder);
    IREE_ASSERT_OK(loom_amdgpu_metadata_append_msgpack(&metadata, &builder));
    const std::string encoded =
        std::string("\xA5.name", 6) + (char)(0xA0 | test_case.name.size) +
        std::string(test_case.name.data, test_case.name.size);
    EXPECT_NE(BuilderString(builder).find(encoded), std::string::npos);
    iree_string_builder_deinitialize(&builder);
  }
}

TEST(AmdgpuMetadataTest, RejectsAggregateNoteBeforeAllocatingItsPayload) {
  if (sizeof(iree_host_size_t) < sizeof(uint64_t)) {
    GTEST_SKIP() << "The host cannot measure a payload exceeding u32";
  }
  // Each string fits MessagePack; their repeated use in independent kernel
  // records exceeds ELF's u32 note extent. Sizing borrows the shared bytes.
  const std::string argument_name(1024 * 1024, 'x');
  const loom_amdgpu_metadata_argument_t argument = {
      .name = iree_make_string_view(argument_name.data(), argument_name.size()),
      .offset = 0,
      .size = 4,
      .alignment = 4,
      .kind = LOOM_AMDGPU_METADATA_ARGUMENT_BY_VALUE,
  };
  constexpr size_t kKernelCount = 4096;
  std::vector<std::string> names;
  std::vector<std::string> descriptor_names;
  names.reserve(kKernelCount);
  descriptor_names.reserve(kKernelCount);
  std::vector<loom_amdgpu_metadata_kernel_t> kernels(kKernelCount);
  for (size_t i = 0; i < kKernelCount; ++i) {
    names.push_back("kernel_" + std::to_string(i));
    descriptor_names.push_back(names.back() + ".kd");
    kernels[i] = MinimalKernel();
    kernels[i].name = iree_make_string_view(names[i].data(), names[i].size());
    kernels[i].descriptor_symbol = iree_make_string_view(
        descriptor_names[i].data(), descriptor_names[i].size());
    kernels[i].kernarg_segment_size = 8;
    kernels[i].arguments = &argument;
    kernels[i].argument_count = 1;
  }
  auto metadata = MetadataForKernel(kernels.data());
  metadata.kernel_count = kernels.size();
  TestArena arena;
  uint32_t emission_count = 0;
  for (bool install_callback : {false, true}) {
    iree_diagnostic_emitter_t emitter = {};
    if (install_callback) {
      emitter = {
          .fn =
              [](void* user_data, const loom_diagnostic_emission_t* emission) {
                ++*static_cast<uint32_t*>(user_data);
                EXPECT_EQ(emission->error, LOOM_ERR_BACKEND_060);
                EXPECT_EQ(emission->op, nullptr);
                EXPECT_GT(emission->params[2].u64, UINT32_MAX);
                EXPECT_EQ(emission->params[3].u64, UINT32_MAX);
                return iree_ok_status();
              },
          .user_data = &emission_count,
      };
    }
    bool accepted = true;
    iree_const_byte_span_t note = iree_const_byte_span_empty();
    IREE_ASSERT_OK(loom_amdgpu_metadata_build_elf_note(
        &metadata, arena.arena(), emitter, &accepted, &note));
    EXPECT_FALSE(accepted);
    EXPECT_EQ(note.data, nullptr);
    EXPECT_EQ(note.data_length, 0u);
  }
  EXPECT_EQ(emission_count, 1u);
}

}  // namespace
}  // namespace loom
