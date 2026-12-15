// Copyright 2023 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/io/formats/gguf/gguf_parser.h"

#include <algorithm>
#include <vector>

#include "iree/io/formats/gguf/testdata/gguf_files.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree {
namespace {

static constexpr uint32_t kMetadataValueTypeUint32 = 4;
static constexpr uint32_t kMetadataValueTypeString = 8;
static constexpr uint32_t kMetadataValueTypeArray = 9;
static constexpr uint32_t kMetadataValueTypeUint64 = 10;
static constexpr char kAlignmentKey[] = "general.alignment";

static const struct iree_file_toc_t* FindTestFile(const char* name) {
  const struct iree_file_toc_t* files = iree_io_gguf_files_create();
  for (size_t i = 0; i < iree_io_gguf_files_size(); ++i) {
    if (strcmp(files[i].name, name) == 0) {
      return &files[i];
    }
  }
  IREE_CHECK_OK(iree_make_status(
      IREE_STATUS_NOT_FOUND,
      "test file `%s` not found embedded into test binary", name));
  return NULL;
}

static iree_io_file_handle_t* OpenTestFileContents(
    iree_byte_span_t file_contents) {
  iree_io_file_handle_t* file_handle = NULL;
  IREE_CHECK_OK(iree_io_file_handle_wrap_host_allocation(
      IREE_IO_FILE_ACCESS_READ, file_contents,
      iree_io_file_handle_release_callback_null(), iree_allocator_system(),
      &file_handle));
  return file_handle;
}

static iree_io_file_handle_t* OpenTestFile(const char* name) {
  const struct iree_file_toc_t* file = FindTestFile(name);
  return OpenTestFileContents(
      iree_make_byte_span((void*)file->data, file->size));
}

static std::vector<uint8_t> CopyTestFile(const char* name) {
  const struct iree_file_toc_t* file = FindTestFile(name);
  return std::vector<uint8_t>(file->data, file->data + file->size);
}

static iree_status_t ParseTestContents(std::vector<uint8_t>& contents) {
  iree_io_parameter_index_t* index = NULL;
  IREE_RETURN_IF_ERROR(
      iree_io_parameter_index_create(iree_allocator_system(), &index));
  iree_io_file_handle_t* file = OpenTestFileContents(
      iree_make_byte_span(contents.data(), contents.size()));
  iree_status_t status =
      iree_io_parse_gguf_index(file, index, iree_allocator_system());
  iree_io_file_handle_release(file);
  iree_io_parameter_index_release(index);
  return status;
}

template <size_t N>
static size_t FindTextOffset(const std::vector<uint8_t>& file_contents,
                             const char (&text)[N]) {
  auto text_position = std::search(file_contents.begin(), file_contents.end(),
                                   text, text + N - 1);
  IREE_ASSERT(text_position != file_contents.end());
  return (size_t)(text_position - file_contents.begin());
}

static void SetGeneralAlignment(uint32_t alignment,
                                std::vector<uint8_t>* file_contents) {
  const size_t metadata_key_offset =
      FindTextOffset(*file_contents, kAlignmentKey);
  const size_t value_type_offset =
      metadata_key_offset + sizeof(kAlignmentKey) - 1;
  const size_t alignment_offset = value_type_offset + sizeof(uint32_t);
  IREE_ASSERT(alignment_offset + sizeof(uint32_t) <= file_contents->size());
  IREE_ASSERT(
      iree_unaligned_load_le_u32(file_contents->data() + value_type_offset) ==
      kMetadataValueTypeUint32);
  iree_unaligned_store_le_u32(file_contents->data() + alignment_offset,
                              alignment);
}

template <size_t N>
static size_t FindTensorTypeOffset(const std::vector<uint8_t>& file_contents,
                                   const char (&name)[N]) {
  const size_t tensor_name_offset = FindTextOffset(file_contents, name);
  const size_t dimension_count_offset = tensor_name_offset + N - 1;
  IREE_ASSERT(dimension_count_offset + sizeof(uint32_t) <=
              file_contents.size());
  const uint32_t dimension_count =
      iree_unaligned_load_le_u32(file_contents.data() + dimension_count_offset);
  const size_t tensor_type_offset = dimension_count_offset +
                                    sizeof(dimension_count) +
                                    dimension_count * sizeof(uint64_t);
  IREE_ASSERT(tensor_type_offset + sizeof(uint32_t) <= file_contents.size());
  return tensor_type_offset;
}

static void SetFirstTensorOffset(uint64_t offset,
                                 std::vector<uint8_t>* file_contents) {
  const size_t tensor_offset_offset =
      FindTensorTypeOffset(*file_contents, "tensor0") + sizeof(uint32_t);
  IREE_ASSERT(tensor_offset_offset + sizeof(uint64_t) <= file_contents->size());
  iree_unaligned_store_le_u64(file_contents->data() + tensor_offset_offset,
                              offset);
}

static iree_io_file_handle_t* OpenTestFileWithFirstTensorType(
    const char* name, uint32_t tensor_type,
    std::vector<uint8_t>* out_file_contents) {
  *out_file_contents = CopyTestFile(name);
  const size_t tensor_type_offset =
      FindTensorTypeOffset(*out_file_contents, "tensor0");
  iree_unaligned_store_le_u32(out_file_contents->data() + tensor_type_offset,
                              tensor_type);

  return OpenTestFileContents(iree_make_byte_span(out_file_contents->data(),
                                                  out_file_contents->size()));
}

TEST(GgufFormatTest, Empty) {
  iree_io_parameter_index_t* index = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_create(iree_allocator_system(), &index));

  iree_io_file_handle_t* file_handle = OpenTestFile("empty.gguf");
  IREE_ASSERT_OK(
      iree_io_parse_gguf_index(file_handle, index, iree_allocator_system()));
  iree_io_file_handle_release(file_handle);

  EXPECT_EQ(iree_io_parameter_index_count(index), 0u);
  iree_io_parameter_index_release(index);
}

TEST(GgufFormatTest, MetadataOnlyShardRequiresCompleteValues) {
  std::vector<uint8_t> contents = CopyTestFile("empty.gguf");
  // The last string in metadata_strs ends at byte 283. All remaining bytes
  // are optional alignment padding.
  contents.resize(283);
  IREE_ASSERT_OK(ParseTestContents(contents));
  contents.pop_back();
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, ParseTestContents(contents));

  // The fixed header still declares metadata even if all of it is missing.
  contents.resize(24);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, ParseTestContents(contents));
  iree_unaligned_store_le_u64(contents.data() + 16, /*metadata_count=*/0);
  IREE_EXPECT_OK(ParseTestContents(contents));
}

TEST(GgufFormatTest, MetadataOnlyShardRejectsInvalidAlignment) {
  std::vector<uint8_t> contents = CopyTestFile("empty.gguf");
  SetGeneralAlignment(0, &contents);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        ParseTestContents(contents));
}

TEST(GgufFormatTest, SingleTensor) {
  iree_io_parameter_index_t* index = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_create(iree_allocator_system(), &index));

  iree_io_file_handle_t* file_handle = OpenTestFile("single.gguf");
  IREE_ASSERT_OK(
      iree_io_parse_gguf_index(file_handle, index, iree_allocator_system()));
  iree_io_file_handle_release(file_handle);

  const iree_io_parameter_index_entry_t* entry0 = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_lookup(index, IREE_SV("tensor0"), &entry0));
  EXPECT_TRUE(iree_string_view_equal(IREE_SV("tensor0"), entry0->key));
  EXPECT_TRUE(iree_const_byte_span_is_empty(entry0->metadata));
  EXPECT_EQ(entry0->storage.file.offset, 384);
  EXPECT_EQ(entry0->storage.file.minimum_alignment, 64);
  EXPECT_EQ(entry0->length, 16);

  iree_io_parameter_index_release(index);
}

TEST(GgufFormatTest, RejectsOverflowingMetadataArrayLength) {
  std::vector<uint8_t> file_contents = CopyTestFile("single.gguf");

  static constexpr char kMetadataKey[] = "metadata_strs";
  const size_t metadata_key_offset =
      FindTextOffset(file_contents, kMetadataKey);
  const size_t value_type_offset =
      metadata_key_offset + sizeof(kMetadataKey) - 1;
  const size_t array_element_type_offset = value_type_offset + sizeof(uint32_t);
  const size_t array_length_offset =
      array_element_type_offset + sizeof(uint32_t);
  const size_t array_data_offset = array_length_offset + sizeof(uint64_t);
  ASSERT_LE(array_data_offset, file_contents.size());
  EXPECT_EQ(
      iree_unaligned_load_le_u32(file_contents.data() + value_type_offset),
      kMetadataValueTypeArray);
  EXPECT_EQ(iree_unaligned_load_le_u32(file_contents.data() +
                                       array_element_type_offset),
            kMetadataValueTypeString);
  EXPECT_EQ(
      iree_unaligned_load_le_u64(file_contents.data() + array_length_offset),
      3u);

  static constexpr char kTensorName[] = "tensor0";
  const size_t tensor_name_offset = FindTextOffset(file_contents, kTensorName);
  ASSERT_GE(tensor_name_offset, sizeof(uint64_t));
  const size_t tensor_info_offset = tensor_name_offset - sizeof(uint64_t);
  ASSERT_LE(array_data_offset, tensor_info_offset);

  iree_unaligned_store_le_u32(file_contents.data() + array_element_type_offset,
                              kMetadataValueTypeUint64);
  const uint64_t overflowing_element_count = UINT64_MAX / sizeof(uint64_t) + 1;
  iree_unaligned_store_le_u64(file_contents.data() + array_length_offset,
                              overflowing_element_count);
  file_contents.erase(file_contents.begin() + array_data_offset,
                      file_contents.begin() + tensor_info_offset);

  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        ParseTestContents(file_contents));
}

TEST(GgufFormatTest, RejectsTruncatedTensorData) {
  std::vector<uint8_t> file_contents = CopyTestFile("single.gguf");

  static constexpr size_t kTensorDataOffset = 384;
  ASSERT_GT(file_contents.size(), kTensorDataOffset);
  file_contents.resize(kTensorDataOffset - 1);

  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        ParseTestContents(file_contents));
}

TEST(GgufFormatTest, RejectsRepeatedAlignment) {
  std::vector<uint8_t> contents = CopyTestFile("single.gguf");
  const size_t key_offset = FindTextOffset(contents, kAlignmentKey);
  const std::vector<uint8_t> record(
      contents.begin() + key_offset - sizeof(uint64_t),
      contents.begin() + key_offset + sizeof(kAlignmentKey) - 1 +
          2 * sizeof(uint32_t));
  // Prepend a second declaration before the original 64-byte alignment.
  uint8_t* metadata_count = contents.data() + 16;
  iree_unaligned_store_le_u64(metadata_count,
                              iree_unaligned_load_le_u64(metadata_count) + 1);
  contents.insert(contents.begin() + 24, record.begin(), record.end());
  for (uint32_t alignment : {32u, 64u}) {
    SCOPED_TRACE(alignment);
    SetGeneralAlignment(alignment, &contents);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          ParseTestContents(contents));
  }
}

TEST(GgufFormatTest, RejectsSignedAlignment) {
  std::vector<uint8_t> contents = CopyTestFile("single.gguf");
  const size_t type_offset =
      FindTextOffset(contents, kAlignmentKey) + sizeof(kAlignmentKey) - 1;
  iree_unaligned_store_le_u32(contents.data() + type_offset, /*INT32=*/5);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        ParseTestContents(contents));
}

TEST(GgufFormatTest, RejectsInvalidTensorAlignments) {
  static constexpr uint32_t kInvalidAlignments[] = {0, 3,  5,  6,
                                                    7, 10, 12, UINT32_MAX};
  for (uint32_t alignment : kInvalidAlignments) {
    SCOPED_TRACE(alignment);
    std::vector<uint8_t> file_contents = CopyTestFile("single.gguf");
    SetGeneralAlignment(alignment, &file_contents);

    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          ParseTestContents(file_contents));
  }
}

TEST(GgufFormatTest, TensorDataAlignment) {
  static constexpr size_t kOriginalDataOffset = 384;
  static constexpr size_t kNameLength = sizeof("tensor") - 1;
  static constexpr struct {
    // Value of general.alignment, or zero to omit the key.
    uint32_t alignment;
    // Expected byte offset of the tensor data in the file.
    size_t data_offset;
    // Power-of-two byte alignment guaranteed to index consumers.
    uint32_t minimum_alignment;
  } kLayouts[] = {
      {0, 352, 32}, {1, 329, 1},  {2, 330, 2},   {4, 332, 4},
      {8, 336, 8},  {24, 336, 8}, {48, 336, 16},
  };
  for (const auto& layout : kLayouts) {
    SCOPED_TRACE(layout.alignment);
    std::vector<uint8_t> contents = CopyTestFile("single.gguf");
    ASSERT_GE(contents.size(), kOriginalDataOffset);
    if (layout.alignment) {
      SetGeneralAlignment(layout.alignment, &contents);
    } else {
      // Rename the key to exercise the default with the same directory size.
      contents[FindTextOffset(contents, kAlignmentKey)] = 'x';
    }

    // Shortening "tensor0" to "tensor" leaves a 329-byte directory. The
    // three compact alignments then give three distinct data offsets.
    const size_t name_offset = FindTextOffset(contents, "tensor0");
    iree_unaligned_store_le_u64(
        contents.data() + name_offset - sizeof(uint64_t), kNameLength);
    contents.erase(contents.begin() + name_offset + kNameLength);
    contents.erase(contents.begin() + layout.data_offset,
                   contents.begin() + (kOriginalDataOffset - 1));

    iree_io_parameter_index_t* index = NULL;
    IREE_ASSERT_OK(
        iree_io_parameter_index_create(iree_allocator_system(), &index));
    iree_io_file_handle_t* file = OpenTestFileContents(
        iree_make_byte_span(contents.data(), contents.size()));
    IREE_ASSERT_OK(
        iree_io_parse_gguf_index(file, index, iree_allocator_system()));
    iree_io_file_handle_release(file);

    const iree_io_parameter_index_entry_t* entry = NULL;
    IREE_ASSERT_OK(
        iree_io_parameter_index_lookup(index, IREE_SV("tensor"), &entry));
    EXPECT_EQ(entry->storage.file.offset, layout.data_offset);
    EXPECT_EQ(entry->storage.file.minimum_alignment, layout.minimum_alignment);
    EXPECT_EQ(entry->length, 16u);
    iree_io_parameter_index_release(index);
  }
}

TEST(GgufFormatTest, RejectsMisalignedTensorOffset) {
  std::vector<uint8_t> file_contents = CopyTestFile("single.gguf");
  SetFirstTensorOffset(1, &file_contents);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        ParseTestContents(file_contents));

  // Relative offsets must satisfy the full file alignment even when the
  // index can only report a weaker power-of-two guarantee.
  SetGeneralAlignment(24, &file_contents);
  SetFirstTensorOffset(8, &file_contents);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        ParseTestContents(file_contents));
}

// Tests that GGUF version 2 parses. Other tests use version 3.
TEST(GgufFormatTest, SingleTensorV2) {
  iree_io_parameter_index_t* index = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_create(iree_allocator_system(), &index));

  iree_io_file_handle_t* file_handle = OpenTestFile("single_v2.gguf");
  IREE_ASSERT_OK(
      iree_io_parse_gguf_index(file_handle, index, iree_allocator_system()));
  iree_io_file_handle_release(file_handle);

  const iree_io_parameter_index_entry_t* entry0 = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_lookup(index, IREE_SV("tensor0"), &entry0));
  EXPECT_TRUE(iree_string_view_equal(IREE_SV("tensor0"), entry0->key));
  EXPECT_TRUE(iree_const_byte_span_is_empty(entry0->metadata));
  EXPECT_EQ(entry0->storage.file.offset, 384);
  EXPECT_EQ(entry0->storage.file.minimum_alignment, 64);
  EXPECT_EQ(entry0->length, 16);

  iree_io_parameter_index_release(index);
}

TEST(GgufFormatTest, MultipleTensors) {
  iree_io_parameter_index_t* index = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_create(iree_allocator_system(), &index));

  iree_io_file_handle_t* file_handle = OpenTestFile("multiple.gguf");
  IREE_ASSERT_OK(
      iree_io_parse_gguf_index(file_handle, index, iree_allocator_system()));
  iree_io_file_handle_release(file_handle);

  const iree_io_parameter_index_entry_t* entry0 = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_lookup(index, IREE_SV("tensor0"), &entry0));
  EXPECT_TRUE(iree_string_view_equal(IREE_SV("tensor0"), entry0->key));
  EXPECT_TRUE(iree_const_byte_span_is_empty(entry0->metadata));
  EXPECT_EQ(entry0->storage.file.offset, 448);
  EXPECT_EQ(entry0->storage.file.minimum_alignment, 64);
  EXPECT_EQ(entry0->length, 16);

  const iree_io_parameter_index_entry_t* entry1 = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_lookup(index, IREE_SV("tensor1"), &entry1));
  EXPECT_TRUE(iree_string_view_equal(IREE_SV("tensor1"), entry1->key));
  EXPECT_TRUE(iree_const_byte_span_is_empty(entry1->metadata));
  EXPECT_EQ(entry1->storage.file.offset, 512);
  EXPECT_EQ(entry1->storage.file.minimum_alignment, 64);
  EXPECT_EQ(entry1->length, 8);

  const iree_io_parameter_index_entry_t* entry2 = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_lookup(index, IREE_SV("tensor2"), &entry2));
  EXPECT_TRUE(iree_string_view_equal(IREE_SV("tensor2"), entry2->key));
  EXPECT_TRUE(iree_const_byte_span_is_empty(entry2->metadata));
  EXPECT_EQ(entry2->storage.file.offset, 576);
  EXPECT_EQ(entry2->storage.file.minimum_alignment, 64);
  EXPECT_EQ(entry2->length, 48);

  iree_io_parameter_index_release(index);
}

TEST(GgufFormatTest, Bfloat16Tensor) {
  iree_io_parameter_index_t* index = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_create(iree_allocator_system(), &index));

  std::vector<uint8_t> file_contents;
  iree_io_file_handle_t* file_handle = OpenTestFileWithFirstTensorType(
      "single.gguf", /*GGML_TYPE_BF16=*/30, &file_contents);
  IREE_ASSERT_OK(
      iree_io_parse_gguf_index(file_handle, index, iree_allocator_system()));
  iree_io_file_handle_release(file_handle);

  const iree_io_parameter_index_entry_t* entry0 = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_lookup(index, IREE_SV("tensor0"), &entry0));
  EXPECT_EQ(entry0->storage.file.offset, 384);
  EXPECT_EQ(entry0->length, 8);

  iree_io_parameter_index_release(index);
}

// Serialized GGML ABI, independently of the parser's private type table. The
// logical row width exercises three blocks per row and two rows per tensor.
// Q8_1's 36-byte block includes two F16 fields, not the old two-F32 layout.
static constexpr struct {
  // Stable file-format type ID.
  uint32_t type;
  // Logical values in one encoded block.
  uint32_t block_elements;
  // Complete encoded block length, including scales and other metadata.
  uint32_t block_bytes;
  // Format name for failure context.
  const char* name;
} kEncodedTypes[] = {
    {0, 1, 4, "F32"},         {1, 1, 2, "F16"},
    {2, 32, 18, "Q4_0"},      {3, 32, 20, "Q4_1"},
    {6, 32, 22, "Q5_0"},      {7, 32, 24, "Q5_1"},
    {8, 32, 34, "Q8_0"},      {9, 32, 36, "Q8_1"},
    {10, 256, 84, "Q2_K"},    {11, 256, 110, "Q3_K"},
    {12, 256, 144, "Q4_K"},   {13, 256, 176, "Q5_K"},
    {14, 256, 210, "Q6_K"},   {15, 256, 292, "Q8_K"},
    {16, 256, 66, "IQ2_XXS"}, {17, 256, 74, "IQ2_XS"},
    {18, 256, 98, "IQ3_XXS"}, {19, 256, 50, "IQ1_S"},
    {20, 32, 18, "IQ4_NL"},   {21, 256, 110, "IQ3_S"},
    {22, 256, 82, "IQ2_S"},   {23, 256, 136, "IQ4_XS"},
    {24, 1, 1, "I8"},         {25, 1, 2, "I16"},
    {26, 1, 4, "I32"},        {27, 1, 8, "I64"},
    {28, 1, 8, "F64"},        {29, 256, 56, "IQ1_M"},
    {30, 1, 2, "BF16"},       {34, 256, 54, "TQ1_0"},
    {35, 256, 66, "TQ2_0"},   {39, 32, 17, "MXFP4"},
    {40, 64, 36, "NVFP4"},    {41, 128, 18, "Q1_0"},
    {42, 64, 18, "Q2_0"},     {43, 1, 1, "F8_E4M3"},
    {143, 128, 28, "PTQ1_0"},
};

// Replaces the dimensions and encoding of the first matrix in a writer fixture.
static void SetFirstTensorEncoding(uint32_t type, uint64_t row_length,
                                   uint64_t row_count,
                                   std::vector<uint8_t>* contents) {
  uint8_t* type_data =
      contents->data() + FindTensorTypeOffset(*contents, "tensor0");
  iree_unaligned_store_le_u64(type_data - 2 * sizeof(uint64_t), row_length);
  iree_unaligned_store_le_u64(type_data - sizeof(uint64_t), row_count);
  iree_unaligned_store_le_u32(type_data, type);
}

// Keeps the real writer's metadata and two-dimensional tensor header while
// replacing its element representation and payload extent.
static std::vector<uint8_t> MakeEncodedTensor(uint32_t type,
                                              uint64_t row_length,
                                              uint64_t row_count,
                                              size_t payload_bytes) {
  std::vector<uint8_t> contents = CopyTestFile("single.gguf");
  SetFirstTensorEncoding(type, row_length, row_count, &contents);
  contents.resize(384 + payload_bytes, 0xA5);
  return contents;
}

TEST(GgufFormatTest, MixedEncodingsExcludePadding) {
  std::vector<uint8_t> contents = CopyTestFile("multiple.gguf");
  SetFirstTensorEncoding(/*PTQ1_0=*/143, 128, 2, &contents);
  iree_unaligned_store_le_u32(
      contents.data() + FindTensorTypeOffset(contents, "tensor1"),
      /*F8_E4M3=*/43);

  iree_io_parameter_index_t* index = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_create(iree_allocator_system(), &index));
  iree_io_file_handle_t* file = OpenTestFileContents(
      iree_make_byte_span(contents.data(), contents.size()));
  IREE_ASSERT_OK(
      iree_io_parse_gguf_index(file, index, iree_allocator_system()));
  iree_io_file_handle_release(file);

  const iree_io_parameter_index_entry_t* entry = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_lookup(index, IREE_SV("tensor0"), &entry));
  EXPECT_EQ(entry->storage.file.offset, 448u);
  EXPECT_EQ(entry->length, 56u);
  IREE_ASSERT_OK(
      iree_io_parameter_index_lookup(index, IREE_SV("tensor1"), &entry));
  EXPECT_EQ(entry->storage.file.offset, 512u);
  EXPECT_EQ(entry->length, 2u);
  iree_io_parameter_index_release(index);
}

TEST(GgufFormatTest, EncodedTensorExtents) {
  for (const auto& type : kEncodedTypes) {
    SCOPED_TRACE(type.name);
    const size_t payload_bytes = 6 * type.block_bytes;
    std::vector<uint8_t> contents =
        MakeEncodedTensor(type.type, 3 * type.block_elements, 2, payload_bytes);
    iree_io_parameter_index_t* index = NULL;
    IREE_ASSERT_OK(
        iree_io_parameter_index_create(iree_allocator_system(), &index));
    iree_io_file_handle_t* file = OpenTestFileContents(
        iree_make_byte_span(contents.data(), contents.size()));
    IREE_ASSERT_OK(
        iree_io_parse_gguf_index(file, index, iree_allocator_system()));
    const iree_io_parameter_index_entry_t* entry = NULL;
    IREE_ASSERT_OK(
        iree_io_parameter_index_lookup(index, IREE_SV("tensor0"), &entry));
    EXPECT_EQ(entry->storage.file.offset, 384u);
    EXPECT_EQ(entry->length, payload_bytes);
    iree_io_file_handle_release(file);
    iree_io_parameter_index_release(index);

    // The same complete header with its final payload byte missing must fail,
    // including scalar types and formats with odd encoded block lengths.
    contents.pop_back();
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          ParseTestContents(contents));
  }
}

TEST(GgufFormatTest, RejectsPartialQuantizedRows) {
  for (const auto& type : kEncodedTypes) {
    if (type.block_elements == 1) {
      continue;
    }
    SCOPED_TRACE(type.name);
    // Two half-block rows have a whole block of elements in total, but no
    // legal encoded row. Checking only the tensor's element count misses this.
    std::vector<uint8_t> contents = MakeEncodedTensor(
        type.type, type.block_elements / 2, 2, type.block_bytes);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          ParseTestContents(contents));
  }
}

TEST(GgufFormatTest, RejectsRemovedAndUnknownTypes) {
  for (uint32_t type :
       {4u, 5u, 31u, 32u, 33u, 36u, 37u, 38u, 44u, 142u, 144u, UINT32_MAX}) {
    SCOPED_TRACE(type);
    std::vector<uint8_t> contents = MakeEncodedTensor(type, 256, 2, 1024);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED,
                          ParseTestContents(contents));
  }
}

}  // namespace
}  // namespace iree
