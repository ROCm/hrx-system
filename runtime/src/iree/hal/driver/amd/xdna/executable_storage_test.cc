// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/xdna/executable_storage.h"

#include <algorithm>
#include <array>
#include <utility>
#include <vector>

#include "iree/hal/driver/amd/xdna/image/testing/image_fixture.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

using iree::StatusCode;
using iree::hal::amd::xdna::testing::ImageFixture;
using iree::hal::amd::xdna::testing::MakeImageTarget;
using iree::hal::amd::xdna::testing::MakeOwnedByteSequence;

// Models an immutable source whose backing becomes unavailable during loading.
struct FailingSource {
  // Sequence interface borrowing bytes for this scope.
  iree_byte_sequence_t base;
  // Unchanged source bytes.
  std::vector<uint8_t> bytes;
  // Successful reads remaining before the backing fails.
  mutable size_t remaining_reads = SIZE_MAX;
};

void DestroyFailingSource(iree_byte_sequence_t* base) {}

iree_status_t EnumerateFailingSource(
    const iree_byte_sequence_t* base,
    iree_byte_sequence_segment_callback_t callback) {
  const auto& source = *reinterpret_cast<const FailingSource*>(base);
  if (source.remaining_reads == 0) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "source backing unavailable");
  }
  --source.remaining_reads;
  return callback.fn(
      callback.user_data,
      iree_make_const_byte_span(source.bytes.data(), source.bytes.size()));
}

const iree_byte_sequence_vtable_t kFailingSourceVtable = {
    DestroyFailingSource, EnumerateFailingSource, nullptr, nullptr};

class XdnaExecutableTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto source = MakeOwnedByteSequence(ImageFixture().Build());
    const auto target = MakeImageTarget();
    IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
        source.get(), &target, iree_allocator_system(), &image_));
    for (size_t i = 0; i < storage_.size(); ++i) {
      const auto allocation = iree_hal_amd_xdna_image_tables_allocation(
          iree_hal_amd_xdna_image_tables(image_), i);
      bytes_[i].assign(allocation.byte_length, 0xCC);
      storage_[i].mapping =
          iree_make_byte_span(bytes_[i].data(), bytes_[i].size());
      storage_[i].memory = reinterpret_cast<amdf_memory_t*>(uintptr_t{16} + i);
      storage_[i].access_ordinal = 3;
      storage_[i].memory_byte_offset = 65536;
      storage_[i].device_address = UINT64_C(0x123456780000) + i * 32768;
    }
    binding_.byte_length = 16;
    binding_.device_address = UINT64_C(0xABCD12340000);
  }

  void TearDown() override { iree_hal_amd_xdna_image_free(image_); }

  void ReplaceImage(
      const ImageFixture& fixture,
      iree_hal_amd_xdna_image_target_t target = MakeImageTarget()) {
    auto source = MakeOwnedByteSequence(fixture.Build());
    iree_hal_amd_xdna_image_t* image = nullptr;
    IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
        source.get(), &target, iree_allocator_system(), &image));
    iree_hal_amd_xdna_image_free(image_);
    image_ = image;
  }

  iree_status_t Load() {
    return iree_hal_amd_xdna_executable_storage_load(image_, 0, storage_.size(),
                                                     storage_.data());
  }

  void Patch() {
    iree_hal_amd_xdna_executable_storage_patch(image_, 0, storage_.data(),
                                               &binding_);
  }

  // Admitted image with no native resource ownership.
  iree_hal_amd_xdna_image_t* image_ = nullptr;
  // Caller-owned command and catalog bytes.
  std::array<std::vector<uint8_t>, 2> bytes_;
  // Resolved native ranges borrowing bytes_.
  std::array<iree_hal_amd_xdna_executable_storage_t, 2> storage_ = {};
  // Validated external address used by dynamic relocations.
  iree_hal_amd_xdna_executable_binding_t binding_ = {};
};

TEST_F(XdnaExecutableTest, LoadsSharedPayloadsAndOnlyExplicitZeroTails) {
  IREE_ASSERT_OK(Load());
  const ImageFixture fixture;
  EXPECT_TRUE(std::equal(bytes_[0].begin() + 32768, bytes_[0].end(),
                         fixture.payloads[1].begin()));
  EXPECT_TRUE(std::all_of(bytes_[0].begin() + 16, bytes_[0].begin() + 32768,
                          [](uint8_t byte) { return byte == 0xCC; }));
  EXPECT_TRUE(std::equal(bytes_[1].begin(), bytes_[1].begin() + 8,
                         fixture.payloads[2].begin()));
  EXPECT_TRUE(std::all_of(bytes_[1].begin() + 8, bytes_[1].end(),
                          [](uint8_t byte) { return byte == 0; }));
  const uint64_t catalog_address = storage_[1].device_address + 4;
  EXPECT_EQ(iree_unaligned_load_le_u32(bytes_[0].data()),
            (uint32_t)catalog_address | 1u);
  EXPECT_EQ(iree_unaligned_load_le_u32(bytes_[0].data() + 4),
            UINT32_C(0xA5A50000) | (uint32_t)(catalog_address >> 32));
}

TEST_F(XdnaExecutableTest, BindsBothControllerFieldLayoutsWithoutTruncation) {
  auto fixture = ImageFixture::Controller();
  const auto target = iree_hal_amd_xdna_image_target_aie4(1, 6);
  ASSERT_NO_FATAL_FAILURE(ReplaceImage(fixture, target));

  // The controller address uses both complete little-endian words. The
  // reversed shim address shares the first and last words with BD attributes.
  storage_[1].device_address = UINT64_C(0xFEDCBA9876543210);
  IREE_ASSERT_OK(Load());
  const uint8_t* fields = bytes_[0].data();
  EXPECT_EQ(iree_unaligned_load_le_u64(fields), UINT64_C(0xFEDCBA9876543214));
  for (uint64_t base :
       {UINT64_C(0x01FFFFFF00000004), UINT64_C(0x00001234FFFFFFFC)}) {
    IREE_ASSERT_OK(iree_hal_amd_xdna_executable_storage_validate_relocation(
        &fixture.relocations[1], base));
    binding_.device_address = base;
    Patch();
    EXPECT_EQ(iree_unaligned_load_le_u32(fields + 8),
              0xA4000000u | (uint32_t)((base + 4) >> 32));
    EXPECT_EQ(iree_unaligned_load_le_u32(fields + 12),
              (uint32_t)(base + 4) | 1u);
    EXPECT_EQ(iree_unaligned_load_le_u64(fields), UINT64_C(0xFEDCBA9876543214));
  }
  IREE_EXPECT_STATUS_IS(
      StatusCode::kOutOfRange,
      iree_hal_amd_xdna_executable_storage_validate_relocation(
          &fixture.relocations[1], (UINT64_C(1) << 57) - 4));

  // Either layout may source a private allocation or an external binding.
  std::swap(fixture.relocations[0].kind, fixture.relocations[1].kind);
  std::swap(fixture.relocations[0].maximum_value,
            fixture.relocations[1].maximum_value);
  ASSERT_NO_FATAL_FAILURE(ReplaceImage(fixture, target));
  storage_[1].device_address = UINT64_C(0x01000000FFFFFFFC);
  IREE_ASSERT_OK(Load());
  binding_.device_address = UINT64_C(0xF0000000FFFFFFFC);
  Patch();
  EXPECT_EQ(iree_unaligned_load_le_u32(fields), 0xA5000001u);
  EXPECT_EQ(iree_unaligned_load_le_u32(fields + 4), 1u);
  EXPECT_EQ(iree_unaligned_load_le_u64(fields + 8),
            UINT64_C(0xF000000100000000));
}

TEST_F(XdnaExecutableTest, BindsColumnProgramsInOneCommandRange) {
  auto target = iree_hal_amd_xdna_image_target_aie4(2, 6);
  target.supports_controller_groups = true;
  ASSERT_NO_FATAL_FAILURE(ReplaceImage(ImageFixture::ColumnPrograms(), target));
  IREE_ASSERT_OK(Load());
  amdf_xdna_kernel_command_t command = {};
  IREE_ASSERT_OK(iree_hal_amd_xdna_executable_storage_query_invocation(
      image_, 0, storage_.size(), storage_.data(), &command));
  ASSERT_EQ(command.memory, storage_[0].memory);
  ASSERT_EQ(command.byte_offset, storage_[0].memory_byte_offset);
  ASSERT_EQ(command.byte_length, 2u * IREE_XDNA_ELF_CONTROLLER_PAGE_SIZE);
  ASSERT_EQ(command.controller_mask, (1u << 0) | (1u << 2));
  Patch();
  const uint8_t* first = storage_[0].mapping.data;
  const uint8_t* second = first + command.byte_length / 2;
  EXPECT_EQ(iree_unaligned_load_le_u64(first), storage_[1].device_address + 4);
  EXPECT_EQ(iree_unaligned_load_le_u32(second + 12),
            (uint32_t)(binding_.device_address + 4) | 1u);
}

TEST_F(XdnaExecutableTest, RebindsWithoutReloadingOrChangingOtherStorage) {
  IREE_ASSERT_OK(Load());
  for (uint64_t address :
       {UINT64_C(0xABCD12340000), UINT64_C(0x123456789000)}) {
    const auto before = bytes_;
    binding_.device_address = address;
    Patch();
    EXPECT_TRUE(std::equal(bytes_[0].begin(), bytes_[0].begin() + 8,
                           before[0].begin()));
    EXPECT_TRUE(std::equal(bytes_[0].begin() + 16, bytes_[0].end(),
                           before[0].begin() + 16));
    EXPECT_EQ(bytes_[1], before[1]);
    EXPECT_EQ(iree_unaligned_load_le_u32(bytes_[0].data() + 8),
              (uint32_t)(address + 4) | 1u);
    EXPECT_EQ(iree_unaligned_load_le_u32(bytes_[0].data() + 12),
              UINT32_C(0xA5A50000) | (uint32_t)((address + 4) >> 32));
  }
}

TEST_F(XdnaExecutableTest, PreservesAndIgnoresUnusedBindingSlots) {
  ImageFixture fixture;
  fixture.bindings.insert(fixture.bindings.begin(),
                          iree_xdna_elf_binding_record_t{});
  fixture.entries[0].binding_count = 2;
  fixture.relocations[1].source_ordinal = 1;
  ASSERT_NO_FATAL_FAILURE(ReplaceImage(fixture));

  IREE_ASSERT_OK(Load());
  std::array<iree_hal_amd_xdna_executable_binding_t, 2> bindings = {};
  bindings[1] = binding_;
  iree_hal_amd_xdna_executable_storage_patch(image_, 0, storage_.data(),
                                             bindings.data());
  const uint64_t address = binding_.device_address + 4;
  EXPECT_EQ(iree_unaligned_load_le_u32(bytes_[0].data() + 8),
            (uint32_t)address | 1u);
  EXPECT_EQ(iree_unaligned_load_le_u32(bytes_[0].data() + 12),
            UINT32_C(0xA5A50000) | (uint32_t)(address >> 32));
}

TEST_F(XdnaExecutableTest, ResolvesIndependentInvocationWithContinuation) {
  IREE_ASSERT_OK(Load());
  Patch();
  const auto before = bytes_;
  // The image names a continuation at offset 32768. Independent invocations
  // must use the establishing range even though that continuation is present.
  amdf_xdna_kernel_command_t command = {};
  IREE_ASSERT_OK(iree_hal_amd_xdna_executable_storage_query_invocation(
      image_, 0, storage_.size(), storage_.data(), &command));
  EXPECT_EQ(command.memory, storage_[0].memory);
  EXPECT_EQ(command.access_ordinal, 3u);
  EXPECT_EQ(command.byte_offset, storage_[0].memory_byte_offset);
  EXPECT_EQ(command.byte_length, 16u);
  EXPECT_EQ(bytes_, before);
}

TEST_F(XdnaExecutableTest,
       ValidatesIndependentInvocationBeforePublishingRange) {
  amdf_xdna_kernel_command_t command = {};
  IREE_EXPECT_STATUS_IS(
      StatusCode::kOutOfRange,
      iree_hal_amd_xdna_executable_storage_query_invocation(
          image_, 1, storage_.size(), storage_.data(), &command));
  EXPECT_EQ(command.memory, nullptr);
  IREE_EXPECT_STATUS_IS(
      StatusCode::kInvalidArgument,
      iree_hal_amd_xdna_executable_storage_query_invocation(
          image_, 0, storage_.size() - 1, storage_.data(), &command));
  EXPECT_EQ(command.memory, nullptr);
  --storage_[0].mapping.data_length;
  IREE_EXPECT_STATUS_IS(
      StatusCode::kInvalidArgument,
      iree_hal_amd_xdna_executable_storage_query_invocation(
          image_, 0, storage_.size(), storage_.data(), &command));
  EXPECT_EQ(command.memory, nullptr);
}

TEST_F(XdnaExecutableTest, ChecksAllBackingBeforeLoading) {
  const auto before = bytes_;
  --storage_[1].mapping.data_length;
  IREE_EXPECT_STATUS_IS(StatusCode::kInvalidArgument, Load());
  EXPECT_EQ(bytes_, before);
  ++storage_[1].mapping.data_length;
  ++storage_[0].device_address;
  IREE_EXPECT_STATUS_IS(StatusCode::kInvalidArgument, Load());
  EXPECT_EQ(bytes_, before);
}

TEST_F(XdnaExecutableTest, PropagatesSourceFailureAfterPartialLoad) {
  FailingSource source = {};
  source.bytes = ImageFixture().Build();
  iree_byte_sequence_initialize(&kFailingSourceVtable, source.bytes.size(),
                                &source.base);
  const auto target = MakeImageTarget();
  iree_hal_amd_xdna_image_t* image = nullptr;
  iree_status_t status = iree_hal_amd_xdna_image_allocate(
      &source.base, &target, iree_allocator_system(), &image);
  iree_byte_sequence_release(&source.base);
  std::unique_ptr<iree_hal_amd_xdna_image_t,
                  decltype(&iree_hal_amd_xdna_image_free)>
      image_owner(image, iree_hal_amd_xdna_image_free);
  IREE_ASSERT_OK(status);
  source.remaining_reads = 1;
  IREE_EXPECT_STATUS_IS(StatusCode::kUnavailable,
                        iree_hal_amd_xdna_executable_storage_load(
                            image, 0, storage_.size(), storage_.data()));
  EXPECT_TRUE(std::all_of(bytes_[0].begin(), bytes_[0].begin() + 16,
                          [](uint8_t byte) { return byte == 0xA5; }));
  EXPECT_TRUE(std::all_of(bytes_[0].begin() + 16, bytes_[0].end(),
                          [](uint8_t byte) { return byte == 0xCC; }));
  EXPECT_TRUE(std::all_of(bytes_[1].begin(), bytes_[1].end(),
                          [](uint8_t byte) { return byte == 0xCC; }));
}

TEST_F(XdnaExecutableTest, LoadingPrivateStorageDoesNotReadSharedPayload) {
  IREE_ASSERT_OK(Load());
  const auto shared_bytes = bytes_[1];
  storage_[1].flags = IREE_HAL_AMD_XDNA_EXECUTABLE_STORAGE_FLAG_SHARED;
  FailingSource source = {};
  source.bytes = ImageFixture().Build();
  iree_byte_sequence_initialize(&kFailingSourceVtable, source.bytes.size(),
                                &source.base);
  const auto target = MakeImageTarget();
  iree_hal_amd_xdna_image_t* image = nullptr;
  iree_status_t status = iree_hal_amd_xdna_image_allocate(
      &source.base, &target, iree_allocator_system(), &image);
  iree_byte_sequence_release(&source.base);
  std::unique_ptr<iree_hal_amd_xdna_image_t,
                  decltype(&iree_hal_amd_xdna_image_free)>
      image_owner(image, iree_hal_amd_xdna_image_free);
  IREE_ASSERT_OK(status);
  // Only the two private command loads may access the source. The immutable
  // catalog has already been published and can have active device readers.
  source.remaining_reads = 2;
  IREE_ASSERT_OK(iree_hal_amd_xdna_executable_storage_load(
      image, 0, storage_.size(), storage_.data()));
  EXPECT_EQ(source.remaining_reads, 0u);
  EXPECT_EQ(bytes_[1], shared_bytes);
}

TEST_F(XdnaExecutableTest, RejectsInvalidAddressesBeforePatching) {
  IREE_ASSERT_OK(Load());
  const auto before = bytes_;
  const auto relocation = iree_hal_amd_xdna_image_tables_relocation(
      iree_hal_amd_xdna_image_tables(image_), 1);
  for (uint64_t address :
       {UINT64_MAX - 3, UINT64_C(0x1000000000000), UINT64_C(3)}) {
    IREE_EXPECT_STATUS_IS(
        StatusCode::kOutOfRange,
        iree_hal_amd_xdna_executable_storage_validate_relocation(&relocation,
                                                                 address));
    EXPECT_EQ(bytes_, before);
  }
  storage_[1].device_address = UINT64_C(0xFFFFFFFFFFFC);
  IREE_EXPECT_STATUS_IS(StatusCode::kOutOfRange, Load());
  EXPECT_EQ(bytes_, before);
}

}  // namespace
