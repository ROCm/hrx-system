// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <vector>

#include "iree/hal/driver/amd/xdna/image/image.h"
#include "iree/hal/driver/amd/xdna/image/target.h"
#include "iree/hal/driver/amd/xdna/image/testdata/arithmetic.h"
#include "iree/hal/driver/amd/xdna/image/testdata/sparse_copy_i32.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

// A file-backed source may split every field across arbitrary segments.
struct SegmentedSource {
  // Ref-counted sequence interface borrowing the static embedded fixture.
  iree_byte_sequence_t base;
  // Complete static compiler output.
  iree_const_byte_span_t bytes;
  // Maximum size delivered per callback.
  size_t segment_length;
  // Observed final release of the borrowed source.
  bool destroyed = false;
};

void DestroySource(iree_byte_sequence_t* base) {
  reinterpret_cast<SegmentedSource*>(base)->destroyed = true;
}

iree_status_t EnumerateSource(const iree_byte_sequence_t* base,
                              iree_byte_sequence_segment_callback_t callback) {
  const auto& source = *reinterpret_cast<const SegmentedSource*>(base);
  for (size_t offset = 0; offset < source.bytes.data_length;
       offset += source.segment_length) {
    IREE_RETURN_IF_ERROR(callback.fn(
        callback.user_data, iree_make_const_byte_span(
                                source.bytes.data + offset,
                                iree_min(source.segment_length,
                                         source.bytes.data_length - offset))));
  }
  return iree_ok_status();
}

const iree_byte_sequence_vtable_t kSourceVtable = {DestroySource,
                                                   EnumerateSource, nullptr};

namespace programs = iree::hal::amd::xdna::testing;

class XdnaImageCorpusTest : public ::testing::TestWithParam<programs::Program> {
};

TEST_P(XdnaImageCorpusTest, RetainsSegmentedImagesAcrossProfiles) {
  const iree_hal_amd_xdna_image_target_t targets[] = {
      iree_hal_amd_xdna_image_target_aie2p(
          IREE_SV("amd.xdna.strix_halo.17f0_11"), 1),
      iree_hal_amd_xdna_image_target_aie2p(IREE_SV("amd.xdna.strix.17f0_10"),
                                           1),
      iree_hal_amd_xdna_image_target_aie2p(IREE_SV("amd.xdna.krackan.17f0_20"),
                                           1),
      iree_hal_amd_xdna_image_target_aie4(1, 6),
  };
  for (const auto& target : targets) {
    SCOPED_TRACE(target.identity.device_profile_id);
    size_t match_count = 0;
    for (const auto& file : GetParam().images) {
      SCOPED_TRACE(file.name);
      std::vector<std::vector<uint8_t>> contiguous_allocations;
      const size_t segment_lengths[] = {file.size, 1, 7, 31, 257};
      for (size_t segment_length : segment_lengths) {
        SCOPED_TRACE(segment_length);
        SegmentedSource source = {};
        source.bytes = iree_make_const_byte_span(file.data, file.size);
        source.segment_length = segment_length;
        iree_byte_sequence_initialize(&kSourceVtable, file.size, &source.base);
        iree_hal_amd_xdna_image_t* image = nullptr;
        iree_status_t status = iree_hal_amd_xdna_image_allocate(
            &source.base, &target, iree_allocator_system(), &image);
        iree_byte_sequence_release(&source.base);
        if (segment_length == file.size &&
            iree_status_is_failed_precondition(status)) {
          iree_status_free(status);
          EXPECT_EQ(image, nullptr);
          EXPECT_TRUE(source.destroyed);
          break;
        }
        IREE_ASSERT_OK(status);
        EXPECT_FALSE(source.destroyed);
        uint32_t ordinal = UINT32_MAX;
        IREE_ASSERT_OK(iree_hal_amd_xdna_image_find_entry(
            image, GetParam().name, &ordinal));
        const auto* tables = iree_hal_amd_xdna_image_tables(image);
        const auto entry =
            iree_hal_amd_xdna_image_tables_entry(tables, ordinal);
        EXPECT_EQ(entry.binding_count, 3u);
        std::vector<std::vector<uint8_t>> allocations(
            entry.allocation_use_count);
        for (uint32_t i = 0; i < entry.allocation_use_count; ++i) {
          const uint32_t allocation_ordinal =
              iree_hal_amd_xdna_image_tables_allocation_use(
                  tables, entry.first_allocation_use + i);
          const auto allocation = iree_hal_amd_xdna_image_tables_allocation(
              tables, allocation_ordinal);
          allocations[i].assign(allocation.byte_length, 0xCD);
          IREE_ASSERT_OK(iree_hal_amd_xdna_image_load_allocation(
              image, allocation_ordinal, allocations[i].data()));
        }
        if (segment_length == file.size) {
          ++match_count;
          contiguous_allocations.swap(allocations);
        } else {
          EXPECT_EQ(allocations, contiguous_allocations);
        }
        iree_hal_amd_xdna_image_free(image);
        EXPECT_TRUE(source.destroyed);
      }
    }
    EXPECT_EQ(match_count, 1u);
  }
}

INSTANTIATE_TEST_SUITE_P(ArithmeticPrograms, XdnaImageCorpusTest,
                         ::testing::Values(programs::MultiplyI32(),
                                           programs::AddI32()));

TEST(XdnaImageSparseBindingTest, PreservesUnusedMiddleLaunchBinding) {
  const iree_file_toc_t* file = iree_hal_amd_xdna_test_sparse_copy_i32_create();
  const auto target = iree_hal_amd_xdna_image_target_aie2p(
      iree_make_cstring_view("amd.xdna.strix_halo.17f0_11"), 1);
  SegmentedSource source = {};
  source.bytes = iree_make_const_byte_span(file->data, file->size);
  source.segment_length = 7;
  iree_byte_sequence_initialize(&kSourceVtable, file->size, &source.base);
  iree_hal_amd_xdna_image_t* image = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      &source.base, &target, iree_allocator_system(), &image));
  iree_byte_sequence_release(&source.base);
  EXPECT_FALSE(source.destroyed);

  uint32_t ordinal = UINT32_MAX;
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_find_entry(
      image, iree_make_cstring_view("sparse_copy_i32"), &ordinal));
  const auto* tables = iree_hal_amd_xdna_image_tables(image);
  const auto entry = iree_hal_amd_xdna_image_tables_entry(tables, ordinal);
  ASSERT_EQ(entry.binding_count, 3u);
  const uint16_t expected_kinds[] = {
      IREE_XDNA_ELF_BINDING_KIND_BUFFER,
      IREE_XDNA_ELF_BINDING_KIND_NONE,
      IREE_XDNA_ELF_BINDING_KIND_BUFFER,
  };
  for (uint32_t i = 0; i < entry.binding_count; ++i) {
    const auto binding =
        iree_hal_amd_xdna_image_tables_binding(tables, entry.first_binding + i);
    EXPECT_EQ(binding.kind, expected_kinds[i]);
  }

  bool referenced_bindings[3] = {};
  for (uint32_t i = 0; i < entry.dynamic_relocation_count; ++i) {
    const auto relocation = iree_hal_amd_xdna_image_tables_relocation(
        tables, entry.first_dynamic_relocation + i);
    EXPECT_LT(relocation.source_ordinal, entry.binding_count);
    if (relocation.source_ordinal < entry.binding_count) {
      referenced_bindings[relocation.source_ordinal] = true;
    }
  }
  EXPECT_TRUE(referenced_bindings[0]);
  EXPECT_FALSE(referenced_bindings[1]);
  EXPECT_TRUE(referenced_bindings[2]);

  iree_hal_amd_xdna_image_free(image);
  EXPECT_TRUE(source.destroyed);
}

}  // namespace
