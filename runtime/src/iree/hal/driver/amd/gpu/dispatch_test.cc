// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/dispatch.h"

#include <array>
#include <cstring>

#include "build_tools/amdgpu/processor_test_data.h"
#include "iree/base/internal/memory_copy.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {
class DispatchTest : public ::testing::Test {
 protected:
  void SetUp() override {
    function_.metadata = &metadata_;
    function_.kernarg = &layout_;
  }
  iree_status_t Prepare(
      iree_hal_dispatch_config_t config, iree_hal_dispatch_flags_t flags = 0,
      iree_const_byte_span_t constants = iree_const_byte_span_empty(),
      iree_host_size_t binding_count = 0) {
    return iree_hal_amd_gpu_dispatch_prepare(&function_, 65536, true, config,
                                             constants, binding_count, flags,
                                             &dispatch_);
  }
  // Image-owned resource and geometry constraints.
  iree_hal_amd_gpu_metadata_kernel_t metadata_ = {};
  // Prepared native argument representation.
  iree_hal_amd_gpu_kernarg_layout_t layout_ = {.alignment = 8};
  // Placed reflection borrowing this fixture's immutable facts.
  iree_hal_amd_gpu_function_t function_ = {};
  // Output of public admission.
  iree_hal_amd_gpu_dispatch_geometry_t dispatch_ = {};
};

TEST_F(DispatchTest, CooperativeGridStateIsPrivateAndCompletelyReinitialized) {
  layout_.requirements = IREE_HAL_AMD_GPU_KERNARG_REQUIREMENT_GRID_SYNC;
  layout_.grid_sync_offset = 13;
  layout_.byte_length = 32;
  dispatch_ = {
      .workgroup_size = {32, 4, 1},
      .workgroup_count = {3, 2, 1},
      .partial_size = {1, 4, 1},
  };
  uint8_t arguments[32];
  memset(arguments, 0xa5, sizeof(arguments));
  iree_hal_amd_gpu_grid_sync_t state;
  memset(&state, 0xa5, sizeof(state));
  const uint64_t address = UINT64_C(0x123456780000);
  for (int replay = 0; replay < 2; ++replay) {
    iree_hal_amd_gpu_dispatch_emplace_grid_sync(&layout_, &dispatch_,
                                                IREE_HAL_DISPATCH_FLAG_NONE,
                                                address, arguments, &state);
    EXPECT_EQ(state.multi_grid_sync, 0u);
    EXPECT_EQ(state.grid_ordinal, 0u);
    EXPECT_EQ(state.grid_count, 1u);
    EXPECT_EQ(state.preceding_workitem_count, 0u);
    EXPECT_EQ(state.total_workitem_count, 65u * 8u);
    EXPECT_EQ(state.single_grid_sync[0], 0u);
    EXPECT_EQ(state.single_grid_sync[1], 0u);
    EXPECT_EQ(state.workgroup_count, 6u);
    EXPECT_EQ(state.reserved, 0u);
    const auto calculated = iree_hal_amd_gpu_dispatch_grid_sync(
        &dispatch_, IREE_HAL_DISPATCH_FLAG_NONE);
    EXPECT_EQ(std::memcmp(&state, &calculated, sizeof(state)), 0);
    uint64_t pointer = 0;
    memcpy(&pointer, arguments + 13, sizeof(pointer));
    EXPECT_EQ(pointer, address);
    for (size_t i = 0; i < sizeof(arguments); ++i) {
      if (i < 13 || i >= 21) {
        EXPECT_EQ(arguments[i], 0xa5);
      }
    }
    state.single_grid_sync[0] = 0x01230004;
    state.single_grid_sync[1] = 7;
  }
}

TEST_F(DispatchTest, CooperativeIndirectGridStateHasDevicePatchedCount) {
  const auto flags = IREE_HAL_DISPATCH_FLAG_COOPERATIVE |
                     IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS;
  const auto state = iree_hal_amd_gpu_dispatch_grid_sync(&dispatch_, flags);
  EXPECT_EQ(state.multi_grid_sync, 0u);
  EXPECT_EQ(state.grid_ordinal, 0u);
  EXPECT_EQ(state.grid_count, 1u);
  EXPECT_EQ(state.preceding_workitem_count, 0u);
  EXPECT_EQ(state.total_workitem_count, 0u);
  EXPECT_EQ(state.single_grid_sync[0], 0u);
  EXPECT_EQ(state.single_grid_sync[1], 0u);
  EXPECT_EQ(state.workgroup_count, 0u);
  EXPECT_EQ(state.reserved, 0u);
}

TEST_F(DispatchTest, DefaultGeometryUsesRequiredMetadata) {
  auto config = iree_hal_make_static_dispatch_config(7, 3, 2);
  IREE_ASSERT_OK(Prepare(config));
  EXPECT_EQ(dispatch_.workgroup_size[0], 1u);
  metadata_.has_required_workgroup_size = true;
  metadata_.required_workgroup_size[0] = 32;
  metadata_.required_workgroup_size[1] = 2;
  metadata_.required_workgroup_size[2] = 1;
  IREE_ASSERT_OK(Prepare(config));
  EXPECT_EQ(dispatch_.workgroup_size[0], 32u);
  EXPECT_EQ(dispatch_.workgroup_size[1], 2u);
  EXPECT_EQ(dispatch_.workgroup_count[0], 7u);
  config.workgroup_size[0] = 16;
  config.workgroup_size[1] = 2;
  config.workgroup_size[2] = 1;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Prepare(config));
}

TEST_F(DispatchTest, ExactItemsAdmitPartialGroupsAndUniformRequirements) {
  iree_hal_dispatch_config_t config = {};
  config.workgroup_size[0] = 32;
  config.workgroup_size[1] = 4;
  config.workgroup_size[2] = 1;
  config.workitem_count[0] = 65;
  config.workitem_count[1] = 8;
  config.workitem_count[2] = 1;
  const auto flags = IREE_HAL_DISPATCH_FLAG_EXACT_WORKITEM_COUNT;
  IREE_ASSERT_OK(Prepare(config, flags));
  EXPECT_EQ(dispatch_.workgroup_count[0], 3u);
  EXPECT_EQ(dispatch_.workgroup_count[1], 2u);
  EXPECT_EQ(dispatch_.partial_size[0], 1u);
  EXPECT_EQ(dispatch_.partial_size[1], 4u);
  EXPECT_EQ(dispatch_.partial_size[2], 1u);
  metadata_.uniform_workgroup_size = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Prepare(config, flags));
  config.workitem_count[0] = 64;
  IREE_ASSERT_OK(Prepare(config, flags));
  EXPECT_EQ(dispatch_.partial_size[0], 0u);
  EXPECT_EQ(dispatch_.partial_size[1], 0u);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Prepare(config));
}

TEST_F(DispatchTest, GeometryAndLdsRespectExecutableLimits) {
  auto config = iree_hal_make_static_dispatch_config(5, 1, 1);
  config.workgroup_size[0] = 32;
  config.workgroup_size[1] = config.workgroup_size[2] = 1;
  metadata_.max_flat_workgroup_size = 16;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, Prepare(config));
  metadata_.max_flat_workgroup_size = 32;
  metadata_.max_workgroup_count[0] = 4;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, Prepare(config));
  metadata_.max_workgroup_count[0] = 5;
  metadata_.group_segment_fixed_size = 32768;
  config.dynamic_workgroup_local_memory = 32768;
  IREE_ASSERT_OK(Prepare(config));
  EXPECT_EQ(dispatch_.group_segment_byte_length, 65536u);
  ++config.dynamic_workgroup_local_memory;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, Prepare(config));
  config.dynamic_workgroup_local_memory = UINT32_MAX;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, Prepare(config));
}

TEST_F(DispatchTest, DirectArgumentsRespectDenseAndNativeExtents) {
  const auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
  std::array<uint8_t, 40> constants = {};
  // A device address and a 32-bit scalar precede hidden fields and padding.
  layout_.byte_length = 24;
  layout_.native_byte_length = 12;
  layout_.constant_byte_length = 4;
  layout_.binding_count = 1;
  IREE_ASSERT_OK(Prepare(config, 0, {constants.data(), 4}, 1));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Prepare(config, 0, {constants.data(), 12}, 1));
  const auto native = IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS;
  IREE_ASSERT_OK(Prepare(config, native, {constants.data(), 12}));
  IREE_ASSERT_OK(Prepare(config, native, {constants.data(), 24}));
  IREE_ASSERT_OK(Prepare(config, native, {constants.data(), 40}));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Prepare(config, native, {constants.data(), 12}, 1));

  const iree::Status short_block(
      Prepare(config, native, {constants.data(), 11}));
  EXPECT_EQ(short_block.code(), iree::StatusCode::kInvalidArgument);
#if IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS
  const auto message = iree_status_message(short_block.get());
  EXPECT_NE(iree_string_view_find(message, IREE_SV("11"), 0),
            IREE_STRING_VIEW_NPOS);
  EXPECT_NE(iree_string_view_find(message, IREE_SV("12"), 0),
            IREE_STRING_VIEW_NPOS);
#endif
}

TEST_F(DispatchTest, CooperativeDispatchRejectsCallerOwnedNativeArguments) {
  auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
  for (auto flags : {IREE_HAL_DISPATCH_FLAG_COOPERATIVE |
                         IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_ARGUMENTS,
                     IREE_HAL_DISPATCH_FLAG_COOPERATIVE |
                         IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS,
                     IREE_HAL_DISPATCH_FLAG_COOPERATIVE |
                         IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS |
                         IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS}) {
    IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED,
                          Prepare(config, flags, {}, 1));
  }
}

TEST_F(DispatchTest, DirectBindingRangesAcceptRemainingExtents) {
  std::array<uint32_t, 4> storage = {};
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_heap_buffer_wrap(
      {}, IREE_HAL_MEMORY_TYPE_HOST_LOCAL, IREE_HAL_MEMORY_ACCESS_READ,
      IREE_HAL_BUFFER_USAGE_STORAGE, sizeof(storage),
      iree_make_byte_span(storage.data(), sizeof(storage)), {},
      iree_allocator_system(), &buffer));
  layout_.byte_length = 8;
  for (iree_hal_dispatch_flags_t flags : {
           IREE_HAL_DISPATCH_FLAG_NONE,
           IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_ARGUMENTS,
           IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS,
       }) {
    const auto validate = [&](iree_hal_buffer_ref_t reference) {
      return iree_hal_amd_gpu_dispatch_validate_direct_bindings(
          &layout_, {}, {1, &reference}, flags);
    };
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, validate({}));
    for (iree_device_size_t offset : {0u, 8u}) {
      IREE_EXPECT_OK(validate(iree_hal_make_buffer_ref(buffer, offset, 8)));
      IREE_EXPECT_OK(validate(
          iree_hal_make_buffer_ref(buffer, offset, IREE_HAL_WHOLE_BUFFER)));
    }
    for (auto reference : {
             iree_hal_make_buffer_ref(buffer, 16, 1),
             iree_hal_make_buffer_ref(buffer, 17, 0),
             iree_hal_make_buffer_ref(buffer, 17, IREE_HAL_WHOLE_BUFFER),
             iree_hal_make_buffer_ref(buffer, UINT64_MAX, 0),
             iree_hal_make_buffer_ref(buffer, 8, UINT64_MAX - 1),
         }) {
      IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, validate(reference));
    }
    for (auto reference : {
             iree_hal_make_buffer_ref(buffer, 12, 4),
             iree_hal_make_buffer_ref(buffer, 12, IREE_HAL_WHOLE_BUFFER),
             iree_hal_make_buffer_ref(buffer, 16, 0),
             iree_hal_make_buffer_ref(buffer, 16, IREE_HAL_WHOLE_BUFFER),
         }) {
      IREE_EXPECT_STATUS_IS(flags ? IREE_STATUS_OUT_OF_RANGE : IREE_STATUS_OK,
                            validate(reference));
    }
  }
  iree_hal_buffer_release(buffer);
}

TEST_F(DispatchTest, IndirectParameterReferencesUseSelectedLayout) {
  std::array<uint32_t, 10> storage = {};
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_heap_buffer_wrap(
      {}, IREE_HAL_MEMORY_TYPE_HOST_LOCAL, IREE_HAL_MEMORY_ACCESS_READ,
      IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS, sizeof(storage),
      iree_make_byte_span(storage.data(), sizeof(storage)), {},
      iree_allocator_system(), &buffer));
  const auto flags = IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS;
  const auto validate = [&](iree_hal_buffer_ref_t reference) {
    return iree_hal_amd_gpu_dispatch_validate_direct_bindings(
        &layout_, reference, {}, flags);
  };
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, validate({}));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        validate(iree_hal_make_buffer_ref(buffer, 1, 12)));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        validate(iree_hal_make_buffer_ref(buffer, 4, 8)));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      validate(iree_hal_make_buffer_ref(buffer, 32, IREE_HAL_WHOLE_BUFFER)));
  IREE_ASSERT_OK(validate(iree_hal_make_buffer_ref(buffer, 4, 12)));
  IREE_ASSERT_OK(
      validate(iree_hal_make_buffer_ref(buffer, 4, IREE_HAL_WHOLE_BUFFER)));

  const auto cooperative = flags | IREE_HAL_DISPATCH_FLAG_COOPERATIVE;
  const auto validate_cooperative = [&](iree_hal_buffer_ref_t reference) {
    return iree_hal_amd_gpu_dispatch_validate_direct_bindings(
        &layout_, reference, {}, cooperative);
  };
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      validate_cooperative(iree_hal_make_buffer_ref(buffer, 4, 24)));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      validate_cooperative(iree_hal_make_buffer_ref(buffer, 8, 20)));
  IREE_ASSERT_OK(validate_cooperative(iree_hal_make_buffer_ref(buffer, 8, 24)));
  IREE_ASSERT_OK(validate_cooperative(
      iree_hal_make_buffer_ref(buffer, 8, IREE_HAL_WHOLE_BUFFER)));
  iree_hal_buffer_release(buffer);
}

TEST_F(DispatchTest, PartialGeometryPacksNativeHiddenArguments) {
  const iree_hal_amd_gpu_metadata_argument_t arguments[] = {
      {
          .offset = 0,
          .size = 4,
          .kind = IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_HIDDEN_BLOCK_COUNT_X,
      },
      {
          .offset = 4,
          .size = 2,
          .kind = IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_HIDDEN_GROUP_SIZE_X,
      },
      {
          .offset = 6,
          .size = 2,
          .kind = IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_HIDDEN_REMAINDER_X,
      },
      {
          .offset = 8,
          .size = 2,
          .kind = IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_HIDDEN_GRID_DIMS,
      },
      {
          .offset = 12,
          .size = 4,
          .kind =
              IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_HIDDEN_DYNAMIC_LDS_SIZE,
      },
  };
  metadata_.has_argument_metadata = true;
  metadata_.arguments = arguments;
  metadata_.argument_count = IREE_ARRAYSIZE(arguments);
  metadata_.kernarg_segment_size = 16;
  metadata_.kernarg_segment_alignment = 8;
  metadata_.group_segment_fixed_size = 128;
  iree_hal_amd_gpu_kernarg_layout_t* layout = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_kernarg_layout_allocate(
      &metadata_, iree_allocator_system(), &layout));
  function_.kernarg = layout;
  iree_hal_dispatch_config_t config = {
      .workgroup_size = {32, 1, 1},
      .dynamic_workgroup_local_memory = 384,
      .workitem_count = {65, 1, 1},
  };
  const auto exact = IREE_HAL_DISPATCH_FLAG_EXACT_WORKITEM_COUNT;
  IREE_ASSERT_OK(Prepare(config, exact));
  std::array<uint32_t, 4> bytes;
  bytes.fill(UINT32_MAX);
  iree_hal_amd_gpu_dispatch_emplace_arguments(&function_, &dispatch_, {},
                                              nullptr, exact, bytes.data());
  EXPECT_EQ(bytes, (std::array<uint32_t, 4>{2, 0x00010020, 1, 384}));
  for (auto flags : {exact, IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS}) {
    bytes.fill(UINT32_MAX);
    iree_hal_amd_gpu_dispatch_emplace_arguments_stream(
        &function_, &dispatch_, {}, nullptr, flags, 0, bytes.data());
#if defined(IREE_ARCH_X86_64)
    _mm_sfence();
#endif  // IREE_ARCH_X86_64
    EXPECT_EQ(bytes, (std::array<uint32_t, 4>{2, 0x00010020, 1, 384}));
  }
  // Caller-owned native arguments never receive host writes.
  bytes.fill(0xcafebabe);
  iree_hal_amd_gpu_dispatch_emplace_arguments(
      &function_, &dispatch_, {}, nullptr,
      IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS, bytes.data());
  EXPECT_EQ(bytes, (std::array<uint32_t, 4>{0xcafebabe, 0xcafebabe, 0xcafebabe,
                                            0xcafebabe}));
  iree_hal_amd_gpu_dispatch_emplace_arguments_stream(
      &function_, &dispatch_, {}, nullptr,
      IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS, UINT64_MAX,
      bytes.data());
#if defined(IREE_ARCH_X86_64)
  _mm_sfence();
#endif  // IREE_ARCH_X86_64
  EXPECT_EQ(bytes, (std::array<uint32_t, 4>{0xcafebabe, 0xcafebabe, 0xcafebabe,
                                            0xcafebabe}));
  iree_hal_amd_gpu_kernarg_layout_free(layout);
}

class DispatchConcurrencyTest : public ::testing::Test {
 protected:
  void SetTarget(uint32_t major, uint32_t minor, uint32_t stepping) {
    target_.gfx_ip = {major, minor, stepping};
    target_.compute.compute_unit_count = 16;
    const bool gfx125 = major == 12 && minor == 5;
    target_.compute.maximum_wave_count_per_compute_unit = gfx125 ? 64 : 32;
    target_.compute.local_data_share_byte_length = gfx125 ? 320u * 1024u
                                                   : major == 9 && minor == 5
                                                       ? 160u * 1024u
                                                       : 64u * 1024u;
    kernel_.code_properties = major >= 10 ? 1u << 10 : 0;
  }

  iree_status_t Query(uint32_t workitems, uint32_t local_bytes = 0,
                      uint32_t selected_compute_units = 0) {
    const iree_hal_queue_dispatch_concurrency_params_t params = {
        .workgroup_size = {workitems, 1, 1},
        .dynamic_workgroup_local_memory = local_bytes,
    };
    return iree_hal_amd_gpu_dispatch_query_concurrency(
        &target_,
        selected_compute_units ? selected_compute_units
                               : target_.compute.compute_unit_count,
        &kernel_, &metadata_, scalar_reservation_, params, &concurrency_);
  }

  // Immutable native facts supplied by the endpoint provider.
  amdf_gpu_endpoint_info_t target_ = {};
  // Descriptor fields retained by the image, independent of reflection.
  iree_hal_amd_gpu_image_kernel_t kernel_ = {};
  // Optional compiler reflection and mandatory per-function LDS footprint.
  iree_hal_amd_gpu_metadata_kernel_t metadata_ = {};
  // Per-wave native trap reserve, independent of the compiler descriptor.
  uint32_t scalar_reservation_ = 0;
  // Caller storage, also used to check transactional failure behavior.
  iree_hal_queue_dispatch_concurrency_t concurrency_ = {};
};

TEST_F(DispatchConcurrencyTest, EncodedVectorAllocationsAcrossArchitectures) {
  for (const auto& target : amdgpu::testing::kProcessors) {
    SCOPED_TRACE(target.name);
    SetTarget(target.major, target.minor, target.stepping);
    uint32_t workitems = 64;
    uint32_t groups = 0;
    if (target.major == 9) {
      // 256 / 80 or 512 / 160 = 3 waves/SIMD.
      kernel_.compute_pgm_rsrc1 = 19;
      groups = 12;
    } else if (target.major == 12 && target.minor == 5) {
      // Four SIMDs, four waves per group, 1024 / 112 = 9 waves/SIMD.
      kernel_.compute_pgm_rsrc1 = 6;
      workitems = 128;
      groups = 9;
    } else {
      // 1024 / 104 or 1024 / 112 = 9 waves/SIMD. Larger register files
      // hold 1536 / 120 = 12 waves/SIMD.
      kernel_.compute_pgm_rsrc1 = 12;
      const bool large_register_file =
          target.major == 12 || std::strcmp(target.name, "gfx1100") == 0 ||
          std::strcmp(target.name, "gfx1101") == 0 ||
          std::strcmp(target.name, "gfx1151") == 0;
      groups = large_register_file ? 12 : 9;
    }
    IREE_ASSERT_OK(Query(workitems));
    EXPECT_EQ(concurrency_.scheduling_domain_count, 16u);
    EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain,
              groups);
    IREE_ASSERT_OK(Query(workitems, 0, 4));
    EXPECT_EQ(concurrency_.scheduling_domain_count, 4u);
    EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain,
              groups);
  }
}

TEST_F(DispatchConcurrencyTest, SelectedUnitsPreserveNativeSchedulingDomains) {
  SetTarget(11, 0, 0);
  IREE_ASSERT_OK(Query(64, 0, 2));
  EXPECT_EQ(concurrency_.scheduling_domain_count, 2u);
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 16u);
  kernel_.compute_pgm_rsrc1 = 1u << 29;
  IREE_ASSERT_OK(Query(64, 0, 2));
  EXPECT_EQ(concurrency_.scheduling_domain_count, 1u);
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 32u);

  SetTarget(12, 5, 0);
  kernel_.compute_pgm_rsrc1 = 0;
  IREE_ASSERT_OK(Query(32, 0, 1));
  EXPECT_EQ(concurrency_.scheduling_domain_count, 1u);
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 64u);
  IREE_ASSERT_OK(Query(32, 320 * 1024, 1));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 1u);
}

TEST_F(DispatchConcurrencyTest, Wave64AndWgpKeepRegisterAndDomainUnits) {
  SetTarget(11, 0, 0);
  kernel_.compute_pgm_rsrc1 = 12;
  kernel_.code_properties = 0;
  // Wave64: 52 registers encode, 60 allocate, 768 / 60 = 12 waves/SIMD.
  IREE_ASSERT_OK(Query(128));
  EXPECT_EQ(concurrency_.scheduling_domain_count, 16u);
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 12u);
  kernel_.compute_pgm_rsrc1 |= 1u << 29;
  IREE_ASSERT_OK(Query(128));
  EXPECT_EQ(concurrency_.scheduling_domain_count, 8u);
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 24u);
  IREE_ASSERT_OK(Query(129));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 16u);
}

TEST_F(DispatchConcurrencyTest, ScalarAllocationIncludesTrapReserve) {
  SetTarget(9, 4, 2);
  kernel_.compute_pgm_rsrc1 = 10u << 6;  // 88 encode; 96 allocate.
  IREE_ASSERT_OK(Query(64));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 32u);
  scalar_reservation_ = 16;  // 112 registers including the native trap reserve.
  IREE_ASSERT_OK(Query(64));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 28u);
  IREE_ASSERT_OK(Query(65));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 14u);
}

TEST_F(DispatchConcurrencyTest, UnknownTrapReserveOnlyBlocksAmbiguousResults) {
  SetTarget(9, 4, 2);
  scalar_reservation_ = UINT32_MAX;
  IREE_ASSERT_OK(Query(64));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 32u);
  kernel_.compute_pgm_rsrc1 = 10u << 6;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Query(64));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 32u);
  // The LDS limit is tighter than either possible scalar-register limit.
  IREE_ASSERT_OK(Query(64, 32768));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 2u);
}

TEST_F(DispatchConcurrencyTest,
       SharedSubvectorsFollowPrivateAllocationRounding) {
  SetTarget(11, 0, 0);
  kernel_.code_properties = 0;
  kernel_.compute_pgm_rsrc1 = 15;  // 64 private VGPRs, rounded to 72.
  kernel_.compute_pgm_rsrc3 = 4;   // 32 shared VGPRs cost 16 wave64 registers.
  IREE_ASSERT_OK(Query(64));       // 768 / (72 + 16) = 8 waves/SIMD.
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 16u);
  SetTarget(10, 3, 0);
  kernel_.code_properties = 0;
  IREE_ASSERT_OK(Query(64));  // 512 / (64 + 16) = 6 waves/SIMD.
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 12u);
  kernel_.code_properties = 1u << 10;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Query(64));
}

TEST_F(DispatchConcurrencyTest, MultipleWavesConsumeStandardBarrierSlots) {
  SetTarget(9, 0, 0);
  target_.compute.maximum_wave_count_per_compute_unit = 40;
  IREE_ASSERT_OK(Query(64));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 40u);
  IREE_ASSERT_OK(Query(65));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 16u);
}

TEST_F(DispatchConcurrencyTest, RdnaLdsAllocationAcrossSchedulingDomains) {
  // Nine 512-byte blocks encode the combined fixed and dynamic requirement.
  // GFX10.1 reserves 4608 bytes. Later RDNA reserves 5120, so 12 workgroups
  // fit in 64 KiB and 25 fit in a shared 128 KiB WGP.
  metadata_.group_segment_fixed_size = 2304;
  for (const auto& target : amdgpu::testing::kProcessors) {
    if (target.major == 9 || (target.major == 12 && target.minor == 5)) {
      continue;
    }
    SCOPED_TRACE(target.name);
    SetTarget(target.major, target.minor, target.stepping);
    const bool gfx101 = target.major == 10 && target.minor == 1;
    kernel_.compute_pgm_rsrc1 = 0;
    IREE_ASSERT_OK(Query(32, 2304));
    EXPECT_EQ(concurrency_.scheduling_domain_count, 16u);
    EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain,
              gfx101 ? 14u : 12u);
    kernel_.compute_pgm_rsrc1 = 1u << 29;
    IREE_ASSERT_OK(Query(32, 2304));
    EXPECT_EQ(concurrency_.scheduling_domain_count, 8u);
    EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain,
              gfx101 ? 28u : 25u);
  }
}

TEST_F(DispatchConcurrencyTest, LdsRoundsTotalExtentAtNativeGranularity) {
  SetTarget(11, 0, 0);
  metadata_.group_segment_fixed_size = 1;
  IREE_ASSERT_OK(Query(32, 32767));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 2u);
  IREE_ASSERT_OK(Query(32, 32768));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 1u);
  kernel_.compute_pgm_rsrc1 = 1u << 29;
  IREE_ASSERT_OK(Query(32, 32767));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 4u);
  IREE_ASSERT_OK(Query(32, 65536));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 0u);
  IREE_ASSERT_OK(Query(32, UINT32_MAX));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 0u);

  kernel_.compute_pgm_rsrc1 = 0;
  metadata_.group_segment_fixed_size = 0;
  SetTarget(9, 5, 0);
  IREE_ASSERT_OK(Query(64, 5121));  // 160 KiB / 6400 = 25.
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 25u);
  SetTarget(12, 5, 0);
  IREE_ASSERT_OK(Query(32, 16385));  // 320 KiB / 18432 = 17.
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 17u);
}

TEST_F(DispatchConcurrencyTest, DynamicRegistersDoNotLimitStaticResidency) {
  SetTarget(12, 0, 0);
  kernel_.compute_pgm_rsrc1 = 63;
  IREE_ASSERT_OK(Query(32));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 4u);
  kernel_.compute_pgm_rsrc2 = 1u << 6;
  IREE_ASSERT_OK(Query(32));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 32u);
  SetTarget(12, 5, 0);
  kernel_.compute_pgm_rsrc2 = 0;
  IREE_ASSERT_OK(Query(128));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 1u);
  kernel_.compute_pgm_rsrc3 = 1u << 17;
  IREE_ASSERT_OK(Query(128));
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 16u);
}

TEST_F(DispatchConcurrencyTest, FailedGeometryPreservesCallerStorage) {
  SetTarget(9, 4, 2);
  concurrency_ = {73, 91};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, Query(UINT32_MAX));
  EXPECT_EQ(concurrency_.scheduling_domain_count, 73u);
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 91u);
  metadata_.has_required_workgroup_size = true;
  metadata_.required_workgroup_size[0] = 64;
  metadata_.required_workgroup_size[1] = 1;
  metadata_.required_workgroup_size[2] = 1;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Query(32));
  EXPECT_EQ(concurrency_.scheduling_domain_count, 73u);
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 91u);
  metadata_.has_required_workgroup_size = false;
  metadata_.max_flat_workgroup_size = 32;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, Query(64));
  EXPECT_EQ(concurrency_.scheduling_domain_count, 73u);
  EXPECT_EQ(concurrency_.maximum_concurrent_workgroup_count_per_domain, 91u);
}

}  // namespace
