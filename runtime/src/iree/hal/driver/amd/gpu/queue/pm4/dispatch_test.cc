// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/pm4/dispatch.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

class DispatchTest : public ::testing::Test {
 protected:
  void SetUp() override {
    function_.base.metadata = &metadata_;
    function_.base.kernarg = &layout_;
  }
  iree_status_t Prepare(
      iree_hal_dispatch_config_t config, iree_hal_dispatch_flags_t flags = 0,
      iree_const_byte_span_t constants = iree_const_byte_span_empty(),
      iree_host_size_t binding_count = 0) {
    return iree_hal_amd_gpu_pm4_dispatch_prepare(
        &function_, 65536, maximum_scratch_wave_byte_length_,
        hostcall_buffer_address_, config, constants, binding_count, flags,
        &dispatch_);
  }
  // Zero unless the fixture provisions the hostcall argument service.
  uint64_t hostcall_buffer_address_ = 0;
  // Zero unless the fixture explicitly provisions native private storage.
  uint32_t maximum_scratch_wave_byte_length_ = 0;
  // Normalized image metadata; launch inputs remain public caller values.
  iree_hal_amd_gpu_metadata_kernel_t metadata_ = {};
  // Argument representation used by launch admission.
  iree_hal_amd_gpu_kernarg_layout_t layout_ = {.alignment = 8};
  // Prepared executable function borrowing this fixture's metadata.
  iree_hal_amd_gpu_pm4_function_t function_ = {};
  // Admitted native launch geometry.
  iree_hal_amd_gpu_pm4_dispatch_t dispatch_ = {};
};

TEST_F(DispatchTest, PrivateStorageUsesCompiledWaveWidthAndNativeCapacity) {
  const auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
  function_.launch.requirements =
      IREE_HAL_AMD_GPU_PM4_LAUNCH_REQUIREMENT_SCRATCH;
  metadata_.private_segment_fixed_size = 36;
  function_.launch.wavefront_size_log2 = 5;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Prepare(config));
  maximum_scratch_wave_byte_length_ = 8192;
  IREE_ASSERT_OK(Prepare(config));
  EXPECT_EQ(dispatch_.scratch_wave_byte_length, 1280u);
  function_.launch.wavefront_size_log2 = 6;
  IREE_ASSERT_OK(Prepare(config));
  EXPECT_EQ(dispatch_.scratch_wave_byte_length, 2304u);
  metadata_.private_segment_fixed_size = 129;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, Prepare(config));
  metadata_.private_segment_fixed_size = UINT32_MAX;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, Prepare(config));
  metadata_.private_segment_fixed_size = 64;
  function_.launch.requirements |=
      IREE_HAL_AMD_GPU_PM4_LAUNCH_REQUIREMENT_DYNAMIC_STACK;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Prepare(config));
}

TEST_F(DispatchTest, UnprovisionedRuntimeServicesFailBeforeCapture) {
  const auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
  function_.launch.requirements =
      IREE_HAL_AMD_GPU_PM4_LAUNCH_REQUIREMENT_SCRATCH;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Prepare(config));
  function_.launch.requirements = 0;
  layout_.requirements = IREE_HAL_AMD_GPU_KERNARG_REQUIREMENT_HOSTCALL;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Prepare(config));
  layout_.requirements = 0;
  metadata_.has_workgroup_cluster_size = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Prepare(config));
}

TEST_F(DispatchTest, PacketGeometryIncludesExactItemsAndRejectsOverflow) {
  const iree_hal_amd_gpu_pm4_dispatch_packet_info_t packet_info = {
      .kernel_object = UINT64_C(0x123456780040),
  };
  function_.packet = &packet_info;
  function_.launch.requirements =
      IREE_HAL_AMD_GPU_PM4_LAUNCH_REQUIREMENT_DISPATCH_POINTER;
  metadata_.group_segment_fixed_size = 128;
  auto config = iree_hal_make_static_dispatch_config(3, 2, 1);
  config.workgroup_size[0] = 32;
  config.workgroup_size[1] = 4;
  config.workgroup_size[2] = 1;
  config.dynamic_workgroup_local_memory = 384;
  IREE_ASSERT_OK(Prepare(config));
  iree_hal_amd_gpu_pm4_dispatch_packet_t packet;
  iree_hal_amd_gpu_pm4_dispatch_emplace_packet(&function_, &dispatch_, 0,
                                               &packet);
  std::array<uint32_t, 16> words;
  memcpy(words.data(), &packet, sizeof(packet));
  EXPECT_EQ(words, (std::array<uint32_t, 16>{0x00020002, 0x00040020, 1, 96, 8,
                                             1, 0, 512, 0x56780040, 0x1234, 0,
                                             0, 0, 0, 0, 0}));
  config.workgroup_count[0] = UINT32_MAX / 32;
  IREE_ASSERT_OK(Prepare(config));
  ++config.workgroup_count[0];
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, Prepare(config));
  config.workitem_count[0] = UINT32_MAX;
  config.workitem_count[1] = 7;
  config.workitem_count[2] = 1;
  const auto exact = IREE_HAL_DISPATCH_FLAG_EXACT_WORKITEM_COUNT;
  IREE_ASSERT_OK(Prepare(config, exact));
  iree_hal_amd_gpu_pm4_dispatch_emplace_packet(&function_, &dispatch_, exact,
                                               &packet);
  EXPECT_EQ(packet.grid_size[0], UINT32_MAX);
  EXPECT_EQ(packet.grid_size[1], 7u);
  EXPECT_EQ(packet.grid_size[2], 1u);
  config.workitem_count[0] = config.workitem_count[1] =
      config.workitem_count[2] = 0;
  const auto indirect = IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS;
  IREE_ASSERT_OK(Prepare(config, indirect));
  iree_hal_amd_gpu_pm4_dispatch_emplace_packet(&function_, &dispatch_, indirect,
                                               &packet);
  EXPECT_EQ(packet.setup, 3u);
  EXPECT_EQ(packet.grid_size[0] | packet.grid_size[1] | packet.grid_size[2],
            0u);
}

TEST_F(DispatchTest, InvocationStoragePreservesArgumentAlignmentAndOwnership) {
  const iree_hal_amd_gpu_pm4_dispatch_packet_info_t packet_info = {};
  layout_.byte_length = 257;
  for (bool packet : {false, true}) {
    function_.packet = packet ? &packet_info : nullptr;
    for (uint32_t alignment : {8u, 64u, 256u}) {
      layout_.alignment = alignment;
      for (auto parameters : std::array<iree_hal_dispatch_flags_t, 3>{
               0, IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_PARAMETERS,
               IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS}) {
        for (auto arguments : std::array<iree_hal_dispatch_flags_t, 4>{
                 0, IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS,
                 IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_ARGUMENTS,
                 IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS}) {
          const auto flags = parameters | arguments;
          const bool external =
              iree_hal_dispatch_uses_indirect_arguments(flags);
          const auto storage =
              iree_hal_amd_gpu_pm4_dispatch_storage(&function_, flags);
          const uint32_t kernarg_length = external ? 0 : 257;
          const uint32_t argument_alignment = external ? 1 : alignment;
          const bool prepare = packet && parameters;
          EXPECT_EQ(storage.alignment, prepare
                                           ? std::max(argument_alignment, 8u)
                                           : argument_alignment);
          EXPECT_EQ(storage.prepare_offset, prepare && !external ? 264u : 0u);
          EXPECT_EQ(storage.length,
                    prepare ? storage.prepare_offset + 16 : kernarg_length);
        }
      }
    }
  }
}

TEST_F(DispatchTest, PreparationArgumentsExcludeShaderPackets) {
  const iree_hal_amd_gpu_pm4_dispatch_packet_info_t packet_info = {
      .kernel_object = UINT64_C(0x123456780040),
  };
  function_.packet = &packet_info;
  layout_.byte_length = layout_.native_byte_length = 17;
  std::array<uint8_t, 17> constants;
  constants.fill(0x42);
  for (bool external : {false, true}) {
    const auto flags =
        IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS |
        (external ? IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS
                  : IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS);
    IREE_ASSERT_OK(Prepare(iree_hal_make_static_dispatch_config(1, 1, 1), flags,
                           external ? iree_const_byte_span_empty()
                                    : iree_make_const_byte_span(
                                          constants.data(), constants.size()),
                           external ? 1 : 0));
    const auto storage =
        iree_hal_amd_gpu_pm4_dispatch_storage(&function_, flags);
    alignas(64) std::array<uint8_t, 192> bytes;
    bytes.fill(0xCD);
    iree_hal_amd_gpu_pm4_dispatch_emplace_arguments(
        &function_, &dispatch_,
        iree_make_const_byte_span(constants.data(), constants.size()), nullptr,
        flags, &storage, bytes.data());
    if (!external) {
      EXPECT_EQ(memcmp(bytes.data(), constants.data(), constants.size()), 0);
    }
    for (size_t i = external ? 0 : constants.size(); i < storage.length; ++i) {
      EXPECT_EQ(bytes[i], 0u) << i;
    }
    for (size_t i = storage.length; i < bytes.size(); ++i) {
      EXPECT_EQ(bytes[i], 0xCD) << i;
    }
    alignas(64) iree_hal_amd_gpu_pm4_dispatch_packet_t packet;
    std::memset(&packet, 0xCD, sizeof(packet));
    iree_hal_amd_gpu_pm4_dispatch_emplace_packet(&function_, &dispatch_, flags,
                                                 &packet);
    EXPECT_EQ(packet.kernel_object, packet_info.kernel_object);
    EXPECT_EQ(packet.kernarg_address, 0u);
    EXPECT_EQ(packet.completion_signal, 0u);
  }
}

TEST_F(DispatchTest, PreparationProgramEmitsCompleteOrderedLaunch) {
  for (auto gfxip : {iree_hal_amd_gpu_gfxip_version_t{11, 0, 0},
                     {11, 5, 1},
                     {11, 7, 0},
                     {12, 0, 1},
                     {12, 5, 0}}) {
    iree_hal_amd_gpu_pm4_dispatch_program_t program;
    IREE_ASSERT_OK(
        iree_hal_amd_gpu_pm4_dispatch_program_query(gfxip, &program));
    EXPECT_GT(program.code.data_length, 0u);
    EXPECT_LE(program.code.data_length + 192,
              IREE_HAL_AMD_GPU_PM4_DISPATCH_PROGRAM_LENGTH);
    iree_hal_amd_gpu_pm4_launch_t launch;
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_launch_initialize(
        gfxip, 0, &program.kernel, UINT64_C(0x123456780000), &launch));
    EXPECT_EQ(launch.requirements, 0u);
    EXPECT_EQ(launch.user_data_count, 2u);
    EXPECT_EQ(launch.user_data.kernarg_pointer, 0u);
    std::array<uint32_t, IREE_HAL_AMD_GPU_PM4_DISPATCH_PREPARE_LAUNCH_WORDS +
                             IREE_HAL_AMD_GPU_PM4_DISPATCH_PREPARE_JOIN_WORDS +
                             2>
        words;
    words.fill(0xCAFEBABE);
    auto* end = iree_hal_amd_gpu_pm4_dispatch_emit_prepare(
        words.data() + 1, &launch, UINT64_C(0x56789ABCDEF0), nullptr, 0,
        0x103E0);
    const uint32_t resource1 = gfxip.major == 11  ? 0xE0AF0000
                               : gfxip.minor == 0 ? 0xE00F0000
                                                  : 0xC00F0000;
    const uint32_t resource3_register =
        gfxip.major == 12 && gfxip.minor == 5 ? 0x223 : 0x228;
    const std::vector<uint32_t> expected = {
        0xC0027602, 0x20C,      0x34567800, 0x12,       0xC0027602,
        0x212,      resource1,  4,          0xC0017602, resource3_register,
        0,          0xC0017602, 0x215,      0,          0xC0067602,
        0x204,      0,          0,          0,          1,
        1,          1,          0xC0027602, 0x240,      0x9ABCDEF0,
        0x5678,     0xC0031502, 1,          1,          1,
        0x8005,     0xC0004600, 0x80000407, 0xC0065800, 0,
        UINT32_MAX, 0xFF,       0,          0,          0xA,
        0x103E0};
    EXPECT_EQ(end - words.data() - 1,
              iree_hal_amd_gpu_pm4_dispatch_prepare_word_count(true, false));
    EXPECT_EQ(std::vector<uint32_t>(words.data() + 1, end), expected);
    EXPECT_EQ(words.front(), 0xCAFEBABEu);
    EXPECT_EQ(words.back(), 0xCAFEBABEu);
  }
  iree_hal_amd_gpu_pm4_dispatch_program_t program;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      iree_hal_amd_gpu_pm4_dispatch_program_query({9, 4, 2}, &program));
}

TEST_F(DispatchTest, IndirectGeometryIgnoresHostCountsAndRejectsExactItems) {
  auto config =
      iree_hal_make_static_dispatch_config(UINT32_MAX, UINT32_MAX, UINT32_MAX);
  for (int i = 0; i < 3; ++i) {
    metadata_.max_workgroup_count[i] = 1;
  }
  for (auto flags : {IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_PARAMETERS,
                     IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS}) {
    IREE_ASSERT_OK(Prepare(config, flags));
    for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(dispatch_.geometry.workgroup_count[i], 0u);
    }
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        Prepare(config, flags | IREE_HAL_DISPATCH_FLAG_EXACT_WORKITEM_COUNT));
  }
}

TEST_F(DispatchTest, IndirectCountsDescribeOnlyNativeDestinationFields) {
  std::array<iree_hal_amd_gpu_metadata_argument_t, 3> arguments = {};
  const uint32_t offsets[] = {4, 12, 16};
  for (uint32_t i = 0; i < arguments.size(); ++i) {
    arguments[i].kind = static_cast<iree_hal_amd_gpu_metadata_argument_kind_t>(
        IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_HIDDEN_BLOCK_COUNT_X + i);
    arguments[i].offset = offsets[i];
    arguments[i].size = 4;
  }
  metadata_.arguments = arguments.data();
  metadata_.has_argument_metadata = true;
  metadata_.argument_count = arguments.size();
  metadata_.kernarg_segment_size = 20;
  metadata_.kernarg_segment_alignment = 4;
  iree_hal_amd_gpu_kernarg_layout_t* layout = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_kernarg_layout_allocate(
      &metadata_, iree_allocator_system(), &layout));
  function_.base.kernarg = layout;
  const auto flags = IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS;
  const auto storage = iree_hal_amd_gpu_pm4_dispatch_storage(&function_, flags);
  EXPECT_EQ(storage.count_offset, 24u);
  EXPECT_EQ(storage.length, 56u);
  alignas(8) std::array<uint32_t, 15> words;
  words.fill(0xCAFEBABE);
  iree_hal_amd_gpu_pm4_dispatch_emplace_arguments(
      &function_, &dispatch_, iree_const_byte_span_empty(), nullptr, flags,
      &storage, words.data());
  // X is a separate field; Y and Z share the next interval after a gap.
  EXPECT_EQ(words[10], 48u);
  EXPECT_EQ(words[11], 2u);
  EXPECT_EQ(words[12], (1u << 18) | 4u);
  EXPECT_EQ(words[13], (2u << 18) | (1u << 16) | 12u);
  EXPECT_EQ(words[14], 0xCAFEBABEu);
  for (auto external : {IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_ARGUMENTS,
                        IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS}) {
    EXPECT_EQ(
        iree_hal_amd_gpu_pm4_dispatch_storage(&function_, flags | external)
            .length,
        0u);
  }
  EXPECT_EQ(iree_hal_amd_gpu_pm4_dispatch_storage(&function_, 0).length, 20u);
  iree_hal_amd_gpu_kernarg_layout_free(layout);
}

// A kernel with one binding followed by a hidden hostcall buffer pointer.
class HostcallDispatchTest : public DispatchTest {
 protected:
  void SetUp() override {
    DispatchTest::SetUp();
    arguments_[0] = {
        .offset = 0,
        .size = 8,
        .kind = IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_GLOBAL_BUFFER};
    arguments_[1] = {
        .offset = 8,
        .size = 8,
        .kind = IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_HIDDEN_HOSTCALL_BUFFER};
    metadata_.has_argument_metadata = true;
    metadata_.arguments = arguments_.data();
    metadata_.argument_count = arguments_.size();
    metadata_.kernarg_segment_size = 16;
    metadata_.kernarg_segment_alignment = 8;
    IREE_ASSERT_OK(iree_hal_amd_gpu_kernarg_layout_allocate(
        &metadata_, iree_allocator_system(), &layout_owned_));
    function_.base.kernarg = layout_owned_;
  }
  void TearDown() override {
    iree_hal_amd_gpu_kernarg_layout_free(layout_owned_);
  }
  std::array<iree_hal_amd_gpu_metadata_argument_t, 2> arguments_ = {};
  iree_hal_amd_gpu_kernarg_layout_t* layout_owned_ = nullptr;
};

TEST_F(HostcallDispatchTest, NamesTheHostcallService) {
  EXPECT_EQ(function_.base.kernarg->requirements,
            IREE_HAL_AMD_GPU_KERNARG_REQUIREMENT_HOSTCALL);
}

TEST_F(HostcallDispatchTest, RejectedUntilTheServiceIsProvisioned) {
  const auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Prepare(config, 0, {}, 1));
}

TEST_F(HostcallDispatchTest, ProvisionedAddressFillsTheHiddenArgument) {
  const auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
  hostcall_buffer_address_ = UINT64_C(0x00007f1234560000);
  IREE_ASSERT_OK(Prepare(config, 0, {}, 1));
  const uint64_t bindings[] = {UINT64_C(0x0000700000001000)};
  const auto storage = iree_hal_amd_gpu_pm4_dispatch_storage(&function_, 0);
  std::array<uint64_t, 2> arguments = {~UINT64_C(0), ~UINT64_C(0)};
  iree_hal_amd_gpu_pm4_dispatch_emplace_arguments_hostcall(
      &function_, &dispatch_, iree_const_byte_span_empty(), bindings, 0,
      hostcall_buffer_address_, &storage, arguments.data());
  EXPECT_EQ(arguments[0], bindings[0]);
  EXPECT_EQ(arguments[1], hostcall_buffer_address_);
}

TEST_F(HostcallDispatchTest, CallerOwnedNativeArgumentsAreNotProvisioned) {
  // The address cannot be delivered to arguments the caller supplies, so the
  // kernel remains rejected instead of reading an unset hostcall pointer.
  const auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
  hostcall_buffer_address_ = UINT64_C(0x00007f1234560000);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      Prepare(config, IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS, {},
              1));
}

TEST_F(DispatchTest, KernelsWithoutTheServiceIgnoreAnyProvisionedAddress) {
  // A kernel that never names a hidden hostcall buffer has no field to write,
  // so ordinary launches are byte-identical with or without a provisioned
  // service.
  const auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
  hostcall_buffer_address_ = UINT64_C(0x00007f1234560000);
  IREE_ASSERT_OK(Prepare(config));
  layout_.byte_length = 8;
  const auto storage = iree_hal_amd_gpu_pm4_dispatch_storage(&function_, 0);
  std::array<uint64_t, 1> with = {~UINT64_C(0)};
  iree_hal_amd_gpu_pm4_dispatch_emplace_arguments_hostcall(
      &function_, &dispatch_, iree_const_byte_span_empty(), nullptr, 0,
      hostcall_buffer_address_, &storage, with.data());
  std::array<uint64_t, 1> without = {~UINT64_C(0)};
  iree_hal_amd_gpu_pm4_dispatch_emplace_arguments(
      &function_, &dispatch_, iree_const_byte_span_empty(), nullptr, 0,
      &storage, without.data());
  EXPECT_EQ(with, without);
}

}  // namespace
