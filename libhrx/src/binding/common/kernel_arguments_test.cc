// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/kernel_arguments.h"

#include <array>
#include <cstdint>
#include <cstring>

#include "common/context.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

hrx_executable_export_info_t MakeExportInfo(
    const hrx_executable_parameter_t* parameters, uint32_t parameter_count,
    hrx_executable_parameter_layout_flags_t parameter_layout_flags,
    uint32_t constant_byte_length = 0, uint32_t binding_count = 0) {
  return {
      .parameters = parameters,
      .parameter_layout_flags = parameter_layout_flags,
      .constant_byte_length = constant_byte_length,
      .binding_count = binding_count,
      .parameter_count = parameter_count,
  };
}

iree_hal_streaming_symbol_t MakeSymbol(
    const hrx_executable_export_info_t* export_info,
    uint32_t native_argument_byte_length) {
  return {
      .type = IREE_HAL_STREAMING_SYMBOL_TYPE_FUNCTION,
      .export_info = export_info,
      .native_argument_byte_length = native_argument_byte_length,
  };
}

TEST(KernelArgumentsTest, PacksReflectedTwelveByteNativeExtent) {
  const std::array<hrx_executable_parameter_t, 2> parameters = {{
      {
          .size = sizeof(uint32_t),
          .native_offset = 0,
          .type = HRX_EXECUTABLE_PARAMETER_TYPE_CONSTANT,
          .flags = HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET,
      },
      {
          .size = sizeof(uint64_t),
          .native_offset = 4,
          .type = HRX_EXECUTABLE_PARAMETER_TYPE_BINDING,
          .flags = HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET,
      },
  }};
  const hrx_executable_export_info_t export_info = MakeExportInfo(
      parameters.data(), parameters.size(),
      HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE);
  const iree_hal_streaming_symbol_t symbol = MakeSymbol(&export_info, 12);

  uint32_t scalar = 0x11223344u;
  const uint64_t pointer = UINT64_C(0x0102030405060708);
  alignas(uint64_t) std::array<uint8_t, sizeof(pointer) + 1> pointer_bytes = {};
  memcpy(pointer_bytes.data() + 1, &pointer, sizeof(pointer));
  std::array<void*, 2> arguments = {&scalar, pointer_bytes.data() + 1};
  std::array<uint8_t, 12> output;
  output.fill(0xA5);
  iree_host_size_t output_size = 0;

  IREE_ASSERT_OK(iree_hal_streaming_pack_raw_argument_list(
      &symbol, arguments.data(), output.data(), &output_size));

  std::array<uint8_t, 12> expected = {};
  memcpy(expected.data(), &scalar, sizeof(scalar));
  memcpy(expected.data() + 4, &pointer, sizeof(pointer));
  EXPECT_EQ(12u, output_size);
  EXPECT_EQ(expected, output);
}

TEST(KernelArgumentsTest, InitializesPaddingThroughSixteenByteExtent) {
  const hrx_executable_parameter_t parameter = {
      .size = sizeof(uint64_t),
      .native_offset = 8,
      .type = HRX_EXECUTABLE_PARAMETER_TYPE_CONSTANT,
      .flags = HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET,
  };
  const hrx_executable_export_info_t export_info = MakeExportInfo(
      &parameter, 1,
      HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE);
  const iree_hal_streaming_symbol_t symbol = MakeSymbol(&export_info, 16);
  const uint64_t value = UINT64_C(0x8899AABBCCDDEEFF);
  void* arguments[] = {const_cast<uint64_t*>(&value)};
  std::array<uint8_t, 16> output;
  output.fill(0xA5);
  iree_host_size_t output_size = 0;

  IREE_ASSERT_OK(iree_hal_streaming_pack_raw_argument_list(
      &symbol, arguments, output.data(), &output_size));

  std::array<uint8_t, 16> expected = {};
  memcpy(expected.data() + 8, &value, sizeof(value));
  EXPECT_EQ(16u, output_size);
  EXPECT_EQ(expected, output);
}

TEST(KernelArgumentsTest, ReportsNineByteNativeTailExtent) {
  const hrx_executable_parameter_t parameter = {
      .size = sizeof(uint8_t),
      .native_offset = 8,
      .type = HRX_EXECUTABLE_PARAMETER_TYPE_CONSTANT,
      .flags = HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET,
  };
  const hrx_executable_export_info_t export_info = MakeExportInfo(
      &parameter, 1,
      HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE);
  const iree_hal_streaming_symbol_t symbol = MakeSymbol(&export_info, 9);
  uint8_t value = 0x7B;
  void* arguments[] = {&value};
  std::array<uint8_t, 9> output = {};
  iree_host_size_t output_size = 0;

  IREE_ASSERT_OK(iree_hal_streaming_pack_raw_argument_list(
      &symbol, arguments, output.data(), &output_size));

  EXPECT_EQ(9u, output_size);
  EXPECT_EQ(value, output[8]);
}

TEST(KernelArgumentsTest, RequiresArgumentStorageButAcceptsZeroPointerValue) {
  const hrx_executable_parameter_t parameter = {
      .size = sizeof(uint64_t),
      .native_offset = 0,
      .type = HRX_EXECUTABLE_PARAMETER_TYPE_BINDING,
      .flags = HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET,
  };
  const hrx_executable_export_info_t export_info = MakeExportInfo(
      &parameter, 1,
      HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE);
  const iree_hal_streaming_symbol_t symbol = MakeSymbol(&export_info, 8);
  uint64_t null_pointer = 0;
  void* valid_arguments[] = {&null_pointer};
  void* missing_arguments[] = {nullptr};
  std::array<uint8_t, 8> output;
  iree_host_size_t output_size = 0;

  IREE_ASSERT_OK(iree_hal_streaming_pack_raw_argument_list(
      &symbol, valid_arguments, output.data(), &output_size));
  const std::array<uint8_t, 8> zero_bytes = {};
  EXPECT_EQ(zero_bytes, output);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_streaming_pack_raw_argument_list(&symbol, missing_arguments,
                                                output.data(), &output_size));
}

TEST(KernelArgumentsTest, PrepackedValidationKeepsCallerDeclaredExtent) {
  const hrx_executable_parameter_t parameter = {
      .size = sizeof(uint32_t),
      .native_offset = 8,
      .type = HRX_EXECUTABLE_PARAMETER_TYPE_CONSTANT,
      .flags = HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET,
  };
  const hrx_executable_export_info_t export_info = MakeExportInfo(
      &parameter, 1,
      HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE);
  const iree_hal_streaming_symbol_t symbol = MakeSymbol(&export_info, 12);
  std::array<uint8_t, 16> bytes = {};
  iree_hal_streaming_dispatch_params_t params = {
      .buffer = bytes.data(),
      .buffer_size = bytes.size(),
      .flags = IREE_HAL_STREAMING_DISPATCH_FLAG_PRE_PACKED,
  };

  IREE_EXPECT_OK(
      iree_hal_streaming_validate_prepacked_kernel_arguments(&symbol, &params));
  params.buffer_size = 11;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_streaming_validate_prepacked_kernel_arguments(&symbol, &params));

  const hrx_executable_export_info_t opaque_info =
      MakeExportInfo(nullptr, 1, HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NONE);
  iree_hal_streaming_symbol_t opaque_symbol = MakeSymbol(&opaque_info, 0);
  params.buffer_size = 1;
  IREE_EXPECT_OK(iree_hal_streaming_validate_prepacked_kernel_arguments(
      &opaque_symbol, &params));
  params.buffer_size = SIZE_MAX;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_streaming_validate_prepacked_kernel_arguments(
                            &opaque_symbol, &params));
}

TEST(KernelArgumentsTest, UnpacksDenseLayoutInSourceOrder) {
  const std::array<hrx_executable_parameter_t, 3> parameters = {{
      {
          .size = sizeof(uint32_t),
          .dense_offset = 8,
          .type = HRX_EXECUTABLE_PARAMETER_TYPE_CONSTANT,
      },
      {
          .size = sizeof(uint64_t),
          .dense_offset = 0,
          .type = HRX_EXECUTABLE_PARAMETER_TYPE_BINDING,
      },
      {
          .size = sizeof(uint64_t),
          .dense_offset = 0,
          .type = HRX_EXECUTABLE_PARAMETER_TYPE_BUFFER_POINTER,
      },
  }};
  const hrx_executable_export_info_t export_info =
      MakeExportInfo(parameters.data(), parameters.size(),
                     HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NONE,
                     /*constant_byte_length=*/12, /*binding_count=*/1);
  const iree_hal_streaming_symbol_t symbol = MakeSymbol(&export_info, 0);
  const uint32_t scalar = 0x11223344u;
  const uint64_t null_pointer = 0;
  const uint64_t opaque_pointer = UINT64_C(0x0102030405060708);
  std::array<uint8_t, 20> packed = {};
  memcpy(packed.data(), &scalar, sizeof(scalar));
  memcpy(packed.data() + 4, &null_pointer, sizeof(null_pointer));
  memcpy(packed.data() + 12, &opaque_pointer, sizeof(opaque_pointer));
  std::array<uint8_t, 12> constants = {};
  hrx_buffer_ref_t binding = {
      .offset = 99,
      .length = 99,
  };
  iree_hal_streaming_context_t context = {};

  IREE_ASSERT_OK(iree_hal_streaming_unpack_parameters(
      &context, &symbol, packed.data(), /*binding_count=*/1, constants.data(),
      &binding));

  std::array<uint8_t, 12> expected_constants = {};
  memcpy(expected_constants.data(), &opaque_pointer, sizeof(opaque_pointer));
  memcpy(expected_constants.data() + 8, &scalar, sizeof(scalar));
  EXPECT_EQ(expected_constants, constants);
  EXPECT_EQ(nullptr, binding.buffer);
  EXPECT_EQ(0u, binding.offset);
  EXPECT_EQ(0u, binding.length);
}

}  // namespace
