// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_CTS_XDNA_RECIPES_ARITHMETIC_FIXTURE_H_
#define AMDF_CTS_XDNA_RECIPES_ARITHMETIC_FIXTURE_H_

#include <array>
#include <span>
#include <vector>

#include "libamdf/cts/xdna/programs/mul_i32.h"
#include "libamdf/cts/xdna/util/controller_program.h"
#include "libamdf/cts/xdna/util/executable.h"
#include "libamdf/cts/xdna/util/execution.h"
#include "libamdf/cts/xdna/xdna_device_fixture.h"

// The arithmetic recipes use three 64-byte bindings on either instruction
// format. The caller owns placement, payload publication and retirement.
class XdnaArithmeticFixture : public XdnaDeviceFixture {
 protected:
  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(XdnaDeviceFixture::SetUp());
    amdf_xdna_endpoint_info_t endpoint = {
        .type = AMDF_STRUCTURE_TYPE_XDNA_ENDPOINT_INFO,
        .structure_size = sizeof(endpoint),
    };
    ASSERT_EQ(xdna_api_->endpoint_query_info(endpoint_, &endpoint),
              AMDF_STATUS_OK);
    RecordProperty("amdf_xdna_target", endpoint.target_id);
    ASSERT_EQ(xdna_api_->device_query_info(device_, &device_info_),
              AMDF_STATUS_OK);
    ASSERT_TRUE(FindXdnaKernelQueueFamily(api_, endpoint_, &family_ordinal_));
    memory_access_.requirements.address_kinds = UINT64_C(1)
                                                << AMDF_MEMORY_ADDRESS_XDNA_DMA;
    ASSERT_NO_FATAL_FAILURE(SelectProgram(endpoint));
  }

  // Marker recipes select a transaction containing their longer recurrence.
  virtual void SelectProgram(const amdf_xdna_endpoint_info_t& endpoint) {
    const auto& format = device_info_.instruction.format;
    if (format.format == AMDF_XDNA_BINARY_FORMAT_CONTROLLER) {
      ASSERT_EQ(format.version, AMDF_XDNA_CONTROLLER_FORMAT_VERSION_1);
      ASSERT_EQ(endpoint.architecture, AMDF_XDNA_ARCHITECTURE_AIE4);
      return;
    }
    ASSERT_NO_FATAL_FAILURE(SelectTransaction(
        endpoint,
        {amdf_cts_xdna_mul_i32_create(), amdf_cts_xdna_mul_i32_size()}));
  }

  void SelectTransaction(const amdf_xdna_endpoint_info_t& endpoint,
                         std::span<const iree_file_toc_t> images) {
    constexpr std::array<amdf_memory_access_t, 3> accesses = {
        AMDF_MEMORY_ACCESS_READ, AMDF_MEMORY_ACCESS_READ,
        AMDF_MEMORY_ACCESS_WRITE};
    ::testing::Message diagnostics;
    for (const auto& image : images) {
      auto admitted = executable_.Initialize(
          {reinterpret_cast<const uint8_t*>(image.data), image.size}, endpoint,
          device_info_, 1, accesses);
      if (admitted) {
        return;
      }
      diagnostics << "\n" << image.name << ": " << admitted.message();
    }
    FAIL() << "no compatible program for " << endpoint.target_id
           << diagnostics.GetString();
  }

  void PrepareExecution(XdnaExecution* execution, uint32_t column_count,
                        std::span<const uint64_t, 3> addresses) {
    if (device_info_.instruction.format.format ==
        AMDF_XDNA_BINARY_FORMAT_CONTROLLER) {
      for (uint64_t address : addresses) {
        ASSERT_EQ(address % 4, 0u);
        ASSERT_LE(address, (UINT64_C(1) << 57) - 64);
      }
      const auto program = MakeControllerMultiply(addresses);
      ASSERT_NO_FATAL_FAILURE(execution->Prepare(
          api_, xdna_api_, device_, family_ordinal_, column_count, program,
          device_info_.instruction.address_alignment));
      return;
    }
    std::vector<uint8_t> storage(executable_.allocation_byte_length());
    executable_.Load(storage);
    ASSERT_TRUE(executable_.Bind(storage, addresses));
    ASSERT_NO_FATAL_FAILURE(
        execution->Prepare(api_, xdna_api_, device_, family_ordinal_,
                           column_count, executable_.ResolveInvocation(storage),
                           executable_.allocation_alignment()));
  }

  // Live instruction and placement limits for all contexts in this case.
  amdf_xdna_device_info_t device_info_ = {
      .type = AMDF_STRUCTURE_TYPE_XDNA_DEVICE_INFO,
      .structure_size = sizeof(device_info_),
  };
  // Kernel-published queue family in the borrowed device.
  uint32_t family_ordinal_ = UINT32_MAX;
  // Immutable Loom fixture used for transaction programs.
  XdnaExecutable executable_;
};

#endif  // AMDF_CTS_XDNA_RECIPES_ARITHMETIC_FIXTURE_H_
