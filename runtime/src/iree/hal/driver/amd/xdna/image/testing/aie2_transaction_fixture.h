// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_XDNA_IMAGE_TESTING_AIE2_TRANSACTION_FIXTURE_H_
#define IREE_HAL_DRIVER_AMD_XDNA_IMAGE_TESTING_AIE2_TRANSACTION_FIXTURE_H_

#include <cstdint>
#include <vector>

#include "iree/hal/driver/amd/xdna/image/target.h"

namespace iree::hal::amd::xdna::testing {

// Returns the Phoenix AIE2 image target for an admitted partition width.
iree_hal_amd_xdna_image_target_t MakeAie2ImageTarget(uint16_t column_count = 4);

// Builds a single-command AIE2 transaction product containing NOOPs. The
// default 12 NOOPs match the Phoenix transaction 0.1 oracle fixture.
std::vector<uint8_t> BuildAie2NoOpTransactionProduct(
    uint16_t column_count = 4, uint8_t header_column_count = 5,
    uint32_t noop_count = 12);

// Builds an AIE2 transaction product whose establishing invocation is one
// chain of |command_count| NOOP transactions (1..32).
std::vector<uint8_t> BuildAie2ChainTransactionProduct(
    uint32_t command_count, uint16_t column_count = 4);

// Builds the Phoenix shim-DMA MM2S->S2MM loopback fixture with two bindings
// (binding 0 destination, binding 1 source) and dynamic 48-bit fixups for the
// two buffer-descriptor address fields. The transaction copies 64 bytes at
// buffer offset 128.
std::vector<uint8_t> BuildAie2DmaLoopbackTransactionProduct(
    uint16_t column_count = 4, uint8_t header_column_count = 5);

// Builds a chain of |command_count| shim-DMA loopback transactions (1..32)
// sharing the same two bindings, with per-command dynamic 48-bit fixups for
// both descriptor address fields.
std::vector<uint8_t> BuildAie2DmaLoopbackChainTransactionProduct(
    uint32_t command_count, uint16_t column_count = 4,
    uint8_t header_column_count = 5);

}  // namespace iree::hal::amd::xdna::testing

#endif  // IREE_HAL_DRIVER_AMD_XDNA_IMAGE_TESTING_AIE2_TRANSACTION_FIXTURE_H_
