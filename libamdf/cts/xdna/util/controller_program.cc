// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/cts/xdna/util/controller_program.h"

#include <cstddef>

namespace {

void WriteU32(std::vector<uint8_t>& bytes, size_t offset, uint32_t value) {
  for (uint32_t i = 0; i < 4; ++i) {
    bytes[offset + i] = static_cast<uint8_t>(value >> (i * 8));
  }
}

// Page header, START_JOB, body, END_JOB, EOF, then optional aligned data.
// START_JOB counts itself and END_JOB. Page length includes all used data.
std::vector<uint8_t> MakePage(uint32_t body_size, uint32_t used_size) {
  std::vector<uint8_t> bytes(8192);
  bytes[0] = bytes[1] = 0xff;
  WriteU32(bytes, 8, used_size);
  WriteU32(bytes, 20, 12 + body_size);
  bytes[24 + body_size] = 7;
  bytes[28 + body_size] = 0xff;
  return bytes;
}

}  // namespace

std::vector<uint8_t> MakeNoOpController() { return MakePage(0, 32); }

std::vector<uint8_t> MakeControllerSample(uint32_t id, uint32_t value) {
  // Establish and sample a word in the first compute tile's local SRAM.
  constexpr uint32_t kAddress = 0x00601000;
  auto bytes = MakePage(24, 56);
  WriteU32(bytes, 24, 0x05);  // WRITE_32.
  WriteU32(bytes, 28, kAddress);
  WriteU32(bytes, 32, value);
  WriteU32(bytes, 36, 0x1e);  // SAVE_REGISTER.
  WriteU32(bytes, 40, kAddress);
  WriteU32(bytes, 44, id);
  return bytes;
}

std::vector<uint8_t> MakeControllerWrites(
    std::span<const uint64_t> destinations, uint32_t first_tag) {
  const auto count = static_cast<uint32_t>(destinations.size());
  const uint32_t body_size = count * 4;
  const uint32_t data_start = (32 + body_size + 15) & ~15u;
  constexpr uint32_t kStride = 16 + kControllerWriteWords * 4;
  auto bytes = MakePage(body_size, data_start + count * kStride);
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t offset = data_start + i * kStride;
    // UC_DMA_WRITE_DES_SYNC addresses the descriptor relative to the end
    // of the page header. Each transfer has a single, final UC_DMA_BD.
    WriteU32(bytes, 24 + 4 * i, 0x09 | ((offset - 16) << 16));
    WriteU32(bytes, offset, kControllerWriteWords | (1u << 17) | (1u << 18));
    WriteU32(bytes, offset + 4, 16);  // Payload relative to the descriptor.
    WriteU32(bytes, offset + 8, static_cast<uint32_t>(destinations[i]));
    WriteU32(bytes, offset + 12, static_cast<uint32_t>(destinations[i] >> 32));
    for (uint32_t word = 0; word < kControllerWriteWords; ++word) {
      WriteU32(bytes, offset + 16 + 4 * word,
               ControllerPayloadWord(first_tag + i, word));
    }
  }
  return bytes;
}
