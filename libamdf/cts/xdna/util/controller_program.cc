// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/cts/xdna/util/controller_program.h"

#include <array>
#include <cassert>
#include <initializer_list>
#include <utility>

namespace {

// Single AIEBU page. Instructions grow from START_JOB and aligned descriptors
// and their inline payloads grow from the end. A reference can then be emitted
// without a fixup, even when later instructions use different-sized payloads.
class ControllerJob {
 public:
  void Emit(std::initializer_list<uint32_t> words) {
    assert(body_end_ + words.size() * 4 <= data_begin_ &&
           data_begin_ <= kPageSize);
    for (uint32_t word : words) {
      WriteU32(body_end_, word);
      body_end_ += 4;
    }
  }

  void Transfer(uint64_t destination, std::span<const uint32_t> payload,
                bool external = false) {
    const uint32_t count = static_cast<uint32_t>(payload.size());
    data_begin_ = (data_begin_ - 16 - count * 4) & ~15u;
    // UC_DMA_WRITE_DES_SYNC references a single UC_DMA_BD relative to the
    // end of the 16-byte page header. Its payload is relative to the BD.
    Emit({0x09 | ((data_begin_ - 16) << 16)});
    WriteU32(data_begin_, count | (uint32_t(external) << 17) | (1u << 18));
    WriteU32(data_begin_ + 4, 16);
    WriteU32(data_begin_ + 8, static_cast<uint32_t>(destination));
    WriteU32(data_begin_ + 12, static_cast<uint32_t>(destination >> 32));
    for (uint32_t i = 0; i < count; ++i) {
      WriteU32(data_begin_ + 16 + 4 * i, payload[i]);
    }
  }

  std::vector<uint8_t> Finish() {
    Emit({7, 0xff});  // END_JOB and EOF.
    WriteU32(0, 0xffff);
    WriteU32(8, data_begin_ == kPageSize ? body_end_ : kPageSize);
    // START_JOB counts itself and END_JOB, excluding the header and EOF.
    WriteU32(20, body_end_ - 20);
    return std::move(bytes_);
  }

 private:
  void WriteU32(uint32_t offset, uint32_t value) {
    for (uint32_t i = 0; i < 4; ++i) {
      bytes_[offset + i] = static_cast<uint8_t>(value >> (i * 8));
    }
  }

  static constexpr uint32_t kPageSize = 8192;
  // Fresh zero-filled page, including unused header fields and padding.
  std::vector<uint8_t> bytes_ = std::vector<uint8_t>(kPageSize);
  // Byte after the page header, START_JOB and emitted instructions.
  uint32_t body_end_ = 24;
  // First byte of the immutable descriptors and data.
  uint32_t data_begin_ = kPageSize;
};

// Linked tile .text at PC zero. The source and regeneration procedure are in
// libamdf/cts/xdna/programs/README.md. Both AIE4 integer targets use this code.
constexpr uint32_t kMultiplyTile[] = {
    0x0a00007f, 0x03000001, 0x00004014, 0x97c1d2eb, 0x037a7e01, 0x00000000,
    0x00000000, 0x00000000, 0x0a00007f, 0x03000001, 0x00005010, 0x97c1d2eb,
    0x02102a01, 0x00000000, 0x00000000, 0x00000000, 0x0e975809, 0xa8065f00,
    0xfff09001, 0x0000aa21, 0x1101a2bc, 0x300001f8, 0xdc7fff08, 0x00f80410,
    0xff08b100, 0x4011fa7f, 0x4099fa3c, 0x000c000c, 0x000000f4, 0xfffe1264,
    0x108052bc, 0x31087abc, 0x98deffe0, 0xa2bc4111, 0xca7c1101, 0xfa3c1047,
    0xfa3c4091, 0x000c4019, 0x000c000c, 0x108052bc, 0x0a00007f, 0x97580001,
    0x210c79f0, 0x97c1d2eb, 0x037a7e01, 0x00000000, 0x00000000, 0x00000000,
    0x0a00007f, 0x03000001, 0x00000018, 0x97d04466, 0x037a7e01, 0x00000000,
    0x00000000, 0x00000000, 0x000c000c, 0x007f000c, 0x00010a00, 0xf9f09758,
    0xd2eb17bf, 0x7e0197c1, 0x0000037a, 0x00000000, 0x00000000, 0x000c0000,
    0x000c000c, 0x000c000c, 0xfabc000c, 0x000c07bf, 0x000c000c, 0x000c000c,
};

}  // namespace

std::vector<uint8_t> MakeNoOpController() { return ControllerJob().Finish(); }

std::vector<uint8_t> MakeControllerSample(uint32_t id, uint32_t value) {
  constexpr uint32_t kAddress = 0x00601000;
  ControllerJob job;
  job.Emit({0x05, kAddress, value});  // WRITE_32.
  job.Emit({0x1e, kAddress, id});     // SAVE_REGISTER.
  return job.Finish();
}

std::vector<uint8_t> MakeControllerWrite(uint64_t destination, uint32_t tag) {
  ControllerJob job;
  std::array<uint32_t, kControllerWriteWords> payload;
  for (uint32_t i = 0; i < payload.size(); ++i) {
    payload[i] = ControllerPayloadWord(tag, i);
  }
  job.Transfer(destination, payload, /*external=*/true);
  return job.Finish();
}

std::vector<uint8_t> MakeControllerMultiply(
    std::span<const uint64_t, 3> addresses) {
  // One shim, memory switch and compute tile in the first logical column.
  constexpr uint32_t kMemory = 0x100000;
  constexpr uint32_t kTile = 0x600000;
  constexpr uint32_t kCore = kTile + 0xA3000;
  constexpr uint32_t kShimReceive = 0x18540;
  constexpr uint32_t kShimSend = 0x18550;
  constexpr uint32_t kTileReceive = kTile + 0xACE00;
  constexpr uint32_t kTileSend = kTile + 0xACE10;

  ControllerJob job;
  auto write = [&](uint32_t address, uint32_t value) {
    job.Emit({0x05, address, value});
  };
  auto reset = [&]() {
    job.Emit({0x03, kCore, 3, 2});  // MASK_WRITE_32: disable and reset.
    job.Emit({0x03, kCore, 2, 0});  // Release reset, leaving the core off.
  };
  auto route = [&](uint32_t source, uint32_t destination, uint32_t source_id) {
    write(destination, 0x80000000u | source_id);
    write(source, 0x80000000u);
  };
  auto drain = [&](uint32_t status) {
    // MASK_POLL_32: no queued tasks, running transfer or active stalls.
    job.Emit({0x14, status, 0x01F8003C, 0});
  };

  reset();
  // MM2S0 -> north -> north -> S2MM0, with the reverse circuit for output.
  // The memory tile forwards both streams without an SRAM transfer.
  route(0x8040, 0x8020, 0);
  route(kMemory + 0x2005C, kMemory + 0x20020, 14);
  route(kTile + 0xB4114, kTile + 0xB4008, 5);
  route(kTile + 0xB4104, kTile + 0xB4018, 1);
  route(kMemory + 0x2006C, kMemory + 0x20014, 22);
  route(0x8064, 0x8000, 18);
  for (uint32_t control : {kShimReceive, kShimSend, kTileReceive, kTileSend}) {
    write(control, 0);
  }

  job.Transfer(kTile + 0x80000, kMultiplyTile);
  for (uint32_t i = 0; i < addresses.size(); ++i) {
    // The shim BD stores the high address bits first. The tile BD addresses
    // local SRAM in words. A task at either end transfers sixteen words.
    std::array<uint32_t, 9> shim = {static_cast<uint32_t>(addresses[i] >> 32),
                                    static_cast<uint32_t>(addresses[i]), 16,
                                    3u << 24};
    const uint32_t local_byte_offset = 0x1000 + i * 0x100;
    std::array<uint32_t, 6> tile = {(local_byte_offset / 4) << 16 | 16};
    job.Transfer(0x18000 + i * 0x30, shim);
    job.Transfer(kTile + 0xAC000 + i * 0x20, tile);
  }

  // Arm the receivers first. A sender can finish while its last words are
  // still in the switch. Join both sides before changing ownership.
  write(kTileReceive + 4, 0);
  write(kTileReceive + 4, 1);
  write(kShimSend + 4, 0);
  write(kShimSend + 4, 1);
  drain(kTile + 0xACF00);
  drain(0x18580);
  job.Emit({0x03, kCore, 1, 1});                    // Enable.
  job.Emit({0x14, kCore + 4, 1u << 20, 1u << 20});  // DONE.
  write(kShimReceive + 4, 2);
  write(kTileSend + 4, 2);
  drain(0x18570);
  drain(kTile + 0xACF10);
  reset();
  return job.Finish();
}
