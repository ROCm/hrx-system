// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Focused Phoenix (NPU1/AIE2) transaction-format 0.1 oracle.
//
// This test intentionally hand-builds raw AIE transaction bytes instead of
// consuming any compiler product. It proves that the public libamdf context,
// kernel-queue, submission, register-operation, and completion paths carry a
// generation-3 transaction to the firmware interpreter and observe retirement.
// It skips cleanly on devices that are not Phoenix/AIE2.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "amdf/amdf.h"
#include "amdf/xdna.h"
#include "gtest/gtest.h"
#include "libamdf/cts/xdna/util/execution.h"
#include "util/mapped_memory.h"
#include "util/wait.h"
#include "xdna_device_fixture.h"

namespace {

// Transaction 0.1 header (four little-endian 32-bit words):
//   byte 0: major version = 0
//   byte 1: minor version = 1
//   byte 2: device generation = 3 (Phoenix/AIE2)
//   byte 3: row count (6 on Phoenix)
//   byte 4: column count (5 raw firmware metadata columns on Phoenix)
//   byte 5: memory row count (1 on Phoenix)
//   bytes 6..7: reserved = 0
//   offset 8: operation count (u32)
//   offset 12: total transaction byte length (u32, includes this header)
constexpr uint32_t kTransactionHeaderBytes = 16;
constexpr uint8_t kPhoenixGeneration = 3;
constexpr uint8_t kPhoenixRows = 6;
constexpr uint8_t kPhoenixColumns = 5;
constexpr uint8_t kPhoenixMemoryRows = 1;
constexpr char kPhoenixTargetPrefix[] = "amd.xdna.phoenix.";

// Operation opcodes from the transaction 0.1 encoding.
constexpr uint8_t kNoOpOpcode = 5;
// AIE-RT register operations are 24 bytes for write and 32 bytes for poll:
//   write: opcode=0, reserved 3 bytes, address at +8 (u32), value at +16 (u32),
//          byte length 24 at +20 (u32)
//   poll:  opcode=4, reserved 3 bytes, address at +8 (u32), value at +16 (u32),
//          mask at +20 (u32), byte length 32 at +24 (u32), pad +28..31 = 0
constexpr uint8_t kWriteOpcode = 0;
constexpr uint8_t kMaskWriteOpcode = 3;
constexpr uint8_t kPollOpcode = 4;
constexpr uint8_t kBlockWriteOpcode = 1;
constexpr uint32_t kWriteOperationBytes = 24;
constexpr uint32_t kPollOperationBytes = 32;
constexpr uint32_t kNoOpOperationBytes = 4;

void WriteU32(std::vector<uint8_t>& bytes, size_t offset, uint32_t value) {
  for (uint32_t i = 0; i < 4; ++i) {
    bytes[offset + i] = static_cast<uint8_t>(value >> (i * 8));
  }
}

void BeginTransaction(std::vector<uint8_t>& bytes,
                      uint8_t column_count = kPhoenixColumns) {
  // Phoenix firmware metadata reports 5 physical columns x 6 rows, with one
  // memory row. See scratch/aie2/geometry.md for the 5-vs-4 reconciliation:
  // the transaction header carries raw array metadata; placement/compiler
  // models use 4 usable columns.
  bytes.assign(kTransactionHeaderBytes, 0);
  bytes[1] = 1;  // Transaction version 0.1.
  bytes[2] = kPhoenixGeneration;
  bytes[3] = kPhoenixRows;
  bytes[4] = column_count;
  bytes[5] = kPhoenixMemoryRows;
}

void FinishTransaction(std::vector<uint8_t>& bytes, uint32_t operation_count) {
  WriteU32(bytes, 8, operation_count);
  WriteU32(bytes, 12, static_cast<uint32_t>(bytes.size()));
}

void AppendNoOps(std::vector<uint8_t>& bytes, uint32_t count) {
  for (uint32_t i = 0; i < count; ++i) {
    const size_t offset = bytes.size();
    bytes.resize(offset + kNoOpOperationBytes, 0);
    bytes[offset] = kNoOpOpcode;
  }
}

void AppendWrite32(std::vector<uint8_t>& bytes, uint32_t address,
                   uint32_t value) {
  const size_t offset = bytes.size();
  bytes.resize(offset + kWriteOperationBytes, 0);
  bytes[offset] = kWriteOpcode;
  WriteU32(bytes, offset + 8, address);
  WriteU32(bytes, offset + 16, value);
  WriteU32(bytes, offset + 20, kWriteOperationBytes);
}

void AppendMaskedOperation(std::vector<uint8_t>& bytes, uint8_t opcode,
                           uint32_t address, uint32_t value, uint32_t mask) {
  const size_t offset = bytes.size();
  bytes.resize(offset + kPollOperationBytes, 0);
  bytes[offset] = opcode;
  WriteU32(bytes, offset + 8, address);
  WriteU32(bytes, offset + 16, value);
  WriteU32(bytes, offset + 20, mask);
  WriteU32(bytes, offset + 24, kPollOperationBytes);
}

void AppendMaskWrite32(std::vector<uint8_t>& bytes, uint32_t address,
                       uint32_t value, uint32_t mask) {
  AppendMaskedOperation(bytes, kMaskWriteOpcode, address, value, mask);
}

void AppendMaskPoll32(std::vector<uint8_t>& bytes, uint32_t address,
                      uint32_t value, uint32_t mask) {
  AppendMaskedOperation(bytes, kPollOpcode, address, value, mask);
}

// BLOCKWRITE (16-byte header + payload words) to a shim BD register bank.
// Header: byte0=opcode1, byte4=column, byte5=row, offset8=address u32,
// offset12=record byte length (16 + 4*word_count).
void AppendBlockWrite32(std::vector<uint8_t>& bytes, uint32_t column,
                        uint32_t row, uint32_t address, const uint32_t* words,
                        uint32_t word_count) {
  constexpr uint32_t kBlockHeaderBytes = 16;
  const uint32_t record_bytes = kBlockHeaderBytes + word_count * 4;
  const size_t offset = bytes.size();
  bytes.resize(offset + record_bytes, 0);
  bytes[offset] = kBlockWriteOpcode;
  bytes[offset + 4] = static_cast<uint8_t>(column);
  bytes[offset + 5] = static_cast<uint8_t>(row);
  WriteU32(bytes, offset + 8, address);
  WriteU32(bytes, offset + 12, record_bytes);
  for (uint32_t i = 0; i < word_count; ++i) {
    WriteU32(bytes, offset + kBlockHeaderBytes + i * 4, words[i]);
  }
}

// Builds an 8-word AIE2 shim DMA buffer descriptor. Field layout follows
// MLIR-AIE AIE2TargetModel::getDmaBdLayout(ShimNOCTile) and AIE-RT
// AieMlShimDmaProp (aie-regdb xaiemlgbl_params.h):
//   word0 bits[0:31]   buffer_length in 32-bit words (LenActualOffset=0)
//   word1 bits[2:31]   BASE_ADDRESS_LOW (address bits [2:31])
//   word2 bits[0:15]   BASE_ADDRESS_HIGH (address bits [32:47])
//   word3              D0 wrap/step (zero for contiguous transfer)
//   word4 bits[30:31]  burst length encoding (2 = 256 bytes on AIE2)
//   word5 bits[24:27]  axcache (2), bits[0:19] D2 step (zero)
//   word6              iteration current/wrap/step (zero for one task)
//   word7 bit25        valid BD (no next BD and no lock acquire/release)
void AppendShimBdWrite(std::vector<uint8_t>& bytes, uint32_t column,
                       uint32_t bd_id, uint64_t dma_address,
                       uint32_t byte_length) {
  constexpr uint32_t kShimBdBase = 0x0001D000;
  constexpr uint32_t kShimBdStride = 0x20;
  constexpr uint32_t kShimBurst256 = 2u << 30;
  constexpr uint32_t kShimAxCache = 2u << 24;
  constexpr uint32_t kShimValidBd = 1u << 25;
  const uint32_t words[8] = {
      byte_length / 4,
      static_cast<uint32_t>(dma_address),
      static_cast<uint32_t>(dma_address >> 32) & 0xFFFFu,
      0,
      kShimBurst256,
      kShimAxCache,
      0,
      kShimValidBd,
  };
  AppendBlockWrite32(bytes, column, /*row=*/0,
                     (column << 25) + kShimBdBase + bd_id * kShimBdStride,
                     words, 8);
}

class PhoenixTransactionTest : public XdnaDeviceFixture {
 protected:
  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(XdnaDeviceFixture::SetUp());
    amdf_xdna_endpoint_info_t endpoint_info = {
        .type = AMDF_STRUCTURE_TYPE_XDNA_ENDPOINT_INFO,
        .structure_size = sizeof(endpoint_info),
    };
    ASSERT_EQ(xdna_api_->endpoint_query_info(endpoint_, &endpoint_info),
              AMDF_STATUS_OK);
    if (endpoint_info.architecture != AMDF_XDNA_ARCHITECTURE_AIE2 ||
        std::strncmp(endpoint_info.target_id, kPhoenixTargetPrefix,
                     sizeof(kPhoenixTargetPrefix) - 1) != 0) {
      GTEST_SKIP() << "requires a Phoenix/AIE2 XDNA endpoint, got "
                   << endpoint_info.target_id;
    }
    ASSERT_EQ(xdna_api_->device_query_info(device_, &device_info_),
              AMDF_STATUS_OK);
    ASSERT_EQ(device_info_.instruction.format.format,
              AMDF_XDNA_BINARY_FORMAT_TRANSACTION);
    ASSERT_EQ(device_info_.instruction.format.version,
              AMDF_XDNA_TRANSACTION_FORMAT_VERSION_0_1);
    ASSERT_GT(device_info_.instruction.address_alignment, 0u);
    ASSERT_GT(device_info_.instruction.byte_length_granularity, 0u);
    ASSERT_GT(device_info_.array.row_count, 0u);
    ASSERT_GT(device_info_.array.column_count, 0u);
    ASSERT_GT(device_info_.context.minimum_column_count, 0u);
    ASSERT_LE(device_info_.context.minimum_column_count,
              device_info_.context.maximum_column_count);
  }

  void TearDown() override {
    if (prepared_) {
      EXPECT_TRUE(execution_.Release(api_, xdna_api_));
      prepared_ = false;
    }
    if (ddr_source_.memory != nullptr) {
      EXPECT_TRUE(ddr_source_.Release(api_));
    }
    if (ddr_dest_.memory != nullptr) {
      EXPECT_TRUE(ddr_dest_.Release(api_));
    }
  }

  void CreateDdrBuffer(CtsMappedMemory* out, uint64_t byte_length) {
    const uint32_t profile = FindMemoryProfileOrdinal(
        AMDF_MEMORY_PROFILE_ROLE_CREATE | AMDF_MEMORY_PROFILE_ROLE_HOST_MAP,
        AMDF_MEMORY_FLAG_HOST_VISIBLE);
    amdf_memory_create_info_t create = {
        .type = AMDF_STRUCTURE_TYPE_MEMORY_CREATE_INFO,
        .structure_size = sizeof(create),
        .memory_profile_ordinal = profile,
        .access_count = 1,
        .required_flags = AMDF_MEMORY_FLAG_HOST_VISIBLE,
        .byte_length = byte_length,
        .accesses = &memory_access_,
    };
    ASSERT_NO_FATAL_FAILURE(out->Create(api_, system_scope_, create));
  }

  void Prepare(const std::vector<uint8_t>& bytes) {
    uint32_t family = 0;
    ASSERT_TRUE(FindXdnaKernelQueueFamily(api_, endpoint_, &family));
    execution_.Prepare(api_, xdna_api_, device_, family,
                       device_info_.context.minimum_column_count, bytes,
                       device_info_.instruction.address_alignment);
    prepared_ = true;
    // Publish the hand-authored instruction bytes to the device.
    ASSERT_EQ(api_->host_mapping_cache_control(execution_.instructions.mapping,
                                               AMDF_HOST_CACHE_OPERATION_FLUSH,
                                               execution_.command.byte_offset,
                                               execution_.command.byte_length),
              AMDF_STATUS_OK);
  }

  amdf_status_t Submit(const amdf_xdna_kernel_command_t& command,
                       uint64_t* out_submission) {
    amdf_xdna_kernel_queue_submission_info_t submit = {
        .type = AMDF_STRUCTURE_TYPE_XDNA_KERNEL_QUEUE_SUBMISSION_INFO,
        .structure_size = sizeof(submit),
        .command_count = 1,
        .commands = &command,
    };
    return xdna_api_->kernel_queue_submit(execution_.queue, &submit,
                                          out_submission);
  }

  void SubmitAndWait() {
    uint64_t submission = 0;
    ASSERT_EQ(Submit(execution_.command, &submission), AMDF_STATUS_OK);
    ASSERT_NE(submission, 0u);
    ASSERT_EQ(api_->kernel_queue_wait(execution_.queue, submission,
                                      amdf::cts::kWaitTimeoutNs,
                                      amdf::cts::kWaitPollIntervalNs),
              AMDF_STATUS_OK);
    amdf_kernel_queue_status_t status = {
        .type = AMDF_STRUCTURE_TYPE_KERNEL_QUEUE_STATUS,
        .structure_size = sizeof(status),
    };
    ASSERT_EQ(api_->kernel_queue_query_status(execution_.queue, &status),
              AMDF_STATUS_OK);
    EXPECT_GE(status.retired_submission, submission);
    EXPECT_EQ(status.terminal_status, AMDF_STATUS_OK);
  }

  amdf_xdna_device_info_t device_info_ = {
      .type = AMDF_STRUCTURE_TYPE_XDNA_DEVICE_INFO,
      .structure_size = sizeof(device_info_),
  };
  XdnaExecution execution_;
  bool prepared_ = false;
  CtsMappedMemory ddr_source_;
  CtsMappedMemory ddr_dest_;
};

TEST_F(PhoenixTransactionTest, SubmitsNoOpTransactionAndCompletes) {
  std::vector<uint8_t> bytes;
  BeginTransaction(bytes);
  AppendNoOps(bytes, 12);
  FinishTransaction(bytes, 12);
  ASSERT_EQ(bytes.size(), 64u);
  ASSERT_EQ(bytes[1], 1u);
  ASSERT_EQ(bytes[2], kPhoenixGeneration);
  ASSERT_EQ(bytes[3], kPhoenixRows);
  ASSERT_EQ(bytes[4], kPhoenixColumns);
  ASSERT_EQ(bytes[5], kPhoenixMemoryRows);

  ASSERT_NO_FATAL_FAILURE(Prepare(bytes));
  // Verify the exact instruction bytes are published unchanged.
  ASSERT_GE(execution_.instructions.bytes().size(),
            execution_.command.byte_offset + bytes.size());
  EXPECT_EQ(std::memcmp(execution_.instructions.bytes().data() +
                            execution_.command.byte_offset,
                        bytes.data(), bytes.size()),
            0);
  ASSERT_NO_FATAL_FAILURE(SubmitAndWait());
  ASSERT_TRUE(execution_.Release(api_, xdna_api_));
  prepared_ = false;
}

TEST_F(PhoenixTransactionTest, ExecutesRegisterWritePollAndCompletes) {
  // Apply register operations to one memory-tile region (row 1) and one core
  // region (row 2) using tile-local offsets at physical column 0 in the full
  // array transaction layout, matching the established kernel_queue oracle.
  const uint32_t memtile_address = (1u << 20) + 0x1000;
  const uint32_t memtile_value = 0x5a17c0deu;
  const uint32_t core_address = (2u << 20) + 0x2000;
  const uint32_t core_value = 0xc0de1502u;

  std::vector<uint8_t> bytes;
  BeginTransaction(bytes);
  AppendNoOps(bytes, 1);
  AppendWrite32(bytes, memtile_address, memtile_value);
  AppendMaskPoll32(bytes, memtile_address, memtile_value, 0xffffffffu);
  AppendWrite32(bytes, core_address, core_value);
  AppendMaskPoll32(bytes, core_address, core_value, 0xffffffffu);
  FinishTransaction(bytes, 5);
  ASSERT_EQ(bytes.size(), kTransactionHeaderBytes + kNoOpOperationBytes +
                              kWriteOperationBytes + kPollOperationBytes +
                              kWriteOperationBytes + kPollOperationBytes);
  ASSERT_EQ(bytes[8], 5u);
  ASSERT_EQ(bytes[12], bytes.size());

  ASSERT_NO_FATAL_FAILURE(Prepare(bytes));
  ASSERT_NO_FATAL_FAILURE(SubmitAndWait());
  ASSERT_TRUE(execution_.Release(api_, xdna_api_));
  prepared_ = false;
}

TEST_F(PhoenixTransactionTest, ExecutesRegisterWritePollWithFourColumnHeader) {
  const uint32_t address = (1u << 20) + 0x1000;
  const uint32_t value = 0x15020004u;
  std::vector<uint8_t> bytes;
  BeginTransaction(bytes, /*column_count=*/4);
  AppendWrite32(bytes, address, value);
  AppendMaskPoll32(bytes, address, value, 0xffffffffu);
  FinishTransaction(bytes, 2);
  ASSERT_EQ(bytes[4], 4u);
  ASSERT_NO_FATAL_FAILURE(Prepare(bytes));
  ASSERT_NO_FATAL_FAILURE(SubmitAndWait());
  ASSERT_TRUE(execution_.Release(api_, xdna_api_));
  prepared_ = false;
}

TEST_F(PhoenixTransactionTest, ExecutesMinimalAie2CoreWorkerAndObservesStore) {
  // Physical column 1, core row 2 (tile address (col<<25)|(row<<20)).
  // Column 0 is reserved for the Phoenix ShimPL and is never used here.
  constexpr uint32_t kColumn = 1;
  constexpr uint32_t kRow = 2;
  constexpr uint32_t kCoreTile = (kColumn << 25) | (kRow << 20);
  constexpr uint32_t kProgramMemory = 0x00020000;
  constexpr uint32_t kCoreControl = 0x00032000;
  constexpr uint32_t kCoreStatus = 0x00032004;
  constexpr uint32_t kCoreControlReset = 1u << 1;
  constexpr uint32_t kCoreControlEnable = 1u << 0;
  constexpr uint32_t kCoreStatusDone = 1u << 20;
  // The core CPU reaches its own 64 KiB data memory through the AIE2 "self"
  // load window at 0x70000 (MLIR-AIE AIE2TargetModel::getMemInternalBaseAddress
  // / getMemEastBaseAddress; npu1.py local_load_base). The host transaction
  // reaches the same bytes at tile-relative offset 0x100.
  constexpr uint32_t kDataMemoryOffset = 0x100;
  constexpr uint32_t kSentinel = 0xa5a5a5a5u;
  constexpr uint32_t kWorkerValue = 0x1502c0deu;

  // Hand-authored linked AIE2 .text at PC zero, derived from the pinned
  // LLVM-AIE a4c2bbf4fdaff89a184e392cc5132ce492a3235c TableGen encodings:
  //   0x0000: movxm r0, #0x1502c0de        6 bytes  55 bc 01 c0 02 15
  //   0x0006: movxm p0, #0x70100           6 bytes  55 00 62 00 07 00
  //   0x000c: st r0, [p0, #0]              4 bytes  19 80 02 08
  //   0x0010: done                         4 bytes  19 08 00 10
  // MOVXM_lng_cg, ST_dms_sts_idx_imm, and DONE are standalone bundles:
  // 48-bit lng (I48_LNG), 32-bit st (I32_ST), and 32-bit alu (I32_ALU).
  // Field values: mMvSclDstCg r0=0 and p0=3, source mSclSt r0=0, ptr p0=0,
  // immediate offset 0, signed 32-bit constant 0x1502c0de, and pointer
  // value 0x70000 + kDataMemoryOffset = 0x70100.
  constexpr uint32_t kWorkerProgramWords[] = {
      0xc001bc55u,  // bytes 0..3: 55 bc 01 c0
      0x00551502u,  // bytes 4..7: 02 15 55 00
      0x00070062u,  // bytes 8..11: 62 00 07 00
      0x08028019u,  // bytes 12..15: 19 80 02 08
      0x10000819u,  // bytes 16..19: 19 08 00 10
  };
  constexpr uint32_t kWorkerProgramWordCount =
      sizeof(kWorkerProgramWords) / sizeof(kWorkerProgramWords[0]);

  // Load/start sequence from MLIR-AIE AIETargetXAIEV2.cpp and AIE-RT
  // xaie_core.c/xaie_core_aieml.c:
  //   Core_Control Reset=1 Enable=0 -> load program memory via BLOCKWRITE ->
  //   Reset=0 -> Enable=1 -> poll store and Core_Status.Done -> Reset=1
  //   Enable=0 to leave the core disabled/reset.
  std::vector<uint8_t> bytes;
  BeginTransaction(bytes);
  AppendMaskWrite32(bytes, kCoreTile + kCoreControl, kCoreControlReset,
                    kCoreControlReset | kCoreControlEnable);
  // Initialize the data-memory cell so observing the worker value is not an
  // artifact of stale tile state.
  AppendWrite32(bytes, kCoreTile + kDataMemoryOffset, kSentinel);
  AppendMaskPoll32(bytes, kCoreTile + kDataMemoryOffset, kSentinel,
                   0xffffffffu);
  AppendBlockWrite32(bytes, kColumn, kRow, kCoreTile + kProgramMemory,
                     kWorkerProgramWords, kWorkerProgramWordCount);
  AppendMaskWrite32(bytes, kCoreTile + kCoreControl, 0, kCoreControlReset);
  AppendMaskWrite32(bytes, kCoreTile + kCoreControl, kCoreControlEnable,
                    kCoreControlEnable);
  AppendMaskPoll32(bytes, kCoreTile + kDataMemoryOffset, kWorkerValue,
                   0xffffffffu);
  AppendMaskPoll32(bytes, kCoreTile + kCoreStatus, kCoreStatusDone,
                   kCoreStatusDone);
  AppendMaskWrite32(bytes, kCoreTile + kCoreControl, kCoreControlReset,
                    kCoreControlReset | kCoreControlEnable);
  FinishTransaction(bytes, 9);
  ASSERT_EQ(bytes.size(), 16u + 7u * 32u + 24u + (16u + 20u));

  ASSERT_NO_FATAL_FAILURE(Prepare(bytes));
  ASSERT_NO_FATAL_FAILURE(SubmitAndWait());
  ASSERT_TRUE(execution_.Release(api_, xdna_api_));
  prepared_ = false;
}

TEST_F(PhoenixTransactionTest, CopiesGuardedDdrBuffersThroughShimDmaLoopback) {
  constexpr uint32_t kBufferBytes = 512;
  constexpr uint32_t kDataOffset = 128;
  constexpr uint32_t kDataBytes = 64;
  constexpr uint8_t kSourceGuard = 0xa5;
  constexpr uint8_t kDestinationGuard = 0x5a;
  ASSERT_EQ(kDataBytes % 4, 0u);

  ASSERT_NO_FATAL_FAILURE(CreateDdrBuffer(&ddr_source_, kBufferBytes));
  ASSERT_NO_FATAL_FAILURE(CreateDdrBuffer(&ddr_dest_, kBufferBytes));
  uint64_t source_dma = 0;
  uint64_t destination_dma = 0;
  ASSERT_EQ(
      api_->memory_query_address(ddr_source_.memory, 0,
                                 AMDF_MEMORY_ADDRESS_XDNA_DMA, &source_dma),
      AMDF_STATUS_OK);
  ASSERT_EQ(
      api_->memory_query_address(
          ddr_dest_.memory, 0, AMDF_MEMORY_ADDRESS_XDNA_DMA, &destination_dma),
      AMDF_STATUS_OK);
  // XDNA DMA addresses carry the 48-bit aperture bias, not the raw device
  // address. The BD high-address word must therefore be captured from this
  // biased query result.
  EXPECT_GE(source_dma, UINT64_C(0x80000000));
  EXPECT_GE(destination_dma, UINT64_C(0x80000000));
  EXPECT_LT(source_dma, UINT64_C(1) << 48);
  EXPECT_LT(destination_dma, UINT64_C(1) << 48);

  std::fill(ddr_source_.bytes().begin(), ddr_source_.bytes().end(),
            kSourceGuard);
  std::vector<uint8_t> payload(kDataBytes);
  for (uint32_t word = 0; word < kDataBytes / 4; ++word) {
    WriteU32(payload, word * 4,
             0x15020000u ^ (word * 0x9e3779b9u) ^ (word << 7));
  }
  std::copy(payload.begin(), payload.end(),
            ddr_source_.bytes().begin() + kDataOffset);

  // Both header column counts (4 usable compiler columns and 5 raw firmware
  // metadata columns) are exercised with the same real DMA payload.
  for (const uint8_t header_columns : {uint8_t{4}, uint8_t{5}}) {
    SCOPED_TRACE(header_columns);
    std::fill(ddr_dest_.bytes().begin(), ddr_dest_.bytes().end(),
              kDestinationGuard);
    ASSERT_EQ(api_->host_mapping_cache_control(ddr_source_.mapping,
                                               AMDF_HOST_CACHE_OPERATION_FLUSH,
                                               0, kBufferBytes),
              AMDF_STATUS_OK);
    ASSERT_EQ(api_->host_mapping_cache_control(ddr_dest_.mapping,
                                               AMDF_HOST_CACHE_OPERATION_FLUSH,
                                               0, kBufferBytes),
              AMDF_STATUS_OK);

    // Shim column 1 loopback (physical column 1 is the first regular ShimNOC
    // column; physical column 0 row 0 is ShimPL and has no shim DMA):
    // shim DMA MM2S channel 0 -> shim stream switch slave SOUTH3 -> master
    // SOUTH2 -> shim DMA S2MM channel 0.
    //   Mux_Config SOUTH3 (bits 10:11) = DMA(1)
    //   Demux_Config SOUTH2 (bits 4:5) = DMA(1)
    //   Slave config SOUTH3 enable = bit31
    //   Master config SOUTH2 enable = bit31 | slave physical index 5
    //   BD0 -> destination (S2MM0), BD1 -> source (MM2S0)
    //   Start queue S2MM0 (0x1D204) with BD0, MM2S0 (0x1D214) with BD1
    //   Poll both channel status registers idle (task queue/running/stalled)
    constexpr uint32_t kColumn = 1;
    constexpr uint32_t kOrigin = kColumn << 25;
    std::vector<uint8_t> bytes;
    BeginTransaction(bytes, header_columns);
    AppendMaskWrite32(bytes, kOrigin + 0x0001F000, 0x00000400, 0x00000C00);
    AppendMaskWrite32(bytes, kOrigin + 0x0001F004, 0x00000010, 0x00000030);
    AppendWrite32(bytes, kOrigin + 0x0003F114, 0x80000000u);
    AppendWrite32(bytes, kOrigin + 0x0003F010, 0x80000005u);
    AppendShimBdWrite(bytes, kColumn, /*bd_id=*/0,
                      destination_dma + kDataOffset, kDataBytes);
    AppendShimBdWrite(bytes, kColumn, /*bd_id=*/1, source_dma + kDataOffset,
                      kDataBytes);
    AppendWrite32(bytes, kOrigin + 0x0001D204, 0);  // S2MM0 -> BD0.
    AppendWrite32(bytes, kOrigin + 0x0001D214, 1);  // MM2S0 -> BD1.
    AppendMaskPoll32(bytes, kOrigin + 0x0001D220, 0, 0x0078003cu);
    AppendMaskPoll32(bytes, kOrigin + 0x0001D228, 0, 0x0078003cu);
    FinishTransaction(bytes, 10);

    ASSERT_NO_FATAL_FAILURE(Prepare(bytes));
    ASSERT_NO_FATAL_FAILURE(SubmitAndWait());
    ASSERT_TRUE(execution_.Release(api_, xdna_api_));
    prepared_ = false;

    ASSERT_EQ(api_->host_mapping_cache_control(
                  ddr_dest_.mapping, AMDF_HOST_CACHE_OPERATION_INVALIDATE, 0,
                  kBufferBytes),
              AMDF_STATUS_OK);
    const auto destination = ddr_dest_.bytes();
    for (uint32_t i = 0; i < kDataOffset; ++i) {
      EXPECT_EQ(destination[i], kDestinationGuard)
          << "leading guard byte " << i;
    }
    for (uint32_t i = 0; i < kDataBytes; ++i) {
      EXPECT_EQ(destination[kDataOffset + i], payload[i])
          << "copied byte " << i;
    }
    for (uint32_t i = kDataOffset + kDataBytes; i < kBufferBytes; ++i) {
      EXPECT_EQ(destination[i], kDestinationGuard)
          << "trailing guard byte " << i;
    }
    // Source guards and payload were not modified by the copy.
    const auto source = ddr_source_.bytes();
    for (uint32_t i = 0; i < kDataOffset; ++i) {
      EXPECT_EQ(source[i], kSourceGuard);
    }
    for (uint32_t i = 0; i < kDataBytes; ++i) {
      EXPECT_EQ(source[kDataOffset + i], payload[i]);
    }
    for (uint32_t i = kDataOffset + kDataBytes; i < kBufferBytes; ++i) {
      EXPECT_EQ(source[i], kSourceGuard);
    }
  }
}

TEST_F(PhoenixTransactionTest, AcceptsFourColumnNoOpTransactionHeader) {
  std::vector<uint8_t> bytes;
  BeginTransaction(bytes, /*column_count=*/4);
  AppendNoOps(bytes, 4);
  FinishTransaction(bytes, 4);
  ASSERT_EQ(bytes[4], 4u);
  ASSERT_NO_FATAL_FAILURE(Prepare(bytes));
  ASSERT_NO_FATAL_FAILURE(SubmitAndWait());
  ASSERT_TRUE(execution_.Release(api_, xdna_api_));
  prepared_ = false;
}

TEST_F(PhoenixTransactionTest, RejectsInvalidCommandBeforePublication) {
  std::vector<uint8_t> bytes;
  BeginTransaction(bytes);
  AppendNoOps(bytes, 1);
  FinishTransaction(bytes, 1);
  ASSERT_NO_FATAL_FAILURE(Prepare(bytes));

  // A byte length that violates the device's 4-byte instruction granularity
  // is rejected at the public boundary without publishing native work.
  amdf_xdna_kernel_command_t invalid = execution_.command;
  invalid.byte_length = invalid.byte_length - 1;
  const uint64_t sentinel = 0xdeadbeefull;
  uint64_t submission = sentinel;
  EXPECT_EQ(amdf_status_code(Submit(invalid, &submission)),
            AMDF_STATUS_CODE_OUT_OF_RANGE);
  EXPECT_EQ(submission, sentinel);

  // The rejected attempt leaves the live queue usable for a valid submission.
  ASSERT_NO_FATAL_FAILURE(SubmitAndWait());
  ASSERT_TRUE(execution_.Release(api_, xdna_api_));
  prepared_ = false;
}

}  // namespace
