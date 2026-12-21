// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/artifact.h"

#include <algorithm>
#include <initializer_list>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "iree/hal/driver/amd/xdna/image/image.h"
#include "iree/hal/driver/amd/xdna/image/target.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/codegen/low/loop_execution.h"
#include "loom/codegen/low/verify.h"
#include "loom/target/arch/amd/xdna/aie4/layout.h"
#include "loom/target/arch/amd/xdna/aie4/provider.h"
#include "loom/target/arch/amd/xdna/aie4/worker.h"
#include "loom/target/arch/amd/xdna/array/artifact_test_base.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"
#include "loom/testing/byte_sequence.h"
#include "loom/testing/diagnostic_matchers.h"

namespace loom {
namespace {

using testing::DiagnosticEmissionCapture;
using testing::ModulePtr;
using ControllerTest =
    testing::XdnaArtifactTestBase<&loom_aie4_target_provider,
                                  &loom_aie4_artifact_backend>;

constexpr char kTarget[] = R"(
aie4.target<array> @device {device_profile = "amd.xdna.aie4:3x6"}
low.func.def retain target<amd.xdna.aie4.array>(@device) abi(array_program)
)";

// Exercise the boundary between entries, page links, and the global relocation
// table. The HAL must accept and load every page with its own zero-filled tail.
TEST_F(ControllerTest, LoadsSparseBindingsAcrossPagesAndEntries) {
  std::string source = std::string(kTarget) + "@stream() asm {\n";
  for (int i = 0; i < 24; ++i) {
    source += "  dma.load 0, " + std::to_string(64 * i) +
              ", 2, 5, 128, 64\n  dma.store 2, " + std::to_string(64 * i) +
              ", 2, 5, 128, 64\n";
  }
  source += R"(  return
}
low.func.def retain target<amd.xdna.aie4.array>(@device) abi(array_program) abi_layout({binding_count = 2}) @reload() asm {
  dma.load 0, 4294967296, 0, 1, 0, 64
  return
}
)";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  bool emitted = false;
  IREE_ASSERT_OK(Compile(module.get(), {}, &compile_report_,
                         iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  const auto target = iree_hal_amd_xdna_image_target_aie4(3, 6);
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      artifact_.contents, &target, iree_allocator_system(), &image_));
  const auto* tables = iree_hal_amd_xdna_image_tables(image_);
  ASSERT_EQ(tables->header.entry_count, 2u);
  const auto& stream = tables->entries[0];
  ASSERT_EQ(stream.binding_count, 3u);
  EXPECT_EQ(tables->bindings[1].kind, IREE_XDNA_ELF_BINDING_KIND_NONE);
  EXPECT_EQ(tables->bindings[2].minimum_byte_length, 24u * 64);
  ASSERT_EQ(stream.dynamic_relocation_count, 48u);
  const auto& reload = tables->entries[1];
  ASSERT_EQ(reload.binding_count, 2u);
  EXPECT_EQ(tables->bindings[reload.first_binding + 1].kind,
            IREE_XDNA_ELF_BINDING_KIND_NONE);
  ASSERT_EQ(reload.dynamic_relocation_count, 1u);
  EXPECT_EQ(tables->relocations[reload.first_dynamic_relocation].addend,
            INT64_C(1) << 32);
  const auto& allocation = tables->allocations[0];
  ASSERT_GT(allocation.load_count, 1u);
  std::vector<uint8_t> bytes(allocation.byte_length, 0xa5);
  IREE_ASSERT_OK(
      iree_hal_amd_xdna_image_load_allocation(image_, 0, bytes.data()));
  constexpr uint32_t kPageSize = IREE_XDNA_ELF_CONTROLLER_PAGE_SIZE;
  for (uint32_t page = 0; page < allocation.load_count; ++page) {
    const auto* base = bytes.data() + page * kPageSize;
    const uint16_t length = iree_unaligned_load_le_u16(base + 8);
    ASSERT_LE(length, kPageSize);
    const uint16_t next = page + 1 < allocation.load_count
                              ? iree_unaligned_load_le_u16(base + kPageSize + 8)
                              : 0;
    EXPECT_EQ(iree_unaligned_load_le_u16(base + 10), next);
    EXPECT_EQ(iree_unaligned_load_le_u16(base + 2), page);
    if (length < kPageSize) {
      EXPECT_EQ(base[kPageSize - 1], 0u);
    }
  }
  for (uint32_t i = 0; i < stream.dynamic_relocation_count; ++i) {
    const auto& field =
        tables->relocations[stream.first_dynamic_relocation + i];
    EXPECT_EQ(field.source_ordinal, (i % 2) * 2);
    EXPECT_EQ(field.addend, (i / 2) * 64);
    ASSERT_LE(field.byte_offset + 12, bytes.size());
    // Each address precedes the word count in a shim descriptor.
    EXPECT_EQ(iree_unaligned_load_le_u32(bytes.data() + field.byte_offset + 8),
              16u);
  }
}

// Put all but one transfer on the last column. Its chain crosses a page
// boundary while the middle column only participates in barriers.
TEST_F(ControllerTest, LoadsUnequalColumnProgramsAtOneStride) {
  std::string source = R"(
aie4.target<array> @device {device_profile = "amd.xdna.aie4:3x6+column-programs"}
low.func.def retain target<amd.xdna.aie4.array>(@device) abi(array_program) @stream() asm {
  dma.load 1, 0, 0, 1, 128, 64
  column.begin
)";
  for (int i = 0; i < 64; ++i) {
    source += "  dma.load 0, " + std::to_string(64 * i) + ", 2, 5, 128, 64\n";
  }
  source += "  column.end\n  return\n}\n";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  bool emitted = false;
  IREE_ASSERT_OK(Compile(module.get(), {}, &compile_report_,
                         iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  auto target = iree_hal_amd_xdna_image_target_aie4(3, 6);
  target.supports_controller_groups = true;
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      artifact_.contents, &target, iree_allocator_system(), &image_));
  const auto* tables = iree_hal_amd_xdna_image_tables(image_);
  const auto& allocation = tables->allocations[0];
  ASSERT_NE(allocation.flags & IREE_XDNA_ELF_ALLOCATION_FLAG_COLUMN_PROGRAMS,
            0u);
  const size_t stride = allocation.byte_length / 3;
  constexpr uint32_t page = IREE_XDNA_ELF_CONTROLLER_PAGE_SIZE;
  ASSERT_GT(stride, page);
  std::vector<uint8_t> bytes(allocation.byte_length, 0xa5);
  IREE_ASSERT_OK(
      iree_hal_amd_xdna_image_load_allocation(image_, 0, bytes.data()));
  for (size_t column = 0; column < 3; ++column) {
    const uint8_t* slot = bytes.data() + column * stride;
    EXPECT_EQ(iree_unaligned_load_le_u16(slot + 2), 0u);
    EXPECT_NE(iree_unaligned_load_le_u16(slot + 8), 0u);
    if (column < 2) {
      EXPECT_EQ(iree_unaligned_load_le_u16(slot + 10), 0u);
      EXPECT_TRUE(std::all_of(slot + page, slot + stride,
                              [](uint8_t value) { return value == 0; }));
    } else {
      EXPECT_EQ(iree_unaligned_load_le_u16(slot + 10),
                iree_unaligned_load_le_u16(slot + page + 8));
      EXPECT_EQ(iree_unaligned_load_le_u16(slot + page + 2), 1u);
    }
  }
  ASSERT_EQ(tables->header.relocation_count, 65u);
  // The idle controller joins the standalone transfer and the whole
  // sequence once each, using alternate remote resources before END_JOB.
  const uint8_t* idle = bytes.data() + stride + 24;
  EXPECT_EQ(iree_unaligned_load_le_u32(idle), 0x10012u);
  EXPECT_EQ(iree_unaligned_load_le_u32(idle + 8), 0x20012u);
  EXPECT_EQ(iree_unaligned_load_le_u32(idle + 16), 0x7u);
  for (uint32_t i = 0; i < tables->header.relocation_count; ++i) {
    const auto& field = tables->relocations[i];
    EXPECT_EQ(field.byte_offset / stride, i ? 2u : 0u);
    EXPECT_EQ(field.source_ordinal, i ? 0u : 1u);
    ASSERT_LE(field.byte_offset + 12, bytes.size());
    EXPECT_EQ(iree_unaligned_load_le_u32(bytes.data() + field.byte_offset + 8),
              16u);
  }
}

// An issue window starts with its first queued DMA and ends with the
// last endpoint drain. Only preposting can cross a page boundary.
struct DmaWindow {
  size_t installs;    // Controller DMA waits to install this window.
  size_t endpoints;   // Concurrent DMA endpoints.
  size_t executions;  // Total task iterations on those endpoints.
  size_t workers;     // Cores enabled and joined with those endpoints.
  size_t resets;      // SRAM DMA channels explicitly stopped before reuse.
  size_t selections;  // Master writes between this and the preceding window.
  uint64_t external_words;  // Total traffic in both directions at the shim.
};

void ReadDmaWindows(iree_hal_amd_xdna_image_t* image,
                    std::vector<DmaWindow>* windows) {
  const auto* tables = iree_hal_amd_xdna_image_tables(image);
  const auto& allocation = tables->allocations[0];
  std::vector<uint8_t> bytes(allocation.byte_length);
  IREE_ASSERT_OK(
      iree_hal_amd_xdna_image_load_allocation(image, 0, bytes.data()));

  // Interpret task writes relative to each engine's physical pool.
  struct Queue {
    uint32_t pool;    // Address of selector zero.
    uint32_t stride;  // Byte distance between descriptors.
    uint32_t status;  // Register polled before reuse.
    bool shim;        // External streams must drain to an exact word count.
  };
  std::map<uint32_t, Queue> queues;
  // An inherited destination can select a live source and stall every
  // receiver. Model all data masters as unknown at program entry.
  std::map<uint32_t, uint32_t> inherited;
  std::set<uint32_t> touched;
  std::map<uint32_t, uint32_t> configured;
  std::set<uint32_t> enabled;
  size_t selections = 0;
  const auto* family = &loom_aie4_partitions[2];
  for (uint16_t column = 0; column < family->column_count; ++column) {
    for (uint16_t row = 0; row < family->row_count; ++row) {
      const loom_xdna_tile_coordinate_t tile = {column, row};
      const auto* facts = loom_xdna_array_tile_facts(family, tile);
      const auto base =
          static_cast<uint32_t>(loom_xdna_array_tile_address(family, tile, 0));
      for (uint8_t p = 0; p < family->stream_port_count; ++p) {
        const auto& port = family->stream_ports[p];
        if (port.tile_kind != facts->kind ||
            port.direction != LOOM_XDNA_STREAM_DIRECTION_MASTER) {
          continue;
        }
        for (uint8_t lane = 0; lane < port.count; ++lane) {
          inherited.emplace(base + loom_aie4_switch_port(&port, lane).offset,
                            base);
        }
      }
      for (const auto direction : {LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM,
                                   LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY}) {
        for (uint8_t i = 0; i < facts->dma.channel_counts[direction - 1]; ++i) {
          const auto engine = loom_aie4_dma_engine(facts->kind, direction, i);
          queues[base + engine.control + 4] = {base + engine.pool_base,
                                               row < 2 ? 48u : 32u,
                                               base + engine.status, row == 0};
        }
      }
    }
  }
  const auto& core_memory =
      loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_COMPUTE)
          ->memory;
  struct Pending {
    const Queue* queue;  // Owns the descriptor bank.
    uint32_t address;    // First descriptor in the chain.
    uint32_t tasks;      // Queue entries posted before any completion wait.
    uint32_t count;      // Total iterations of the descriptor chain.
    bool reset;          // Channel stopped after its last transfer.
  };
  std::map<uint32_t, Pending> active;
  struct Descriptor {
    uint32_t link;  // Chained descriptor selector in this engine's pool.
    uint32_t external_words;  // Words per shim execution, zero on SRAM engines.
  };
  std::map<uint32_t, Descriptor> descriptors;
  size_t installs = 0;
  for (uint32_t page = 0; page < allocation.load_count; ++page) {
    const auto* base = bytes.data() + page * IREE_XDNA_ELF_CONTROLLER_PAGE_SIZE;
    const uint32_t length = iree_unaligned_load_le_u16(base + 8);
    std::set<uint32_t> running;
    for (uint32_t i = 24; i < length;) {
      const uint32_t command = iree_unaligned_load_le_u32(base + i);
      if (command == 7) {
        break;
      }
      if ((command & 0xff) == 9) {
        ++installs;
        for (uint32_t descriptor = 16 + (command >> 16);; descriptor += 16) {
          ASSERT_LE(descriptor + 16, length);
          const uint32_t words = iree_unaligned_load_le_u16(base + descriptor);
          const uint32_t flags =
              iree_unaligned_load_le_u16(base + descriptor + 2);
          const uint32_t prefix =
              iree_unaligned_load_le_u32(base + descriptor + 4);
          ASSERT_TRUE(flags == 4 || flags == 5);
          ASSERT_EQ(iree_unaligned_load_le_u32(base + descriptor + 12), 0u);
          ASSERT_GE(prefix, 16u);
          ASSERT_LE(prefix, length - descriptor);
          ASSERT_LE(descriptor + prefix + 4 * words, length);
          const auto address =
              iree_unaligned_load_le_u32(base + descriptor + 8);
          const uint32_t offset = address & ((1u << family->row_shift) - 1);
          if (offset >= core_memory.program_configuration_offset &&
              offset - core_memory.program_configuration_offset <
                  core_memory.program_capacity) {
            EXPECT_TRUE(active.empty());
          } else {
            const auto* payload = base + descriptor + prefix;
            const uint32_t link = iree_unaligned_load_le_u32(
                payload + 4 * (words == 9 ? 5 : words - 1));
            const uint32_t external_words =
                words == 9 ? iree_unaligned_load_le_u32(payload + 8) : 0;
            EXPECT_TRUE(
                descriptors.emplace(address, Descriptor{link, external_words})
                    .second);
          }
          if (flags == 4) {
            break;
          }
        }
        i += 4;
      } else if (command == 5) {
        ASSERT_LE(i + 12, length);
        const auto reg = iree_unaligned_load_le_u32(base + i + 4);
        const auto value = iree_unaligned_load_le_u32(base + i + 8);
        auto prior = inherited.find(reg);
        if (prior != inherited.end()) {
          touched.insert(prior->second);
          inherited.erase(prior);
          configured.emplace(reg, 0);
        }
        auto master = configured.find(reg);
        if (master != configured.end()) {
          EXPECT_TRUE(active.empty());
          master->second = value;
          ++selections;
        }
        const auto it = queues.find(reg);
        if (it != queues.end()) {
          const auto& queue = it->second;
          EXPECT_EQ(enabled.count(reg), 1u);
          const auto slot = iree_unaligned_load_le_u16(base + i + 8);
          ASSERT_LT(slot, 16u);
          const auto address = queue.pool + slot * queue.stride;
          ASSERT_EQ(descriptors.count(address), 1u);
          if (active.empty()) {
            ASSERT_FALSE(touched.empty());
            for (const auto& [master, tile] : inherited) {
              ASSERT_EQ(touched.count(tile), 0u)
                  << "stale selector at address " << master;
            }
            windows->push_back({});
            windows->back().selections = selections;
            selections = 0;
          }
          DmaWindow& window = windows->back();
          window.installs += installs;
          installs = 0;
          EXPECT_EQ(window.endpoints, active.size());
          EXPECT_EQ(window.workers, 0u);
          const auto [pending, inserted] = active.emplace(
              queue.status, Pending{&queue, address, 0, 0, false});
          EXPECT_EQ(pending->second.address, address);
          EXPECT_LE(++pending->second.tasks, 16u);
          const uint32_t count = 1u + iree_unaligned_load_le_u16(base + i + 10);
          EXPECT_LE(count, 4096u);
          window.executions += count;
          window.endpoints += inserted;
          pending->second.count += count;
        } else if (auto channel = queues.find(reg + 4);
                   channel != queues.end()) {
          if (value == 0) {
            EXPECT_TRUE(enabled.insert(reg + 4).second);
          } else {
            EXPECT_EQ(value, 2u);
            EXPECT_EQ(enabled.erase(reg + 4), 1u);
            EXPECT_TRUE(running.empty());
            EXPECT_FALSE(channel->second.shim);
            ASSERT_EQ(active.count(channel->second.status), 1u);
            auto& pending = active.at(channel->second.status);
            EXPECT_FALSE(pending.reset);
            pending.reset = true;
            ++windows->back().resets;
          }
        }
        i += 12;
      } else {
        ASSERT_LE(i + 16, length);
        const auto address = iree_unaligned_load_le_u32(base + i + 4);
        const auto mask = iree_unaligned_load_le_u32(base + i + 8);
        if (command == 3 && mask == 1) {
          ASSERT_FALSE(active.empty());
          EXPECT_EQ(windows->back().workers, running.size());
          ++windows->back().workers;
          EXPECT_TRUE(running.insert(address + 4).second);
        } else if (command == 3) {
          EXPECT_TRUE(active.empty());  // Core reset.
        } else if (command == 0x14 && mask == (1u << 20)) {
          EXPECT_EQ(running.erase(address), 1u);  // Core DONE.
        } else {
          ASSERT_EQ(command, 0x14u);
          EXPECT_TRUE(running.empty());
          const auto it = active.find(address);
          ASSERT_NE(it, active.end());
          const Pending& pending = it->second;
          uint32_t next = pending.address;
          do {
            const auto descriptor = descriptors.find(next);
            ASSERT_NE(descriptor, descriptors.end());
            const uint32_t link = descriptor->second.link;
            windows->back().external_words +=
                uint64_t{pending.count} * descriptor->second.external_words;
            descriptors.erase(descriptor);
            if (!(link & (1u << 26))) {
              EXPECT_FALSE(pending.reset);
              break;
            }
            next = pending.queue->pool + (link >> 27) * pending.queue->stride;
            if (next == pending.address) {
              EXPECT_TRUE(pending.reset);
            }
          } while (next != pending.address);
          active.erase(it);
        }
        i += 16;
      }
    }
    if (!active.empty()) {
      EXPECT_EQ(windows->back().endpoints, active.size());
      EXPECT_EQ(windows->back().workers, 0u);
    }
    EXPECT_TRUE(running.empty());
  }
  EXPECT_TRUE(active.empty());
  EXPECT_TRUE(descriptors.empty());
  for (const auto& [master, value] : configured) {
    EXPECT_EQ(value, 0u) << "still connected at return: " << master;
  }
}

TEST_F(ControllerTest, ReusesIdleCircuitAcrossIndependentTransfers) {
  const std::string source = std::string(kTarget) + R"(@move() asm {
    dma.load 0, 0, 0, 4, 0, 64
    dma.load 0, 64, 1, 2, 0, 64
    dma.load 0, 128, 0, 4, 64, 64
    return
  })";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  bool emitted = false;
  IREE_ASSERT_OK(
      Compile(module.get(), {}, nullptr, iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  const auto target = iree_hal_amd_xdna_image_target_aie4(3, 6);
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      artifact_.contents, &target, iree_allocator_system(), &image_));
  std::vector<DmaWindow> windows;
  ASSERT_NO_FATAL_FAILURE(ReadDmaWindows(image_, &windows));
  ASSERT_EQ(windows.size(), 3u);
  EXPECT_EQ(windows.back().selections, 0u);
  EXPECT_EQ(windows.back().external_words, 16u);
}

// Use every shim engine and all three channels sharing each core's pool.
// Then oversubscribe the senders. The fifth load in each column and the
// one-word tails of full-tile loads must wait for a later issue window.
TEST_F(ControllerTest, JoinsIndependentTransfersBeforeReusingDescriptors) {
  std::string source = std::string(kTarget) + "@move() asm {\n  dma.group 18\n";
  for (uint16_t column = 0; column < 3; ++column) {
    for (uint16_t row = 4; row <= 5; ++row) {
      const auto tile =
          std::to_string(column) + ", " + std::to_string(row) + ", ";
      source += "  dma.load 0, 0, " + tile + "0, 64\n";
      source += "  dma.load 0, 64, " + tile + "192, 64\n";
      source += "  dma.store 1, " +
                std::to_string(64 * (2 * column + row - 4)) + ", " + tile +
                "128, 64\n";
    }
  }
  source += "  dma.group 17\n";
  source += "  dma.load 7, 0, 0, 1, 0, 0\n";
  for (uint16_t column = 0; column < 3; ++column) {
    const auto prefix = "  dma.load 0, 0, " + std::to_string(column) + ", ";
    source += prefix + "2, 0, 64\n" + prefix + "2, 128, 64\n";
    for (uint16_t row = 3; row <= 5; ++row) {
      source += prefix + std::to_string(row) + ", 0, 131072\n";
    }
  }
  source += "  dma.load 0, 0, 1, 1, 0, 64\n  return\n}\n";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  bool emitted = false;
  IREE_ASSERT_OK(
      Compile(module.get(), {}, nullptr, iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  const auto target = iree_hal_amd_xdna_image_target_aie4(3, 6);
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      artifact_.contents, &target, iree_allocator_system(), &image_));
  const auto* tables = iree_hal_amd_xdna_image_tables(image_);
  EXPECT_EQ(tables->entries[0].binding_count, 2u);
  std::vector<DmaWindow> windows;
  ASSERT_NO_FATAL_FAILURE(ReadDmaWindows(image_, &windows));
  ASSERT_GE(windows.size(), 3u);
  EXPECT_EQ(windows[0].endpoints, 18u * 2);
  EXPECT_EQ(windows[1].endpoints, 12u * 2);
  size_t drains = 0;
  for (const auto& window : windows) {
    // Idle descriptors install together, including in the tail windows.
    EXPECT_EQ(window.installs, 1u);
    EXPECT_EQ(window.executions, window.endpoints);
    drains += window.endpoints;
  }
  // Both endpoints drain for each transfer and again for each tail.
  EXPECT_EQ(drains, (18u + 16u + 9u) * 2);
}

// Fill one shim pool with alternating dense and strided sources. The
// next source and a concurrent store must share the other pool. Even
// with both pools free, a full core exceeds one local descriptor.
TEST_F(ControllerTest, ChainsLocalRangesWithinBothDescriptorLimits) {
  std::string source = std::string(kTarget) + "@join() asm {\n  dma.group 18\n";
  for (int i = 0; i < 17; ++i) {
    const bool strided = (i % 2) != 0;
    const uint64_t offset = (uint64_t{strided} << 32) + i * 64;
    source +=
        "  dma.load " + std::to_string(i % 2) + ", " + std::to_string(offset) +
        ", 0, 2, " + std::to_string(i * 8) +
        (strided ? ", 8 {word_d0_wrap = 1, word_d1_step = 3}\n" : ", 8\n");
  }
  source += R"(  dma.store 2, 0, 0, 2, 136, 4
  dma.group 2
  dma.load 3, 0, 0, 2, 0, 131068
  dma.load 3, 0, 0, 2, 131068, 4
  return
}
)";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  bool emitted = false;
  IREE_ASSERT_OK(
      Compile(module.get(), {}, nullptr, iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  const auto target = iree_hal_amd_xdna_image_target_aie4(3, 6);
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      artifact_.contents, &target, iree_allocator_system(), &image_));
  const auto* tables = iree_hal_amd_xdna_image_tables(image_);
  EXPECT_EQ(tables->bindings[0].minimum_byte_length, 16u * 64 + 8);
  EXPECT_EQ(tables->bindings[1].minimum_byte_length,
            (UINT64_C(1) << 32) + 15 * 64 + 16);
  const auto& entry = tables->entries[0];
  ASSERT_EQ(entry.dynamic_relocation_count, 20u);
  for (int i = 0; i < 17; ++i) {
    const auto& field = tables->relocations[entry.first_dynamic_relocation + i];
    EXPECT_EQ(field.source_ordinal, i % 2);
    EXPECT_EQ(field.addend, (int64_t{i % 2} << 32) + i * 64);
  }
  std::vector<DmaWindow> windows;
  ASSERT_NO_FATAL_FAILURE(ReadDmaWindows(image_, &windows));
  ASSERT_EQ(windows.size(), 2u);
  EXPECT_EQ(windows[0].endpoints, 6u);
  EXPECT_EQ(windows[0].external_words, 35u);
  EXPECT_EQ(windows[1].endpoints, 4u);
  EXPECT_EQ(windows[1].external_words, 32768u);
}

// Each pair consumes 4096 records across columns through unequal rings.
// One shim reads short strided rows in bulk. The other steps its descriptor
// once per row. Each binding needs one relocation covering the whole period.
TEST_F(ControllerTest, BindsEachStridedPeriodOnceAcrossItsReceivers) {
  const std::string source = std::string(kTarget) + R"(@consume() asm {
  program.group 4
  program.run @tile, 0, 2
  fifo.load 0, 4294967296, 0, 12 {binding_stride = 24, capacity = 63, free_lock = 14, period = 128, records = 4096, tile_stride = 16}
  program.run @tile, 1, 2
  fifo.load 1, 64, 0, 16384 {binding_stride = 32768, capacity = 1, free_lock = 14, period = 64, records = 4096, tile_stride = 16384}
  program.run @tile, 2, 2
  fifo.receive 0, 256 {capacity = 1, free_lock = 14, tile_stride = 16}
  program.run @tile, 0, 4
  fifo.receive 1, 64 {capacity = 3, free_lock = 14, tile_stride = 16384}
  return
}
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @tile() asm {
  %take = mov.r.long -1
  %give = mov.r.long 1
  %start = mov.r.long 4096
  low.br ^loop(%start: reg<aie4.r>)
^loop(%remaining: reg<aie4.r>):
  acq %take, 63
  rel %give, 62
  %next = add.r.imm %remaining, -1
  low.cond_br %next, ^body, ^exit : reg<aie4.r>
^body:
  low.br ^loop(%next: reg<aie4.r>)
^exit:
  return
}
)";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  bool emitted = false;
  IREE_ASSERT_OK(
      Compile(module.get(), {}, nullptr, iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  const auto target = iree_hal_amd_xdna_image_target_aie4(3, 6);
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      artifact_.contents, &target, iree_allocator_system(), &image_));
  const auto* tables = iree_hal_amd_xdna_image_tables(image_);
  const auto& entry = tables->entries[0];
  ASSERT_EQ(entry.binding_count, 2u);
  ASSERT_EQ(entry.dynamic_relocation_count, 2u);
  const uint64_t origins[] = {UINT64_C(1) << 32, 64};
  const uint32_t spans[] = {127 * 24 + 12, 63 * 32768 + 16384};
  const auto& allocation = tables->allocations[0];
  ASSERT_EQ(allocation.load_count, 1u);
  std::vector<uint8_t> bytes(allocation.byte_length);
  IREE_ASSERT_OK(
      iree_hal_amd_xdna_image_load_allocation(image_, 0, bytes.data()));
  for (size_t i = 0; i < 2; ++i) {
    const auto& binding = tables->bindings[entry.first_binding + i];
    const auto& field = tables->relocations[entry.first_dynamic_relocation + i];
    EXPECT_EQ(binding.minimum_byte_length, origins[i] + spans[i]);
    EXPECT_EQ(field.source_ordinal, i);
    EXPECT_EQ(field.addend, static_cast<int64_t>(origins[i]));
    EXPECT_EQ(field.maximum_value, (UINT64_C(1) << 57) - spans[i]);
    ASSERT_LE(field.byte_offset + 36, bytes.size());
    const auto* bd = bytes.data() + field.byte_offset;
    EXPECT_EQ(iree_unaligned_load_le_u32(bd + 8), i ? 4096u : 128u * 3);
    EXPECT_EQ(iree_unaligned_load_le_u32(bd + 16), i ? 0u : 3u << 19);
    EXPECT_EQ(iree_unaligned_load_le_u32(bd + 20), i ? 0u : 6u);
    EXPECT_EQ(iree_unaligned_load_le_u32(bd + 28),
              i ? (63u << 22) | 8192u : 0u);
  }
}

// All 12 cores replay two inputs through full DMA queues. Posting the tasks
// spans pages. Half of the outputs use shim receivers during execution and
// the other half reuse them after all workers finish.
TEST_F(ControllerTest, JoinsEveryCoreEngineBeforeScatteringHeldOutputs) {
  std::string source =
      std::string(kTarget) + "@sum() asm {\n  program.group 12\n";
  constexpr int64_t kOrigin = INT64_C(1) << 32;
  std::set<int64_t> destinations;
  for (int i = 0; i < 12; ++i) {
    const int column = i / 4;
    const int row = 2 + i % 4;
    const int scratch = (8 + 65536 * 4) * (row - 2);
    source += "  program.run @tile, " + std::to_string(column) + ", " +
              std::to_string(row) + "\n";
    for (int input = 0; input < 2; ++input) {
      source +=
          "  fifo.replay 0, " + std::to_string(i * 8 + input * 4) + ", " +
          std::to_string(input * 4) +
          ", 4 {capacity = 1, tile_stride = 4, records = 65536, period = 1, "
          "binding_stride = 0, free_lock = " +
          std::to_string(input * 2) +
          ", via_offset = " + std::to_string(scratch + input * 4) + "}\n";
    }
    const int64_t origin = kOrigin + i * 4;
    destinations.insert(origin);
    source += row < 4 ? "  fifo.store " : "  fifo.drain ";
    source += "1, " + std::to_string(origin) +
              ", 8, 4 {capacity = 1, tile_stride = 4, records = 65536, period "
              "= 65536, "
              "binding_stride = 48, free_lock = 4";
    if (row >= 4) {
      source += ", via_offset = " + std::to_string(scratch + 8);
    }
    source += "}\n";
  }
  source += R"(
  return
}
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @tile() asm {
  %ptr = mov.p 917504
  %take = mov.r -1
  %give = mov.r 1
  %start = mov.r.long 65536
  low.br ^loop(%start: reg<aie4.r>)
^loop(%remaining: reg<aie4.r>):
  acq %take, 49
  acq %take, 51
  %lhs = load.r.32 %ptr, 0
  %rhs = load.r.32 %ptr, 4
  rel %give, 48
  rel %give, 50
  %sum = add.r %lhs, %rhs
  acq %take, 52
  store.r.32 %sum, %ptr, 8
  rel %give, 53
  %next = add.r.imm %remaining, -1
  low.cond_br %next, ^body, ^exit : reg<aie4.r>
^body:
  low.br ^loop(%next: reg<aie4.r>)
^exit:
  return
}
)";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  bool emitted = false;
  IREE_ASSERT_OK(
      Compile(module.get(), {}, nullptr, iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  const auto target = iree_hal_amd_xdna_image_target_aie4(3, 6);
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      artifact_.contents, &target, iree_allocator_system(), &image_));
  const auto* tables = iree_hal_amd_xdna_image_tables(image_);
  const auto& entry = tables->entries[0];
  ASSERT_EQ(entry.binding_count, 2u);
  EXPECT_EQ(tables->bindings[entry.first_binding + 1].minimum_byte_length,
            kOrigin + 65536 * 48);
  ASSERT_EQ(entry.dynamic_relocation_count, 36u);
  for (uint32_t i = 0; i < entry.dynamic_relocation_count; ++i) {
    const auto& field = tables->relocations[entry.first_dynamic_relocation + i];
    if (field.source_ordinal == 1) {
      EXPECT_EQ(destinations.erase(field.addend), 1u);
    }
  }
  EXPECT_TRUE(destinations.empty());

  // Two preloads fill the 12 shim senders, then all 36 worker streams
  // share one issue window. The six held outputs drain after the join.
  std::vector<DmaWindow> windows;
  ASSERT_NO_FATAL_FAILURE(ReadDmaWindows(image_, &windows));
  ASSERT_EQ(windows.size(), 4u);
  EXPECT_EQ(windows[0].endpoints, 12u * 2);
  EXPECT_EQ(windows[1].endpoints, 12u * 2);
  EXPECT_EQ(windows[2].endpoints, 36u * 2);
  // Every core engine and both input senders per core visit 65536 slots.
  // Each result receiver consumes the whole output in one execution.
  EXPECT_EQ(windows[2].executions, (36u + 24u) * 65536 + 12u);
  EXPECT_EQ(windows[2].workers, 12u);
  EXPECT_EQ(windows[2].resets, 0u);
  EXPECT_EQ(windows[3].endpoints, 6u * 2);
}

// Both cores visit each 256-word input panel 256 times before reading
// the next one. They repeat the entire traversal 256 times and publish
// 2^32 words apiece. Nine SRAM engines run under two finite shim queues.
TEST_F(ControllerTest, MulticastsAndInterleavesBeyondThe32BitRecordCount) {
  const std::string source = std::string(kTarget) + R"(@consume() asm {
  program.group 2
  program.run @tile, 0, 2
  fifo.replay 0, 0, 0, 4 {binding_stride = 4, capacity = 3, free_lock = 0, period = 256, records = 4294967296, tile_stride = 4, via_offset = 48, window_count = 256, window_periods = 256, window_stride = 2048}
  fifo.interleave 1, 64, 16, 4 {binding_stride = 8, capacity = 1, free_lock = 2, period = 65536, records = 4294967296, tile_stride = 4, via_offset = 32, via_part = 1}
  program.run @tile, 0, 3
  fifo.receive 0, 0 {capacity = 1, free_lock = 0, tile_stride = 4}
  fifo.send 1, 16 {capacity = 1, free_lock = 2, tile_stride = 4}
  return
}
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @tile() asm {
  %take = mov.r.long -1
  %give = mov.r 1
  %start = mov.r 0
  %result = mov.p 917520
  low.br ^loop(%start: reg<aie4.r>)
^loop(%remaining: reg<aie4.r>):
  acq %take, 49
  rel %give, 48
  acq %take, 50
  store.r.32 %remaining, %result, 0
  rel %give, 51
  %next = add.r.imm %remaining, -1
  low.cond_br %next, ^body, ^exit : reg<aie4.r>
^body:
  low.br ^loop(%next: reg<aie4.r>)
^exit:
  return
}
)";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  bool emitted = false;
  IREE_ASSERT_OK(
      Compile(module.get(), {}, nullptr, iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  const auto target = iree_hal_amd_xdna_image_target_aie4(3, 6);
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      artifact_.contents, &target, iree_allocator_system(), &image_));
  const auto* tables = iree_hal_amd_xdna_image_tables(image_);
  EXPECT_EQ(tables->bindings[0].minimum_byte_length, 255u * 2048 + 256u * 4);
  EXPECT_EQ(tables->bindings[1].minimum_byte_length, 64 + 65536u * 8);
  std::vector<DmaWindow> windows;
  ASSERT_NO_FATAL_FAILURE(ReadDmaWindows(image_, &windows));
  ASSERT_EQ(windows.size(), 1u);
  EXPECT_EQ(windows[0].endpoints, 11u);
  EXPECT_EQ(windows[0].executions, 256 + 65536u + 9);
  EXPECT_EQ(windows[0].resets, 9u);
  EXPECT_EQ(windows[0].external_words,
            (UINT64_C(1) << 24) + (UINT64_C(1) << 33));
}

// A full compute tile needs a second descriptor for its last word. That
// word is at the end of the fourth address axis, far beyond the payload size.
TEST_F(ControllerTest, SplitsTheLastWordOfAStridedBinding) {
  const std::string source = std::string(kTarget) + R"(@move() asm {
  dma.store 0, 64, 0, 2, 0, 131072 {word_d0_wrap = 16, word_d1_step = 32, word_d1_wrap = 4, word_d2_step = 512, word_d2_wrap = 8, word_d3_step = 4194303}
  return
}
)";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  bool emitted = false;
  IREE_ASSERT_OK(
      Compile(module.get(), {}, nullptr, iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  const auto target = iree_hal_amd_xdna_image_target_aie4(3, 6);
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      artifact_.contents, &target, iree_allocator_system(), &image_));
  const auto* tables = iree_hal_amd_xdna_image_tables(image_);
  const auto& entry = tables->entries[0];
  ASSERT_EQ(entry.binding_count, 1u);
  ASSERT_EQ(entry.dynamic_relocation_count, 2u);
  const uint64_t span = 4u * (63u * 4194303 + 7 * 512 + 3 * 32 + 16);
  EXPECT_EQ(tables->bindings[entry.first_binding].minimum_byte_length,
            64 + span);
  std::vector<uint8_t> bytes(tables->allocations[0].byte_length);
  IREE_ASSERT_OK(
      iree_hal_amd_xdna_image_load_allocation(image_, 0, bytes.data()));
  for (size_t i = 0; i < 2; ++i) {
    const auto& field = tables->relocations[entry.first_dynamic_relocation + i];
    EXPECT_EQ(field.addend, static_cast<int64_t>(i ? 64 + span - 4 : 64));
    EXPECT_EQ(field.maximum_value, (UINT64_C(1) << 57) - (i ? 4 : span));
    ASSERT_LE(field.byte_offset + 36, bytes.size());
    const auto* bd = bytes.data() + field.byte_offset;
    EXPECT_EQ(iree_unaligned_load_le_u32(bd + 8), i ? 1u : 32767u);
    EXPECT_EQ(iree_unaligned_load_le_u32(bd + 12),
              (3u << 24) | (i ? 0u : (4u << 12) | 8u));
    EXPECT_EQ(iree_unaligned_load_le_u32(bd + 16), i ? 0u : 16u << 19);
    EXPECT_EQ(iree_unaligned_load_le_u32(bd + 20), i ? 0u : 32u);
    EXPECT_EQ(iree_unaligned_load_le_u32(bd + 24), i ? 0u : 512u);
    EXPECT_EQ(iree_unaligned_load_le_u32(bd + 32), i ? 0u : 4194303u << 10);
  }
}

TEST_F(ControllerTest, SpillsPartiallyFilledLookupVectors) {
  // Keep the lookup addresses and sixteen low halves live at once. At least
  // one incomplete X must survive a spill before its high half is filled.
  std::string source = std::string(kTarget) + R"(@run() asm {
  program.run @tile, 0, 2
  return
}
aie4.target<core> @core
low.func.def schedule(locked) target<amd.xdna.aie4.core>(@core) abi(object_function) @tile() asm {
  %base = mov.p 917504
  %addresses = load.x %base, 0
  %middle = mov.p 918144
)";
  for (int i = 0; i < 16; ++i) {
    source += "  %low" + std::to_string(i) + " = vldb.4x64.lo %addresses\n";
  }
  for (int i = 0; i < 16; ++i) {
    const std::string ordinal = std::to_string(i);
    source += "  %full" + ordinal + " = vldb.4x64.hi %addresses, %low" +
              ordinal + "\n  store.x %full" + ordinal + ", %middle, " +
              std::to_string(64 * (i - 8)) + "\n";
  }
  source += "  return\n}\n";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  const auto allocator = iree_allocator_system();
  loom_target_compile_report_initialize(allocator, &compile_report_);
  compile_report_.requested_detail_flags =
      LOOM_TARGET_COMPILE_REPORT_DETAIL_SPILL_ROWS;
  bool emitted = false;
  IREE_ASSERT_OK(
      Compile(module.get(), {}, &compile_report_, allocator, &emitted));
  ASSERT_TRUE(emitted);
  EXPECT_GT(compile_report_.spill_rows.count, 0u);
}

// Two controller entries install the same program. In each worker execution
// the leaf runs once directly and twice through a helper.
TEST_F(ControllerTest, ReportsOneResidentWorkerAndThreeLeafInvocations) {
  const std::string source = std::string(kTarget) + R"(@run() asm {
  program.group 2
  program.run @worker, 0, 2
  program.run @worker, 2, 3
  return
}
low.func.def retain target<amd.xdna.aie4.array>(@device) abi(array_program) @again() asm {
  program.run @worker, 0, 2
  return
}
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @worker() asm {
  low.func.call @twice() : ()
  low.func.call @add_words() : ()
  return
}
low.func.def target<amd.xdna.aie4.core>(@core) @twice() asm {
  low.func.call @add_words() : ()
  low.func.call @add_words() : ()
  return
}
low.func.def target<amd.xdna.aie4.core>(@core) @add_words() asm {
  %ptr = mov.p 917504
  %left = load.r.32 %ptr, 0
  %right = load.r.32 %ptr, 4
  %sum = add.r %left, %right
  store.r.32 %sum, %ptr, 8
  return
}
)";
  const auto allocator = iree_allocator_system();
  const auto text = iree_make_cstring_view(source.c_str());
  testing::ByteSequenceClone baseline(allocator);
  bool emitted = false;
  {
    ModulePtr module;
    IREE_ASSERT_OK(ParseModule(text, &module));
    IREE_ASSERT_OK(Compile(module.get(), {}, nullptr, allocator, &emitted));
    ASSERT_TRUE(emitted);
    IREE_ASSERT_OK(baseline.Clone(artifact_.contents));
    loom_target_emit_artifact_release(&artifact_);
  }
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(text, &module));
  loom_target_compile_report_initialize(allocator, &compile_report_);
  compile_report_.requested_detail_flags =
      LOOM_TARGET_COMPILE_REPORT_DETAIL_PRESSURE_ROWS |
      LOOM_TARGET_COMPILE_REPORT_DETAIL_PRESSURE_ORIGIN_ROWS;
  IREE_ASSERT_OK(
      Compile(module.get(), {}, &compile_report_, allocator, &emitted));
  ASSERT_TRUE(emitted);
  // The returned report and ELF both outlive the worker and its frame arenas.
  ASSERT_EQ(compile_report_.entry_rows.count, 1u);
  const auto* entry = static_cast<const loom_target_compile_report_entry_t*>(
      loom_target_compile_report_vec_const_rows(
          compile_report_.entry_rows.head));
  EXPECT_TRUE(iree_string_view_equal(entry->function_name, IREE_SV("worker")));
  EXPECT_EQ(entry->register_pressure_peak_live_units, 2u);
  EXPECT_EQ(entry->allocation_assignment_count, 4u);
  ASSERT_EQ(compile_report_.pressure_rows.count, 2u);  // Pointer and scalar.
  const auto* pressure =
      static_cast<const loom_target_compile_report_pressure_row_t*>(
          loom_target_compile_report_vec_const_rows(
              compile_report_.pressure_rows.head));
  EXPECT_TRUE(
      iree_string_view_equal(pressure->function_name, IREE_SV("add_words")));
  EXPECT_GT(compile_report_.pressure_origin_rows.count, 0u);
  EXPECT_EQ(compile_report_.static_instruction_mix.descriptor_count, 5u);
  EXPECT_EQ(compile_report_.dynamic_instruction_mix.descriptor_count, 15u);

  testing::ByteSequenceClone observed(allocator);
  IREE_ASSERT_OK(observed.Clone(artifact_.contents));
  ASSERT_EQ(baseline.contents().data_length, observed.contents().data_length);
  EXPECT_TRUE(
      std::equal(baseline.contents().data,
                 baseline.contents().data + baseline.contents().data_length,
                 observed.contents().data));
}

// Both incoming values occupy the sole select register at the same branch.
TEST_F(ControllerTest, RetainsCompletedAndRejectedAllocationsWithoutAnEntry) {
  const std::string source = std::string(kTarget) + R"(@run() asm {
  program.run @worker, 0, 2
  return
}
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @worker() asm {
  low.func.call @overlap() : ()
  return
}
low.func.def target<amd.xdna.aie4.core>(@core) @overlap() asm {
  %ptr = mov.p 917504
  %left = low.func.call @read(%ptr) : (reg<aie4.p>) -> (reg<aie4.r>)
  %right = load.r.32 %ptr, 4
  %a = copy %left : reg<aie4.r> -> reg<aie4.rsel>
  %b = copy %right : reg<aie4.r> -> reg<aie4.rsel>
  low.br ^use(%a: reg<aie4.rsel>, %b: reg<aie4.rsel>)
^use(%first: reg<aie4.rsel>, %second: reg<aie4.rsel>):
  %x = copy %first : reg<aie4.rsel> -> reg<aie4.r>
  %y = copy %second : reg<aie4.rsel> -> reg<aie4.r>
  %sum = add.r %x, %y
  store.r.32 %sum, %ptr, 8
  return
}
low.func.def target<amd.xdna.aie4.core>(@core) @read(%ptr: reg<aie4.p>) -> (reg<aie4.r>) asm {
  %value = load.r.32 %ptr, 0
  return %value
}
)";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  const auto allocator = iree_allocator_system();
  loom_target_compile_report_initialize(allocator, &compile_report_);
  compile_report_.requested_detail_flags =
      LOOM_TARGET_COMPILE_REPORT_DETAIL_ALLOCATION_FAILURE_ROWS |
      LOOM_TARGET_COMPILE_REPORT_DETAIL_PRESSURE_ROWS;
  DiagnosticEmissionCapture capture;
  bool emitted = false;
  IREE_ASSERT_OK(Compile(module.get(), capture.emitter(), &compile_report_,
                         allocator, &emitted));
  EXPECT_FALSE(emitted);
  EXPECT_EQ(compile_report_.entry_rows.count, 0u);
  ASSERT_EQ(compile_report_.allocation_failure_rows.count, 1u);
  const auto* failure =
      static_cast<const loom_target_compile_report_allocation_failure_row_t*>(
          loom_target_compile_report_vec_const_rows(
              compile_report_.allocation_failure_rows.head));
  EXPECT_TRUE(
      iree_string_view_equal(failure->function_name, IREE_SV("overlap")));
  EXPECT_TRUE(
      iree_string_view_equal(failure->register_class, IREE_SV("aie4.rsel")));
  EXPECT_EQ(failure->peak_live_units, 2u);
  EXPECT_EQ(failure->budget_units, 1u);
  std::set<std::string> functions;
  for (auto* vec = compile_report_.pressure_rows.head; vec; vec = vec->next) {
    const auto* rows =
        static_cast<const loom_target_compile_report_pressure_row_t*>(
            loom_target_compile_report_vec_const_rows(vec));
    for (iree_host_size_t i = 0; i < vec->count; ++i) {
      functions.emplace(rows[i].function_name.data, rows[i].function_name.size);
    }
  }
  EXPECT_THAT(functions, ::testing::UnorderedElementsAre("read", "overlap"));
}

// Two nonadjacent placements share a worker larger than a controller page.
// Only column 0 switches workers and back. All three must start cold again
// in the second entry, even though the compiled images are shared.
TEST_F(ControllerTest, SharesWorkerChunksAndReplacesOnlyChangedPlacements) {
  const std::string group = R"(  program.group 3
  program.run @large, 0, 2
  program.run @tile, 1, 2
  program.run @large, 2, 2
)";
  std::string source = std::string(kTarget) + "@many() asm {\n" + group +
                       "  program.run @tile, 0, 2\n" + group + R"(  return
}
low.func.def retain target<amd.xdna.aie4.array>(@device) abi(array_program) @cold() asm {
)" + group + R"(  return
}
aie4.target<core> @core
)";
  const std::string body = R"(() asm {
  %base = mov.p 917504
  %left = load.x %base, 0
  %right = load.x %base, 64
  %state = broadcast.za %right
  %active = activate.zb %state
  %control = mov.rv8 777
  %result = mmul.i %left, %control, %active
  store.dm.low %result, %base, 256
  store.dm.high %result, %base, 384
)";
  const std::string definition =
      "low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) ";
  source += definition + "@tile" + body + "  return\n}\n";
  source += definition + "@large" + body;
  constexpr uint32_t kStores = 2048;
  for (uint32_t i = 0; i < kStores; ++i) {
    source += "  store.dm.high %result, %base, 384\n";
  }
  source += "  return\n}\n";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  bool emitted = false;
  IREE_ASSERT_OK(
      Compile(module.get(), {}, nullptr, iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  const auto target = iree_hal_amd_xdna_image_target_aie4(3, 6);
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      artifact_.contents, &target, iree_allocator_system(), &image_));
  const auto* tables = iree_hal_amd_xdna_image_tables(image_);
  ASSERT_EQ(tables->header.entry_count, 2u);

  // Native program including delay slots and fetch padding.
  constexpr uint8_t kWorker[] = {
      0xf8, 0x00, 0x00, 0x30, 0x00, 0x07, 0x00, 0x6a, 0x20, 0x61, 0xbc, 0xe6,
      0x04, 0x84, 0xbc, 0xe6, 0x0c, 0x80, 0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00,
      0x7c, 0xea, 0xe2, 0x0f, 0x7c, 0xea, 0x12, 0x9a, 0x0c, 0x00, 0x0c, 0x00,
      0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00, 0x7c, 0x29, 0x00, 0x00, 0x0c, 0x00,
      0x0c, 0x00, 0x0c, 0x00, 0xbc, 0x5c, 0x00, 0x88, 0xbc, 0x5c, 0x02, 0x8c,
      0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00, 0xbc, 0xfa, 0xbf, 0x17,
      0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00,
      0xbc, 0xfa, 0xbf, 0x07, 0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00,
      0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00,
      0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00,
      0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00, 0x0c, 0x00,
  };
  const std::vector<uint8_t> small(kWorker, kWorker + sizeof(kWorker));
  std::vector<uint8_t> large(kWorker, kWorker + 56);
  for (uint32_t i = 0; i < kStores; ++i) {
    large.insert(large.end(), {0xbc, 0x5c, 0x02, 0x8c});
  }
  large.insert(large.end(), kWorker + 56, kWorker + sizeof(kWorker));

  for (uint32_t entry = 0; entry < 2; ++entry) {
    const auto& allocation = tables->allocations[entry];
    std::vector<uint8_t> bytes(allocation.byte_length);
    IREE_ASSERT_OK(
        iree_hal_amd_xdna_image_load_allocation(image_, entry, bytes.data()));
    std::vector<uint8_t> loaded[3];
    constexpr uint32_t kColumns[] = {0, 1, 2, 0, 0, 1, 2};
    const uint32_t runs = entry == 0 ? 7 : 3;
    uint32_t enabled = 0, drained = 0, group_end = 3;
    for (uint32_t page = 0; page < allocation.load_count; ++page) {
      const auto* base =
          bytes.data() + page * IREE_XDNA_ELF_CONTROLLER_PAGE_SIZE;
      const uint32_t length = iree_unaligned_load_le_u16(base + 8);
      for (uint32_t i = 24; i < length;) {
        const uint32_t command = iree_unaligned_load_le_u32(base + i);
        if (command == 7) {
          break;
        }
        if ((command & 0xff) == 9) {
          EXPECT_EQ(enabled, drained);
          ASSERT_LT(drained, runs);
          uint32_t descriptor = 16 + (command >> 16);
          ASSERT_LE(descriptor + 16, length);
          const uint32_t first =
              iree_unaligned_load_le_u32(base + descriptor + 8);
          const uint32_t copies = drained == 0 && (first >> 25) != 1 ? 2 : 1;
          const uint32_t payload = descriptor + 16 * copies;
          const uint32_t size =
              (iree_unaligned_load_le_u32(base + descriptor) & 0xffff) * 4;
          ASSERT_LE(payload + size, length);
          for (uint32_t copy = 0; copy < copies; ++copy, descriptor += 16) {
            const auto* bd = base + descriptor;
            const uint32_t flags = copy + 1 < copies ? 0x50000 : 0x40000;
            EXPECT_EQ(iree_unaligned_load_le_u32(bd), flags | (size / 4));
            EXPECT_EQ(iree_unaligned_load_le_u32(bd + 4), payload - descriptor);
            EXPECT_EQ(iree_unaligned_load_le_u32(bd + 12), 0u);
            const uint32_t address = iree_unaligned_load_le_u32(bd + 8);
            const uint32_t column = address >> 25;
            ASSERT_LT(column, 3u);
            if (drained) {
              EXPECT_EQ(column, 0u);
            }
            EXPECT_EQ(address,
                      0x680000u + (column << 25) + loaded[column].size());
            loaded[column].insert(loaded[column].end(), base + payload,
                                  base + payload + size);
          }
          i += 4;
        } else {
          ASSERT_TRUE(command == 3 || command == 0x14);
          ASSERT_LE(i + 16, length);
          const uint32_t address = iree_unaligned_load_le_u32(base + i + 4);
          const uint32_t mask = iree_unaligned_load_le_u32(base + i + 8);
          const uint32_t value = iree_unaligned_load_le_u32(base + i + 12);
          if (command == 3 && mask == 1) {
            ASSERT_LT(enabled, group_end);
            ASSERT_LT(enabled, runs);
            if (enabled == drained) {
              EXPECT_EQ(loaded[0], drained == 3 ? small : large);
              EXPECT_EQ(loaded[1], small);
              EXPECT_EQ(loaded[2], large);
            }
            EXPECT_EQ(address, 0x6a3000u + (kColumns[enabled] << 25));
            EXPECT_EQ(value, 1u);
            ++enabled;
          } else if (command == 0x14) {
            EXPECT_EQ(enabled, group_end);
            ASSERT_LT(drained, runs);
            EXPECT_EQ(address, 0x6a3004u + (kColumns[drained] << 25));
            EXPECT_EQ(mask, 1u << 20);
            EXPECT_EQ(value, mask);
            if (++drained == group_end) {
              group_end = drained == 3 ? 4 : 7;
              loaded[0].clear();
            }
          }
          i += 16;
        }
      }
      // No page transition can split the enables or waits of a group.
      EXPECT_EQ(enabled, drained);
    }
    EXPECT_EQ(drained, runs);
  }
}

TEST_F(ControllerTest, RejectsUnknownLayoutBeforeEmission) {
  const std::string source =
      std::string(kTarget) +
      "abi_layout({foo = 7}) @invalid() asm { return }\n";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  DiagnosticEmissionCapture capture;
  const loom_low_verify_options_t options = {
      .descriptor_registry = &low_registry_.registry,
      .emitter = capture.emitter(),
      .provider_list = loom_aie4_target_provider.low_verify_provider_list,
  };
  auto scratch = loom_low_verify_scratch_for_module(module.get());
  loom_low_verify_result_t result = {};
  IREE_ASSERT_OK(
      loom_low_verify_module(module.get(), &options, &scratch, &result));
  ASSERT_EQ(capture.emissions.size(), 1u);
  EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_030);
}

// Full and partial fetch-group idle packets from the native assembler.
constexpr std::initializer_list<uint8_t> kFullIdle = {
    0x7f, 0x00, 0x00, 0x0a, 0x01, 0x00, 0x58, 0x97, 0xf0, 0xf9, 0xbf,
    0x37, 0xeb, 0xd2, 0xc1, 0x97, 0x01, 0x7e, 0x7a, 0x03, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
constexpr std::initializer_list<uint8_t> kPartialIdle = {
    0x7e, 0x00, 0x00, 0x0a, 0x01, 0x00, 0x58, 0x97, 0xf0, 0xf9,
    0xbf, 0x37, 0xeb, 0xd2, 0xc1, 0x97, 0x01, 0x7e, 0x7a, 0x03};

// Duplicate one accumulator half into an aligned pair, then keep both
// halves live across a loop. Compare the complete worker against the
// native assembler encoding, including delay slots and fallthroughs.
TEST_F(ControllerTest, PlacesAccumulatorCopyAndAlignedLoop) {
  const std::string source = std::string(kTarget) + R"(@repeat() asm {
  program.run @tile, 0, 2
  return
}
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @tile() asm {
  %base = mov.p 917504
  %half = load.cm %base, 0
  %pair = concat(%half, %half) : (reg<aie4.cm>, reg<aie4.cm>) -> reg<aie4.cm x2>
  %start = mov.r 4
  low.br ^loop(%start: reg<aie4.r>)
^loop(%remaining: reg<aie4.r>):
  %next = add.r.imm %remaining, -1
  store.dm.low %pair, %base, 256
  low.cond_br %next, ^body, ^exit : reg<aie4.r>
^body:
  low.br ^loop(%next: reg<aie4.r>)
^exit:
  store.dm.high %pair, %base, 384
  return
}
)";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  bool emitted = false;
  IREE_ASSERT_OK(
      Compile(module.get(), {}, nullptr, iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  std::vector<uint8_t> expected(192);
  for (size_t i = 0; i < expected.size(); i += 2) {
    expected[i] = 0x0c;  // Architectural NOP.
  }
  const auto packet = [&](size_t address,
                          std::initializer_list<uint8_t> bytes) {
    std::copy(bytes.begin(), bytes.end(), expected.begin() + address);
  };
  // MOVA R0, 4 and MOVXM P0, 0xe0000.
  packet(0x00, {0xf8, 0x00, 0x00, 0x30, 0x00, 0x07, 0x00, 0x2a, 0x80, 0x00});
  // VLDA CMAL0, [P0].
  packet(0x0a, {0x3c, 0x2e, 0x00, 0x80});
  // VMOV CMAH0, CMAL0.
  packet(0x18, {0x7c, 0x98, 0x00, 0x04});
  // Widen the last of three drain cycles to align the loop entry.
  packet(0x20, kFullIdle);
  // VST CMAL0, [P0 + 256] and ADDM.NC R0, R0, -1.
  packet(0x40, {0x44, 0x00, 0xf0, 0x0f, 0x02, 0x5c, 0x00, 0x88});
  // JZ R0, 0x80.
  packet(0x48, {0xf4, 0x00, 0x00, 0x03, 0x00, 0x40, 0x00, 0x00});
  // J 0x40.
  packet(0x5a, {0xf4, 0x00, 0x00, 0x03, 0x08, 0x20, 0x00, 0x00});
  // Three short idles, NOPX and a wide idle fill exactly five delay slots.
  packet(0x68, {0xbc, 0xfa, 0xbf, 0x37});
  packet(0x6c, kPartialIdle);
  // VST CMAH0, [P0 + 384].
  packet(0x80, {0xbc, 0x5c, 0x02, 0x8c});
  // DONE.
  packet(0x8c, {0xbc, 0xfa, 0xbf, 0x17});
  // RET LR.
  packet(0x9c, {0xbc, 0xfa, 0xbf, 0x07});
  const auto target = iree_hal_amd_xdna_image_target_aie4(3, 6);
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      artifact_.contents, &target, iree_allocator_system(), &image_));
  const auto& job = iree_hal_amd_xdna_image_tables(image_)->allocations[0];
  std::vector<uint8_t> page(job.byte_length);
  IREE_ASSERT_OK(
      iree_hal_amd_xdna_image_load_allocation(image_, 0, page.data()));
  EXPECT_NE(
      std::search(page.begin(), page.end(), expected.begin(), expected.end()),
      page.end());
}

class LoopTest : public ControllerTest {
 protected:
  // Omit the loop fact to exercise software control. An explicit capacity
  // models a smaller available region in the tile's instruction memory.
  void Encode(iree_string_view_t source, uint32_t header_index,
              uint32_t trip_count, uint32_t capacity,
              iree_const_byte_span_t* out_contents) {
    ModulePtr module;
    IREE_ASSERT_OK(ParseModule(source, &module));
    const auto id = loom_module_find_symbol(
        module.get(), loom_module_lookup_string(module.get(), IREE_SV("tile")));
    const auto function = loom_func_like_cast(
        module.get(), module->symbols.entries[id].defining_op);
    loom_target_function_version_t version = {
        .base =
            {
                .type = &loom_target_function_version_type,
                .function = function,
            },
    };
    if (trip_count) {
      const auto* header =
          loom_region_block(loom_func_like_body(function), header_index);
      IREE_ASSERT_OK(loom_low_loop_execution_map_allocate(
          &scratch_arena_, &version.loop_execution));
      IREE_ASSERT_OK(loom_low_loop_execution_map_insert(
          version.loop_execution, header->last_op,
          {
              .trip_count = trip_count,
              .count_kind = LOOM_LOW_LOOP_EXECUTION_COUNT_EXACT,
          }));
    }
    loom_function_version_t* handle = &version.base;
    const loom_function_version_list_t versions = {
        .values = &handle,
        .count = 1,
    };
    loom_xdna_sources_t sources = {};
    loom_symbol_fact_table_initialize(&sources.symbols, &scratch_arena_);
    IREE_ASSERT_OK(loom_target_function_version_snapshot_build(
        module.get(), &versions, &scratch_arena_, &sources.versions));
    const loom_target_emit_request_t request = {
        .low_descriptor_registry = &low_registry_.registry,
        .module = module.get(),
        .scratch_arena = &scratch_arena_,
    };
    auto memory =
        loom_xdna_array_tile_facts(&loom_aie4_partitions[0], {0, 2})->memory;
    if (capacity) {
      memory.program_capacity = capacity;
    }
    loom_aie4_workers_t workers = {.sources = &sources};
    const loom_aie4_worker_image_t* image = nullptr;
    IREE_ASSERT_OK(loom_aie4_worker_image(&request, &workers, function.op,
                                          loom_func_like_callee(function),
                                          &memory, &image));
    ASSERT_NE(image, nullptr);
    *out_contents = image->contents;
  }
};

// The small body must still honor the distance from the preceding jump
// to LE. Only the loop control should change when program memory is tight.
TEST_F(LoopTest, FitsCountedLoopOrRetainsSoftwareControl) {
  constexpr char kSource[] = R"(
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @tile() asm {
  %start = mov.r.long 2051
  low.cond_br %start, ^preheader, ^exit : reg<aie4.r>
^preheader:
  low.br ^loop(%start: reg<aie4.r>)
^loop(%remaining: reg<aie4.r>):
  low.cond_br %remaining, ^body, ^exit : reg<aie4.r>
^body:
  %next = add.r.imm %remaining, -1
  low.br ^loop(%next: reg<aie4.r>)
^exit:
  return
}
)";
  iree_const_byte_span_t software;
  ASSERT_NO_FATAL_FAILURE(
      Encode(IREE_SV(kSource), 2, /*trip_count=*/0, /*capacity=*/0, &software));
  iree_const_byte_span_t hardware;
  ASSERT_NO_FATAL_FAILURE(
      Encode(IREE_SV(kSource), 2, 2051, /*capacity=*/0, &hardware));
  // Complete native assembler output. JZ skips to DONE at 0x100. The
  // four full idle packets before LS run once, the one at LE on every trip.
  std::vector<uint8_t> expected(0x120);
  for (size_t i = 0; i < expected.size(); i += 2) {
    expected[i] = 0x0c;
  }
  const auto packet = [&](size_t address,
                          std::initializer_list<uint8_t> bytes) {
    std::copy(bytes.begin(), bytes.end(), expected.begin() + address);
  };
  // MOVXM R0, 2051 and JZ R0, 0x100.
  packet(0x00, {0xf4, 0x00, 0x00, 0x06, 0x10, 0x08, 0x00, 0x00});
  packet(0x08, {0xf4, 0x00, 0x00, 0x03, 0x00, 0x80, 0x00, 0x00});
  // MOVXM LS, 0xc0 then MOVXM LE, 0xe0 then MOVXM LC, 2051.
  packet(0x1a, {0xf4, 0x00, 0x00, 0x03, 0x14, 0x60, 0x00, 0x00});
  packet(0x22, {0xf4, 0x00, 0x00, 0x03, 0x10, 0x70, 0x00, 0x00});
  packet(0x2a, {0xf4, 0x00, 0x00, 0x06, 0xe0, 0x09, 0x00, 0x00});
  packet(0x32, {0x55, 0x03, 0x60, 0x5d, 0x3a, 0x58, 0x97, 0xf0, 0xf9, 0xbf,
                0x37, 0x7e, 0x7a, 0x03});
  for (uint32_t address : {0x40u, 0x60u, 0x80u, 0xa0u, 0xe0u}) {
    packet(address, kFullIdle);
  }
  // ADDM.NC R0, R0, -1 and three idle packets before LE.
  packet(0xc0, {0x7c, 0xf0, 0x0f, 0x02});
  packet(0xc6, {0x30, 0xff, 0xf7, 0xe6, 0xcb, 0x00});
  packet(0xcc, kPartialIdle);
  // DONE and RET LR.
  packet(0x100, {0xbc, 0xfa, 0xbf, 0x17});
  packet(0x110, {0xbc, 0xfa, 0xbf, 0x07});
  EXPECT_EQ(expected, std::vector<uint8_t>(
                          hardware.data, hardware.data + hardware.data_length));

  ASSERT_LT(software.data_length, hardware.data_length);
  iree_const_byte_span_t compact;
  ASSERT_NO_FATAL_FAILURE(Encode(IREE_SV(kSource), 2, 2051,
                                 static_cast<uint32_t>(software.data_length),
                                 &compact));
  EXPECT_TRUE(std::equal(software.data, software.data + software.data_length,
                         compact.data, compact.data + compact.data_length));
}

// Both workers add 2 to an initial 1 four times and store 9. Reading
// the previous sum in the first add requires a recurring wait. Reading
// it four cycles later in the second add lets the next iteration start
// immediately. Compare the complete native assembler images.
TEST_F(LoopTest, WaitsForCarriedSumAtItsFirstRead) {
  for (bool early : {true, false}) {
    std::string source = R"(
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @tile() asm {
  %start = mov.r.long 4
  %bits = mov.r.long 1065353216
  %seed = copy %bits : reg<aie4.r> -> reg<aie4.rs8>
  low.br ^loop(%start: reg<aie4.r>, %seed: reg<aie4.rs8>)
^loop(%remaining: reg<aie4.r>, %sum: reg<aie4.rs8>):
  low.cond_br %remaining, ^body, ^exit : reg<aie4.r>
^body:
  %next = add.r.imm %remaining, -1
)";
    if (early) {
      source += R"(
  %a = add.f %sum, %seed
  %b = add.f %a, %seed
)";
    } else {
      source += R"(
  %a = add.f %seed, %seed
  %b = add.f %a, %sum
)";
    }
    source += R"(
  low.br ^loop(%next: reg<aie4.r>, %b: reg<aie4.rs8>)
^exit:
  %address = mov.p 917504
  %out = copy %sum : reg<aie4.rs8> -> reg<aie4.r>
  store.r.32 %out, %address, 0
  return
}
)";
    iree_const_byte_span_t image;
    ASSERT_NO_FATAL_FAILURE(Encode(iree_make_cstring_view(source.c_str()), 1, 4,
                                   /*capacity=*/0, &image));
    // R3 = 4, R0 = 1.0, R1 = R0. LS = 0x40, LE = 0x60, LC = 4.
    std::vector<uint32_t> expected = {
        0x080000f4, 0x000000d0, 0x000000f4, 0x3f800010, 0x0a07ca7c, 0x00f4000c,
        0x20140300, 0x00f40000, 0x30100300, 0x00f40000, 0x01e00800, 0x428d0000,
        0x0cbe0000, 0x583a5d60, 0xbff9f097, 0x037a7e37};
    if (early) {
      // ADD.F R1, R1, R0 twice, then drain through the idle LE.
      expected.insert(expected.end(),
                      {0x20008a94, 0x1a3ff001, 0x000c000c, 0x115c000c,
                       0x000c2400, 0x000c000c, 0xff30000c, 0x00cbe6f7,
                       0x0a00007f, 0x97580001, 0x37bff9f0, 0x97c1d2eb,
                       0x037a7e01, 0x00000000, 0x00000000, 0x00000000});
    } else {
      // ADD.F R2, R0, R0. Widen one idle to align ADD.F R1, R2, R1
      // at LE. Six drain cycles follow the final iteration.
      expected.insert(
          expected.end(),
          {0x00008a94, 0x1a3ff002, 0x0a00007e, 0x97580001, 0x37bff9f0,
           0x97c1d2eb, 0x037a7e01, 0x000c000c, 0x8a00007f, 0x97594002,
           0x37bff9f0, 0x97c1d2eb, 0x037a7e01, 0x00000000, 0x00000000,
           0x00000000, 0x000c000c, 0x000c000c, 0x000c000c});
    }
    // MOVXM P0, 0xe0000, ST R1, [P0, #0], DONE and RET LR.
    expected.insert(
        expected.end(),
        {0x000000f4, 0x000e0060, 0x800598bc, 0x000c000c, 0x000c000c, 0x17bffabc,
         0x000c000c, 0x000c000c, 0x000c000c, 0x07bffabc});
    expected.resize(48, 0x000c000c);
    ASSERT_EQ(expected.size() * sizeof(uint32_t), image.data_length);
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_EQ(expected[i],
                iree_unaligned_load_le_u32(image.data + i * sizeof(uint32_t)))
          << "early read " << early << " word " << i;
    }
  }
}

// The 80-byte allocation needs 128 bytes at the top of the aperture.
// Both runs share one image. Their resident prefixes are independent.
TEST_F(ControllerTest, AdmitsAlignedLocalStorageOnEveryPlacement) {
  const uint32_t capacity =
      loom_xdna_array_tile_facts(&loom_aie4_partitions[2], {0, 2})
          ->memory.local_capacity;
  for (uint32_t resident : {capacity - 127, capacity - 128}) {
    const std::string source = std::string(kTarget) + R"(@copy() asm {
  program.group 2
  program.run @tile, 0, 2
  program.run @tile, 1, 2 {storage_bytes = )" +
                               std::to_string(resident) + R"(}
  return
}
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @tile() asm {
  %storage = storage {byte_length = 80, byte_alignment = 64} : low.storage<private>
  %scratch = storage_address %storage : low.storage<private> -> reg<aie4.p>
  %base = mov.p 917504
  %value = load.x %base, 0
  store.x %value, %scratch, 0
  return
}
)";
    ModulePtr module;
    IREE_ASSERT_OK(
        ParseModule(iree_make_cstring_view(source.c_str()), &module));
    DiagnosticEmissionCapture capture;
    bool emitted = false;
    IREE_ASSERT_OK(Compile(module.get(), capture.emitter(), nullptr,
                           iree_allocator_system(), &emitted));
    if (resident == capacity - 128) {
      EXPECT_TRUE(emitted);
      EXPECT_TRUE(capture.emissions.empty());
    } else {
      EXPECT_FALSE(emitted);
      ASSERT_EQ(capture.emissions.size(), 1u);
      EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_049);
    }
  }
}

// Place a word from each pair in the top bank and its peer just below it.
// Both pairs must fit when only two words of the lower bank are available.
TEST_F(ControllerTest, ReusesBanksAcrossIndependentConstantPairs) {
  const auto& memory =
      loom_xdna_array_tile_facts(&loom_aie4_partitions[2], {0, 2})->memory;
  const uint32_t top =
      memory.local_capacity - memory.local_capacity / memory.bank_count;
  for (uint32_t resident : {top - 8, top - 4}) {
    const std::string source = std::string(kTarget) + R"(@run() asm {
  program.run @tile, 0, 2 {storage_bytes = )" +
                               std::to_string(resident) + R"(}
  return
}
global.rodata.def @a = conflicts([@b]) bytes("01000000")
global.rodata.def @b = conflicts([@a]) bytes("02000000")
global.rodata.def @c = conflicts([@d]) bytes("03000000")
global.rodata.def @d = conflicts([@c]) bytes("04000000")
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @tile() asm {
  %out = mov.p 917504
  %p = mov.local-address @a
  %q = mov.local-address @b
  %r = mov.local-address @c
  %s = mov.local-address @d
  %left = load.r.32 %p, 0
  %right = load.r.32 %q, 0
  %first = load.r.32 %r, 0
  %second = load.r.32 %s, 0
  store.r.32 %left, %out, 0
  store.r.32 %right, %out, 4
  store.r.32 %first, %out, 8
  store.r.32 %second, %out, 12
  return
}
)";
    ModulePtr module;
    IREE_ASSERT_OK(
        ParseModule(iree_make_cstring_view(source.c_str()), &module));
    DiagnosticEmissionCapture capture;
    bool emitted = false;
    IREE_ASSERT_OK(Compile(module.get(), capture.emitter(), nullptr,
                           iree_allocator_system(), &emitted));
    loom_target_emit_artifact_release(&artifact_);
    if (resident == top - 8) {
      EXPECT_TRUE(emitted);
      EXPECT_TRUE(capture.emissions.empty());
    } else {
      EXPECT_FALSE(emitted);
      ASSERT_EQ(capture.emissions.size(), 1u);
      EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_049);
    }
  }
}

// Each call and its delay slots span one aligned fetch. The entry tail and
// empty helper take one fetch each. Exercise the last usable group, then
// overflow first in the linked helper and finally in the entry alone.
TEST_F(ControllerTest, KeepsLinkedCodeBelowTheInstructionFetchReserve) {
  constexpr uint32_t kCodeBytes = 0x7f00;
  constexpr uint32_t kCalls = kCodeBytes / LOOM_AIE4_FETCH_BYTES - 2;
  std::string source = std::string(kTarget) + R"(@execute() asm {
  program.run @tile, 0, 2
  return
}
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) @helper() asm {
  return
}
low.func.def target<amd.xdna.aie4.core>(@core) @tile() asm {
)";
  for (uint32_t i = 0; i < kCalls; ++i) {
    source += "  low.func.call @helper() : ()\n";
  }
  for (uint32_t extra = 0; extra < 3; ++extra) {
    SCOPED_TRACE(extra);
    const std::string program = source + "  return\n}\n";
    ModulePtr module;
    IREE_ASSERT_OK(
        ParseModule(iree_make_cstring_view(program.c_str()), &module));
    DiagnosticEmissionCapture capture;
    bool emitted = false;
    IREE_ASSERT_OK(Compile(module.get(), capture.emitter(), nullptr,
                           iree_allocator_system(), &emitted));
    if (extra == 0) {
      ASSERT_TRUE(emitted);
      loom_target_emit_artifact_release(&artifact_);
    } else {
      EXPECT_FALSE(emitted);
      ASSERT_EQ(capture.emissions.size(), 1u);
      const auto& rejection = capture.emissions.front();
      EXPECT_EQ(rejection.error, LOOM_ERR_XDNA_058);
      EXPECT_EQ(rejection.string_params, std::vector<std::string>{"tile"});
      EXPECT_EQ(rejection.u64_params,
                (std::vector<uint64_t>{kCodeBytes + LOOM_AIE4_FETCH_BYTES,
                                       kCodeBytes}));
    }
    source += "  low.func.call @helper() : ()\n";
  }
}

// Each reachable helper has one statically placed frame. A recursive helper
// would overwrite its own saved link and private storage on its second entry.
TEST_F(ControllerTest, DiagnosesRecursiveHelperAtItsDefinition) {
  const std::string source = std::string(kTarget) + R"(@execute() asm {
  program.run @tile, 0, 2
  return
}
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) @tile() asm {
  low.func.call @recur() : ()
  return
}
low.func.def target<amd.xdna.aie4.core>(@core) @recur() asm {
  low.func.call @recur() : ()
  return
}
)";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  const auto id = loom_module_find_symbol(
      module.get(), loom_module_lookup_string(module.get(), IREE_SV("recur")));
  DiagnosticEmissionCapture capture;
  bool emitted = false;
  IREE_ASSERT_OK(Compile(module.get(), capture.emitter(), nullptr,
                         iree_allocator_system(), &emitted));
  EXPECT_FALSE(emitted);
  ASSERT_EQ(capture.emissions.size(), 1u);
  EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_051);
  EXPECT_EQ(capture.emissions[0].op, module->symbols.entries[id].defining_op);
}

TEST_F(ControllerTest, RejectsIncompatiblePhysicalOperands) {
  for (const char* body : {
           R"(  low.cond_br %value, ^store, ^exit : reg<aie4.x>
^store:
  store.x %value, %base, 64
  low.br ^exit
^exit:
)",
           R"(  %other = move %value : reg<aie4.x> -> reg<aie4.cm>
  %pair = concat(%other, %other) : (reg<aie4.cm>, reg<aie4.cm>) -> reg<aie4.cm x2>
  store.dm.low %pair, %base, 128
)",
       }) {
    SCOPED_TRACE(body);
    const std::string source = std::string(kTarget) + R"(@invalid() asm {
  program.run @tile, 0, 2
  return
}
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @tile() asm {
  %base = mov.p 917504
  %value = load.x %base, 0
)" + body + "  return\n}\n";
    ModulePtr module;
    IREE_ASSERT_OK(
        ParseModule(iree_make_cstring_view(source.c_str()), &module));
    DiagnosticEmissionCapture capture;
    bool emitted = false;
    IREE_ASSERT_OK(Compile(module.get(), capture.emitter(), nullptr,
                           iree_allocator_system(), &emitted));
    EXPECT_FALSE(emitted);
    ASSERT_EQ(capture.emissions.size(), 1u);
    EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_051);
  }
}

// A later launch cannot supply a blocked core, even on the correct tile.
// Vertically adjacent tiles can only exchange records towards row zero.
TEST_F(ControllerTest, RejectsDisconnectedCascadePorts) {
  for (const char* placements : {
           "program.run @send, 0, 3\nprogram.run @receive, 0, 2",
           "program.group 2\nprogram.run @send, 0, 2\n"
           "program.run @receive, 0, 3",
           "program.run @receive, 0, 5",
       }) {
    SCOPED_TRACE(placements);
    const std::string source =
        std::string(kTarget) + "@invalid() asm {\n" + placements + R"(
  return
}
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @send() asm {
  %base = mov.p 917504
  %value = load.x %base, 0
  %port = mov.mcden 1
  vmov.mcd %value, %port
  return
}
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @receive() asm {
  %port = mov.scden 1
  %value = vmov.scd %port
  return
}
)";
    ModulePtr module;
    IREE_ASSERT_OK(
        ParseModule(iree_make_cstring_view(source.c_str()), &module));
    DiagnosticEmissionCapture capture;
    bool emitted = false;
    IREE_ASSERT_OK(Compile(module.get(), capture.emitter(), nullptr,
                           iree_allocator_system(), &emitted));
    EXPECT_FALSE(emitted);
    ASSERT_EQ(capture.emissions.size(), 1u);
    EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_051);
  }
}

TEST_F(ControllerTest, RejectsInvalidTransfersAndCoreReferences) {
  for (const char* instruction : {
           "dma.load 0, 0, 3, 2, 0, 4",
           "dma.store 0, 0, 1, 5, 131068, 8",
           "dma.load 1, 0, 0, 2, 0, 4",
           "dma.load 0, 0, 0, 2, 0, 16 {word_d0_wrap = 1}",
           "dma.load 0, 0, 0, 2, 0, 16 {word_d1_wrap = 1, word_d2_step = 2}",
           "dma.load 0, 0, 0, 2, 0, 16 {word_d0_wrap = 3, word_d1_step = 8}",
           "dma.load 0, 0, 0, 2, 0, 16 {word_d0_wrap = 1, word_d1_step = "
           "4194304}",
           "dma.load 0, 0, 0, 2, 0, 32768 {word_d0_wrap = 4096, word_d1_step = "
           "8192}",
           "dma.store 0, 144115188075855860, 0, 2, 0, 8 {word_d0_wrap = 1, "
           "word_d1_step = 3}",
           "dma.group 0",
           "dma.group 4294967295\ndma.load 0, 0, 0, 1, 0, 4",
           "dma.group 2\ndma.store 0, 0, 0, 1, 0, 4\nprogram.run @tile, 0, 2",
           "dma.group 2\ndma.group 1\ndma.load 0, 0, 0, 1, 0, 4",
           "program.run 0, 0, 2",
           "program.run @invalid, 0, 1",
           "program.run @invalid, 0, 2",
           "program.address 0, 0",
           "program.run @tile, 0, 2 {storage_bytes = 16}\nprogram.address 1, 0",
           "program.run @tile, 0, 2 {storage_bytes = 16}\nprogram.address 0, 4",
           "program.run @tile, 0, 2 {storage_bytes = 16}\nprogram.address 0, "
           "16",
           "program.group 0",
           "program.group 4294967295",
           "program.group 2\nprogram.run @tile, 0, 2",
           "program.group 2\nprogram.run @tile, 0, 2\nprogram.run @tile, 0, 2",
           "program.group 2\ndma.load 0, 0, 0, 1, 0, 4",
           "column.begin",
           "column.end",
           "column.begin\ncolumn.begin\ncolumn.end\ncolumn.end",
       }) {
    SCOPED_TRACE(instruction);
    const std::string source =
        std::string(kTarget) +
        "abi_layout({binding_count = 1}) @invalid() asm {\n" + instruction +
        R"(
  return
}
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @tile() asm {
  return
}
)";
    ModulePtr module;
    IREE_ASSERT_OK(
        ParseModule(iree_make_cstring_view(source.c_str()), &module));
    DiagnosticEmissionCapture capture;
    bool emitted = false;
    IREE_ASSERT_OK(Compile(module.get(), capture.emitter(), nullptr,
                           iree_allocator_system(), &emitted));
    EXPECT_FALSE(emitted);
    ASSERT_EQ(capture.emissions.size(), 1u);
    EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_051);
  }
}

// All records share one relocated bank address. The furthest word can lie
// past the 32-bit displacement even before adding the wide layer origin.
TEST_F(ControllerTest, BoundsIndexedTraversalAtTheLargestDisplacement) {
  const std::string source = std::string(kTarget) + R"(@indexed() asm {
  program.run @tile, 0, 2
  fifo.load.indexed 0, 4294967296, 0, 16 {binding_stride = 32, capacity = 2, free_lock = 0, period = 2, records = 2, tile_stride = 16, value_column = 1, value_row = 3, value_offset = 8, value_maximum = 4294967292}
  return
}
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @tile() asm {
  %take = mov.r.long -2
  acq %take, 49
  %give = mov.r.long 2
  rel %give, 48
  return
}
)";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  bool emitted = false;
  IREE_ASSERT_OK(
      Compile(module.get(), {}, nullptr, iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  const auto target = iree_hal_amd_xdna_image_target_aie4(3, 6);
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      artifact_.contents, &target, iree_allocator_system(), &image_));
  const auto* tables = iree_hal_amd_xdna_image_tables(image_);
  const auto& entry = tables->entries[0];
  ASSERT_EQ(entry.binding_count, 1u);
  ASSERT_EQ(entry.dynamic_relocation_count, 1u);
  constexpr uint64_t kOrigin = UINT64_C(1) << 32;
  constexpr uint64_t kSpan = kOrigin - 4 + 32 + 16;
  EXPECT_EQ(tables->bindings[entry.first_binding].minimum_byte_length,
            kOrigin + kSpan);
  const auto& field = tables->relocations[entry.first_dynamic_relocation];
  EXPECT_EQ(field.addend, static_cast<int64_t>(kOrigin));
  EXPECT_EQ(field.maximum_value, (UINT64_C(1) << 57) - kSpan);
}

// The largest segment must fit at every selected origin. Concatenation
// occurs on the stream, so the binding need only cover one such span.
// Each 4096-word row exceeds a single shim wrap. Both rows must fit
// in one descriptor execution before the next selected origin.
TEST_F(ControllerTest, BindsEverySegmentAtTheSameWideOrigin) {
  const std::string source = std::string(kTarget) + R"(@segments() asm {
  program.run @tile, 0, 2
  fifo.load.segments 0, 4294967296, 0, 16384 {binding_stride = 32768, capacity = 4, free_lock = 0, period = 2, records = 4, tile_stride = 16384, value_column = 1, value_row = 3, value_offset = 8, value_extent = 4295016444, value_stride = 8}
  return
}
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @tile() asm {
  %take = mov.r.long -4
  acq %take, 49
  %give = mov.r.long 4
  rel %give, 48
  return
}
)";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  bool emitted = false;
  IREE_ASSERT_OK(
      Compile(module.get(), {}, nullptr, iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  const auto target = iree_hal_amd_xdna_image_target_aie4(3, 6);
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      artifact_.contents, &target, iree_allocator_system(), &image_));
  const auto* tables = iree_hal_amd_xdna_image_tables(image_);
  const auto& entry = tables->entries[0];
  ASSERT_EQ(entry.binding_count, 1u);
  ASSERT_EQ(entry.dynamic_relocation_count, 2u);
  constexpr uint64_t kOrigin = UINT64_C(1) << 32;
  constexpr uint64_t kSpan = kOrigin - 4 + 32768 + 16384;
  EXPECT_EQ(tables->bindings[entry.first_binding].minimum_byte_length,
            kOrigin + kSpan);
  for (uint32_t i = 0; i < entry.dynamic_relocation_count; ++i) {
    const auto& field = tables->relocations[entry.first_dynamic_relocation + i];
    EXPECT_EQ(field.addend, static_cast<int64_t>(kOrigin));
    EXPECT_EQ(field.maximum_value, (UINT64_C(1) << 57) - kSpan);
  }
}

std::string LoadTaskList(uint32_t records, uint32_t field, uint32_t width,
                         uint32_t scratch = 0) {
  return "fifo.load.list 0, 0, 0, 16 {capacity = 1, free_lock = 0, "
         "tile_stride = 16, binding_stride = 0, period = 1, records = " +
         std::to_string(records) +
         ", value_column = 0, value_row = 3, value_extent = 512, "
         "value_step = 1, value_count = 0, value_unit = 0, value_limit = 0, "
         "value_limit_stride = 0, value_stride = 8, value_offset = " +
         std::to_string(field) + ", value_width = " + std::to_string(width) +
         ", value_program = @writer, via_offset = " + std::to_string(scratch) +
         "}\n";
}

// The task writer borrows the last bytes of a selector core's SRAM.
// Both runs of the consumer need those bytes, even when its code is resident.
TEST_F(ControllerTest, RestoresBindingAddressesAfterTaskWriterAndOnReuse) {
  const uint32_t capacity =
      loom_xdna_array_tile_facts(&loom_aie4_partitions[2], {0, 3})
          ->memory.local_capacity;
  const std::string run =
      "program.run @tile, 0, 3 {storage_bytes = " + std::to_string(capacity) +
      "}\n";
  const std::string slot = ", " + std::to_string(capacity - 8) + "\n";
  const std::string source =
      std::string(kTarget) + "@read() asm {\n" + run + "program.address 1" +
      slot + LoadTaskList(4, 4, 4) + run + "program.address 2" + slot + R"(
  return
}
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @writer() asm {
  return
}
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @tile() asm {
  return
}
)";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  bool emitted = false;
  IREE_ASSERT_OK(
      Compile(module.get(), {}, nullptr, iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  const auto target = iree_hal_amd_xdna_image_target_aie4(3, 6);
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      artifact_.contents, &target, iree_allocator_system(), &image_));
  const auto* tables = iree_hal_amd_xdna_image_tables(image_);
  const auto& entry = tables->entries[0];
  ASSERT_EQ(entry.dynamic_relocation_count, 3u);
  const auto* fields = &tables->relocations[entry.first_dynamic_relocation];
  EXPECT_EQ(fields[0].kind, IREE_XDNA_ELF_RELOCATION_KIND_SHIM_ADDRESS_57);
  EXPECT_EQ(fields[0].source_ordinal, 0u);
  for (uint32_t i : {1u, 2u}) {
    EXPECT_EQ(fields[i].kind,
              IREE_XDNA_ELF_RELOCATION_KIND_CONTROLLER_ADDRESS_64);
    EXPECT_EQ(fields[i].source_ordinal, i);
  }
}

TEST_F(ControllerTest, RejectsUnrepresentableOrConflictingFifos) {
  const std::string run = "program.run @tile, 0, 2\n";
  const auto load = [](uint32_t free_lock, uint32_t slots = 2,
                       uint32_t count = 4, uint32_t period = 2,
                       uint32_t tile_stride = 16, uint32_t step = 16,
                       uint64_t offset = 0) {
    return "fifo.load 0, " + std::to_string(offset) + ", " +
           std::to_string(64 * free_lock) +
           ", 16 {free_lock = " + std::to_string(free_lock) +
           ", capacity = " + std::to_string(slots) +
           ", records = " + std::to_string(count) +
           ", period = " + std::to_string(period) +
           ", tile_stride = " + std::to_string(tile_stride) +
           ", binding_stride = " + std::to_string(step) + "}\n";
  };
  const auto indexed = [](uint32_t row, uint32_t offset, uint64_t base = 0) {
    return "fifo.store.indexed 0, " + std::to_string(base) +
           ", 0, 16 {free_lock = 0, capacity = 2, records = 2, period = 2, "
           "tile_stride = 16, binding_stride = 16, value_maximum = 4, "
           "value_column = 0, value_row = " +
           std::to_string(row) + ", value_offset = " + std::to_string(offset) +
           "}\n";
  };
  const auto replay = [](uint32_t offset) {
    return "fifo.replay 0, 0, 0, 16 {capacity = 1, free_lock = 0, "
           "records = 8, period = 4, tile_stride = 16, binding_stride = 32, "
           "via_offset = " +
           std::to_string(offset) + "}\n";
  };
  const auto drain = [](uint32_t offset) {
    return "fifo.drain 1, 0, 0, 16 {capacity = 1, free_lock = 0, "
           "records = 8, period = 8, tile_stride = 16, binding_stride = 32, "
           "via_offset = " +
           std::to_string(offset) + "}\n";
  };
  const auto preload = [](uint32_t windows) {
    return "fifo.preload 0, 0, 0, 16 {capacity = 1, free_lock = 0, "
           "period = 1, binding_stride = 0, tile_stride = 16, via_offset = 0, "
           "window_stride = 32, window_periods = 2, window_count = " +
           std::to_string(windows) +
           ", records = " + std::to_string(windows * 2) + "}\n";
  };
  const std::string pair = "program.group 2\n" + run;
  const std::string next = "program.run @tile, 0, 3\n";
  const auto segments = [&run](uint64_t extent = 1056, uint32_t period = 2) {
    return run +
           "fifo.load.segments 0, 0, 0, 16 {capacity = 2, free_lock = 0, "
           "period = " +
           std::to_string(period) +
           ", tile_stride = 16, binding_stride = 16, "
           "value_column = 1, value_row = 2, value_extent = " +
           std::to_string(extent) + ", value_stride = 8, ";
  };
  const std::string lengths =
      "records = 4096, value_offset = 0, words_offset = 4, words_stride = 8, ";
  const std::string selected =
      " 1, 0, 0, 16 {capacity = 1, free_lock = 0, records = 8, period = 4, "
      "tile_stride = 16, binding_stride = 16, value_column = 0, value_row = 3, "
      "value_offset = 0, value_extent = 256, via_offset = 0";
  const std::string receive =
      "fifo.receive 0, 0 {capacity = 1, free_lock = 0, tile_stride = 16}\n";
  const std::string link =
      "fifo.link 0, 1, 16 {records = 1, source_offset = 0, "
      "source_capacity = 1, source_stride = 16, source_lock = 0, "
      "sink_offset = 0, sink_capacity = 1, sink_stride = 16, sink_lock = 0}\n";
  const std::string interleave =
      "fifo.interleave 1, 0, 0, 16 {capacity = 1, free_lock = 0, records = 4, "
      "period = 4, tile_stride = 16, binding_stride = 32, via_offset = 0, "
      "via_part = 0}\n";
  const std::string send =
      "fifo.send 0, 0 {capacity = 1, free_lock = 0, tile_stride = 16}\n";
  const std::string store =
      "fifo.store 0, 0, 0, 16 {capacity = 1, free_lock = 0, records = 4, "
      "period = 4, tile_stride = 16, binding_stride = 16}\n";
  const std::string window =
      run +
      "fifo.load 0, 16, 0, 16 {capacity = 1, free_lock = 0, "
      "records = 24, period = 4, tile_stride = 16, binding_stride = 16, ";
  const std::string chain =
      run +
      "fifo.load.chain 0, 2 {capacity = 2, free_lock = 0, "
      "records = 65, tile_stride = 16}\n";
  const std::string fixed =
      "fifo.piece 0, 0, 8 {period = 1, binding_stride = 0}\n";
  for (const auto& schedule : {
           chain + fixed,                  // Missing second piece.
           chain + fixed + fixed + fixed,  // Unclaimed piece.
           // The second piece cannot move all 65 records in one issue.
           chain + fixed +
               "fifo.piece 0, 16, 8 {period = 65, binding_stride = 8}\n",
           // The start fits, but the final stride exceeds the address domain.
           chain + fixed +
               "fifo.piece 0, 144115188075855864, 8 "
               "{period = 5, binding_stride = 8}\n",
           run + LoadTaskList(4093, 4, 4),    // Four terminal tasks must fit.
           run + LoadTaskList(1, 2, 4),       // Unaligned selector.
           run + LoadTaskList(2, 4, 2),       // No half-word selector.
           run + LoadTaskList(2, 130996, 8),  // Selector overlaps arguments.
           run + LoadTaskList(4, 4, 4, 3145536),  // Token past column SRAM.
           run + "fifo.transpose 0\n" + LoadTaskList(1, 4, 4),
           run + "fifo.transpose 1\n" + store,
           // The single selected segment follows the terminal word.
           // The list fits but its packed payload overlaps the replay.
           pair + "fifo.transpose 2\n" + LoadTaskList(1, 4, 4) + next +
               replay(128),
           pair + replay(128) + next + "fifo.transpose 2\n" +
               LoadTaskList(1, 4, 4),
           // Four packed tasks and four terminals occupy bytes [0,192).
           // Their completion word conflicts even if no payload overlaps.
           pair + LoadTaskList(4, 4, 4) + next + replay(192),
           pair + replay(192) + next + LoadTaskList(4, 4, 4),
           pair + LoadTaskList(4, 4, 4) + next + LoadTaskList(4, 4, 4, 192),
           run + link,                    // Missing receiving worker.
           pair + next + load(1) + link,  // Overlapping receive credits.
           pair + store + next + link,    // Outgoing engine already occupied.
           load(0),                       // No worker.
           run + load(0) + load(1),       // Overlapping credit pairs.
           run + load(0) + load(2) + load(4),  // Only two receive engines.
           run + load(15),                     // Missing ready lock.
           run + load(0, 64),                  // Cannot initialize free count.
           run + load(0, 2, 0, 1),             // No records.
           run + load(0, 2, 1u << 30, 1u << 30),  // Shim length overflow.
           // A prime width of 4099 words cannot be split into shim wraps,
           // and 65 strided records cannot use the independent iterator.
           run + "fifo.load 0, 0, 0, 16396 {capacity = 1, free_lock = 0, "
                 "records = 65, period = 65, tile_stride = 16396, "
                 "binding_stride = 16400}\n",
           run + load(0, 2, UINT32_MAX, UINT32_MAX, 16, UINT32_MAX - 3,
                      UINT64_C(1) << 40),   // External reach would wrap.
           run + load(0, 2, 4, 3),          // Partial external period.
           run + load(0, 2, 4, 2, 8),       // Two live slots overlap.
           run + load(0, 2, 4, 2, 131056),  // Second slot hits private data.
           run + load(0, 2, 4, 2, 16, 1u << 24),
           run + load(0, 2, 4, 2, 16, 16, (UINT64_C(1) << 57) - 16),
           run + indexed(0, 0),           // Shim has no SRAM word.
           run + indexed(2, 2),           // Split word.
           run + indexed(2, 128 * 1024),  // Outside compute SRAM.
           run + indexed(2, 0, (UINT64_C(1) << 57) - 32),
           // A fixed segment occupies two records. A counted segment
           // transfers at least one, even for its shortest legal count.
           segments(16) + "records = 8, value_offset = 0}\n",
           segments(12) + "records = 8, value_offset = 0, words_offset = 4, "
                          "words_stride = 8}\n",
           // Two runs of two words at an eight-word pitch reach byte 40.
           // A fixed two-record segment adds its 16-byte binding stride.
           segments(52) + "records = 8, value_offset = 0, word_d0_wrap = 2, "
                          "word_d1_step = 8}\n",
           segments(36) + "records = 8, value_offset = 0, word_d0_wrap = 2, "
                          "word_d1_step = 8, words_offset = 4, "
                          "words_stride = 8}\n",
           segments() + "records = 8, value_offset = 0, word_d1_step = 8, "
                        "words_offset = 4, words_stride = 8}\n",
           // A drain writes once. Its optional live word must be aligned.
           run + "fifo.drain.indexed" + selected + "}\n",
           run + "fifo.replay.indexed" + selected + ", words_offset = 2}\n",
           segments() + "records = 34, value_offset = 0}\n",
           segments() + "records = 8, value_offset = 131048}\n",
           segments() + "records = 8, value_offset = 0, words_stride = 8}\n",
           segments() + "records = 8, value_offset = 0, words_offset = 4, "
                        "words_stride = 2}\n",
           segments() + "records = 8, value_offset = 0, words_offset = 131052, "
                        "words_stride = 8}\n",
           // Incomplete selectors, a partial row, and a four-byte shortfall
           // even at the smallest live count (4096 words in 16 rows).
           segments() + "records = 8, value_offset = 0, window_count = 2, "
                        "window_stride = 64}\n",
           segments(65536, 2048) + lengths + "window_count = 16}\n",
           segments(65536, 2048) + lengths +
               "window_count = 3, window_stride = 4096}\n",
           segments(15 * 4096 + 1020, 2048) + lengths +
               "window_count = 16, window_stride = 4096}\n",
           window + "window_stride = 64, word_d0_wrap = 2, word_d1_step = 8}\n",
           window + "window_count = 3, window_periods = 2}\n",
           window +
               "window_count = 4, window_periods = 2, window_stride = 64}\n",
           window +
               "window_count = 3, window_periods = 2, window_stride = 63}\n",
           window + "window_count = 3, window_periods = 2, window_stride = " +
               std::to_string((UINT64_C(1) << 56) - 32) + "}\n",
           run + replay(2),                     // Misaligned staging address.
           run + replay(3 * 1024 * 1024 - 60),  // Last word outside SRAM.
           run + preload(257),  // Exceeds the column DMA's iteration wrap.
           pair + preload(3) + next + drain(44),  // Last word of window three.
           pair + replay(0) + next + replay(60),
           run + drain(3 * 1024 * 1024 - 124),
           pair + replay(0) + next + drain(60),
           pair + drain(0) + next + replay(124),
           pair + drain(0) + next + drain(124),
           run + receive,                   // No sender yet.
           run + load(2) + receive,         // Same core.
           run + load(0) + next + receive,  // Sender has already drained.
           pair + load(0) + next + receive + load(0),  // Credit collision.
           pair + store + next + receive,  // An output has no siblings.
           pair + drain(0) + next + receive,
           run + interleave,  // Missing second producer.
           pair + store + next + send,
           pair + interleave + "program.run @tile, 1, 3\n" + send,
           "program.group 3\n" + run + interleave + next + send +
               "program.run @tile, 0, 4\n" + send,  // Third producer.
           "program.group 3\n" + run + interleave + next + send +
               "program.run @tile, 0, 4\n" + replay(60),  // Last scratch word.
           "program.group 3\n" + run + load(0) + next + receive +
               "program.run @tile, 0, 4\n"
               "fifo.receive 1, 0 {capacity = 1, free_lock = 0, tile_stride = "
               "16}\n",
       }) {
    SCOPED_TRACE(schedule);
    const std::string source =
        std::string(kTarget) + "@invalid() asm {\n" + schedule + R"(
  return
}
aie4.target<core> @core
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @writer() asm {
  return
}
low.func.def target<amd.xdna.aie4.core>(@core) abi(object_function) @tile() asm {
  %storage = storage {byte_length = 64, byte_alignment = 64} : low.storage<private>
  %scratch = storage_address %storage : low.storage<private> -> reg<aie4.p>
  %value = mov.r 1
  store.r.32 %value, %scratch, 0
  return
}
)";
    ModulePtr module;
    IREE_ASSERT_OK(
        ParseModule(iree_make_cstring_view(source.c_str()), &module));
    DiagnosticEmissionCapture capture;
    bool emitted = false;
    IREE_ASSERT_OK(Compile(module.get(), capture.emitter(), nullptr,
                           iree_allocator_system(), &emitted));
    EXPECT_FALSE(emitted);
    ASSERT_EQ(capture.emissions.size(), 1u);
    EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_051);
  }
}

}  // namespace
}  // namespace loom
