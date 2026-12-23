// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/emit/product.h"

#include <cstring>
#include <string>
#include <vector>

#include "iree/base/internal/arena.h"
#include "iree/hal/driver/amd/xdna/image/image.h"
#include "iree/hal/driver/amd/xdna/image/target.h"
#include "iree/hal/driver/amd/xdna/image/testing/image_fixture.h"
#include "iree/schemas/xdna_transaction.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/codegen/low/text_asm.h"
#include "loom/format/text/parser.h"
#include "loom/ir/context.h"
#include "loom/ops/op_registry.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/low_registry.h"
#include "loom/target/arch/amd/xdna/aie2/ops/registry.h"
#include "loom/target/arch/amd/xdna/array/facts.h"
#include "loom/target/arch/amd/xdna/array/registers.h"
#include "loom/target/low_descriptor_registry.h"
#include "loom/testing/diagnostic_matchers.h"

namespace loom {
namespace {

using ::iree::hal::amd::xdna::testing::MakeOwnedByteSequence;
using ::loom::testing::DiagnosticEmissionCapture;

struct DecodedOperation {
  uint8_t opcode = 0;
  uint32_t address = 0;
  uint32_t value = 0;
  uint32_t mask = 0;
  uint8_t column = 0;
  uint8_t row = 0;
  uint32_t record_bytes = 0;
  std::vector<uint32_t> words;
};

static std::vector<DecodedOperation> DecodeTransaction(const uint8_t* data,
                                                       uint32_t length) {
  std::vector<DecodedOperation> operations;
  if (length < 16) {
    return operations;
  }
  const uint32_t op_count = iree_unaligned_load_le_u32(data + 8);
  uint32_t offset = 16;
  for (uint32_t i = 0; i < op_count && offset < length; ++i) {
    DecodedOperation op;
    op.opcode = data[offset];
    switch (op.opcode) {
      case IREE_XDNA_TRANSACTION_OPCODE_WRITE:
        op.address = iree_unaligned_load_le_u32(data + offset + 8);
        op.value = iree_unaligned_load_le_u32(data + offset + 16);
        offset += 24;
        break;
      case IREE_XDNA_TRANSACTION_OPCODE_MASKWRITE:
      case IREE_XDNA_TRANSACTION_OPCODE_MASKPOLL:
        op.address = iree_unaligned_load_le_u32(data + offset + 8);
        op.value = iree_unaligned_load_le_u32(data + offset + 16);
        op.mask = iree_unaligned_load_le_u32(data + offset + 20);
        offset += 32;
        break;
      case IREE_XDNA_TRANSACTION_OPCODE_BLOCKWRITE: {
        op.column = data[offset + 4];
        op.row = data[offset + 5];
        op.address = iree_unaligned_load_le_u32(data + offset + 8);
        op.record_bytes = iree_unaligned_load_le_u32(data + offset + 12);
        const uint32_t word_count = (op.record_bytes - 16) / 4;
        for (uint32_t word = 0; word < word_count; ++word) {
          op.words.push_back(
              iree_unaligned_load_le_u32(data + offset + 16 + word * 4));
        }
        offset += op.record_bytes;
        break;
      }
      default:
        offset = length;
        break;
    }
    operations.push_back(std::move(op));
  }
  return operations;
}

class Aie2ProductTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &block_pool_);
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &plan_block_pool_);
    iree_arena_initialize(&plan_block_pool_, &plan_arena_);
    iree_arena_initialize(&plan_block_pool_, &product_arena_);
    loom_context_initialize(iree_allocator_system(), &context_);
    IREE_ASSERT_OK(loom_op_registry_register_all_dialects(&context_));
    IREE_ASSERT_OK(loom_aie2_register_context(&context_));
    IREE_ASSERT_OK(loom_context_finalize(&context_));
    loom_aie2_low_descriptor_registry_initialize(&registry_);
  }

  void TearDown() override {
    loom_context_deinitialize(&context_);
    iree_arena_deinitialize(&product_arena_);
    iree_arena_deinitialize(&plan_arena_);
    iree_arena_block_pool_deinitialize(&plan_block_pool_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  loom_module_t* Parse(const std::string& source) {
    loom_text_parse_options_t options = {.max_errors = 20};
    loom_low_descriptor_text_asm_environment_initialize(
        &registry_.registry, &options.low_asm_environment);
    loom_module_t* module = nullptr;
    IREE_CHECK_OK(loom_text_parse(iree_make_cstring_view(source.c_str()),
                                  IREE_SV("product_test.loom"), &context_,
                                  &block_pool_, &options, &module));
    return module;
  }

  loom_op_t* FindFunction(loom_module_t* module, const char* name) {
    const loom_string_id_t name_id =
        loom_module_lookup_string(module, iree_make_cstring_view(name));
    if (name_id == LOOM_STRING_ID_INVALID) {
      return nullptr;
    }
    for (iree_host_size_t i = 0; i < module->symbols.count; ++i) {
      const loom_symbol_t* symbol = &module->symbols.entries[i];
      if (symbol->name_id == name_id && symbol->defining_op) {
        return symbol->defining_op;
      }
    }
    return nullptr;
  }

  bool Plan(loom_module_t* module, loom_aie2_array_plan_t* out_plan,
            DiagnosticEmissionCapture* capture) {
    loom_op_t* entry = FindFunction(module, "entry");
    EXPECT_NE(entry, nullptr);
    bool valid = false;
    IREE_CHECK_OK(loom_aie2_array_plan_build(
        module, entry, loom_xdna_npu1_array_family(), &plan_arena_,
        capture->emitter(), out_plan, &valid));
    return valid;
  }

  bool Assemble(loom_module_t* module, const loom_aie2_array_plan_t& plan,
                loom_aie2_program_set_t* out_programs) {
    bool assembled = false;
    loom_aie2_product_issue_t issue = {};
    IREE_CHECK_OK(loom_aie2_program_assemble(module, &plan, nullptr,
                                             &product_arena_, &assembled,
                                             out_programs, &issue));
    EXPECT_TRUE(assembled) << "issue kind " << issue.kind << " ordinal "
                           << issue.ordinal;
    return assembled;
  }

  bool Emit(const loom_aie2_array_plan_t& plan,
            const loom_aie2_program_set_t& programs,
            const loom_aie2_transaction_product_options_t& options,
            loom_aie2_transaction_product_t* out_product,
            loom_aie2_product_issue_t* out_issue = nullptr) {
    bool emitted = false;
    loom_aie2_product_issue_t issue = {};
    IREE_CHECK_OK(loom_aie2_transaction_product_emit(&plan, &programs, &options,
                                                     &product_arena_, &emitted,
                                                     out_product, &issue));
    if (out_issue) {
      *out_issue = issue;
    }
    return emitted;
  }

  iree_xdna_transaction_image_t ParseProduct(
      const loom_aie2_transaction_product_t& product,
      uint16_t column_count = 4) {
    iree_xdna_transaction_target_t target = {};
    iree_xdna_transaction_target_initialize_phoenix(column_count, &target);
    iree_xdna_transaction_image_t image = {};
    iree_xdna_transaction_issue_t issue = {};
    IREE_CHECK_OK(iree_xdna_transaction_image_parse(
        iree_make_const_byte_span(product.image.data,
                                  product.image.data_length),
        &target, &image, &issue));
    return image;
  }

  std::vector<uint8_t> LoadCommandAllocation(
      const loom_aie2_transaction_product_t& product) {
    auto source = MakeOwnedByteSequence(std::vector<uint8_t>(
        product.image.data, product.image.data + product.image.data_length));
    const auto target = iree_hal_amd_xdna_image_target_aie2(4, 6);
    iree_hal_amd_xdna_image_t* image = nullptr;
    IREE_CHECK_OK(iree_hal_amd_xdna_image_allocate(
        source.get(), &target, iree_allocator_system(), &image));
    const auto* tables = iree_hal_amd_xdna_image_tables(image);
    if (tables->header.allocation_count != 1) {
      iree_hal_amd_xdna_image_free(image);
      return {};
    }
    std::vector<uint8_t> bytes(tables->allocations[0].byte_length);
    IREE_CHECK_OK(
        iree_hal_amd_xdna_image_load_allocation(image, 0, bytes.data()));
    iree_hal_amd_xdna_image_free(image);
    return bytes;
  }

  iree_arena_block_pool_t block_pool_;
  iree_arena_block_pool_t plan_block_pool_;
  iree_arena_allocator_t plan_arena_;
  iree_arena_allocator_t product_arena_;
  loom_context_t context_ = {};
  loom_target_low_descriptor_registry_t registry_ = {};
};

TEST_F(Aie2ProductTest, EmitsValidatedProgramDmaAndFixupProduct) {
  constexpr char kSource[] = R"(
aie2.target<core> @core
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.core>(@core) @worker() asm {
  return
}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 1}) @entry() asm {
  lock.init 0, 2, 0, 1
  lock.init 0, 2, 1, 0
  group 2
  program.run @worker, 0, 2 {storage_bytes = 64}
  dma.load 0, 0, 0, 2, 0, 16 {acquire_lock = 0, release_lock = 1}
  group 1
  dma.store 0, 0, 0, 2, 64, 64 {acquire_lock = 1, release_lock = 0, word_d0_wrap = 4, word_d1_step = 12}
  return
}
)";
  DiagnosticEmissionCapture capture;
  loom_module_t* module = Parse(kSource);
  loom_aie2_array_plan_t plan = {};
  ASSERT_TRUE(Plan(module, &plan, &capture));
  loom_aie2_program_set_t programs = {};
  ASSERT_TRUE(Assemble(module, plan, &programs));
  ASSERT_EQ(programs.program_count, 1u);
  EXPECT_EQ(programs.programs[0].code_length, 4u);
  const uint8_t kDone[] = {0x19, 0x08, 0x00, 0x10};
  EXPECT_EQ(memcmp(programs.programs[0].code, kDone, 4), 0);

  const loom_aie2_transaction_product_options_t options = {
      .entry_name = IREE_SV("entry"),
      .column_count = 4,
      .header_column_count = 5,
      .max_chain_commands = 32,
  };
  loom_aie2_transaction_product_t product = {};
  ASSERT_TRUE(Emit(plan, programs, options, &product));
  EXPECT_EQ(product.command_count, 2u);
  EXPECT_EQ(product.invocation_count, 1u);
  EXPECT_EQ(product.binding_count, 1u);
  EXPECT_EQ(product.relocation_count, 2u);

  const iree_xdna_transaction_image_t schema = ParseProduct(product);
  EXPECT_EQ(schema.header.magic, IREE_XDNA_TRANSACTION_MAGIC);
  EXPECT_EQ(schema.header.version, IREE_XDNA_TRANSACTION_VERSION);
  EXPECT_EQ(schema.header.transaction_format_major, 0);
  EXPECT_EQ(schema.header.transaction_format_minor, 1);
  EXPECT_EQ(schema.header.transaction_generation, 3);
  EXPECT_EQ(schema.header.transaction_header_column_count, 5);
  EXPECT_EQ(schema.header.required_column_count, 4);
  EXPECT_EQ(schema.header.required_row_count, 6);
  EXPECT_EQ(schema.header.allocation_count, 1u);
  EXPECT_EQ(schema.header.load_count, 2u);
  EXPECT_EQ(schema.header.entry_count, 1u);
  EXPECT_EQ(schema.header.binding_count, 1u);
  EXPECT_EQ(schema.header.command_count, 2u);
  EXPECT_EQ(schema.header.invocation_count, 1u);

  const auto entry = iree_xdna_transaction_image_entry(&schema, 0);
  EXPECT_TRUE(iree_string_view_equal(
      iree_xdna_transaction_image_entry_name(&schema, &entry),
      IREE_SV("entry")));
  const auto binding = iree_xdna_transaction_image_binding(&schema, 0);
  EXPECT_EQ(binding.kind, IREE_XDNA_TRANSACTION_BINDING_KIND_BUFFER);
  EXPECT_EQ(binding.address_space,
            IREE_XDNA_TRANSACTION_BINDING_ADDRESS_SPACE_GLOBAL);
  EXPECT_EQ(binding.access, IREE_XDNA_TRANSACTION_BINDING_ACCESS_READ |
                                IREE_XDNA_TRANSACTION_BINDING_ACCESS_WRITE);
  EXPECT_EQ(binding.minimum_byte_length, 160u);
  EXPECT_EQ(binding.minimum_alignment, 4u);
  const auto invocation = iree_xdna_transaction_image_invocation(&schema, 0);
  EXPECT_EQ(invocation.first_command, 0u);
  EXPECT_EQ(invocation.command_count, 2u);
  EXPECT_EQ(invocation.next_invocation, 0u);
  const auto command0 = iree_xdna_transaction_image_command(&schema, 0);
  const auto command1 = iree_xdna_transaction_image_command(&schema, 1);
  EXPECT_EQ(command0.byte_offset, 0u);
  EXPECT_EQ(command1.byte_offset, 32768u);
  EXPECT_EQ(command0.byte_length % 4, 0u);
  EXPECT_EQ(command1.byte_length % 4, 0u);

  // Hal loader admits the product, bridges tables, and loads the allocation.
  std::vector<uint8_t> allocation = LoadCommandAllocation(product);
  ASSERT_GE(allocation.size(), command1.byte_offset + command1.byte_length);
  const std::vector<DecodedOperation> ops0 = DecodeTransaction(
      allocation.data() + command0.byte_offset, command0.byte_length);
  const std::vector<DecodedOperation> ops1 = DecodeTransaction(
      allocation.data() + command1.byte_offset, command1.byte_length);

  // Exact transaction header structure.
  EXPECT_EQ(allocation[0], 0);
  EXPECT_EQ(allocation[1], 1);
  EXPECT_EQ(allocation[2], 3);
  EXPECT_EQ(allocation[3], 6);
  EXPECT_EQ(allocation[4], 5);
  EXPECT_EQ(allocation[5], 1);

  // Lock initialization writes use the compute-tile lock register fields.
  uint32_t lock0_address = 0;
  {
    const uint16_t indices[] = {0};
    lock0_address = (uint32_t)loom_xdna_register_field_address(
        plan.family, LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_LOCK_VALUE_VALUE,
        {0, 2}, indices);
  }
  int lock_writes = 0;
  for (const auto& op : ops0) {
    if (op.opcode == IREE_XDNA_TRANSACTION_OPCODE_WRITE &&
        op.address == lock0_address && op.value == 1) {
      ++lock_writes;
    }
  }
  EXPECT_EQ(lock_writes, 1);

  // Core program load uses the 0x20000 program-memory aperture and exact DONE
  // bytes, surrounded by reset/disable and enable operations.
  int program_loads = 0;
  int core_reset_disable = 0;
  int core_enables = 0;
  int core_done_polls = 0;
  for (const auto& op : ops0) {
    if (op.opcode == IREE_XDNA_TRANSACTION_OPCODE_BLOCKWRITE &&
        op.address == UINT32_C(0x02220000)) {
      ++program_loads;
      EXPECT_EQ(op.column, 1u);
      EXPECT_EQ(op.row, 2u);
      ASSERT_EQ(op.words.size(), 1u);
      EXPECT_EQ(op.words[0], 0x10000819u);
    }
    if (op.opcode == IREE_XDNA_TRANSACTION_OPCODE_MASKWRITE &&
        op.address == UINT32_C(0x02232000)) {
      if (op.mask == 3u && op.value == 2u) {
        ++core_reset_disable;
      }
      if (op.mask == 1u && op.value == 1u) {
        ++core_enables;
      }
    }
    if (op.opcode == IREE_XDNA_TRANSACTION_OPCODE_MASKPOLL &&
        op.address == UINT32_C(0x02232004)) {
      ++core_done_polls;
      EXPECT_EQ(op.mask, 1u << 20);
      EXPECT_EQ(op.value, 1u << 20);
    }
  }
  EXPECT_EQ(program_loads, 1);
  EXPECT_EQ(core_done_polls, 1);
  EXPECT_GE(core_enables, 1);
  EXPECT_GE(core_reset_disable, 2);  // Launch reset + completion cleanup.

  // Descriptor writes preserve planner descriptor words and the descriptor
  // address words remain zero until relocation.
  const auto& load = plan.dmas[0];
  const uint16_t shim_indices[] = {load.shim_endpoint.descriptor};
  const uint32_t shim_bd_address = (uint32_t)loom_xdna_register_field_address(
      plan.family, LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD0_BUFFER_LENGTH,
      load.shim_endpoint.tile, shim_indices);
  bool saw_shim_descriptor = false;
  bool saw_compute_descriptor = false;
  int shim_polls = 0;
  int compute_polls = 0;
  for (const auto& op : ops0) {
    if (op.opcode == IREE_XDNA_TRANSACTION_OPCODE_BLOCKWRITE &&
        op.address == shim_bd_address) {
      saw_shim_descriptor = true;
      ASSERT_EQ(op.words.size(), 8u);
      EXPECT_EQ(op.words[0], load.shim_endpoint.descriptor_words[0]);
      EXPECT_EQ(op.words[1], 0u);
      EXPECT_EQ(op.words[2], 0u);
      EXPECT_EQ(op.words[3], load.shim_endpoint.descriptor_words[3]);
      EXPECT_EQ(op.words[7], load.shim_endpoint.descriptor_words[7]);
    }
    if (op.opcode == IREE_XDNA_TRANSACTION_OPCODE_BLOCKWRITE) {
      const uint16_t compute_indices[] = {load.compute_endpoint.descriptor};
      const uint32_t compute_bd_address =
          (uint32_t)loom_xdna_register_field_address(
              plan.family,
              LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD0_BUFFER_LENGTH,
              load.compute_endpoint.tile, compute_indices);
      if (op.address == compute_bd_address) {
        saw_compute_descriptor = true;
        ASSERT_EQ(op.words.size(), 6u);
        EXPECT_EQ(op.words[0], load.compute_endpoint.descriptor_words[0]);
        EXPECT_EQ(op.words[5], load.compute_endpoint.descriptor_words[5]);
      }
    }
    if (op.opcode == IREE_XDNA_TRANSACTION_OPCODE_MASKPOLL) {
      // Shim and compute status polls use the queue/running/stalled mask.
      if (op.mask == 0x0078003cu && op.value == 0) {
        if (op.address < UINT32_C(0x02200000)) {
          ++shim_polls;
        } else {
          ++compute_polls;
        }
      }
    }
  }
  EXPECT_TRUE(saw_shim_descriptor);
  EXPECT_TRUE(saw_compute_descriptor);
  EXPECT_EQ(shim_polls, 1);
  EXPECT_EQ(compute_polls, 1);
  // Store command is a separate ordered transaction command without setup:
  // exactly the two engine queue-start writes plus descriptor writes/polls.
  EXPECT_FALSE(ops1.empty());
  int store_queue_writes = 0;
  for (const auto& op : ops1) {
    if (op.opcode == IREE_XDNA_TRANSACTION_OPCODE_WRITE) {
      ++store_queue_writes;
    }
  }
  EXPECT_EQ(store_queue_writes, 2);
  bool saw_store_descriptor = false;
  for (const auto& op : ops1) {
    if (op.opcode == IREE_XDNA_TRANSACTION_OPCODE_BLOCKWRITE) {
      EXPECT_GE(op.words.size(), 6u);
      if (op.words.size() == 8u && op.words[7] != 0) {
        saw_store_descriptor = true;
      }
    }
  }
  EXPECT_TRUE(saw_store_descriptor);

  // Both dynamic 48-bit address fixups target shim descriptor word 1.
  const auto relocation0 = iree_xdna_transaction_image_relocation(&schema, 0);
  const auto relocation1 = iree_xdna_transaction_image_relocation(&schema, 1);
  EXPECT_EQ(relocation0.source_ordinal, 0u);
  EXPECT_EQ(relocation0.destination_use, 0u);
  EXPECT_EQ(relocation0.kind,
            IREE_XDNA_TRANSACTION_RELOCATION_KIND_DMA_ADDRESS_48);
  EXPECT_EQ(relocation0.addend, 0);
  EXPECT_EQ(relocation0.minimum_value, IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIAS);
  EXPECT_EQ(relocation0.maximum_value,
            IREE_XDNA_TRANSACTION_DMA_ADDRESS_MAXIMUM);
  EXPECT_EQ(relocation0.alignment, 4u);
  EXPECT_LT(relocation0.byte_offset, command0.byte_length);
  EXPECT_GE(relocation1.byte_offset, command1.byte_offset);
  EXPECT_LT(relocation1.byte_offset,
            command1.byte_offset + command1.byte_length);
  EXPECT_LT(relocation0.byte_offset, relocation1.byte_offset);
  // Patching a simulated runtime binding address writes both descriptor words.
  std::vector<uint8_t> patched = allocation;
  const uint64_t binding_address = UINT64_C(0x80000100);
  uint64_t resolved = 0;
  IREE_ASSERT_OK(iree_xdna_transaction_resolve_relocation_address(
      &relocation0, binding_address, &resolved));
  EXPECT_EQ(resolved, binding_address);
  iree_xdna_transaction_patch_dma_address_48(
      patched.data() + relocation0.byte_offset, resolved);
  EXPECT_EQ(
      iree_unaligned_load_le_u32(patched.data() + relocation0.byte_offset),
      UINT32_C(0x80000100));
  EXPECT_EQ(
      iree_unaligned_load_le_u32(patched.data() + relocation0.byte_offset + 4),
      0u);
}

TEST_F(Aie2ProductTest, AssemblesDirectCallHelperClosure) {
  constexpr char kSource[] = R"(
aie2.target<core> @core
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.core>(@core) @helper() asm {
  return
}
low.func.def target<amd.xdna.aie2.core>(@core) @worker() asm {
  low.func.call @helper() : ()
  return
}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 0}) @entry() asm {
  group 1
  program.run @worker, 0, 2 {storage_bytes = 0}
  return
}
)";
  DiagnosticEmissionCapture capture;
  loom_module_t* module = Parse(kSource);
  loom_aie2_array_plan_t plan = {};
  ASSERT_TRUE(Plan(module, &plan, &capture));
  loom_aie2_program_set_t programs = {};
  ASSERT_TRUE(Assemble(module, plan, &programs));
  ASSERT_EQ(programs.program_count, 1u);
  // Entry(20 bytes JL+delays+DONE), 16-byte aligned helper(14 bytes RET).
  EXPECT_EQ(programs.programs[0].code_length, 46u);
  EXPECT_GT(programs.programs[0].issue_cycle_count, 0u);
}

TEST_F(Aie2ProductTest, RejectsCyclicDirectCallClosure) {
  constexpr char kSource[] = R"(
aie2.target<core> @core
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.core>(@core) @recurse() asm {
  low.func.call @recurse() : ()
  return
}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 0}) @entry() asm {
  group 1
  program.run @recurse, 0, 2
  return
}
)";
  DiagnosticEmissionCapture capture;
  loom_module_t* module = Parse(kSource);
  loom_aie2_array_plan_t plan = {};
  ASSERT_TRUE(Plan(module, &plan, &capture));
  bool assembled = false;
  loom_aie2_program_set_t programs = {};
  loom_aie2_product_issue_t issue = {};
  IREE_ASSERT_OK(loom_aie2_program_assemble(
      module, &plan, nullptr, &product_arena_, &assembled, &programs, &issue));
  EXPECT_FALSE(assembled);
  EXPECT_EQ(issue.kind, LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_CALL_FIXUP);
}

TEST_F(Aie2ProductTest, AssemblesTransitiveDirectCallClosure) {
  constexpr char kSource[] = R"(
aie2.target<core> @core
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.core>(@core) @leaf() asm {
  return
}
low.func.def target<amd.xdna.aie2.core>(@core) @middle() asm {
  low.func.call @leaf() : ()
  return
}
low.func.def target<amd.xdna.aie2.core>(@core) @worker() asm {
  low.func.call @middle() : ()
  return
}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 0}) @entry() asm {
  group 1
  program.run @worker, 0, 2
  return
}
)";
  DiagnosticEmissionCapture capture;
  loom_module_t* module = Parse(kSource);
  loom_aie2_array_plan_t plan = {};
  ASSERT_TRUE(Plan(module, &plan, &capture));
  loom_aie2_program_set_t programs = {};
  ASSERT_TRUE(Assemble(module, plan, &programs));
  ASSERT_EQ(programs.program_count, 1u);
  // Root worker, link-preserving middle helper, and leaf helper are all laid
  // out in one program; each helper call target is patched after layout.
  EXPECT_EQ(programs.programs[0].code_length, 104u);
}

TEST_F(Aie2ProductTest, EmitsMultipleIndependentEntriesInOneProduct) {
  constexpr char kSource[] = R"(
aie2.target<core> @core
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.core>(@core) @worker() asm {
  return
}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 0}) @entry_a() asm {
  group 1
  program.run @worker, 0, 2
  return
}
low.func.def public target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 0}) @entry_b() asm {
  group 1
  program.run @worker, 0, 2
  return
}
)";
  DiagnosticEmissionCapture capture;
  loom_module_t* module = Parse(kSource);
  loom_aie2_array_plan_t plans[2] = {};
  loom_aie2_program_set_t programs[2] = {};
  const char* names[2] = {"entry_a", "entry_b"};
  for (int i = 0; i < 2; ++i) {
    loom_op_t* entry = FindFunction(module, names[i]);
    ASSERT_NE(entry, nullptr);
    bool valid = false;
    IREE_ASSERT_OK(loom_aie2_array_plan_build(
        module, entry, loom_xdna_npu1_array_family(), &plan_arena_,
        capture.emitter(), &plans[i], &valid));
    ASSERT_TRUE(valid);
    ASSERT_TRUE(Assemble(module, plans[i], &programs[i]));
  }
  const loom_aie2_transaction_product_entry_t entries[2] = {
      {&plans[0], &programs[0], IREE_SV("entry_a")},
      {&plans[1], &programs[1], IREE_SV("entry_b")},
  };
  const loom_aie2_transaction_product_options_t options = {
      .column_count = 4,
      .header_column_count = 5,
      .max_chain_commands = 32,
  };
  loom_aie2_transaction_product_t product = {};
  bool emitted = false;
  loom_aie2_product_issue_t issue = {};
  IREE_ASSERT_OK(loom_aie2_transaction_product_emit_entries(
      entries, 2, &options, &product_arena_, &emitted, &product, &issue));
  ASSERT_TRUE(emitted) << "issue " << issue.kind;
  EXPECT_EQ(product.command_count, 2u);
  EXPECT_EQ(product.invocation_count, 2u);
  const iree_xdna_transaction_image_t schema = ParseProduct(product);
  EXPECT_EQ(schema.header.entry_count, 2u);
  EXPECT_EQ(schema.header.command_count, 2u);
  EXPECT_EQ(schema.header.invocation_count, 2u);
  for (uint32_t i = 0; i < 2; ++i) {
    const auto entry = iree_xdna_transaction_image_entry(&schema, i);
    EXPECT_TRUE(iree_string_view_equal(
        iree_xdna_transaction_image_entry_name(&schema, &entry),
        iree_make_cstring_view(names[i])));
    EXPECT_EQ(entry.first_command, i);
    EXPECT_EQ(entry.command_count, 1u);
    EXPECT_EQ(entry.first_invocation, i);
    EXPECT_EQ(entry.invocation_count, 1u);
    const auto invocation = iree_xdna_transaction_image_invocation(&schema, i);
    EXPECT_EQ(invocation.first_command, 0u);
    EXPECT_EQ(invocation.command_count, 1u);
    EXPECT_EQ(invocation.next_invocation, 0u);
  }
}

TEST_F(Aie2ProductTest, EmitsMultipleEntriesWithBindingsAndRelocations) {
  constexpr char kSource[] = R"(
aie2.target<core> @core
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.core>(@core) @worker() asm {
  return
}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 1}) @entry_a() asm {
  lock.init 0, 2, 0, 1
  lock.init 0, 2, 1, 0
  group 2
  program.run @worker, 0, 2 {storage_bytes = 64}
  dma.load 0, 0, 0, 2, 0, 16 {acquire_lock = 0, release_lock = 1}
  group 1
  dma.store 0, 0, 0, 2, 64, 64 {acquire_lock = 1, release_lock = 0, word_d0_wrap = 4, word_d1_step = 12}
  return
}
low.func.def public target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 1}) @entry_b() asm {
  lock.init 0, 2, 0, 1
  lock.init 0, 2, 1, 0
  group 2
  program.run @worker, 0, 2 {storage_bytes = 64}
  dma.load 0, 0, 0, 2, 0, 16 {acquire_lock = 0, release_lock = 1}
  group 1
  dma.store 0, 0, 0, 2, 64, 64 {acquire_lock = 1, release_lock = 0, word_d0_wrap = 4, word_d1_step = 12}
  return
}
)";
  DiagnosticEmissionCapture capture;
  loom_module_t* module = Parse(kSource);
  loom_aie2_array_plan_t plans[2] = {};
  loom_aie2_program_set_t programs[2] = {};
  const char* names[2] = {"entry_a", "entry_b"};
  for (int i = 0; i < 2; ++i) {
    loom_op_t* entry = FindFunction(module, names[i]);
    ASSERT_NE(entry, nullptr);
    bool valid = false;
    IREE_ASSERT_OK(loom_aie2_array_plan_build(
        module, entry, loom_xdna_npu1_array_family(), &plan_arena_,
        capture.emitter(), &plans[i], &valid));
    ASSERT_TRUE(valid);
    ASSERT_TRUE(Assemble(module, plans[i], &programs[i]));
  }
  const loom_aie2_transaction_product_entry_t entries[2] = {
      {&plans[0], &programs[0], IREE_SV("entry_a")},
      {&plans[1], &programs[1], IREE_SV("entry_b")},
  };
  const loom_aie2_transaction_product_options_t options = {
      .column_count = 4,
      .header_column_count = 5,
      .max_chain_commands = 32,
  };
  loom_aie2_transaction_product_t product = {};
  bool emitted = false;
  loom_aie2_product_issue_t issue = {};
  IREE_ASSERT_OK(loom_aie2_transaction_product_emit_entries(
      entries, 2, &options, &product_arena_, &emitted, &product, &issue));
  ASSERT_TRUE(emitted) << "issue " << issue.kind << " ordinal "
                       << issue.ordinal;
  EXPECT_EQ(product.command_count, 4u);
  EXPECT_EQ(product.invocation_count, 2u);
  EXPECT_EQ(product.binding_count, 2u);
  EXPECT_EQ(product.relocation_count, 4u);
  const iree_xdna_transaction_image_t schema = ParseProduct(product);
  ASSERT_EQ(schema.header.entry_count, 2u);
  ASSERT_EQ(schema.header.binding_count, 2u);
  ASSERT_EQ(schema.header.relocation_count, 4u);
  for (uint32_t i = 0; i < 2; ++i) {
    const auto entry = iree_xdna_transaction_image_entry(&schema, i);
    EXPECT_TRUE(iree_string_view_equal(
        iree_xdna_transaction_image_entry_name(&schema, &entry),
        iree_make_cstring_view(names[i])));
    EXPECT_EQ(entry.first_binding, i);
    EXPECT_EQ(entry.binding_count, 1u);
    const auto binding = iree_xdna_transaction_image_binding(&schema, i);
    EXPECT_EQ(binding.kind, IREE_XDNA_TRANSACTION_BINDING_KIND_BUFFER);
    EXPECT_EQ(entry.first_dynamic_relocation, i * 2u);
    EXPECT_EQ(entry.dynamic_relocation_count, 2u);
    for (uint32_t r = 0; r < 2; ++r) {
      const auto relocation =
          iree_xdna_transaction_image_relocation(&schema, i * 2u + r);
      EXPECT_EQ(relocation.source_ordinal, 0u);
      EXPECT_GE(relocation.byte_offset, entry.first_command * 32768u);
      EXPECT_LT(relocation.byte_offset,
                (entry.first_command + entry.command_count) * 32768u);
    }
    const auto invocation = iree_xdna_transaction_image_invocation(&schema, i);
    EXPECT_EQ(invocation.first_command, 0u);
    EXPECT_EQ(invocation.command_count, 2u);
    EXPECT_EQ(invocation.next_invocation, 0u);
    EXPECT_EQ(entry.first_command, i * 2u);
    EXPECT_EQ(entry.command_count, 2u);
  }
  // HAL image admission and relocation patching accept the merged product.
  std::vector<uint8_t> allocation = LoadCommandAllocation(product);
  ASSERT_GE(allocation.size(), 32768u + 16u);
}

TEST_F(Aie2ProductTest, SplitsInvocationChainsAtExactBoundaries) {
  std::string source = R"(
aie2.target<core> @core
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.core>(@core) @worker() asm {
  return
}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 0}) @entry() asm {
)";
  for (int i = 0; i < 33; ++i) {
    source += "  group 1\n  program.run @worker, 0, 2 {storage_bytes = 4}\n";
  }
  source += "  return\n}\n";
  DiagnosticEmissionCapture capture;
  loom_module_t* module = Parse(source);
  loom_aie2_array_plan_t plan = {};
  ASSERT_TRUE(Plan(module, &plan, &capture));
  ASSERT_EQ(plan.group_count, 33u);
  loom_aie2_program_set_t programs = {};
  ASSERT_TRUE(Assemble(module, plan, &programs));
  ASSERT_EQ(programs.program_count, 1u);

  // Default chain limit splits 33 commands into 32 + 1 ordered invocations.
  loom_aie2_transaction_product_t product = {};
  ASSERT_TRUE(Emit(plan, programs, {.entry_name = IREE_SV("entry")}, &product));
  EXPECT_EQ(product.command_count, 33u);
  EXPECT_EQ(product.invocation_count, 2u);
  const iree_xdna_transaction_image_t schema = ParseProduct(product);
  ASSERT_EQ(schema.header.command_count, 33u);
  ASSERT_EQ(schema.header.invocation_count, 2u);
  const auto first = iree_xdna_transaction_image_invocation(&schema, 0);
  const auto second = iree_xdna_transaction_image_invocation(&schema, 1);
  EXPECT_EQ(first.first_command, 0u);
  EXPECT_EQ(first.command_count, 32u);
  EXPECT_EQ(first.next_invocation, 1u);
  EXPECT_EQ(second.first_command, 32u);
  EXPECT_EQ(second.command_count, 1u);
  EXPECT_EQ(second.next_invocation, 1u);

  // An explicit smaller chain limit partitions every command in order.
  loom_aie2_transaction_product_t split = {};
  ASSERT_TRUE(Emit(plan, programs,
                   {.entry_name = IREE_SV("entry"), .max_chain_commands = 7},
                   &split));
  EXPECT_EQ(split.command_count, 33u);
  EXPECT_EQ(split.invocation_count, 5u);
  const iree_xdna_transaction_image_t split_schema = ParseProduct(split);
  const uint32_t expected_counts[] = {7, 7, 7, 7, 5};
  uint32_t expected_first = 0;
  for (uint32_t i = 0; i < split_schema.header.invocation_count; ++i) {
    const auto invocation =
        iree_xdna_transaction_image_invocation(&split_schema, i);
    EXPECT_EQ(invocation.first_command, expected_first);
    EXPECT_EQ(invocation.command_count, expected_counts[i]);
    EXPECT_EQ(invocation.next_invocation,
              i + 1 < split_schema.header.invocation_count ? i + 1 : i);
    expected_first += expected_counts[i];
  }
  EXPECT_EQ(expected_first, 33u);

  // Exactly 32 commands remain one self-contained invocation.
  std::string source32 = R"(
aie2.target<core> @core
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.core>(@core) @worker() asm {
  return
}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 0}) @entry() asm {
)";
  for (int i = 0; i < 32; ++i) {
    source32 += "  group 1\n  program.run @worker, 0, 2 {storage_bytes = 4}\n";
  }
  source32 += "  return\n}\n";
  loom_module_t* module32 = Parse(source32);
  loom_aie2_array_plan_t plan32 = {};
  ASSERT_TRUE(Plan(module32, &plan32, &capture));
  loom_aie2_program_set_t programs32 = {};
  ASSERT_TRUE(Assemble(module32, plan32, &programs32));
  loom_aie2_transaction_product_t product32 = {};
  ASSERT_TRUE(
      Emit(plan32, programs32, {.entry_name = IREE_SV("entry")}, &product32));
  EXPECT_EQ(product32.command_count, 32u);
  EXPECT_EQ(product32.invocation_count, 1u);
  const iree_xdna_transaction_image_t schema32 = ParseProduct(product32);
  const auto invocation32 =
      iree_xdna_transaction_image_invocation(&schema32, 0);
  EXPECT_EQ(invocation32.first_command, 0u);
  EXPECT_EQ(invocation32.command_count, 32u);
  EXPECT_EQ(invocation32.next_invocation, 0u);
}

TEST_F(Aie2ProductTest, RejectsInvalidOptionsAndUnresolvedPrograms) {
  constexpr char kSource[] = R"(
aie2.target<core> @core
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.core>(@core) @worker() asm {
  return
}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 0}) @entry() asm {
  group 1
  program.run @worker, 0, 2
  return
}
)";
  DiagnosticEmissionCapture capture;
  loom_module_t* module = Parse(kSource);
  loom_aie2_array_plan_t plan = {};
  ASSERT_TRUE(Plan(module, &plan, &capture));
  loom_aie2_program_set_t programs = {};
  ASSERT_TRUE(Assemble(module, plan, &programs));

  loom_aie2_transaction_product_t product = {};
  loom_aie2_product_issue_t issue = {};
  EXPECT_FALSE(
      Emit(plan, programs, {.entry_name = IREE_SV("")}, &product, &issue));
  EXPECT_EQ(issue.kind, LOOM_AIE2_PRODUCT_ISSUE_ENTRY_NAME);
  EXPECT_FALSE(Emit(plan, programs,
                    {.entry_name = IREE_SV("entry"), .column_count = 5},
                    &product, &issue));
  EXPECT_EQ(issue.kind, LOOM_AIE2_PRODUCT_ISSUE_COLUMN_COUNT);
  EXPECT_FALSE(Emit(plan, programs,
                    {.entry_name = IREE_SV("entry"), .header_column_count = 6},
                    &product, &issue));
  EXPECT_EQ(issue.kind, LOOM_AIE2_PRODUCT_ISSUE_HEADER_COLUMN_COUNT);
  EXPECT_FALSE(Emit(plan, programs,
                    {.entry_name = IREE_SV("entry"), .max_chain_commands = 33},
                    &product, &issue));
  EXPECT_EQ(issue.kind, LOOM_AIE2_PRODUCT_ISSUE_CHAIN_LIMIT);

  // An emitter call without assembled native images rejects the planned
  // program reference.
  const loom_aie2_program_set_t empty = {};
  EXPECT_FALSE(
      Emit(plan, empty, {.entry_name = IREE_SV("entry")}, &product, &issue));
  EXPECT_EQ(issue.kind, LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_UNRESOLVED);
  EXPECT_EQ(issue.ordinal, 0u);

  // Zero groups still emit a valid self-contained setup-only transaction.
  constexpr char kEmptyPlan[] = R"(
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 0}) @entry() asm {
  return
}
)";
  DiagnosticEmissionCapture empty_capture;
  loom_module_t* empty_module = Parse(kEmptyPlan);
  loom_aie2_array_plan_t empty_plan = {};
  ASSERT_TRUE(Plan(empty_module, &empty_plan, &empty_capture));
  loom_aie2_program_set_t empty_programs = {};
  bool assembled = false;
  IREE_ASSERT_OK(loom_aie2_program_assemble(empty_module, &empty_plan, nullptr,
                                            &product_arena_, &assembled,
                                            &empty_programs, &issue));
  ASSERT_TRUE(assembled);
  loom_aie2_transaction_product_t setup_only = {};
  ASSERT_TRUE(Emit(empty_plan, empty_programs, {.entry_name = IREE_SV("entry")},
                   &setup_only));
  EXPECT_EQ(setup_only.command_count, 1u);
  EXPECT_EQ(setup_only.invocation_count, 1u);
  const iree_xdna_transaction_image_t schema = ParseProduct(setup_only);
  EXPECT_EQ(schema.header.command_count, 1u);
}

}  // namespace
}  // namespace loom
