// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/native/amdgpu/hal_kernel_library.h"

#include <string>
#include <vector>

#include "iree/base/byte_sequence.h"
#include "iree/base/internal/arena.h"
#include "iree/hal/driver/amd/gpu/image/hsaco.h"
#include "iree/hal/driver/amd/gpu/image/image.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/analysis/symbol_facts.h"
#include "loom/codegen/low/text_asm.h"
#include "loom/error/error_catalog.h"
#include "loom/format/text/parser.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/func_symbol_facts.h"
#include "loom/ops/op_registry.h"
#include "loom/ops/sanitizer/ops.h"
#include "loom/ops/target/facts.h"
#include "loom/sanitizer/site_table.h"
#include "loom/target/arch/amdgpu/amdhsa_target_id.h"
#include "loom/target/arch/amdgpu/artifact_key.h"
#include "loom/target/arch/amdgpu/descriptors/low_registry.h"
#include "loom/target/arch/amdgpu/error_catalog.h"
#include "loom/target/arch/amdgpu/matrix/contract.h"
#include "loom/target/arch/amdgpu/planning/wait_counters.h"
#include "loom/target/arch/amdgpu/profile.h"
#include "loom/target/arch/amdgpu/records/target_records.h"
#include "loom/target/arch/amdgpu/target_info.h"
#include "loom/target/emit/native/amdgpu/runtime_globals.h"
#include "loom/target/emit/native/elf.h"
#include "loom/target/facts_builder.h"
#include "loom/target/function_contract.h"
#include "loom/target/function_version.h"
#include "loom/target/profile.h"
#include "loom/target/provider.h"
#include "loom/testing/diagnostic_matchers.h"
#include "loomc/interop.h"
#include "loomc/iree.h"
#include "loomc/loomc.h"
#include "loomc/target/amdgpu.h"

namespace loom {
namespace {

using ::loom::testing::CapturedDiagnostic;
using ::loom::testing::DiagnosticCapture;
using ::loom::testing::FindDiagnostic;
using ::loom::testing::GetStringParam;

iree_status_t InitializeAmdgpuContext(
    const loom_target_environment_t* target_environment,
    loom_context_t* context) {
  loom_context_initialize(iree_allocator_system(), context);
  iree_status_t status = loom_op_registry_register_all_dialects(context);
  if (iree_status_is_ok(status)) {
    status =
        loom_target_environment_register_context(target_environment, context);
  }
  if (iree_status_is_ok(status)) {
    status = loom_context_finalize(context);
  }
  if (!iree_status_is_ok(status)) {
    loom_context_deinitialize(context);
  }
  return status;
}

std::string StringViewToString(iree_string_view_t value) {
  return std::string(value.data, value.size);
}

iree_status_t CloneByteSequenceToString(const iree_byte_sequence_t* sequence,
                                        std::string* out_value) {
  out_value->clear();
  iree_byte_span_t contents = iree_byte_span_empty();
  iree_status_t status =
      iree_byte_sequence_clone(sequence, iree_allocator_system(), &contents);
  if (iree_status_is_ok(status)) {
    out_value->assign(reinterpret_cast<const char*>(contents.data),
                      contents.data_length);
  }
  iree_allocator_free(iree_allocator_system(), contents.data);
  return status;
}

bool HasTargetCapabilityString(const loom_target_compile_report_t& report,
                               const char* namespace_name, const char* key,
                               const char* value) {
  const iree_string_view_t expected_namespace =
      iree_make_cstring_view(namespace_name);
  const iree_string_view_t expected_key = iree_make_cstring_view(key);
  const iree_string_view_t expected_value = iree_make_cstring_view(value);
  for (const loom_target_compile_report_vec_t* vec =
           report.target_capability_rows.head;
       vec != nullptr; vec = vec->next) {
    const loom_target_compile_report_target_capability_row_t* rows =
        static_cast<const loom_target_compile_report_target_capability_row_t*>(
            loom_target_compile_report_vec_const_rows(vec));
    for (iree_host_size_t i = 0; i < vec->count; ++i) {
      const loom_target_compile_report_target_capability_row_t& row = rows[i];
      if (row.value_kind ==
              LOOM_TARGET_COMPILE_REPORT_CAPABILITY_VALUE_STRING &&
          iree_string_view_equal(row.namespace_name, expected_namespace) &&
          iree_string_view_equal(row.key, expected_key) &&
          iree_string_view_equal(row.value_string, expected_value)) {
        return true;
      }
    }
  }
  return false;
}

bool HasTargetCapabilityU64(const loom_target_compile_report_t& report,
                            const char* namespace_name, const char* key,
                            uint64_t value) {
  const iree_string_view_t expected_namespace =
      iree_make_cstring_view(namespace_name);
  const iree_string_view_t expected_key = iree_make_cstring_view(key);
  for (const loom_target_compile_report_vec_t* vec =
           report.target_capability_rows.head;
       vec != nullptr; vec = vec->next) {
    const loom_target_compile_report_target_capability_row_t* rows =
        static_cast<const loom_target_compile_report_target_capability_row_t*>(
            loom_target_compile_report_vec_const_rows(vec));
    for (iree_host_size_t i = 0; i < vec->count; ++i) {
      const loom_target_compile_report_target_capability_row_t& row = rows[i];
      if (row.value_kind == LOOM_TARGET_COMPILE_REPORT_CAPABILITY_VALUE_U64 &&
          iree_string_view_equal(row.namespace_name, expected_namespace) &&
          iree_string_view_equal(row.key, expected_key) &&
          row.value_u64 == value) {
        return true;
      }
    }
  }
  return false;
}

bool HasTargetCapabilityBool(const loom_target_compile_report_t& report,
                             const char* namespace_name,
                             iree_string_view_t expected_key, bool value) {
  const iree_string_view_t expected_namespace =
      iree_make_cstring_view(namespace_name);
  for (const loom_target_compile_report_vec_t* vec =
           report.target_capability_rows.head;
       vec != nullptr; vec = vec->next) {
    const loom_target_compile_report_target_capability_row_t* rows =
        static_cast<const loom_target_compile_report_target_capability_row_t*>(
            loom_target_compile_report_vec_const_rows(vec));
    for (iree_host_size_t i = 0; i < vec->count; ++i) {
      const loom_target_compile_report_target_capability_row_t& row = rows[i];
      if (row.value_kind == LOOM_TARGET_COMPILE_REPORT_CAPABILITY_VALUE_BOOL &&
          iree_string_view_equal(row.namespace_name, expected_namespace) &&
          iree_string_view_equal(row.key, expected_key) &&
          (row.value_u64 != 0) == value) {
        return true;
      }
    }
  }
  return false;
}

bool HasWaitCounter(const loom_target_compile_report_t& report,
                    uint32_t counter_id, const char* counter_name) {
  const iree_string_view_t expected_name = iree_make_cstring_view(counter_name);
  for (const loom_target_compile_report_vec_t* vec =
           report.wait_counter_rows.head;
       vec != nullptr; vec = vec->next) {
    const loom_target_compile_report_wait_counter_row_t* rows =
        static_cast<const loom_target_compile_report_wait_counter_row_t*>(
            loom_target_compile_report_vec_const_rows(vec));
    for (iree_host_size_t i = 0; i < vec->count; ++i) {
      const loom_target_compile_report_wait_counter_row_t& row = rows[i];
      if (row.counter_id == counter_id &&
          iree_string_view_equal(row.counter_name, expected_name) &&
          row.summary.action_count > 0) {
        return true;
      }
    }
  }
  return false;
}

bool HasEntry(const loom_target_compile_report_t& report,
              const char* function_name) {
  const iree_string_view_t expected_name =
      iree_make_cstring_view(function_name);
  for (const loom_target_compile_report_vec_t* vec = report.entry_rows.head;
       vec != nullptr; vec = vec->next) {
    const loom_target_compile_report_entry_t* rows =
        static_cast<const loom_target_compile_report_entry_t*>(
            loom_target_compile_report_vec_const_rows(vec));
    for (iree_host_size_t i = 0; i < vec->count; ++i) {
      if (iree_string_view_equal(rows[i].function_name, expected_name)) {
        return true;
      }
    }
  }
  return false;
}

const loom_target_compile_report_entry_t* FindEntry(
    const loom_target_compile_report_t& report, const char* function_name) {
  const iree_string_view_t expected_name =
      iree_make_cstring_view(function_name);
  for (const loom_target_compile_report_vec_t* vec = report.entry_rows.head;
       vec != nullptr; vec = vec->next) {
    const loom_target_compile_report_entry_t* rows =
        static_cast<const loom_target_compile_report_entry_t*>(
            loom_target_compile_report_vec_const_rows(vec));
    for (iree_host_size_t i = 0; i < vec->count; ++i) {
      if (iree_string_view_equal(rows[i].function_name, expected_name)) {
        return &rows[i];
      }
    }
  }
  return nullptr;
}

uint32_t LoadLeU32(const uint8_t* bytes, size_t offset) {
  return (uint32_t)bytes[offset] | ((uint32_t)bytes[offset + 1] << 8) |
         ((uint32_t)bytes[offset + 2] << 16) |
         ((uint32_t)bytes[offset + 3] << 24);
}

uint16_t LoadLeU16(const std::string& bytes, size_t offset) {
  return (uint16_t)(uint8_t)bytes[offset] |
         ((uint16_t)(uint8_t)bytes[offset + 1] << 8);
}

uint32_t LoadLeU32(const std::string& bytes, size_t offset) {
  return (uint32_t)(uint8_t)bytes[offset] |
         ((uint32_t)(uint8_t)bytes[offset + 1] << 8) |
         ((uint32_t)(uint8_t)bytes[offset + 2] << 16) |
         ((uint32_t)(uint8_t)bytes[offset + 3] << 24);
}

uint64_t LoadLeU64(const std::string& bytes, size_t offset) {
  uint64_t value = 0;
  for (size_t i = 0; i < 8; ++i) {
    value |= (uint64_t)(uint8_t)bytes[offset + i] << (8 * i);
  }
  return value;
}

std::string ReadNullTerminatedString(const std::string& bytes, size_t offset) {
  std::string value;
  while (offset < bytes.size() && bytes[offset] != '\0') {
    value.push_back(bytes[offset++]);
  }
  return value;
}

struct Section {
  // Section table ordinal.
  size_t index;
  // Section name from .shstrtab.
  std::string name;
  // ELF section type.
  uint32_t type;
  // ELF section flags.
  uint64_t flags;
  // Runtime virtual address assigned to the section.
  uint64_t address;
  // File offset of section contents.
  uint64_t offset;
  // Byte length of section contents.
  uint64_t size;
  // Linked section index.
  uint32_t link;
  // Section entry size for table-like sections.
  uint64_t entry_size;
};

std::vector<Section> ReadSections(const std::string& bytes) {
  const size_t section_header_offset = (size_t)LoadLeU64(bytes, 40);
  const size_t section_count = LoadLeU16(bytes, 60);
  const size_t section_name_index = LoadLeU16(bytes, 62);
  EXPECT_LT(section_name_index, section_count);

  const size_t section_name_header =
      section_header_offset + section_name_index * 64;
  const size_t section_name_offset =
      (size_t)LoadLeU64(bytes, section_name_header + 24);
  const size_t section_name_size =
      (size_t)LoadLeU64(bytes, section_name_header + 32);
  EXPECT_LE(section_name_offset + section_name_size, bytes.size());

  std::vector<Section> sections;
  sections.reserve(section_count);
  for (size_t i = 0; i < section_count; ++i) {
    const size_t header_offset = section_header_offset + i * 64;
    const uint32_t name_offset = LoadLeU32(bytes, header_offset);
    EXPECT_LT(name_offset, section_name_size);
    sections.push_back({
        .index = i,
        .name =
            ReadNullTerminatedString(bytes, section_name_offset + name_offset),
        .type = LoadLeU32(bytes, header_offset + 4),
        .flags = LoadLeU64(bytes, header_offset + 8),
        .address = LoadLeU64(bytes, header_offset + 16),
        .offset = LoadLeU64(bytes, header_offset + 24),
        .size = LoadLeU64(bytes, header_offset + 32),
        .link = LoadLeU32(bytes, header_offset + 40),
        .entry_size = LoadLeU64(bytes, header_offset + 56),
    });
  }
  return sections;
}

const Section& FindSection(const std::vector<Section>& sections,
                           const char* name) {
  for (const Section& section : sections) {
    if (section.name == name) {
      return section;
    }
  }
  ADD_FAILURE() << "section not found: " << name;
  return sections[0];
}

struct ElfSymbol {
  // Symbol table ordinal.
  size_t index;
  // Symbol name.
  std::string name;
  // ELF symbol info byte.
  uint8_t info;
  // Section index containing the symbol.
  uint16_t section_index;
  // Runtime virtual address assigned to the symbol.
  uint64_t value;
  // Byte length of the symbol.
  uint64_t size;
};

ElfSymbol FindSymbol(const std::string& bytes, const Section& symbol_table,
                     const Section& string_table, const char* name) {
  const std::string strings =
      bytes.substr((size_t)string_table.offset, (size_t)string_table.size);
  const size_t symbol_count =
      (size_t)(symbol_table.size / symbol_table.entry_size);
  for (size_t i = 0; i < symbol_count; ++i) {
    const size_t offset =
        (size_t)symbol_table.offset + i * symbol_table.entry_size;
    ElfSymbol symbol = {
        .index = i,
        .name = ReadNullTerminatedString(strings, LoadLeU32(bytes, offset)),
        .info = (uint8_t)bytes[offset + 4],
        .section_index = LoadLeU16(bytes, offset + 6),
        .value = LoadLeU64(bytes, offset + 8),
        .size = LoadLeU64(bytes, offset + 16),
    };
    if (symbol.name == name) {
      return symbol;
    }
  }
  ADD_FAILURE() << "symbol not found: " << name;
  return {};
}

size_t CountSymbolsNamed(const std::string& bytes, const Section& symbol_table,
                         const Section& string_table, const char* name) {
  const std::string strings =
      bytes.substr((size_t)string_table.offset, (size_t)string_table.size);
  const size_t symbol_count =
      (size_t)(symbol_table.size / symbol_table.entry_size);
  size_t match_count = 0;
  for (size_t i = 0; i < symbol_count; ++i) {
    const size_t offset =
        (size_t)symbol_table.offset + i * symbol_table.entry_size;
    if (ReadNullTerminatedString(strings, LoadLeU32(bytes, offset)) == name) {
      ++match_count;
    }
  }
  return match_count;
}

std::string DiagnosticSummary(const DiagnosticCapture& capture) {
  std::string result;
  for (const CapturedDiagnostic& diagnostic : capture.diagnostics) {
    if (!result.empty()) {
      result += "\n";
    }
    result +=
        diagnostic.error ? loom_error_def_id(diagnostic.error) : "<unknown>";
    result += ": ";
    result += diagnostic.error ? loom_error_def_summary(diagnostic.error) : "";
    for (const loom_diagnostic_param_t& param : diagnostic.params) {
      result += " [";
      switch (param.kind) {
        case LOOM_PARAM_STRING:
          result.append(param.string.data, param.string.size);
          break;
        case LOOM_PARAM_I64:
          result += std::to_string(param.i64);
          break;
        case LOOM_PARAM_U32:
          result += std::to_string(param.u32);
          break;
        case LOOM_PARAM_U64:
          result += std::to_string(param.u64);
          break;
        default:
          result += "?";
          break;
      }
      result += "]";
    }
  }
  return result;
}

std::string LoomcDiagnosticSummary(const loomc_result_t* result) {
  std::string summary;
  if (result == nullptr) {
    return "operation did not return a result";
  }
  for (loomc_host_size_t i = 0; i < loomc_result_diagnostic_count(result);
       ++i) {
    if (!summary.empty()) {
      summary += "\n";
    }
    const loomc_diagnostic_t* diagnostic =
        loomc_result_diagnostic_at(result, i);
    summary.append(diagnostic->message.data, diagnostic->message.size);
  }
  return summary;
}

class AmdgpuHalKernelLibraryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &block_pool_);
    IREE_ASSERT_OK(
        iree_status_from_loomc(loomc_target_environment_create_amdgpu(
            loomc_allocator_system(), &target_environment_)));
    native_target_environment_ =
        loomc_target_environment_get_interop_view(target_environment_);
    ASSERT_NE(native_target_environment_, nullptr);
    IREE_ASSERT_OK(
        InitializeAmdgpuContext(native_target_environment_, &context_));
    low_registry_ = loom_target_environment_low_descriptor_registry(
        native_target_environment_);
  }

  void TearDown() override {
    loom_context_deinitialize(&context_);
    loomc_target_environment_release(target_environment_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  void ParseSource(iree_string_view_t source, loom_module_t** out_module) {
    DiagnosticCapture parse_capture;
    loom_text_parse_options_t parse_options = {
        .diagnostic_sink = parse_capture.sink(),
        .max_errors = 20,
    };
    loom_low_descriptor_text_asm_environment_initialize(
        &low_registry_.registry, &parse_options.low_asm_environment);
    iree_status_t status =
        loom_text_parse(source, IREE_SV("amdgpu_emit_test.loom"), &context_,
                        &block_pool_, &parse_options, out_module);
    if (!parse_capture.diagnostics.empty()) {
      ADD_FAILURE() << DiagnosticSummary(parse_capture);
    }
    IREE_ASSERT_OK(status);
    ASSERT_TRUE(parse_capture.diagnostics.empty());
    ASSERT_NE(*out_module, nullptr);
  }

  void ParseGfx11Kernel(loom_module_t** out_module) {
    static const char kSource[] =
        "amdgpu.target<gfx1100> @gfx_target\n"
        "low.kernel.def target<amdgpu.rdna3.core>(@gfx_target) "
        "workgroup_size(64, 1, 1) "
        "@loom_kernel() {\n"
        "  low.return\n"
        "}\n";
    ASSERT_NO_FATAL_FAILURE(
        ParseSource(iree_make_cstring_view(kSource), out_module));
  }

  void ParseGfx11KernelsWithSharedLeafCall(loom_module_t** out_module) {
    static const char kSource[] =
        "global.rodata.def @shared_data = "
        "align(16) bytes(\"000102030405060708090a0b0c0d0e0f\")\n"
        "amdgpu.target<gfx1100> @gfx_target\n"
        "low.func.def target<amdgpu.rdna3.core>(@gfx_target) @leaf() {\n"
        "  %pc = low.op<amdgpu.s_getpc_b64>() : () -> "
        "reg<amdgpu.sgpr x2>\n"
        "  %pc_lo = low.slice %pc[0] : reg<amdgpu.sgpr x2> -> "
        "reg<amdgpu.sgpr>\n"
        "  %pc_hi = low.slice %pc[1] : reg<amdgpu.sgpr x2> -> "
        "reg<amdgpu.sgpr>\n"
        "  %data_lo, %carry = "
        "low.op<amdgpu.s_add_u32.rhs_symbol_rel32_lo>(%pc_lo) "
        "{symbol = @shared_data, byte_offset = 8} : "
        "(reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr>, reg<amdgpu.scc>\n"
        "  %data_hi, %carry_out = "
        "low.op<amdgpu.s_addc_u32.rhs_symbol_rel32_hi>(%pc_hi, %carry) "
        "{symbol = @shared_data, byte_offset = 8} : "
        "(reg<amdgpu.sgpr>, reg<amdgpu.scc>) -> "
        "reg<amdgpu.sgpr>, reg<amdgpu.scc>\n"
        "  %storage = low.storage.reserve {byte_alignment = 16, "
        "byte_length = 16} : "
        "low.storage<private>\n"
        "  low.return\n"
        "}\n"
        "low.func.def target<amdgpu.rdna3.core>(@gfx_target) @unused() {\n"
        "  %storage = low.storage.reserve {byte_alignment = 64, "
        "byte_length = 64} : "
        "low.storage<private>\n"
        "  low.return\n"
        "}\n"
        "low.kernel.def target<amdgpu.rdna3.core>(@gfx_target) "
        "workgroup_size(64, 1, 1) @loom_kernel_a() {\n"
        "  low.func.call @leaf() : ()\n"
        "  low.return\n"
        "}\n"
        "low.kernel.def target<amdgpu.rdna3.core>(@gfx_target) "
        "workgroup_size(64, 1, 1) @loom_kernel_b() {\n"
        "  low.func.call @leaf() : ()\n"
        "  low.return\n"
        "}\n";
    ASSERT_NO_FATAL_FAILURE(
        ParseSource(iree_make_cstring_view(kSource), out_module));
  }

  void ParseGfx11DynamicHalKernel(loom_module_t** out_module) {
    static const char kSource[] =
        "amdgpu.target<gfx1100> @gfx_target\n"
        "low.kernel.def target<amdgpu.rdna3.core>(@gfx_target) @loom_kernel() "
        "{\n"
        "  low.return\n"
        "}\n";
    ASSERT_NO_FATAL_FAILURE(
        ParseSource(iree_make_cstring_view(kSource), out_module));
  }

  void ParseGfx11KernelWithArguments(loom_module_t** out_module) {
    static const char kSource[] =
        "amdgpu.target<gfx1100> @gfx_target\n"
        "low.kernel.def target<amdgpu.rdna3.core>(@gfx_target) "
        "abi_layout({constant_count = 1, direct_arg_count = 1, "
        "direct_arg_names = {arg0 = \"extent\"}, direct_arg_offsets = [8], "
        "direct_arg_parameter_indices = [1], direct_arg_sizes = [4], "
        "geometry_args = 13, parameter_count = 2, resource_count = 1, "
        "resource_offsets = [0], "
        "resource_parameter_indices = [0], uses_kernarg_segment_ptr = true}) "
        "workgroup_size(64, 1, 1) @loom_kernel() {\n"
        "  %kernarg = low.live_in<amdgpu.kernarg_segment_ptr> : "
        "reg<amdgpu.sgpr x2>\n"
        "  %extent = low.op<amdgpu.s_load_dword_offset_only>(%kernarg) "
        "{offset = 8} : (reg<amdgpu.sgpr x2>) -> reg<amdgpu.sgpr>\n"
        "  %view = low.op<amdgpu.s_load_dwordx2_offset_only>(%kernarg) "
        "{offset = 0} : (reg<amdgpu.sgpr x2>) -> reg<amdgpu.sgpr x2>\n"
        "  low.return\n"
        "}\n";
    ASSERT_NO_FATAL_FAILURE(
        ParseSource(iree_make_cstring_view(kSource), out_module));
  }

  iree_string_view_t Gfx11ScalarArgumentPayloadSource() {
    static const char kSource[] =
        "amdgpu.target<gfx1100> @gfx_target\n"
        "kernel.def target(@gfx_target) export(\"scalar_payloads\") "
        "@scalar_payloads() {\n"
        "  %unit = index.constant 1 : index\n"
        "  kernel.launch.config workgroups(%unit, %unit, %unit) "
        "workgroup_size(%unit, %unit, %unit) : index\n"
        "} launch(%flag: i1, %i8: i8, %i16: i16, %i32: i32, %i64: i64, "
        "%f8e4: f8E4M3, %f8e5: f8E5M2, %f16: f16, %bf16: bf16, "
        "%f32: f32, %f64: f64, %index: index, %offset: offset, "
        "%output: buffer) {\n"
        "  kernel.return\n"
        "}\n";
    return iree_make_cstring_view(kSource);
  }

  iree_string_view_t Gfx11VectorArgumentPayloadSource() {
    static const char kSource[] =
        "amdgpu.target<gfx1100> @gfx_target\n"
        "kernel.def target(@gfx_target) export(\"vector_payloads\") "
        "@vector_payloads() {\n"
        "  %unit = index.constant 1 : index\n"
        "  kernel.launch.config workgroups(%unit, %unit, %unit) "
        "workgroup_size(%unit, %unit, %unit) : index\n"
        "} launch(%i1: vector<3xi1>, %i8: vector<5xi8>, "
        "%i16: vector<3xi16>, %i32: vector<3xi32>, "
        "%i64: vector<3xi64>, %f8e4: vector<5xf8E4M3>, "
        "%f8e5: vector<5xf8E5M2>, %f16: vector<3xf16>, "
        "%bf16: vector<3xbf16>, %f32: vector<3xf32>, "
        "%f64: vector<3xf64>, %output: buffer) {\n"
        "  kernel.return\n"
        "}\n";
    return iree_make_cstring_view(kSource);
  }

  iree_string_view_t Gfx1250TensorLoadSource() {
    static const char kSource[] =
        "amdgpu.target<gfx1250> @gfx_target\n"
        "kernel.def target(@gfx_target) @tensor_load() {\n"
        "  %one = index.constant 1 : index\n"
        "  %size = index.constant 64 : index\n"
        "  kernel.launch.config workgroups(%one, %one, %one) "
        "workgroup_size(%size, %one, %one) : index\n"
        "} launch(%input: buffer) {\n"
        "  %zero = index.constant 0 : offset\n"
        "  %bytes = index.constant 16384 : offset\n"
        "  %d0 = vector.splati 0 : vector<4xi32>\n"
        "  %d1 = vector.splati 0 : vector<8xi32>\n"
        "  %descriptor = kernel.tensor.lds.descriptor dgroups(%d0, %d1) : "
        "vector<4xi32>, vector<8xi32> -> kernel.tensor.lds.descriptor\n"
        "  %global = buffer.assume.memory_space<global> %input : buffer\n"
        "  %source = buffer.view %global[%zero] : buffer -> "
        "view<64x64xf32>\n"
        "  %scratch = buffer.alloca<workgroup> align(256) %bytes : buffer\n"
        "  %dest = buffer.view %scratch[%zero] : buffer -> "
        "view<64x64xf32>\n"
        "  %copy = kernel.async.tensor.load.to.lds %source to %dest using "
        "%descriptor {cache_scope = workgroup, cache_temporal = regular} : "
        "view<64x64xf32> to view<64x64xf32>, "
        "kernel.tensor.lds.descriptor -> kernel.async.token\n"
        "  %group = kernel.async.group %copy : kernel.async.token -> "
        "kernel.async.group\n"
        "  kernel.async.wait %group {newer_groups = 0} : "
        "kernel.async.group\n"
        "  kernel.return\n"
        "}\n";
    return iree_make_cstring_view(kSource);
  }

  void ParseGfx11MultiKernel(loom_module_t** out_module) {
    static const char kSource[] =
        "amdgpu.target<gfx1100> @gfx_target\n"
        "low.kernel.def target<amdgpu.rdna3.core>(@gfx_target) "
        "workgroup_size(64, 1, 1) "
        "@first_kernel() {\n"
        "  low.return\n"
        "}\n"
        "low.kernel.def target<amdgpu.rdna3.core>(@gfx_target) "
        "workgroup_size(64, 1, 1) "
        "@second_kernel() {\n"
        "  low.return\n"
        "}\n";
    ASSERT_NO_FATAL_FAILURE(
        ParseSource(iree_make_cstring_view(kSource), out_module));
  }

  void ParseGfx942FeatureDistinctMultiKernel(loom_module_t** out_module) {
    static const char kSource[] =
        "amdgpu.target<gfx942> @first_target "
        "{features = [-sramecc, -xnack]}\n"
        "amdgpu.target<gfx942> @second_target "
        "{features = [sramecc, -xnack]}\n"
        "low.kernel.def target<amdgpu.cdna3.core>(@first_target) "
        "workgroup_size(64, 1, 1) "
        "@first_kernel() {\n"
        "  low.return\n"
        "}\n"
        "low.kernel.def target<amdgpu.cdna3.core>(@second_target) "
        "workgroup_size(64, 1, 1) "
        "@second_kernel() {\n"
        "  low.return\n"
        "}\n";
    ASSERT_NO_FATAL_FAILURE(
        ParseSource(iree_make_cstring_view(kSource), out_module));
  }

  iree_string_view_t Gfx11SourceSanitizerKernelsSource() {
    static const char kSource[] =
        "amdgpu.target<gfx1100> @gfx_target\n"
        "kernel.def target(@gfx_target) @read_kernel() {\n"
        "  %one = index.constant 1 : index\n"
        "  %size = index.constant 64 : index\n"
        "  kernel.launch.config workgroups(%one, %one, %one) "
        "workgroup_size(%size, %one, %one) : index\n"
        "} launch(%input: buffer) {\n"
        "  %base = index.constant 0 : offset\n"
        "  %input_global = buffer.assume.memory_space<global> %input : "
        "buffer\n"
        "  %input_view = buffer.view %input_global[%base] : buffer -> "
        "view<1xi32>\n"
        "  sanitizer.assert.access<read> %input_view[0] : "
        "view<1xi32>\n"
        "  kernel.return\n"
        "}\n"
        "kernel.def target(@gfx_target) @write_kernel() {\n"
        "  %one = index.constant 1 : index\n"
        "  %size = index.constant 64 : index\n"
        "  kernel.launch.config workgroups(%one, %one, %one) "
        "workgroup_size(%size, %one, %one) : index\n"
        "} launch(%output: buffer) {\n"
        "  %base = index.constant 0 : offset\n"
        "  %output_global = buffer.assume.memory_space<global> %output : "
        "buffer\n"
        "  %output_view = buffer.view %output_global[%base] : buffer -> "
        "view<1xi32>\n"
        "  sanitizer.assert.access<write> %output_view[0] : "
        "view<1xi32>\n"
        "  kernel.return\n"
        "}\n";
    return iree_make_cstring_view(kSource);
  }

  void CompilePreparedLowSource(iree_string_view_t source,
                                loomc_module_t** out_module_handle,
                                loom_module_t** out_module) {
    *out_module_handle = nullptr;
    *out_module = nullptr;
    const loomc_allocator_t allocator = loomc_allocator_system();
    loomc_context_target_options_t target_options = {
        .type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS,
        .structure_size = sizeof(target_options),
        .next = nullptr,
        .target_environment = target_environment_,
    };
    loomc_context_options_t context_options = {
        .type = LOOMC_STRUCTURE_TYPE_CONTEXT_OPTIONS,
        .structure_size = sizeof(context_options),
        .next = &target_options,
    };
    loomc_context_t* compiler_context = nullptr;
    IREE_ASSERT_OK(iree_status_from_loomc(
        loomc_context_create(&context_options, allocator, &compiler_context)));
    loomc_workspace_t* workspace = nullptr;
    IREE_ASSERT_OK(iree_status_from_loomc(loomc_workspace_create(
        /*options=*/nullptr, allocator, &workspace)));
    loomc_compiler_t* compiler = nullptr;
    IREE_ASSERT_OK(iree_status_from_loomc(loomc_compiler_create(
        compiler_context, /*options=*/nullptr, allocator, &compiler)));
    loomc_result_t* program_result = nullptr;
    loomc_pass_program_t* pass_program = nullptr;
    IREE_ASSERT_OK(
        iree_status_from_loomc(loomc_pass_program_create_from_target_pipeline(
            compiler_context, /*options=*/nullptr, allocator, &pass_program,
            &program_result)));
    ASSERT_TRUE(loomc_result_succeeded(program_result))
        << LoomcDiagnosticSummary(program_result);
    loomc_result_release(program_result);

    const loomc_source_options_t source_options = {
        .type = LOOMC_STRUCTURE_TYPE_SOURCE_OPTIONS,
        .structure_size = sizeof(source_options),
        .next = nullptr,
        .format = LOOMC_SOURCE_FORMAT_TEXT,
        .identifier = loomc_make_cstring_view("amdgpu_emit_test.loom"),
        .contents = loomc_make_byte_span(source.data, source.size),
        .storage = LOOMC_SOURCE_STORAGE_COPY,
    };
    loomc_source_t* compiler_source = nullptr;
    IREE_ASSERT_OK(iree_status_from_loomc(
        loomc_source_create(&source_options, allocator, &compiler_source)));
    loomc_module_t* module_handle = nullptr;
    loomc_result_t* deserialize_result = nullptr;
    IREE_ASSERT_OK(iree_status_from_loomc(loomc_module_deserialize_from_source(
        compiler_context, workspace, compiler_source, /*options=*/nullptr,
        allocator, &module_handle, &deserialize_result)));
    loomc_source_release(compiler_source);
    ASSERT_TRUE(loomc_result_succeeded(deserialize_result))
        << LoomcDiagnosticSummary(deserialize_result);
    loomc_result_release(deserialize_result);

    loomc_result_t* compile_result = nullptr;
    IREE_ASSERT_OK(iree_status_from_loomc(
        loomc_compile_module(compiler, workspace, pass_program, module_handle,
                             /*options=*/nullptr, allocator, &compile_result)));
    ASSERT_TRUE(loomc_result_succeeded(compile_result))
        << LoomcDiagnosticSummary(compile_result);
    loomc_result_release(compile_result);

    loomc_module_t* projected_module = nullptr;
    IREE_ASSERT_OK(iree_status_from_loomc(loomc_module_clone(
        module_handle, workspace, allocator, &projected_module)));
    loomc_module_release(module_handle);
    const loomc_module_mutable_interop_view_t view =
        loomc_module_get_mutable_interop_view(projected_module);
    ASSERT_NE(view.module, nullptr);
    *out_module_handle = projected_module;
    *out_module = view.module;

    loomc_pass_program_release(pass_program);
    loomc_compiler_release(compiler);
    loomc_workspace_release(workspace);
    loomc_context_release(compiler_context);
  }

  void ParseGfx942Kernel(loom_module_t** out_module) {
    static const char kSource[] =
        "amdgpu.target<gfx942> @gfx_target\n"
        "low.kernel.def target<amdgpu.cdna3.core>(@gfx_target) "
        "workgroup_size(64, 1, 1) "
        "@loom_kernel() {\n"
        "  low.return\n"
        "}\n";
    ASSERT_NO_FATAL_FAILURE(
        ParseSource(iree_make_cstring_view(kSource), out_module));
  }

  void ParseKernelForTarget(const loom_amdgpu_target_info_t* target,
                            iree_string_view_t target_attrs,
                            loom_module_t** out_module) {
    ASSERT_NE(target, nullptr);

    std::string source = "amdgpu.target<";
    source.append(target->name.data, target->name.size);
    source += "> @gfx_target";
    if (!iree_string_view_is_empty(target_attrs)) {
      source += " {";
      source.append(target_attrs.data, target_attrs.size);
      source += "}";
    }
    source +=
        "\n"
        "low.kernel.def target<";
    source.append(target->descriptor_set_key.data,
                  target->descriptor_set_key.size);
    source +=
        ">(@gfx_target) workgroup_size(64, 1, 1) "
        "@loom_kernel() {\n"
        "  low.return\n"
        "}\n";

    ASSERT_NO_FATAL_FAILURE(ParseSource(
        iree_make_string_view(source.data(), source.size()), out_module))
        << StringViewToString(target->name);
  }

  void ParseKernelForTarget(const loom_amdgpu_target_info_t* target,
                            loom_module_t** out_module) {
    ParseKernelForTarget(target, iree_string_view_empty(), out_module);
  }

  bool IsDescriptorSetLinked(iree_string_view_t descriptor_set_key) const {
    return loom_low_descriptor_registry_lookup(&low_registry_.registry,
                                               descriptor_set_key) != nullptr;
  }

  bool IsTargetDescriptorSetLinked(
      const loom_amdgpu_target_info_t* target) const {
    return IsDescriptorSetLinked(target->descriptor_set_key);
  }

  void EmitGfx942Kernel(DiagnosticCapture* capture, bool* out_emitted) {
    loom_module_t* module = nullptr;
    ASSERT_NO_FATAL_FAILURE(ParseGfx942Kernel(&module));

    loom_amdgpu_hal_kernel_library_t library = {};
    loom_amdgpu_hal_kernel_library_options_t options = {
        .diagnostic_sink = capture->sink(),
        .max_errors = 20,
    };
    iree_status_t status = loom_amdgpu_compile_hal_kernel_library(
        module, &options, iree_allocator_system(), out_emitted, &library);
    loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                                iree_allocator_system());
    loom_module_free(module);
    IREE_ASSERT_OK(status);
  }

  iree_arena_block_pool_t block_pool_;
  loomc_target_environment_t* target_environment_ = nullptr;
  const loom_target_environment_t* native_target_environment_ = nullptr;
  loom_context_t context_ = {};
  loom_target_low_descriptor_registry_t low_registry_ = {};
};

TEST_F(AmdgpuHalKernelLibraryTest, EmitsGfx942Kernel) {
  if (!IsDescriptorSetLinked(IREE_SV("amdgpu.cdna3.core"))) {
    GTEST_SKIP() << "amdgpu.cdna3.core is not linked in this build";
  }
  DiagnosticCapture capture;
  bool emitted = false;
  ASSERT_NO_FATAL_FAILURE(EmitGfx942Kernel(&capture, &emitted));

  EXPECT_TRUE(emitted) << DiagnosticSummary(capture);
  EXPECT_TRUE(capture.diagnostics.empty()) << DiagnosticSummary(capture);
}

TEST_F(AmdgpuHalKernelLibraryTest, SharesLeafFunctionAcrossKernelEntries) {
  loom_module_t* module = nullptr;
  ASSERT_NO_FATAL_FAILURE(ParseGfx11KernelsWithSharedLeafCall(&module));

  loom_target_compile_report_t report = {};
  loom_target_compile_report_initialize(iree_allocator_system(), &report);
  DiagnosticCapture capture;
  loom_amdgpu_hal_kernel_library_options_t options = {
      .diagnostic_sink = capture.sink(),
      .max_errors = 20,
      .report = &report,
      .capture_target_listing = true,
  };
  bool emitted = false;
  loom_amdgpu_hal_kernel_library_t library = {};
  IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
      module, &options, iree_allocator_system(), &emitted, &library));

  ASSERT_TRUE(emitted) << DiagnosticSummary(capture);
  EXPECT_TRUE(capture.diagnostics.empty()) << DiagnosticSummary(capture);
  std::string listing;
  IREE_ASSERT_OK(
      CloneByteSequenceToString(library.target_listing_data, &listing));
  EXPECT_NE(listing.find("s_add_u32 s32, s32, @leaf@rel32_lo"),
            std::string::npos);
  EXPECT_NE(listing.find("s_addc_u32 s33, s33, @leaf@rel32_hi"),
            std::string::npos);
  EXPECT_NE(listing.find("s_swappc_b64 s[30:31], s[32:33]"), std::string::npos);
  const size_t leaf_definition = listing.find(".type leaf,@function\nleaf:\n");
  ASSERT_NE(leaf_definition, std::string::npos);
  EXPECT_EQ(listing.find(".type leaf,@function\nleaf:\n", leaf_definition + 1),
            std::string::npos);
  EXPECT_NE(listing.find("s_setpc_b64 s[30:31]"), std::string::npos);
  const size_t first_private_size =
      listing.find(".amdhsa_private_segment_fixed_size 16");
  ASSERT_NE(first_private_size, std::string::npos);
  const size_t second_private_size = listing.find(
      ".amdhsa_private_segment_fixed_size 16", first_private_size + 1);
  ASSERT_NE(second_private_size, std::string::npos);
  EXPECT_EQ(listing.find(".amdhsa_private_segment_fixed_size 16",
                         second_private_size + 1),
            std::string::npos);

  ASSERT_NE(library.hsaco_data, nullptr);
  std::string hsaco;
  IREE_ASSERT_OK(CloneByteSequenceToString(library.hsaco_data, &hsaco));
  const std::vector<Section> sections = ReadSections(hsaco);
  const Section& dynamic_symbol_table = FindSection(sections, ".dynsym");
  const Section& dynamic_string_table = FindSection(sections, ".dynstr");
  const Section& symbol_table = FindSection(sections, ".symtab");
  const Section& string_table = FindSection(sections, ".strtab");
  const Section& text = FindSection(sections, ".text");
  EXPECT_EQ(CountSymbolsNamed(hsaco, dynamic_symbol_table, dynamic_string_table,
                              "leaf"),
            0u);
  ASSERT_EQ(CountSymbolsNamed(hsaco, symbol_table, string_table, "leaf"), 1u);
  EXPECT_EQ(CountSymbolsNamed(hsaco, symbol_table, string_table, "unused"), 0u);
  const ElfSymbol helper =
      FindSymbol(hsaco, symbol_table, string_table, "leaf");
  EXPECT_EQ(helper.info, 2u);  // STB_LOCAL | STT_FUNC.
  EXPECT_EQ(helper.section_index, text.index);
  EXPECT_EQ(helper.size, 24u);

  const Section& rodata = FindSection(sections, ".rodata");
  const ElfSymbol shared_data = FindSymbol(hsaco, dynamic_symbol_table,
                                           dynamic_string_table, "shared_data");
  EXPECT_EQ(shared_data.info, 0x11u);  // STB_GLOBAL | STT_OBJECT.
  EXPECT_EQ(shared_data.section_index, rodata.index);
  EXPECT_EQ(shared_data.size, 16u);
  const uint64_t data_displacement =
      shared_data.value + 8u - (helper.value + 4u);
  const size_t helper_file_offset =
      (size_t)(text.offset + (helper.value - text.address));
  ASSERT_LE(helper_file_offset + helper.size, hsaco.size());
  EXPECT_EQ(LoadLeU32(hsaco, helper_file_offset + 8u),
            (uint32_t)data_displacement);
  EXPECT_EQ(LoadLeU32(hsaco, helper_file_offset + 16u),
            (uint32_t)(data_displacement >> 32));

  for (const char* entry_name : {"loom_kernel_a", "loom_kernel_b"}) {
    const ElfSymbol entry = FindSymbol(hsaco, dynamic_symbol_table,
                                       dynamic_string_table, entry_name);
    ASSERT_EQ(entry.section_index, text.index);
    ASSERT_GE(entry.value, text.address);
    ASSERT_EQ(entry.size, 28u);
    const size_t entry_file_offset =
        (size_t)(text.offset + (entry.value - text.address));
    ASSERT_LE(entry_file_offset + entry.size, hsaco.size());
    // S_GETPC_B64 captures entry byte 4. Both call sites resolve to the one
    // artifact-local helper symbol laid out after the kernel entries.
    ASSERT_GE(helper.value, entry.value + 4u);
    const uint64_t displacement = helper.value - (entry.value + 4u);
    EXPECT_EQ(LoadLeU32(hsaco, entry_file_offset + 8u), (uint32_t)displacement);
    EXPECT_EQ(LoadLeU32(hsaco, entry_file_offset + 16u),
              (uint32_t)(displacement >> 32));
  }

  ASSERT_EQ(report.entry_rows.count, 2u);
  const loom_target_compile_report_entry_t* entry_a =
      FindEntry(report, "loom_kernel_a");
  const loom_target_compile_report_entry_t* entry_b =
      FindEntry(report, "loom_kernel_b");
  ASSERT_NE(entry_a, nullptr);
  ASSERT_NE(entry_b, nullptr);
  EXPECT_EQ(entry_a->emitted_code_byte_count, 52u);
  EXPECT_EQ(entry_b->emitted_code_byte_count, 52u);
  EXPECT_EQ(entry_a->schedule_node_count, entry_b->schedule_node_count);
  EXPECT_GT(entry_a->schedule_node_count, 1u);
  EXPECT_GT(entry_a->static_instruction_mix.scalar_alu_count, 0u);
  EXPECT_GT(entry_b->static_instruction_mix.scalar_alu_count, 0u);
  EXPECT_EQ(report.emitted_code_byte_count, 80u);
  EXPECT_EQ(report.emitted_code_storage_byte_count, text.size);
  EXPECT_LT(
      report.emitted_instruction_count,
      entry_a->emitted_instruction_count + entry_b->emitted_instruction_count);

  loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                              iree_allocator_system());
  loom_target_compile_report_deinitialize(&report);
  loom_module_free(module);
}

TEST_F(AmdgpuHalKernelLibraryTest, RetainsRequestedArtifactMetadata) {
  loom_module_t* module = nullptr;
  ASSERT_NO_FATAL_FAILURE(ParseGfx11KernelWithArguments(&module));

  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(&block_pool_, &scratch_arena);
  loom_target_compile_report_t report = {};
  loom_target_compile_report_initialize(iree_allocator_system(), &report);
  report.requested_detail_flags =
      LOOM_TARGET_COMPILE_REPORT_DETAIL_PRESSURE_ROWS |
      LOOM_TARGET_COMPILE_REPORT_DETAIL_SPILL_ROWS |
      LOOM_TARGET_COMPILE_REPORT_DETAIL_SOURCE_LOW_ROWS;
  loom_target_emit_request_t request = {
      .module = module,
      .flags = LOOM_TARGET_EMIT_REQUEST_FLAG_RETAIN_TARGET_BUNDLE |
               LOOM_TARGET_EMIT_REQUEST_FLAG_TARGET_LISTING,
      .compile_report = &report,
      .scratch_arena = &scratch_arena,
      .allocator = iree_allocator_system(),
  };
  loom_target_emit_artifact_t artifact = {};
  bool emitted = false;
  IREE_ASSERT_OK(loom_amdgpu_hal_kernel_library_emitter.emit(&request, &emitted,
                                                             &artifact));

  ASSERT_TRUE(emitted);
  ASSERT_NE(artifact.target_bundle, nullptr);
  EXPECT_EQ(artifact.target_bundle->snapshot->codegen_format,
            LOOM_TARGET_CODEGEN_FORMAT_LOW_NATIVE);
  EXPECT_EQ(artifact.target_bundle->snapshot->artifact_format,
            LOOM_TARGET_ARTIFACT_FORMAT_ELF);
  EXPECT_EQ(artifact.target_bundle->export_plan->abi_kind,
            LOOM_TARGET_ABI_HAL_KERNEL);
  EXPECT_EQ(artifact.target_artifact_format, LOOM_TARGET_ARTIFACT_FORMAT_ELF);
  ASSERT_NE(artifact.contents, nullptr);
  EXPECT_GT(iree_byte_sequence_length(artifact.contents), 0u);
  iree_const_byte_span_t contiguous_contents = iree_const_byte_span_empty();
  EXPECT_TRUE(iree_byte_sequence_try_get_contiguous_span(artifact.contents,
                                                         &contiguous_contents));
  EXPECT_EQ(contiguous_contents.data_length,
            iree_byte_sequence_length(artifact.contents));
  EXPECT_TRUE(iree_string_view_equal(artifact.target_listing_format,
                                     IREE_SV("amdgpu-assembly")));
  ASSERT_NE(artifact.target_listing_contents, nullptr);
  EXPECT_GT(iree_byte_sequence_length(artifact.target_listing_contents), 0u);
  EXPECT_EQ(report.source_low_rows.count, 0u);
  EXPECT_GT(report.pressure_rows.count, 0u);
  EXPECT_NE(report.pressure_rows.head, nullptr);

  loom_target_emit_artifact_release(&artifact);
  loom_target_compile_report_deinitialize(&report);
  iree_arena_deinitialize(&scratch_arena);
  loom_module_free(module);
}

TEST_F(AmdgpuHalKernelLibraryTest,
       EmitsGenericGfx11RepresentationForGfx1151Version) {
  const loom_amdgpu_target_info_t* gfx1151 = nullptr;
  IREE_ASSERT_OK(
      loom_amdgpu_target_info_lookup_target(IREE_SV("gfx1151"), &gfx1151));
  ASSERT_NE(gfx1151, nullptr);
  if (!IsDescriptorSetLinked(IREE_SV("amdgpu.gfx11.generic.core")) ||
      !IsTargetDescriptorSetLinked(gfx1151)) {
    GTEST_SKIP() << "generic gfx11 and gfx1151 descriptor sets are required";
  }

  static const char kSource[] =
      "amdgpu.target<gfx11-generic> @authored_target\n"
      "low.kernel.def target<amdgpu.gfx11.generic.core>(@authored_target) "
      "workgroup_size(64, 1, 1) @loom_kernel() {\n"
      "  %lane = low.live_in<amdgpu.workitem_id.x> : "
      "reg<amdgpu.vgpr>\n"
      "  low.return\n"
      "}\n";
  loom_module_t* module = nullptr;
  ASSERT_NO_FATAL_FAILURE(
      ParseSource(iree_make_cstring_view(kSource), &module));

  iree_arena_allocator_t version_arena;
  iree_arena_initialize(&block_pool_, &version_arena);
  loom_symbol_fact_table_t symbol_facts = {};
  loom_symbol_fact_table_initialize(&symbol_facts, &version_arena);
  const loom_string_id_t function_name_id =
      loom_module_lookup_string(module, IREE_SV("loom_kernel"));
  ASSERT_NE(function_name_id, LOOM_STRING_ID_INVALID);
  const loom_symbol_id_t function_symbol_id =
      loom_module_find_symbol(module, function_name_id);
  ASSERT_NE(function_symbol_id, LOOM_SYMBOL_ID_INVALID);
  const loom_symbol_facts_base_t* function_base_facts = nullptr;
  IREE_ASSERT_OK(loom_symbol_fact_table_lookup(
      &symbol_facts, module, function_symbol_id, &function_base_facts));
  const loom_func_symbol_facts_t* function_facts =
      loom_func_symbol_facts_cast(function_base_facts);
  ASSERT_NE(function_facts, nullptr);
  const loom_symbol_facts_base_t* target_base_facts = nullptr;
  IREE_ASSERT_OK(loom_symbol_fact_table_lookup_ref(
      &symbol_facts, module, function_facts->target_symbol,
      &target_base_facts));
  const loom_target_symbol_facts_t* authored_target =
      loom_target_symbol_facts_cast(target_base_facts);
  ASSERT_NE(authored_target, nullptr);
  const loom_symbol_ref_t authored_target_symbol = authored_target->symbol;

  loom_amdgpu_target_identity_t identity = {};
  loom_amdgpu_target_identity_initialize(gfx1151, &identity);
  loom_amdgpu_target_profile_t target_profile = {};
  IREE_ASSERT_OK(
      loom_amdgpu_target_profile_initialize(&identity, &target_profile));
  loom_target_facts_t* exact_facts = nullptr;
  IREE_ASSERT_OK(loom_target_profile_project_facts(
      &target_profile.base, &version_arena, &exact_facts));
  ASSERT_TRUE(loom_target_facts_satisfy_specialization_requirement(
      exact_facts, authored_target->projection));
  loom_target_facts_builder_apply_requirement(authored_target->projection,
                                              exact_facts);

  bool contract_valid = false;
  const loom_target_facts_t* function_target_facts = nullptr;
  IREE_ASSERT_OK(loom_target_function_contract_refine_facts(
      module, function_facts, authored_target->name, exact_facts,
      iree_diagnostic_emitter_t{}, &version_arena, &contract_valid,
      &function_target_facts));
  ASSERT_TRUE(contract_valid);
  ASSERT_NE(function_target_facts, nullptr);
  loom_target_function_version_t function_version = {};
  function_version.base.type = &loom_target_function_version_type;
  function_version.base.function = loom_func_like_cast(
      module, module->symbols.entries[function_symbol_id].defining_op);
  ASSERT_TRUE(loom_func_like_isa(function_version.base.function));
  function_version.authored_target_name = authored_target->name;
  function_version.target_requirement_facts = authored_target->projection;
  function_version.function_target_facts = function_target_facts;
  loom_function_version_t* version_values[] = {
      &function_version.base,
  };
  loom_function_version_list_t function_versions = {
      .values = version_values,
      .count = IREE_ARRAYSIZE(version_values),
  };

  loom_target_compile_report_t report = {};
  loom_target_compile_report_initialize(iree_allocator_system(), &report);
  DiagnosticCapture capture;
  loom_amdgpu_hal_kernel_library_options_t options = {
      .function_versions = &function_versions,
      .diagnostic_sink = capture.sink(),
      .max_errors = 20,
      .report = &report,
  };
  bool emitted = false;
  loom_amdgpu_hal_kernel_library_t library = {};
  IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
      module, &options, iree_allocator_system(), &emitted, &library));

  EXPECT_TRUE(emitted) << DiagnosticSummary(capture);
  EXPECT_TRUE(capture.diagnostics.empty()) << DiagnosticSummary(capture);
  EXPECT_TRUE(
      iree_string_view_equal(report.target_family_name, IREE_SV("amdgpu")));
  char expected_target_key_storage[128] = {};
  iree_string_view_t expected_target_key = iree_string_view_empty();
  IREE_ASSERT_OK(loom_amdgpu_artifact_key_format(
      &identity, sizeof(expected_target_key_storage),
      expected_target_key_storage, &expected_target_key));
  EXPECT_TRUE(iree_string_view_equal(library.target_key, expected_target_key))
      << "actual: " << StringViewToString(library.target_key)
      << ", expected: " << StringViewToString(expected_target_key);
  EXPECT_TRUE(
      HasTargetCapabilityString(report, "amdgpu", "processor", "gfx1151"));
  EXPECT_TRUE(HasTargetCapabilityString(report, "amdgpu", "descriptor_set",
                                        "amdgpu.rdna3_5.core"));
  loom_symbol_fact_table_t retained_symbol_facts = {};
  loom_symbol_fact_table_initialize(&retained_symbol_facts, &version_arena);
  const loom_symbol_facts_base_t* retained_target_base_facts = nullptr;
  IREE_ASSERT_OK(loom_symbol_fact_table_lookup_ref(
      &retained_symbol_facts, module, authored_target_symbol,
      &retained_target_base_facts));
  const loom_target_symbol_facts_t* retained_target =
      loom_target_symbol_facts_cast(retained_target_base_facts);
  ASSERT_NE(retained_target, nullptr);
  ASSERT_NE(retained_target->projection, nullptr);
  EXPECT_TRUE(iree_string_view_equal(
      loom_target_facts_identity_name(retained_target->projection),
      IREE_SV("gfx11-generic")));

  loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                              iree_allocator_system());
  loom_target_compile_report_deinitialize(&report);
  iree_arena_deinitialize(&version_arena);
  loom_module_free(module);
}

TEST_F(AmdgpuHalKernelLibraryTest, RejectsIncompatibleRepresentationContract) {
  const loom_amdgpu_target_info_t* gfx1151 = nullptr;
  IREE_ASSERT_OK(
      loom_amdgpu_target_info_lookup_target(IREE_SV("gfx1151"), &gfx1151));
  ASSERT_NE(gfx1151, nullptr);
  if (!IsDescriptorSetLinked(IREE_SV("amdgpu.rdna3.core")) ||
      !IsTargetDescriptorSetLinked(gfx1151)) {
    GTEST_SKIP() << "RDNA3 and gfx1151 descriptor sets are required";
  }

  static const char kSource[] =
      "amdgpu.target<gfx1151> @gfx_target\n"
      "low.kernel.def target<amdgpu.rdna3.core>(@gfx_target) "
      "workgroup_size(64, 1, 1) @loom_kernel() {\n"
      "  low.return\n"
      "}\n";
  loom_module_t* module = nullptr;
  ASSERT_NO_FATAL_FAILURE(
      ParseSource(iree_make_cstring_view(kSource), &module));

  DiagnosticCapture capture;
  loom_amdgpu_hal_kernel_library_options_t options = {
      .diagnostic_sink = capture.sink(),
      .max_errors = 20,
  };
  bool emitted = true;
  loom_amdgpu_hal_kernel_library_t library = {};
  IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
      module, &options, iree_allocator_system(), &emitted, &library));

  EXPECT_FALSE(emitted);
  ASSERT_EQ(capture.diagnostics.size(), 1u) << DiagnosticSummary(capture);
  const CapturedDiagnostic* diagnostic =
      FindDiagnostic(capture, LOOM_ERR_TARGET_065);
  ASSERT_NE(diagnostic, nullptr);
  EXPECT_EQ(GetStringParam(*diagnostic, 0), "loom_kernel");
  EXPECT_EQ(GetStringParam(*diagnostic, 1), "amdgpu.rdna3.core");
  EXPECT_EQ(GetStringParam(*diagnostic, 2), "gfx1151");
  EXPECT_EQ(GetStringParam(*diagnostic, 3), "amdgpu.rdna3_5.core");

  loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                              iree_allocator_system());
  loom_module_free(module);
}

TEST_F(AmdgpuHalKernelLibraryTest, EmitsGfx1250HardwareEntryEnvelope) {
  const loom_amdgpu_target_info_t* target = nullptr;
  IREE_ASSERT_OK(
      loom_amdgpu_target_info_lookup_target(IREE_SV("gfx1250"), &target));
  ASSERT_NE(target, nullptr);
  const loom_amdgpu_processor_info_t* processor =
      loom_amdgpu_target_info_target_processor(target);
  ASSERT_NE(processor, nullptr);
  if (!IsTargetDescriptorSetLinked(target)) {
    GTEST_SKIP() << "amdgpu.rdna4.gfx125x.core is not linked in this build";
  }
  loom_module_t* module = nullptr;
  ASSERT_NO_FATAL_FAILURE(ParseKernelForTarget(target, &module));

  loom_target_compile_report_t report = {};
  loom_target_compile_report_initialize(iree_allocator_system(), &report);
  DiagnosticCapture capture;
  loom_amdgpu_hal_kernel_library_t library = {};
  loom_amdgpu_hal_kernel_library_options_t options = {
      .diagnostic_sink = capture.sink(),
      .max_errors = 20,
      .report = &report,
  };
  bool emitted = false;
  IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
      module, &options, iree_allocator_system(), &emitted, &library));

  EXPECT_TRUE(emitted) << DiagnosticSummary(capture);
  EXPECT_TRUE(capture.diagnostics.empty()) << DiagnosticSummary(capture);
  ASSERT_NE(library.hsaco_data, nullptr);
  std::string hsaco;
  IREE_ASSERT_OK(CloneByteSequenceToString(library.hsaco_data, &hsaco));
  const std::vector<Section> sections = ReadSections(hsaco);
  const Section& dynamic_symbol_table = FindSection(sections, ".dynsym");
  const Section& dynamic_string_table = FindSection(sections, ".dynstr");
  const Section& text = FindSection(sections, ".text");
  const ElfSymbol entry = FindSymbol(hsaco, dynamic_symbol_table,
                                     dynamic_string_table, "loom_kernel");
  static const uint8_t kExpectedEntryText[] = {
      0x00, 0x40, 0x17, 0xee, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x7e, 0x41, 0x06, 0x80, 0xb9,
      0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0xb0, 0xbf,
  };
  ASSERT_EQ(entry.section_index, text.index);
  ASSERT_GE(entry.value, text.address);
  ASSERT_LE(entry.value - text.address, text.size);
  ASSERT_EQ(entry.size, sizeof(kExpectedEntryText));
  const size_t entry_file_offset =
      (size_t)(text.offset + (entry.value - text.address));
  ASSERT_LE(entry_file_offset + sizeof(kExpectedEntryText), hsaco.size());
  EXPECT_EQ(hsaco.substr(entry_file_offset, sizeof(kExpectedEntryText)),
            std::string(reinterpret_cast<const char*>(kExpectedEntryText),
                        sizeof(kExpectedEntryText)));
  EXPECT_EQ(report.entry_rows.count, 1u);
  EXPECT_TRUE(HasEntry(report, "loom_kernel"));
  EXPECT_EQ(report.emitted_instruction_count,
            report.emission_breakdown.body_instruction_count +
                report.emission_breakdown.entry_instruction_count);
  EXPECT_EQ(report.emission_breakdown.entry_instruction_count, 3u);
  EXPECT_EQ(report.target_resources.subgroup_size, 32u);
  EXPECT_EQ(report.target_resources.max_subgroups_per_simd, 16u);
  EXPECT_EQ(report.target_resources.resident_subgroups_per_simd, 8u);
  EXPECT_EQ(report.target_resources.occupancy_percent, 50u);
  EXPECT_TRUE(iree_string_view_equal(report.target_resources.limiting_resource,
                                     IREE_SV("amdgpu.workgroup_slots")));

  loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                              iree_allocator_system());
  loom_target_compile_report_deinitialize(&report);
  loom_module_free(module);
}

TEST_F(AmdgpuHalKernelLibraryTest, EmitsDynamicLocalSizeKernel) {
  loom_module_t* module = nullptr;
  ASSERT_NO_FATAL_FAILURE(ParseGfx11DynamicHalKernel(&module));

  loom_target_artifact_manifest_collect_options_t artifact_manifest_options;
  loom_target_artifact_manifest_collect_options_initialize(
      &artifact_manifest_options);
  artifact_manifest_options.mode = LOOM_TARGET_ARTIFACT_MANIFEST_MODE_SUMMARY;

  DiagnosticCapture capture;
  loom_amdgpu_hal_kernel_library_t library = {};
  loom_amdgpu_hal_kernel_library_options_t options = {
      .diagnostic_sink = capture.sink(),
      .max_errors = 20,
      .artifact_manifest = artifact_manifest_options,
  };
  bool emitted = false;
  IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
      module, &options, iree_allocator_system(), &emitted, &library));

  EXPECT_TRUE(emitted) << DiagnosticSummary(capture);
  EXPECT_TRUE(capture.diagnostics.empty()) << DiagnosticSummary(capture);
  ASSERT_NE(library.hsaco_data, nullptr);
  std::string hsaco;
  IREE_ASSERT_OK(CloneByteSequenceToString(library.hsaco_data, &hsaco));
  EXPECT_NE(hsaco.find("loom_kernel.kd"), std::string::npos);
  EXPECT_NE(hsaco.find(".max_flat_workgroup_size"), std::string::npos);
  EXPECT_EQ(hsaco.find(".reqd_workgroup_size"), std::string::npos);
  EXPECT_EQ(hsaco.find(".cluster_dims"), std::string::npos);

  ASSERT_NE(library.artifact_manifest.contents, nullptr);
  std::string manifest;
  IREE_ASSERT_OK(
      CloneByteSequenceToString(library.artifact_manifest.contents, &manifest));
  EXPECT_NE(manifest.find("\"name\":\"loom_kernel\""), std::string::npos)
      << manifest;
  EXPECT_NE(manifest.find("\"subgroup_size\":32"), std::string::npos)
      << manifest;
  EXPECT_EQ(manifest.find("\"workgroup_size\""), std::string::npos) << manifest;

  loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                              iree_allocator_system());
  loom_module_free(module);
}

TEST_F(AmdgpuHalKernelLibraryTest, EmitsEveryLinkedCanonicalTarget) {
  iree_host_size_t linked_supported_count = 0;
  const iree_host_size_t target_count = loom_amdgpu_target_info_target_count();
  for (iree_host_size_t i = 0; i < target_count; ++i) {
    const loom_amdgpu_target_info_t* target =
        loom_amdgpu_target_info_target_at(i);
    ASSERT_NE(target, nullptr);
    const loom_amdgpu_processor_info_t* processor =
        loom_amdgpu_target_info_target_processor(target);
    ASSERT_NE(processor, nullptr);
    ASSERT_TRUE(
        loom_amdgpu_processor_properties_support_hsaco(&processor->properties));
    if (!IsTargetDescriptorSetLinked(target)) {
      continue;
    }
    ++linked_supported_count;

    loom_module_t* module = nullptr;
    ASSERT_NO_FATAL_FAILURE(ParseKernelForTarget(target, &module));

    DiagnosticCapture capture;
    loom_amdgpu_hal_kernel_library_t library = {};
    loom_amdgpu_hal_kernel_library_options_t options = {
        .diagnostic_sink = capture.sink(),
        .max_errors = 20,
    };
    bool emitted = false;
    IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
        module, &options, iree_allocator_system(), &emitted, &library))
        << StringViewToString(target->name);

    EXPECT_TRUE(emitted) << StringViewToString(target->name);
    EXPECT_TRUE(capture.diagnostics.empty())
        << StringViewToString(target->name);
    EXPECT_NE(library.hsaco_data, nullptr) << StringViewToString(target->name);
    // Exercise the runtime image boundary directly with the emitted sequence.
    // No contiguous clone or compiler-private representation reaches the
    // loader.
    iree_hal_amd_gpu_image_t image = {};
    iree_status_t image_status = iree_hal_amd_gpu_hsaco_image_initialize(
        library.hsaco_data, iree_allocator_system(), &image);
    if (!iree_status_is_ok(image_status)) {
      loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                                  iree_allocator_system());
      loom_module_free(module);
      IREE_ASSERT_OK(image_status) << StringViewToString(target->name);
    }
    ASSERT_EQ(image.metadata.kernel_count, 1u);
    EXPECT_EQ(StringViewToString(image.metadata.kernels[0].name),
              "loom_kernel");
    // HIP reads the metadata while the GPU uses COMPUTE_PGM_RSRC1.WGP_MODE.
    constexpr uint32_t kWgpMode = 1u << 29;
    const bool wgp_mode = (image.kernels[0].compute_pgm_rsrc1 & kWgpMode) != 0;
    EXPECT_EQ(image.metadata.kernels[0].has_workgroup_processor_mode, wgp_mode)
        << StringViewToString(target->name);
    EXPECT_EQ(image.metadata.kernels[0].workgroup_processor_mode, wgp_mode)
        << StringViewToString(target->name);
    std::vector<uint8_t> loaded(image.byte_length, 0xa5);
    std::vector<iree_byte_span_t> mappings;
    for (iree_host_size_t j = 0; j < image.segment_count; ++j) {
      mappings.push_back(iree_make_byte_span(
          loaded.data() + image.segments[j].offset, image.segments[j].length));
    }
    IREE_ASSERT_OK(iree_hal_amd_gpu_image_load(
        &image, 0x100000000ull, 0, nullptr, mappings.size(), mappings.data()));
    EXPECT_EQ(image.kernels[0].entry_offset % 256, 0u);
    EXPECT_EQ(image.kernels[0].descriptor_offset % 64, 0u);
    iree_hal_amd_gpu_image_deinitialize(&image);

    std::string hsaco;
    IREE_ASSERT_OK(CloneByteSequenceToString(library.hsaco_data, &hsaco));
    EXPECT_GT(hsaco.size(), 64u) << StringViewToString(target->name);
    if (hsaco.size() > 64u) {
      EXPECT_EQ(LoadLeU32(hsaco, 48),
                processor->properties.elf.machine_flags |
                    processor->properties.elf.feature_flags |
                    (processor->properties.elf.generic_version
                     << LOOM_AMDGPU_ELF_GENERIC_VERSION_OFFSET_V6))
          << StringViewToString(target->name);
    }
    EXPECT_NE(iree_string_view_find(library.target_key, target->name, 0),
              IREE_STRING_VIEW_NPOS)
        << StringViewToString(target->name);
    loom_amdgpu_target_identity_t identity = {};
    loom_amdgpu_target_identity_initialize(target, &identity);
    iree_arena_allocator_t target_id_arena;
    iree_arena_initialize(&block_pool_, &target_id_arena);
    iree_string_view_t expected_target_id = iree_string_view_empty();
    IREE_ASSERT_OK(loom_amdgpu_artifact_key_format_arena(
        &identity, &target_id_arena, &expected_target_id));
    EXPECT_TRUE(iree_string_view_equal(library.target_key, expected_target_id))
        << StringViewToString(target->name);
    iree_arena_deinitialize(&target_id_arena);
    EXPECT_NE(hsaco.find("loom_kernel.kd"), std::string::npos)
        << StringViewToString(target->name);

    loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                                iree_allocator_system());
    loom_module_free(module);
  }
  EXPECT_GE(linked_supported_count, 1u);
}

TEST_F(AmdgpuHalKernelLibraryTest,
       PreservesStructuredIdentityAcrossArtifactSurfaces) {
  struct TargetCase {
    // Canonical target represented across every artifact surface.
    const loom_amdgpu_target_info_t* target;
    // Target-record attributes selecting AMDHSA feature coordinates.
    std::string target_attrs;
    // Exact canonical feature array expected in the artifact manifest.
    std::string features_json;
  };
  std::vector<TargetCase> cases;
  const loom_amdgpu_target_info_t* gfx942 = nullptr;
  IREE_ASSERT_OK(
      loom_amdgpu_target_info_lookup_target(IREE_SV("gfx942"), &gfx942));
  cases.push_back({
      .target = gfx942,
      .target_attrs = "features = [sramecc, -xnack]",
      .features_json = "\"features\":[\"sramecc+\",\"xnack-\"]",
  });
  const loom_amdgpu_target_info_t* gfx1250_strict = nullptr;
  IREE_ASSERT_OK(loom_amdgpu_target_info_lookup_target(
      IREE_SV("gfx1250-strict"), &gfx1250_strict));
  cases.push_back({
      .target = gfx1250_strict,
      .target_attrs = {},
      .features_json = {},
  });

  iree_host_size_t exercised_count = 0;
  iree_host_size_t exercised_strict_count = 0;
  for (const TargetCase& test_case : cases) {
    SCOPED_TRACE(StringViewToString(test_case.target->name));
    const loom_amdgpu_processor_info_t* processor =
        loom_amdgpu_target_info_target_processor(test_case.target);
    ASSERT_NE(processor, nullptr);
    if (!IsTargetDescriptorSetLinked(test_case.target)) {
      continue;
    }
    ++exercised_count;

    loom_amdgpu_target_identity_t identity = {};
    loom_amdgpu_target_identity_initialize(test_case.target, &identity);
    if (test_case.target == gfx942) {
      identity.amdhsa_features.sramecc = LOOM_AMDGPU_TARGET_FEATURE_ON;
      identity.amdhsa_features.xnack = LOOM_AMDGPU_TARGET_FEATURE_OFF;
    }
    char artifact_target_key_storage[128] = {};
    iree_string_view_t artifact_target_key = iree_string_view_empty();
    IREE_ASSERT_OK(loom_amdgpu_artifact_key_format(
        &identity, sizeof(artifact_target_key_storage),
        artifact_target_key_storage, &artifact_target_key));
    iree_arena_allocator_t target_id_arena;
    iree_arena_initialize(&block_pool_, &target_id_arena);
    iree_string_view_t code_object_target_view = iree_string_view_empty();
    IREE_ASSERT_OK(loom_amdgpu_amdhsa_target_id_format(
        &identity, &target_id_arena, &code_object_target_view));
    const std::string code_object_target =
        StringViewToString(code_object_target_view);

    loom_module_t* module = nullptr;
    ASSERT_NO_FATAL_FAILURE(ParseKernelForTarget(
        test_case.target,
        iree_make_string_view(test_case.target_attrs.data(),
                              test_case.target_attrs.size()),
        &module));
    loom_target_artifact_manifest_collect_options_t manifest_options = {};
    loom_target_artifact_manifest_collect_options_initialize(&manifest_options);
    manifest_options.mode = LOOM_TARGET_ARTIFACT_MANIFEST_MODE_SUMMARY;
    DiagnosticCapture capture;
    loom_amdgpu_hal_kernel_library_t library = {};
    loom_amdgpu_hal_kernel_library_options_t options = {
        .diagnostic_sink = capture.sink(),
        .max_errors = 20,
        .artifact_manifest = manifest_options,
    };
    bool emitted = false;
    IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
        module, &options, iree_allocator_system(), &emitted, &library));
    EXPECT_TRUE(emitted) << DiagnosticSummary(capture);
    EXPECT_TRUE(capture.diagnostics.empty()) << DiagnosticSummary(capture);
    EXPECT_TRUE(
        iree_string_view_equal(library.target_key, artifact_target_key));

    ASSERT_NE(library.hsaco_data, nullptr);
    std::string hsaco;
    IREE_ASSERT_OK(CloneByteSequenceToString(library.hsaco_data, &hsaco));
    ASSERT_GE(hsaco.size(), 64u);
    const uint32_t expected_elf_flags = loom_amdgpu_amdhsa_elf_flags(&identity);
    EXPECT_EQ(LoadLeU32(hsaco, 48), expected_elf_flags);
    EXPECT_NE(hsaco.find(code_object_target), std::string::npos);

    ASSERT_NE(library.artifact_manifest.contents, nullptr);
    std::string manifest;
    IREE_ASSERT_OK(CloneByteSequenceToString(library.artifact_manifest.contents,
                                             &manifest));
    EXPECT_NE(manifest.find("\"family\":\"amdgpu\""), std::string::npos)
        << manifest;
    EXPECT_NE(manifest.find(std::string("\"selector\":\"") +
                            StringViewToString(test_case.target->name) + "\""),
              std::string::npos)
        << manifest;
    EXPECT_NE(manifest.find(std::string("\"processor\":\"") +
                            StringViewToString(processor->name) + "\""),
              std::string::npos)
        << manifest;
    EXPECT_NE(manifest.find(std::string("\"code_object_target\":\"") +
                            code_object_target + "\""),
              std::string::npos)
        << manifest;
    if (!test_case.features_json.empty()) {
      EXPECT_NE(manifest.find(test_case.features_json), std::string::npos)
          << manifest;
    }
    if (test_case.target == gfx1250_strict) {
      ++exercised_strict_count;
    }

    loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                                iree_allocator_system());
    loom_module_free(module);
    iree_arena_deinitialize(&target_id_arena);
  }
  EXPECT_GE(exercised_count, 1u);
  EXPECT_GE(exercised_strict_count, 1u);
}

TEST_F(AmdgpuHalKernelLibraryTest, RecordsMatrixFeatureCapabilities) {
  struct MatrixFeatureReportCase {
    // Concrete AMDGPU processor to compile for.
    const char* processor_name;
    // Matrix feature profile expected for |processor_name|.
    const char* profile_name;
    // Native FP8/BF8 support kind expected for |processor_name|.
    const char* fp8_bf8_native_kind;
  };
  static constexpr MatrixFeatureReportCase kCases[] = {
      {"gfx942", "mfma-gfx940", "unscaled"},
      {"gfx950", "mfma-gfx950", "unscaled_scaled"},
      {"gfx1100", "wmma-gfx11", "none"},
      {"gfx1170", "wmma-gfx12", "unscaled"},
      {"gfx1200", "wmma-gfx12", "unscaled"},
      {"gfx1250", "wmma-gfx1250", "unscaled_scaled"},
  };

  iree_host_size_t checked_count = 0;
  for (const MatrixFeatureReportCase& test_case : kCases) {
    const loom_amdgpu_target_info_t* target =
        loom_amdgpu_target_info_find_target(
            iree_make_cstring_view(test_case.processor_name));
    ASSERT_NE(target, nullptr) << test_case.processor_name;
    const loom_amdgpu_processor_info_t* processor =
        loom_amdgpu_target_info_target_processor(target);
    ASSERT_NE(processor, nullptr) << test_case.processor_name;
    if (!loom_amdgpu_processor_properties_support_hsaco(
            &processor->properties) ||
        !IsTargetDescriptorSetLinked(target)) {
      continue;
    }
    ++checked_count;

    loom_module_t* module = nullptr;
    ASSERT_NO_FATAL_FAILURE(ParseKernelForTarget(target, &module));

    loom_target_compile_report_t report = {};
    loom_target_compile_report_initialize(iree_allocator_system(), &report);
    DiagnosticCapture capture;
    loom_amdgpu_hal_kernel_library_t library = {};
    loom_amdgpu_hal_kernel_library_options_t options = {
        .diagnostic_sink = capture.sink(),
        .max_errors = 20,
        .report = &report,
    };
    bool emitted = false;
    IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
        module, &options, iree_allocator_system(), &emitted, &library))
        << test_case.processor_name;

    EXPECT_TRUE(emitted) << test_case.processor_name;
    EXPECT_TRUE(capture.diagnostics.empty()) << test_case.processor_name;
    EXPECT_TRUE(HasTargetCapabilityString(
        report, "amdgpu", "matrix_feature_profile", test_case.profile_name))
        << test_case.processor_name;
    EXPECT_TRUE(HasTargetCapabilityString(report, "amdgpu",
                                          "matrix_fp8_native_kind",
                                          test_case.fp8_bf8_native_kind))
        << test_case.processor_name;
    EXPECT_TRUE(HasTargetCapabilityString(report, "amdgpu",
                                          "matrix_bf8_native_kind",
                                          test_case.fp8_bf8_native_kind))
        << test_case.processor_name;
    loom_amdgpu_matrix_feature_bits_t feature_bits = 0;
    ASSERT_TRUE(loom_amdgpu_matrix_feature_bits_from_profile(
        processor->properties.features.matrix, &feature_bits))
        << test_case.processor_name;
    EXPECT_TRUE(HasTargetCapabilityU64(report, "amdgpu", "matrix_feature_bits",
                                       feature_bits))
        << test_case.processor_name;
    for (iree_host_size_t i = 0; i < loom_amdgpu_matrix_feature_info_count();
         ++i) {
      const loom_amdgpu_matrix_feature_info_t* feature_info =
          loom_amdgpu_matrix_feature_info_at(i);
      ASSERT_NE(feature_info, nullptr);
      if (!iree_all_bits_set(feature_bits, feature_info->feature_bit)) {
        continue;
      }
      EXPECT_TRUE(HasTargetCapabilityBool(report, "amdgpu.matrix_feature",
                                          feature_info->name, true))
          << test_case.processor_name << ": "
          << StringViewToString(feature_info->name);
    }
    loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                                iree_allocator_system());
    loom_target_compile_report_deinitialize(&report);
    loom_module_free(module);
  }
  EXPECT_GE(checked_count, 1u);
}

TEST_F(AmdgpuHalKernelLibraryTest, RecordsTensorWaitCounter) {
  if (!IsDescriptorSetLinked(IREE_SV("amdgpu.rdna4.gfx125x.core"))) {
    GTEST_SKIP() << "amdgpu.rdna4.gfx125x.core is not linked in this build";
  }

  loomc_module_t* module_handle = nullptr;
  loom_module_t* module = nullptr;
  ASSERT_NO_FATAL_FAILURE(CompilePreparedLowSource(Gfx1250TensorLoadSource(),
                                                   &module_handle, &module));
  DiagnosticCapture capture;

  loom_target_compile_report_t report = {};
  loom_target_compile_report_initialize(iree_allocator_system(), &report);
  report.requested_detail_flags =
      LOOM_TARGET_COMPILE_REPORT_DETAIL_WAIT_PLAN |
      LOOM_TARGET_COMPILE_REPORT_DETAIL_TARGET_INSERTION_ROWS;
  loom_amdgpu_hal_kernel_library_t library = {};
  loom_amdgpu_hal_kernel_library_options_t options = {
      .diagnostic_sink = capture.sink(),
      .max_errors = 20,
      .report = &report,
  };
  bool emitted = false;
  IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
      module, &options, iree_allocator_system(), &emitted, &library));

  EXPECT_TRUE(emitted) << DiagnosticSummary(capture);
  EXPECT_TRUE(capture.diagnostics.empty()) << DiagnosticSummary(capture);
  EXPECT_TRUE(
      HasWaitCounter(report, LOOM_AMDGPU_WAIT_COUNTER_TENSOR, "tensor"));
  EXPECT_GT(report.target_insertion_summary.static_packet_count, 0u);
  EXPECT_GT(report.target_insertion_rows.count, 0u);

  loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                              iree_allocator_system());
  loom_target_compile_report_deinitialize(&report);
  loomc_module_release(module_handle);
}

TEST_F(AmdgpuHalKernelLibraryTest, EmitsArgumentMetadataFromLowKernelAbi) {
  loom_module_t* module = nullptr;
  ASSERT_NO_FATAL_FAILURE(ParseGfx11KernelWithArguments(&module));

  DiagnosticCapture capture;
  loom_amdgpu_hal_kernel_library_t library = {};
  loom_amdgpu_hal_kernel_library_options_t options = {
      .diagnostic_sink = capture.sink(),
      .max_errors = 20,
  };
  bool emitted = false;
  IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
      module, &options, iree_allocator_system(), &emitted, &library));

  ASSERT_TRUE(emitted) << DiagnosticSummary(capture);
  ASSERT_TRUE(capture.diagnostics.empty()) << DiagnosticSummary(capture);
  iree_hal_amd_gpu_image_t image = {};
  IREE_ASSERT_OK(iree_hal_amd_gpu_hsaco_image_initialize(
      library.hsaco_data, iree_allocator_system(), &image));
  ASSERT_EQ(image.metadata.kernel_count, 1u);
  const auto& kernel = image.metadata.kernels[0];
  ASSERT_EQ(kernel.argument_count, 5u);
  EXPECT_EQ(StringViewToString(kernel.arguments[0].name), "binding0");
  EXPECT_EQ(StringViewToString(kernel.arguments[1].name), "extent");
  const iree_hal_amd_gpu_metadata_argument_kind_t kinds[] = {
      IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_GLOBAL_BUFFER,
      IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_BY_VALUE,
      IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_HIDDEN_BLOCK_COUNT_X,
      IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_HIDDEN_BLOCK_COUNT_Z,
      IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_HIDDEN_REMAINDER_X,
  };
  const uint32_t offsets[] = {0, 8, 16, 24, 34};
  const uint32_t sizes[] = {8, 4, 4, 4, 2};
  for (size_t i = 0; i < IREE_ARRAYSIZE(kinds); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(kernel.arguments[i].kind, kinds[i]);
    EXPECT_EQ(kernel.arguments[i].offset, offsets[i]);
    EXPECT_EQ(kernel.arguments[i].size, sizes[i]);
  }
  EXPECT_EQ(kernel.kernarg_segment_size, 40u);

  iree_hal_amd_gpu_image_deinitialize(&image);
  loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                              iree_allocator_system());
  loom_module_free(module);
}

TEST_F(AmdgpuHalKernelLibraryTest,
       PreservesLogicalScalarPayloadsInArgumentMetadata) {
  loomc_module_t* module_handle = nullptr;
  loom_module_t* module = nullptr;
  ASSERT_NO_FATAL_FAILURE(CompilePreparedLowSource(
      Gfx11ScalarArgumentPayloadSource(), &module_handle, &module));

  DiagnosticCapture capture;
  loom_amdgpu_hal_kernel_library_t library = {};
  loom_amdgpu_hal_kernel_library_options_t options = {
      .diagnostic_sink = capture.sink(),
      .max_errors = 20,
  };
  bool emitted = false;
  IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
      module, &options, iree_allocator_system(), &emitted, &library));

  ASSERT_TRUE(emitted) << DiagnosticSummary(capture);
  ASSERT_TRUE(capture.diagnostics.empty()) << DiagnosticSummary(capture);
  ASSERT_NE(library.hsaco_data, nullptr);
  iree_hal_amd_gpu_image_t image = {};
  IREE_ASSERT_OK(iree_hal_amd_gpu_hsaco_image_initialize(
      library.hsaco_data, iree_allocator_system(), &image));
  ASSERT_EQ(image.metadata.kernel_count, 1u);
  const iree_hal_amd_gpu_metadata_kernel_t& kernel = image.metadata.kernels[0];
  EXPECT_EQ(StringViewToString(kernel.name), "scalar_payloads");
  ASSERT_TRUE(kernel.has_argument_metadata);
  ASSERT_EQ(kernel.argument_count, 14u);

  static const uint32_t kExpectedOffsets[] = {
      0, 4, 8, 12, 16, 24, 28, 32, 36, 40, 44, 52, 56, 64,
  };
  static const uint32_t kExpectedSizes[] = {
      1, 1, 2, 4, 8, 1, 1, 2, 2, 4, 8, 4, 8, 8,
  };
  for (iree_host_size_t i = 0; i < kernel.argument_count; ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(kernel.arguments[i].offset, kExpectedOffsets[i]);
    EXPECT_EQ(kernel.arguments[i].size, kExpectedSizes[i]);
    EXPECT_EQ(kernel.arguments[i].alignment, i == 13 ? 8u : 4u);
    EXPECT_EQ(kernel.arguments[i].kind,
              i == 13 ? IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_GLOBAL_BUFFER
                      : IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_BY_VALUE);
  }
  EXPECT_EQ(kernel.kernarg_segment_size, 72u);

  iree_hal_amd_gpu_image_deinitialize(&image);
  loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                              iree_allocator_system());
  loomc_module_release(module_handle);
}

TEST_F(AmdgpuHalKernelLibraryTest,
       PreservesLogicalVectorPayloadsInArgumentMetadata) {
  loomc_module_t* module_handle = nullptr;
  loom_module_t* module = nullptr;
  ASSERT_NO_FATAL_FAILURE(CompilePreparedLowSource(
      Gfx11VectorArgumentPayloadSource(), &module_handle, &module));

  DiagnosticCapture capture;
  loom_amdgpu_hal_kernel_library_t library = {};
  loom_amdgpu_hal_kernel_library_options_t options = {
      .diagnostic_sink = capture.sink(),
      .max_errors = 20,
  };
  bool emitted = false;
  IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
      module, &options, iree_allocator_system(), &emitted, &library));

  ASSERT_TRUE(emitted) << DiagnosticSummary(capture);
  ASSERT_TRUE(capture.diagnostics.empty()) << DiagnosticSummary(capture);
  ASSERT_NE(library.hsaco_data, nullptr);
  iree_hal_amd_gpu_image_t image = {};
  IREE_ASSERT_OK(iree_hal_amd_gpu_hsaco_image_initialize(
      library.hsaco_data, iree_allocator_system(), &image));
  ASSERT_EQ(image.metadata.kernel_count, 1u);
  const iree_hal_amd_gpu_metadata_kernel_t& kernel = image.metadata.kernels[0];
  EXPECT_EQ(StringViewToString(kernel.name), "vector_payloads");
  ASSERT_TRUE(kernel.has_argument_metadata);
  ASSERT_EQ(kernel.argument_count, 12u);

  static const uint32_t kExpectedOffsets[] = {
      0, 4, 12, 20, 32, 56, 64, 72, 80, 88, 100, 128,
  };
  static const uint32_t kExpectedSizes[] = {
      3, 5, 6, 12, 24, 5, 5, 6, 6, 12, 24, 8,
  };
  for (iree_host_size_t i = 0; i < kernel.argument_count; ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(kernel.arguments[i].offset, kExpectedOffsets[i]);
    EXPECT_EQ(kernel.arguments[i].size, kExpectedSizes[i]);
    EXPECT_EQ(kernel.arguments[i].alignment, i == 11 ? 8u : 4u);
    EXPECT_EQ(kernel.arguments[i].kind,
              i == 11 ? IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_GLOBAL_BUFFER
                      : IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_BY_VALUE);
  }
  EXPECT_EQ(kernel.kernarg_segment_size, 136u);

  iree_hal_amd_gpu_image_deinitialize(&image);
  loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                              iree_allocator_system());
  loomc_module_release(module_handle);
}

TEST_F(AmdgpuHalKernelLibraryTest, EmitsAllCompatibleKernels) {
  loom_module_t* module = nullptr;
  ASSERT_NO_FATAL_FAILURE(ParseGfx11MultiKernel(&module));

  loom_target_compile_report_t report = {};
  loom_target_compile_report_initialize(iree_allocator_system(), &report);
  DiagnosticCapture capture;
  loom_amdgpu_hal_kernel_library_t library = {};
  loom_amdgpu_hal_kernel_library_options_t options = {
      .diagnostic_sink = capture.sink(),
      .max_errors = 20,
      .report = &report,
  };
  bool emitted = false;
  IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
      module, &options, iree_allocator_system(), &emitted, &library));

  EXPECT_TRUE(emitted);
  EXPECT_TRUE(capture.diagnostics.empty());
  ASSERT_NE(library.hsaco_data, nullptr);
  std::string hsaco;
  IREE_ASSERT_OK(CloneByteSequenceToString(library.hsaco_data, &hsaco));
  const std::vector<Section> sections = ReadSections(hsaco);
  const Section& dynamic_symbol_table = FindSection(sections, ".dynsym");
  const Section& dynamic_string_table = FindSection(sections, ".dynstr");
  EXPECT_GT(FindSymbol(hsaco, dynamic_symbol_table, dynamic_string_table,
                       "first_kernel")
                .size,
            0u);
  EXPECT_GT(FindSymbol(hsaco, dynamic_symbol_table, dynamic_string_table,
                       "second_kernel")
                .size,
            0u);
  EXPECT_EQ(report.entry_rows.count, 2u);
  EXPECT_TRUE(HasEntry(report, "first_kernel"));
  EXPECT_TRUE(HasEntry(report, "second_kernel"));

  loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                              iree_allocator_system());
  loom_target_compile_report_deinitialize(&report);
  loom_module_free(module);
}

TEST_F(AmdgpuHalKernelLibraryTest,
       RejectsFeatureDistinctCodeObjectTargetsBeforeEmission) {
  if (!IsDescriptorSetLinked(IREE_SV("amdgpu.cdna3.core"))) {
    GTEST_SKIP() << "amdgpu.cdna3.core is not linked in this build";
  }
  loom_module_t* module = nullptr;
  ASSERT_NO_FATAL_FAILURE(ParseGfx942FeatureDistinctMultiKernel(&module));

  DiagnosticCapture capture;
  loom_amdgpu_hal_kernel_library_t library = {};
  loom_amdgpu_hal_kernel_library_options_t options = {
      .diagnostic_sink = capture.sink(),
      .max_errors = 20,
  };
  bool emitted = true;
  IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
      module, &options, iree_allocator_system(), &emitted, &library));

  EXPECT_FALSE(emitted);
  EXPECT_EQ(library.hsaco_data, nullptr);
  ASSERT_EQ(capture.diagnostics.size(), 1u) << DiagnosticSummary(capture);
  const CapturedDiagnostic* diagnostic =
      FindDiagnostic(capture, LOOM_ERR_AMDGPU_051);
  ASSERT_NE(diagnostic, nullptr);
  EXPECT_EQ(GetStringParam(*diagnostic, 0), "second_kernel");
  EXPECT_NE(GetStringParam(*diagnostic, 1).find("sramecc+"), std::string::npos);
  EXPECT_EQ(GetStringParam(*diagnostic, 2), "first_kernel");
  EXPECT_NE(GetStringParam(*diagnostic, 3).find("sramecc-"), std::string::npos);
  EXPECT_EQ(diagnostic->filename, "amdgpu_emit_test.loom");
  EXPECT_EQ(diagnostic->origin_line, 6u);
  EXPECT_EQ(diagnostic->origin_column, 1u);
  ASSERT_EQ(diagnostic->related_locations.size(), 1u);
  const auto& first_target = diagnostic->related_locations[0];
  EXPECT_EQ(first_target.label, "first code-object target selected here");
  EXPECT_EQ(StringViewToString(first_target.source_location.filename),
            "amdgpu_emit_test.loom");
  EXPECT_EQ(first_target.source_location.start_line, 3u);
  EXPECT_EQ(first_target.source_location.start_column, 1u);

  loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                              iree_allocator_system());
  loom_module_free(module);
}

TEST_F(AmdgpuHalKernelLibraryTest,
       OmitsRuntimeGlobalsAbsentFromTargetLowModule) {
  loom_module_t* module = nullptr;
  ASSERT_NO_FATAL_FAILURE(ParseGfx11Kernel(&module));

  DiagnosticCapture capture;
  loom_amdgpu_hal_kernel_library_t library = {};
  loom_amdgpu_hal_kernel_library_options_t options = {
      .diagnostic_sink = capture.sink(),
      .max_errors = 20,
  };
  bool emitted = false;
  IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
      module, &options, iree_allocator_system(), &emitted, &library));

  EXPECT_TRUE(emitted);
  EXPECT_TRUE(capture.diagnostics.empty());
  ASSERT_NE(library.hsaco_data, nullptr);
  std::string hsaco;
  IREE_ASSERT_OK(CloneByteSequenceToString(library.hsaco_data, &hsaco));
  EXPECT_EQ(hsaco.find(LOOM_AMDGPU_ASAN_CONFIG_GLOBAL_NAME), std::string::npos);
  EXPECT_EQ(hsaco.find(LOOM_AMDGPU_ASAN_GLOBAL_LAYOUT_V0_MARKER_NAME),
            std::string::npos);
  EXPECT_EQ(hsaco.find(LOOM_AMDGPU_TSAN_CONFIG_GLOBAL_NAME), std::string::npos);
  EXPECT_EQ(hsaco.find(LOOM_AMDGPU_FEEDBACK_CONFIG_GLOBAL_NAME),
            std::string::npos);

  loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                              iree_allocator_system());
  loom_module_free(module);
}

TEST_F(AmdgpuHalKernelLibraryTest,
       EmitsRuntimeGlobalsDeclaredByTargetLowModule) {
  static const char kSource[] =
      "global.rodata.decl @iree_asan_config\n"
      "global.rodata.decl @iree_tsan_config\n"
      "global.rodata.decl @iree_feedback_config\n"
      "amdgpu.target<gfx1100> @gfx_target\n"
      "low.kernel.def target<amdgpu.rdna3.core>(@gfx_target) "
      "workgroup_size(64, 1, 1) @loom_kernel() {\n"
      "  low.return\n"
      "}\n";
  loom_module_t* module = nullptr;
  ASSERT_NO_FATAL_FAILURE(
      ParseSource(iree_make_cstring_view(kSource), &module));

  DiagnosticCapture capture;
  loom_amdgpu_hal_kernel_library_t library = {};
  loom_amdgpu_hal_kernel_library_options_t options = {
      .diagnostic_sink = capture.sink(),
      .max_errors = 20,
  };
  bool emitted = false;
  IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
      module, &options, iree_allocator_system(), &emitted, &library));

  EXPECT_TRUE(emitted);
  EXPECT_TRUE(capture.diagnostics.empty());
  ASSERT_NE(library.hsaco_data, nullptr);
  std::string hsaco;
  IREE_ASSERT_OK(CloneByteSequenceToString(library.hsaco_data, &hsaco));

  const std::vector<Section> sections = ReadSections(hsaco);
  const Section& dynsym = FindSection(sections, ".dynsym");
  const Section& dynstr = FindSection(sections, ".dynstr");
  const Section& rodata = FindSection(sections, ".rodata");
  const Section& data = FindSection(sections, ".data");

  constexpr uint64_t kAsanConfigOffset = 0u;
  constexpr uint64_t kTsanConfigOffset =
      kAsanConfigOffset + LOOM_AMDGPU_RUNTIME_GLOBAL_ASAN_CONFIG_BYTE_LENGTH +
      LOOM_AMDGPU_ASAN_GLOBAL_LAYOUT_V0_GRANULE_SIZE;
  constexpr uint64_t kFeedbackConfigOffset =
      kTsanConfigOffset + LOOM_AMDGPU_RUNTIME_GLOBAL_TSAN_CONFIG_BYTE_LENGTH +
      LOOM_AMDGPU_ASAN_GLOBAL_LAYOUT_V0_GRANULE_SIZE;
  constexpr uint64_t kDataByteLength =
      kFeedbackConfigOffset +
      LOOM_AMDGPU_RUNTIME_GLOBAL_FEEDBACK_CONFIG_BYTE_LENGTH +
      LOOM_AMDGPU_ASAN_GLOBAL_LAYOUT_V0_GRANULE_SIZE;

  EXPECT_EQ(data.type, LOOM_NATIVE_ELF_SECTION_TYPE_PROGBITS);
  EXPECT_EQ(data.flags, LOOM_NATIVE_ELF_SECTION_FLAG_WRITE |
                            LOOM_NATIVE_ELF_SECTION_FLAG_ALLOC);
  EXPECT_EQ(data.size, kDataByteLength);
  EXPECT_EQ(rodata.size, 80u);

  const std::string dynstr_contents =
      hsaco.substr((size_t)dynstr.offset, (size_t)dynstr.size);
  ASSERT_EQ(dynsym.entry_size, 24u);
  ASSERT_EQ(dynsym.size, 7u * 24u);

  const size_t asan_symbol = (size_t)dynsym.offset + 3u * 24u;
  const size_t tsan_symbol = asan_symbol + 24u;
  const size_t final_feedback_symbol = tsan_symbol + 24u;
  const size_t layout_marker_symbol = final_feedback_symbol + 24u;
  EXPECT_EQ(ReadNullTerminatedString(dynstr_contents,
                                     LoadLeU32(hsaco, asan_symbol + 0)),
            StringViewToString(LOOM_AMDGPU_RUNTIME_GLOBAL_ASAN_CONFIG_NAME));
  EXPECT_EQ((uint8_t)hsaco[asan_symbol + 4], 0x11u);
  EXPECT_EQ(LoadLeU16(hsaco, asan_symbol + 6), data.index);
  EXPECT_EQ(LoadLeU64(hsaco, asan_symbol + 16),
            LOOM_AMDGPU_RUNTIME_GLOBAL_ASAN_CONFIG_BYTE_LENGTH);
  EXPECT_EQ(LoadLeU64(hsaco, asan_symbol + 8),
            data.address + kAsanConfigOffset);

  EXPECT_EQ(ReadNullTerminatedString(dynstr_contents,
                                     LoadLeU32(hsaco, tsan_symbol + 0)),
            StringViewToString(LOOM_AMDGPU_RUNTIME_GLOBAL_TSAN_CONFIG_NAME));
  EXPECT_EQ((uint8_t)hsaco[tsan_symbol + 4], 0x11u);
  EXPECT_EQ(LoadLeU16(hsaco, tsan_symbol + 6), data.index);
  EXPECT_EQ(LoadLeU64(hsaco, tsan_symbol + 16),
            LOOM_AMDGPU_RUNTIME_GLOBAL_TSAN_CONFIG_BYTE_LENGTH);
  EXPECT_EQ(LoadLeU64(hsaco, tsan_symbol + 8),
            data.address + kTsanConfigOffset);

  EXPECT_EQ(
      ReadNullTerminatedString(dynstr_contents,
                               LoadLeU32(hsaco, final_feedback_symbol + 0)),
      StringViewToString(LOOM_AMDGPU_RUNTIME_GLOBAL_FEEDBACK_CONFIG_NAME));
  EXPECT_EQ((uint8_t)hsaco[final_feedback_symbol + 4], 0x11u);
  EXPECT_EQ(LoadLeU16(hsaco, final_feedback_symbol + 6), data.index);
  EXPECT_EQ(LoadLeU64(hsaco, final_feedback_symbol + 16),
            LOOM_AMDGPU_RUNTIME_GLOBAL_FEEDBACK_CONFIG_BYTE_LENGTH);
  EXPECT_EQ(LoadLeU64(hsaco, final_feedback_symbol + 8),
            data.address + kFeedbackConfigOffset);

  EXPECT_EQ(
      ReadNullTerminatedString(dynstr_contents,
                               LoadLeU32(hsaco, layout_marker_symbol + 0)),
      StringViewToString(LOOM_AMDGPU_RUNTIME_GLOBAL_ASAN_LAYOUT_MARKER_NAME));
  EXPECT_EQ((uint8_t)hsaco[layout_marker_symbol + 4], 0x11u);
  EXPECT_EQ(LoadLeU16(hsaco, layout_marker_symbol + 6), rodata.index);
  EXPECT_EQ(LoadLeU64(hsaco, layout_marker_symbol + 8), rodata.address + 64u);
  EXPECT_EQ(LoadLeU64(hsaco, layout_marker_symbol + 16),
            LOOM_AMDGPU_RUNTIME_GLOBAL_ASAN_LAYOUT_MARKER_BYTE_LENGTH);

  loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                              iree_allocator_system());
  loom_module_free(module);
}

TEST_F(AmdgpuHalKernelLibraryTest,
       EmitsGfx1250GlobalRodataAndRel32AddressMaterialization) {
  static constexpr char kSiteSymbolName[] = "loom_sanitizer_sites";
  static const uint8_t kSiteRecords[] = {
      0x00, 0x02, 0x03, 0x02, 0x01, 0x01, 0x00, 0x00,
      0x00, 0x01, 0x01, 0x06, 0x01, 0x01, 0x00, 0x00,
  };
  static const char kSource[] =
      "amdgpu.target<gfx1250> @gfx_target\n"
      "global.rodata.decl @iree_feedback_config\n"
      "global.rodata.def @loom_sanitizer_sites = "
      "align(16) bytes(\"00020302010100000001010601010000\")\n"
      "low.kernel.def target<amdgpu.gfx12_5.generic.core>(@gfx_target) "
      "workgroup_size(64, 1, 1) "
      "@loom_kernel() {\n"
      "  %site = low.op<amdgpu.s_mov_b64.symbol>() "
      "{symbol = @loom_sanitizer_sites, byte_offset = 8} : "
      "() -> reg<amdgpu.sgpr x2>\n"
      "  %record = low.op<amdgpu.s_load_dwordx2_offset_only>(%site) "
      "{offset = 0} : (reg<amdgpu.sgpr x2>) -> reg<amdgpu.sgpr x2>\n"
      "  low.return\n"
      "}\n";
  loom_module_t* module = nullptr;
  ASSERT_NO_FATAL_FAILURE(
      ParseSource(iree_make_cstring_view(kSource), &module));

  DiagnosticCapture capture;
  loom_amdgpu_hal_kernel_library_t library = {};
  loom_amdgpu_hal_kernel_library_options_t options = {
      .diagnostic_sink = capture.sink(),
      .max_errors = 20,
  };
  bool emitted = false;
  IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
      module, &options, iree_allocator_system(), &emitted, &library));

  EXPECT_TRUE(emitted) << DiagnosticSummary(capture);
  EXPECT_TRUE(capture.diagnostics.empty()) << DiagnosticSummary(capture);
  ASSERT_NE(library.hsaco_data, nullptr);
  std::string hsaco;
  IREE_ASSERT_OK(CloneByteSequenceToString(library.hsaco_data, &hsaco));

  const std::vector<Section> sections = ReadSections(hsaco);
  const Section& dynsym = FindSection(sections, ".dynsym");
  const Section& dynstr = FindSection(sections, ".dynstr");
  const Section& rodata = FindSection(sections, ".rodata");
  const Section& text = FindSection(sections, ".text");
  const std::string feedback_name =
      StringViewToString(LOOM_AMDGPU_RUNTIME_GLOBAL_FEEDBACK_CONFIG_NAME);
  const ElfSymbol site = FindSymbol(hsaco, dynsym, dynstr, kSiteSymbolName);
  const ElfSymbol feedback =
      FindSymbol(hsaco, dynsym, dynstr, feedback_name.c_str());

  EXPECT_EQ(site.info, 0x11u);
  EXPECT_EQ(site.section_index, rodata.index);
  EXPECT_EQ(site.size, sizeof(kSiteRecords));
  ASSERT_GE(site.value, rodata.address);
  ASSERT_LE(site.value - rodata.address, rodata.size);
  const size_t site_file_offset =
      (size_t)(rodata.offset + (site.value - rodata.address));
  ASSERT_LE(site_file_offset + sizeof(kSiteRecords), hsaco.size());
  EXPECT_EQ(hsaco.substr(site_file_offset, sizeof(kSiteRecords)),
            std::string((const char*)kSiteRecords, sizeof(kSiteRecords)));

  EXPECT_EQ(feedback.info, 0x11u);
  EXPECT_NE(feedback.section_index, site.section_index);
  EXPECT_EQ(feedback.size,
            LOOM_AMDGPU_RUNTIME_GLOBAL_FEEDBACK_CONFIG_BYTE_LENGTH);

  const uint64_t base_pc_address = text.address + 28u;
  const uint64_t site_delta = site.value + 8u - base_pc_address;
  ASSERT_LE(text.offset + 44u, hsaco.size());
  EXPECT_EQ(LoadLeU32(hsaco, (size_t)text.offset + 32u), (uint32_t)site_delta);
  EXPECT_EQ(LoadLeU32(hsaco, (size_t)text.offset + 40u),
            (uint32_t)(site_delta >> 32));

  loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                              iree_allocator_system());
  loom_module_free(module);
}

TEST_F(AmdgpuHalKernelLibraryTest, AssemblyRejectionRequiresNoDiagnosticSink) {
  static const char kEntrySource[] =
      "amdgpu.target<gfx1201> @target\n"
      "low.kernel.def target<amdgpu.rdna4.core>(@target) "
      "workgroup_size(32, 1, 1) @entry() asm {\n"
      "  %zero = v_mov_b32 0\n"
      "  %address = concat(%zero, %zero) : (reg<amdgpu.vgpr>, "
      "reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>\n"
      "  %value = flat_load_dword %address {th = 7}\n"
      "  return\n"
      "}\n";
  static const char kHelperSource[] =
      "amdgpu.target<gfx1201> @target\n"
      "low.func.def target<amdgpu.rdna4.core>(@target) @helper() asm {\n"
      "  %zero = v_mov_b32 0\n"
      "  %address = concat(%zero, %zero) : (reg<amdgpu.vgpr>, "
      "reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>\n"
      "  %value = flat_load_dword %address {th = 7}\n"
      "  return\n"
      "}\n"
      "low.kernel.def target<amdgpu.rdna4.core>(@target) "
      "workgroup_size(32, 1, 1) @first() asm {\n"
      "  low.func.call noinline @helper() : ()\n"
      "  return\n"
      "}\n"
      "low.kernel.def target<amdgpu.rdna4.core>(@target) "
      "workgroup_size(32, 1, 1) @second() asm {\n"
      "  low.func.call noinline @helper() : ()\n"
      "  return\n"
      "}\n";
  const struct {
    // Source rejected only when its optional assembly listing is requested.
    const char* source;
    // Shared helper failures have no individual export owner.
    const char* export_name;
  } cases[] = {{kEntrySource, "entry"}, {kHelperSource, ""}};
  for (const auto& test_case : cases) {
    SCOPED_TRACE(test_case.source);
    for (bool capture_diagnostics : {false, true}) {
      loom_module_t* module = nullptr;
      ASSERT_NO_FATAL_FAILURE(
          ParseSource(iree_make_cstring_view(test_case.source), &module));
      DiagnosticCapture capture;
      loom_amdgpu_hal_kernel_library_t library = {};
      loom_amdgpu_hal_kernel_library_options_t options = {
          .diagnostic_sink =
              capture_diagnostics ? capture.sink() : loom_diagnostic_sink_t{},
          .max_errors = 20,
          .capture_target_listing = true,
      };
      bool emitted = true;
      IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
          module, &options, iree_allocator_system(), &emitted, &library));
      EXPECT_FALSE(emitted);
      EXPECT_EQ(library.hsaco_data, nullptr);
      EXPECT_EQ(library.target_listing_data, nullptr);
      if (capture_diagnostics) {
        ASSERT_EQ(capture.diagnostics.size(), 1u);
        const CapturedDiagnostic& diagnostic = capture.diagnostics.front();
        EXPECT_EQ(diagnostic.error, LOOM_ERR_BACKEND_063);
        EXPECT_EQ(GetStringParam(diagnostic, 1), "th");
        EXPECT_EQ(diagnostic.origin_line, 5u);
        EXPECT_EQ(diagnostic.export_name, test_case.export_name);
      }
      loom_module_free(module);
    }
  }
}

TEST_F(AmdgpuHalKernelLibraryTest,
       AddressStateRejectionRequiresNoDiagnosticSink) {
  if (!IsDescriptorSetLinked(IREE_SV("amdgpu.rdna4.gfx125x.core"))) {
    GTEST_SKIP() << "amdgpu.rdna4.gfx125x.core is not linked in this build";
  }
  static const char kSource[] =
      "amdgpu.target<gfx1250> @target\n"
      "low.kernel.def target<amdgpu.rdna4.gfx125x.core>(@target) "
      "workgroup_size(32, 1, 1) @entry() asm {\n"
      "  s_set_vgpr_msb 256\n"
      "  return\n"
      "}\n";
  for (bool capture_diagnostics : {false, true}) {
    loom_module_t* module = nullptr;
    ASSERT_NO_FATAL_FAILURE(
        ParseSource(iree_make_cstring_view(kSource), &module));
    DiagnosticCapture capture;
    loom_amdgpu_hal_kernel_library_t library = {};
    loom_amdgpu_hal_kernel_library_options_t options = {
        .diagnostic_sink =
            capture_diagnostics ? capture.sink() : loom_diagnostic_sink_t{},
        .max_errors = 20,
    };
    bool emitted = true;
    IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
        module, &options, iree_allocator_system(), &emitted, &library));
    EXPECT_FALSE(emitted);
    EXPECT_EQ(library.hsaco_data, nullptr);
    if (capture_diagnostics) {
      ASSERT_EQ(capture.diagnostics.size(), 1u);
      EXPECT_EQ(capture.diagnostics.front().error, LOOM_ERR_AMDGPU_062);
      EXPECT_EQ(capture.diagnostics.front().origin_line, 3u);
    }
    loom_module_free(module);
  }
}

TEST_F(AmdgpuHalKernelLibraryTest, RejectsArtifactWithOrWithoutDiagnosticSink) {
  static const char kMissingNativeFormat[] =
      "amdgpu.target<gfx1100> @target\n"
      "low.kernel.def target<amdgpu.rdna3.core>(@target) "
      "workgroup_size(64, 1, 1) @entry() {\n"
      "  %zero = low.const<amdgpu.s_mov_b32> {imm32 = 0} : "
      "reg<amdgpu.sgpr>\n"
      "  %address = low.concat(%zero, %zero) : "
      "(reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>\n"
      "  %descriptor = low.op<amdgpu.hal.buffer_descriptor>(%address) "
      "{cache_swizzle_stride = 0, extent = 16} : "
      "(reg<amdgpu.sgpr x2>) -> reg<amdgpu.sgpr x4>\n"
      "  low.return\n"
      "}\n";
  static const char kSource[] =
      "global.rodata.def @loom_kernel.kd = bytes(\"00\")\n"
      "amdgpu.target<gfx1100> @gfx_target\n"
      "low.kernel.def target<amdgpu.rdna3.core>(@gfx_target) "
      "workgroup_size(64, 1, 1) @loom_kernel() {\n"
      "  low.return\n"
      "}\n";
  static const char kInvalidLayout[] =
      "amdgpu.target<gfx942> @target\n"
      "low.kernel.def target<amdgpu.cdna3.core>(@target) "
      "abi_layout({}) workgroup_size(64, 1, 1) @entry() {\n"
      "  low.return\n"
      "}\n";
  static const char kUnboundData[] =
      "amdgpu.target<gfx1100> @target\n"
      "global.rodata.decl @data\n"
      "low.kernel.def target<amdgpu.rdna3.core>(@target) "
      "workgroup_size(64, 1, 1) @entry() asm {\n"
      "  %address = s_mov_b64_symbol {symbol = @data}\n"
      "  return\n"
      "}\n";
  static const char kUnboundHelperData[] =
      "amdgpu.target<gfx1100> @target\n"
      "global.rodata.decl @data\n"
      "low.func.def target<amdgpu.rdna3.core>(@target) @helper() asm {\n"
      "  %address = s_mov_b64_symbol {symbol = @data}\n"
      "  return\n"
      "}\n"
      "low.kernel.def target<amdgpu.rdna3.core>(@target) "
      "workgroup_size(64, 1, 1) @entry() asm {\n"
      "  low.func.call noinline @helper() : ()\n"
      "  return\n"
      "}\n";
  static const char kMissingPc[] =
      "amdgpu.target<gfx1100> @target\n"
      "global.rodata.def @data = bytes(\"00\")\n"
      "low.kernel.def target<amdgpu.rdna3.core>(@target) "
      "workgroup_size(64, 1, 1) @entry() asm {\n"
      "  %zero = s_mov_b32 0\n"
      "  %address, %carry = s_add_u32_rhs_symbol_rel32_lo %zero {symbol = "
      "@data}\n"
      "  return\n"
      "}\n";
  const struct {
    // Authored program rejected through the public emission boundary.
    const char* source;
    // Expected structured error identity.
    const loom_error_def_t* error;
    // String parameter carrying the rejected field or symbol.
    size_t parameter_index;
    // Value identifying the source of rejection.
    const char* parameter;
    // One-based source line of the owning operation.
    uint32_t line;
  } cases[] = {
      {kMissingNativeFormat, LOOM_ERR_BACKEND_062, 1,
       "amdgpu.hal.buffer_descriptor", 5},
      {kSource, LOOM_ERR_BACKEND_057, 1, "loom_kernel.kd", 3},
      {kInvalidLayout, LOOM_ERR_AMDGPU_059, 0, "parameter_count", 2},
      {kUnboundData, LOOM_ERR_BACKEND_057, 1, "data", 4},
      {kUnboundHelperData, LOOM_ERR_BACKEND_057, 1, "data", 4},
      {kMissingPc, LOOM_ERR_AMDGPU_061, 0, "the low 32 bits", 5},
  };
  for (const auto& test_case : cases) {
    SCOPED_TRACE(test_case.source);
    for (bool capture_diagnostics : {false, true}) {
      SCOPED_TRACE(capture_diagnostics);
      loom_module_t* module = nullptr;
      ASSERT_NO_FATAL_FAILURE(
          ParseSource(iree_make_cstring_view(test_case.source), &module));
      DiagnosticCapture capture;
      loom_amdgpu_hal_kernel_library_t library = {};
      loom_amdgpu_hal_kernel_library_options_t options = {
          .diagnostic_sink =
              capture_diagnostics ? capture.sink() : loom_diagnostic_sink_t{},
          .max_errors = 20,
      };
      bool emitted = true;
      IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
          module, &options, iree_allocator_system(), &emitted, &library));
      EXPECT_FALSE(emitted);
      EXPECT_EQ(library.hsaco_data, nullptr);
      if (capture_diagnostics) {
        ASSERT_EQ(capture.diagnostics.size(), 1u);
        const CapturedDiagnostic& diagnostic = capture.diagnostics.front();
        EXPECT_EQ(diagnostic.error, test_case.error);
        EXPECT_EQ(GetStringParam(diagnostic, test_case.parameter_index),
                  test_case.parameter);
        EXPECT_EQ(diagnostic.origin_line, test_case.line);
      }
      loom_module_free(module);
    }
  }
}

TEST_F(AmdgpuHalKernelLibraryTest,
       EmitsGlobalRodataSymbolsAndRel32AddressMaterialization) {
  static constexpr char kSiteSymbolName[] = "loom_sanitizer_sites";
  static const uint8_t kSiteRecords[] = {
      0x00, 0x02, 0x03, 0x02, 0x01, 0x01, 0x00, 0x00,
      0x00, 0x01, 0x01, 0x06, 0x01, 0x01, 0x00, 0x00,
  };
  static const char kSource[] =
      "global.rodata.def @loom_sanitizer_sites = "
      "align(16) bytes(\"00020302010100000001010601010000\")\n"
      "global.rodata.decl @iree_feedback_config\n"
      "amdgpu.target<gfx1100> @gfx_target\n"
      "low.kernel.def target<amdgpu.rdna3.core>(@gfx_target) "
      "workgroup_size(64, 1, 1) "
      "@loom_kernel() {\n"
      "  %site = low.op<amdgpu.s_mov_b64.symbol>() "
      "{symbol = @loom_sanitizer_sites, byte_offset = 8} : "
      "() -> reg<amdgpu.sgpr x2>\n"
      "  %record = low.op<amdgpu.s_load_dwordx2_offset_only>(%site) "
      "{offset = 0} : (reg<amdgpu.sgpr x2>) -> reg<amdgpu.sgpr x2>\n"
      "  low.return\n"
      "}\n";
  loom_module_t* module = nullptr;
  ASSERT_NO_FATAL_FAILURE(
      ParseSource(iree_make_cstring_view(kSource), &module));

  DiagnosticCapture capture;
  loom_amdgpu_hal_kernel_library_t library = {};
  loom_amdgpu_hal_kernel_library_options_t options = {
      .diagnostic_sink = capture.sink(),
      .max_errors = 20,
  };
  bool emitted = false;
  IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
      module, &options, iree_allocator_system(), &emitted, &library));

  EXPECT_TRUE(emitted);
  EXPECT_TRUE(capture.diagnostics.empty());
  ASSERT_NE(library.hsaco_data, nullptr);
  std::string hsaco;
  IREE_ASSERT_OK(CloneByteSequenceToString(library.hsaco_data, &hsaco));

  const std::vector<Section> sections = ReadSections(hsaco);
  const Section& dynsym = FindSection(sections, ".dynsym");
  const Section& dynstr = FindSection(sections, ".dynstr");
  const Section& rodata = FindSection(sections, ".rodata");
  const Section& text = FindSection(sections, ".text");
  const std::string feedback_name =
      StringViewToString(LOOM_AMDGPU_RUNTIME_GLOBAL_FEEDBACK_CONFIG_NAME);
  const ElfSymbol site = FindSymbol(hsaco, dynsym, dynstr, kSiteSymbolName);
  const ElfSymbol feedback =
      FindSymbol(hsaco, dynsym, dynstr, feedback_name.c_str());

  EXPECT_EQ(site.info, 0x11u);
  EXPECT_EQ(site.section_index, rodata.index);
  EXPECT_EQ(site.size, sizeof(kSiteRecords));
  ASSERT_GE(site.value, rodata.address);
  ASSERT_LE(site.value - rodata.address, rodata.size);
  const size_t site_file_offset =
      (size_t)(rodata.offset + (site.value - rodata.address));
  ASSERT_LE(site_file_offset + sizeof(kSiteRecords), hsaco.size());
  EXPECT_EQ(hsaco.substr(site_file_offset, sizeof(kSiteRecords)),
            std::string((const char*)kSiteRecords, sizeof(kSiteRecords)));

  EXPECT_EQ(feedback.info, 0x11u);
  EXPECT_NE(feedback.section_index, site.section_index);
  EXPECT_EQ(feedback.size,
            LOOM_AMDGPU_RUNTIME_GLOBAL_FEEDBACK_CONFIG_BYTE_LENGTH);

  const uint64_t base_pc_address = text.address + 4u;
  const uint64_t site_delta = site.value + 8u - base_pc_address;
  ASSERT_LE(text.offset + 20u, hsaco.size());
  EXPECT_EQ(LoadLeU32(hsaco, (size_t)text.offset + 8u), (uint32_t)site_delta);
  EXPECT_EQ(LoadLeU32(hsaco, (size_t)text.offset + 16u),
            (uint32_t)(site_delta >> 32));

  loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                              iree_allocator_system());
  loom_module_free(module);
}

TEST_F(AmdgpuHalKernelLibraryTest, EmitsSourceLoweredSanitizerSiteTableRodata) {
  static constexpr char kSiteSymbolName[] = "loom_sanitizer_sites";
  loomc_module_t* module_handle = nullptr;
  loom_module_t* module = nullptr;
  ASSERT_NO_FATAL_FAILURE(CompilePreparedLowSource(
      Gfx11SourceSanitizerKernelsSource(), &module_handle, &module));
  DiagnosticCapture capture;

  loom_amdgpu_hal_kernel_library_t library = {};
  loom_amdgpu_hal_kernel_library_options_t options = {
      .diagnostic_sink = capture.sink(),
      .max_errors = 20,
  };
  bool emitted = false;
  IREE_ASSERT_OK(loom_amdgpu_compile_hal_kernel_library(
      module, &options, iree_allocator_system(), &emitted, &library));

  EXPECT_TRUE(emitted);
  EXPECT_TRUE(capture.diagnostics.empty()) << DiagnosticSummary(capture);
  ASSERT_NE(library.hsaco_data, nullptr);
  std::string hsaco;
  IREE_ASSERT_OK(CloneByteSequenceToString(library.hsaco_data, &hsaco));

  const std::vector<Section> sections = ReadSections(hsaco);
  const Section& dynsym = FindSection(sections, ".dynsym");
  const Section& dynstr = FindSection(sections, ".dynstr");
  const Section& rodata = FindSection(sections, ".rodata");
  const Section& data = FindSection(sections, ".data");
  const ElfSymbol site = FindSymbol(hsaco, dynsym, dynstr, kSiteSymbolName);
  const std::string asan_name =
      StringViewToString(LOOM_AMDGPU_RUNTIME_GLOBAL_ASAN_CONFIG_NAME);
  const std::string feedback_name =
      StringViewToString(LOOM_AMDGPU_RUNTIME_GLOBAL_FEEDBACK_CONFIG_NAME);
  const ElfSymbol asan = FindSymbol(hsaco, dynsym, dynstr, asan_name.c_str());
  const ElfSymbol feedback =
      FindSymbol(hsaco, dynsym, dynstr, feedback_name.c_str());

  EXPECT_EQ(site.info, 0x11u);
  EXPECT_EQ(site.section_index, rodata.index);
  EXPECT_EQ(site.value & 7u, 0u);
  ASSERT_GE(site.value, rodata.address);
  ASSERT_LE(site.value - rodata.address, rodata.size);
  ASSERT_LE(site.size, hsaco.size());
  const size_t site_file_offset =
      (size_t)(rodata.offset + (site.value - rodata.address));
  const size_t site_size = (size_t)site.size;
  ASSERT_LE(site_file_offset + site_size, hsaco.size());
  const std::string site_table = hsaco.substr(site_file_offset, site_size);

  ASSERT_GE(site_table.size(),
            LOOM_SANITIZER_SITE_TABLE_HEADER_LENGTH +
                2u * LOOM_SANITIZER_SITE_TABLE_RECORD_LENGTH);
  EXPECT_EQ(
      LoadLeU32(site_table, LOOM_SANITIZER_SITE_TABLE_HEADER_MAGIC_OFFSET),
      LOOM_SANITIZER_SITE_TABLE_MAGIC);
  EXPECT_EQ(
      (uint8_t)site_table[LOOM_SANITIZER_SITE_TABLE_HEADER_VERSION_OFFSET],
      LOOM_SANITIZER_SITE_TABLE_VERSION);
  EXPECT_EQ(LoadLeU16(site_table,
                      LOOM_SANITIZER_SITE_TABLE_HEADER_RECORD_LENGTH_OFFSET),
            LOOM_SANITIZER_SITE_TABLE_RECORD_LENGTH);
  EXPECT_EQ(
      LoadLeU32(site_table, LOOM_SANITIZER_SITE_TABLE_HEADER_ROW_COUNT_OFFSET),
      2u);

  const size_t record0 = LOOM_SANITIZER_SITE_TABLE_HEADER_LENGTH;
  const size_t record1 = record0 + LOOM_SANITIZER_SITE_TABLE_RECORD_LENGTH;
  EXPECT_EQ(
      LoadLeU32(site_table,
                record0 + LOOM_SANITIZER_SITE_TABLE_RECORD_SITE_ID_OFFSET),
      0u);
  EXPECT_EQ(
      LoadLeU32(site_table,
                record0 + LOOM_SANITIZER_SITE_TABLE_RECORD_OP_KIND_OFFSET),
      LOOM_OP_SANITIZER_ASSERT_ACCESS);
  EXPECT_EQ(
      LoadLeU32(site_table,
                record1 + LOOM_SANITIZER_SITE_TABLE_RECORD_SITE_ID_OFFSET),
      1u);
  EXPECT_EQ(
      LoadLeU32(site_table,
                record1 + LOOM_SANITIZER_SITE_TABLE_RECORD_OP_KIND_OFFSET),
      LOOM_OP_SANITIZER_ASSERT_ACCESS);

  EXPECT_EQ(asan.section_index, data.index);
  EXPECT_EQ(asan.size, LOOM_AMDGPU_RUNTIME_GLOBAL_ASAN_CONFIG_BYTE_LENGTH);
  EXPECT_EQ(feedback.section_index, data.index);
  EXPECT_EQ(feedback.size,
            LOOM_AMDGPU_RUNTIME_GLOBAL_FEEDBACK_CONFIG_BYTE_LENGTH);

  loom_amdgpu_hal_kernel_library_deinitialize(&library,
                                              iree_allocator_system());
  loomc_module_release(module_handle);
}

}  // namespace
}  // namespace loom
