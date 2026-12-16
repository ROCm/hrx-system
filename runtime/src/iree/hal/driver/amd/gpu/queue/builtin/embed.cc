// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Builds the immutable table used to place native queue programs.

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "iree/hal/driver/amd/gpu/queue/builtin/image.h"
#include "iree/hal/driver/amd/gpu/queue/isa.h"
#include "iree/io/file_contents.h"

namespace {

#define ISA_NAME(name) #name
constexpr const char* kISAs[] = {IREE_HAL_AMD_GPU_QUEUE_ISAS(ISA_NAME)};
#undef ISA_NAME

struct Entry {
  // Instructions excluding padding between exports.
  std::vector<uint32_t> words;
  // Launch registers and properties from the linked AMDHSA descriptor.
  iree_hal_amd_gpu_image_kernel_t kernel;
  // Byte length of the caller-supplied argument block.
  uint32_t argument_length;
};

// Keyed by export name so image order and symbol order cannot affect output.
using Entries = std::map<std::string, Entry>;
using Table = std::array<Entries, IREE_HAL_AMD_GPU_QUEUE_ISA_COUNT>;

iree_status_t AddKernel(const iree::hal::amd::gpu::QueueImage& source,
                        size_t ordinal, Entries& entries) {
  const auto& kernel = source.image.kernels[ordinal];
  const auto& metadata = source.image.metadata.kernels[ordinal];
  const auto* symbol =
      iree_hal_amd_gpu_image_find_symbol(&source.image, metadata.name);
  std::string name(metadata.name.data, metadata.name.size);
  // Export names become C member designators in the generated table.
  if (name.empty() ||
      name.find_first_not_of("abcdefghijklmnopqrstuvwxyz_0123456789") !=
          std::string::npos) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid queue export name");
  }
  if (!symbol || symbol->kind != IREE_HAL_AMD_GPU_IMAGE_SYMBOL_FUNCTION ||
      symbol->address.kind != IREE_HAL_AMD_GPU_IMAGE_ADDRESS_IMAGE ||
      symbol->address.offset != kernel.entry_offset || !symbol->length ||
      symbol->length % sizeof(uint32_t)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing instruction extent for %s", name.c_str());
  }
  if (metadata.group_segment_fixed_size ||
      metadata.private_segment_fixed_size || metadata.uses_dynamic_stack ||
      metadata.has_workgroup_cluster_size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported queue launch requirements for %s",
                            name.c_str());
  }
  auto [it, inserted] = entries.try_emplace(name);
  if (!inserted) {
    return iree_make_status(IREE_STATUS_ALREADY_EXISTS,
                            "duplicate queue export %s", name.c_str());
  }
  auto& entry = it->second;
  entry.words.resize(symbol->length / sizeof(uint32_t));
  std::memcpy(entry.words.data(), source.storage.data() + kernel.entry_offset,
              symbol->length);
  entry.kernel = kernel;
  entry.argument_length = metadata.kernarg_segment_size;
  return iree_ok_status();
}

iree_status_t AddImage(const char* path, Table& table) {
  iree_io_file_contents_t* contents = nullptr;
  IREE_RETURN_IF_ERROR(iree_io_file_contents_read(
      IREE_SV(path), iree_allocator_system(), &contents));
  iree::hal::amd::gpu::QueueImage source;
  iree_status_t status = source.Load(contents->const_buffer);
  iree_io_file_contents_free(contents);
  IREE_RETURN_IF_ERROR(status);
  const auto isa = iree_hal_amd_gpu_queue_isa(source.image.target.version);
  if (isa == IREE_HAL_AMD_GPU_QUEUE_ISA_UNKNOWN) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "unknown queue ISA");
  }
  for (size_t i = 0;
       i < source.image.metadata.kernel_count && iree_status_is_ok(status);
       ++i) {
    status = AddKernel(source, i, table[isa]);
  }
  return status;
}

// Use byte offsets so the host linker needs no relocations. Identical
// instructions can share storage even when launch requirements differ.
iree_status_t WriteTable(const Table& table, const char* path) {
  std::ostringstream words;
  std::ostringstream sets;
  std::map<std::vector<uint32_t>, size_t> offsets;
  size_t length = 0;
  words << "static const uint32_t iree_hal_amd_gpu_builtin_words[] = {\n";
  sets << "static const iree_hal_amd_gpu_builtin_set_t "
          "iree_hal_amd_gpu_builtin_sets[IREE_HAL_AMD_GPU_QUEUE_ISA_COUNT] = "
          "{\n";
  std::ostringstream checks;
  iree_status_t status = iree_ok_status();
  for (size_t isa = 0; isa < table.size(); ++isa) {
    const auto& entries = table[isa];
    const bool pm4 = iree_hal_amd_gpu_queue_isa_has_pm4(
        static_cast<iree_hal_amd_gpu_queue_isa_t>(isa));
    if (entries.empty() || entries.contains("prepare_grids") != pm4) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "incorrect queue images for %s", kISAs[isa]);
      break;
    }
    // Each unique export must name a member of the C struct. Only the grid
    // writer may be absent, and only on AQL-only targets.
    checks << "static_assert(sizeof(iree_hal_amd_gpu_builtin_set_t) == "
           << entries.size() + !pm4
           << " * sizeof(iree_hal_amd_gpu_builtin_t), \"incomplete "
           << kISAs[isa] << " queue exports\");\n";
    sets << "  [IREE_HAL_AMD_GPU_QUEUE_ISA_" << kISAs[isa] << "] = {\n";
    for (const auto& [name, entry] : entries) {
      size_t code_length = entry.words.size() * sizeof(uint32_t);
      auto [offset, inserted] = offsets.try_emplace(entry.words, length);
      if (inserted) {
        length += code_length;
        words << "  // " << kISAs[isa] << " " << name << std::hex
              << std::setfill('0');
        for (size_t j = 0; j < entry.words.size(); ++j) {
          words << (j % 6 == 0 ? "\n  " : " ") << "0x" << std::setw(8)
                << entry.words[j] << ",";
        }
        words << "\n";
      }
      const auto& kernel = entry.kernel;
      sets << "    ." << name << " = {" << std::dec << offset->second << ", "
           << code_length << ", " << entry.argument_length << ", 0x" << std::hex
           << kernel.compute_pgm_rsrc1 << ", 0x" << kernel.compute_pgm_rsrc2
           << ", 0x" << kernel.compute_pgm_rsrc3 << ", 0x"
           << kernel.code_properties << ", 0x" << kernel.kernarg_preload
           << "},\n";
    }
    sets << "  },\n";
  }
  IREE_RETURN_IF_ERROR(status);
  words
      << "};\n"
         "static_assert(sizeof(iree_hal_amd_gpu_builtin_words) <= UINT32_MAX, "
         "\"queue code offset overflow\");\n";
  sets << "};\n";
  std::string text = words.str() + sets.str() + checks.str();
  return iree_io_file_contents_write(
      IREE_SV(path), iree_make_const_byte_span(text.data(), text.size()),
      iree_allocator_system());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s image.hsaco ... table.inl\n", argv[0]);
    return 1;
  }
  Table table;
  iree_status_t status = iree_ok_status();
  for (int i = 1; i < argc - 1 && iree_status_is_ok(status); ++i) {
    status = iree_status_annotate(AddImage(argv[i], table), IREE_SV(argv[i]));
  }
  if (iree_status_is_ok(status)) {
    status = WriteTable(table, argv[argc - 1]);
  }
  if (iree_status_is_ok(status)) {
    return 0;
  }
  iree_status_fprint(stderr, status);
  iree_status_ignore(status);
  return 1;
}
