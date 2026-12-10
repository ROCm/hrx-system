// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_DIRECTORY_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_DIRECTORY_H_

#include "iree/schemas/xdna_executable.h"

// Byte offsets from the start of the metadata segment in an XDNA ELF.
typedef struct loom_xdna_directory_t {
  // Metadata allocation-record table offset.
  uint32_t allocation_offset;
  // Metadata allocation-use table offset.
  uint32_t use_offset;
  // Metadata entry-record table offset.
  uint32_t entry_offset;
  // Metadata binding-record table offset.
  uint32_t binding_offset;
  // Metadata relocation-record table offset.
  uint32_t relocation_offset;
  // Metadata invocation-record table offset.
  uint32_t invocation_offset;
  // Metadata entry-name string table offset.
  uint32_t string_offset;
  // Complete metadata byte length.
  uint32_t metadata_byte_length;
} loom_xdna_directory_t;

// All counts have already been bounded by the image's record and name limits.
// Both transaction and controller products use this directory without padding.
static inline loom_xdna_directory_t loom_xdna_directory(
    const iree_xdna_elf_header_record_t* header) {
  loom_xdna_directory_t layout;
  layout.allocation_offset = IREE_XDNA_ELF_HEADER_RECORD_SIZE;
  layout.use_offset =
      layout.allocation_offset +
      header->allocation_count * IREE_XDNA_ELF_ALLOCATION_RECORD_SIZE;
  layout.entry_offset = layout.use_offset + header->allocation_use_count * 4;
  layout.binding_offset = layout.entry_offset +
                          header->entry_count * IREE_XDNA_ELF_ENTRY_RECORD_SIZE;
  layout.relocation_offset =
      layout.binding_offset +
      header->binding_count * IREE_XDNA_ELF_BINDING_RECORD_SIZE;
  layout.invocation_offset =
      layout.relocation_offset +
      header->relocation_count * IREE_XDNA_ELF_RELOCATION_RECORD_SIZE;
  layout.string_offset =
      layout.invocation_offset +
      header->invocation_count * IREE_XDNA_ELF_INVOCATION_RECORD_SIZE;
  layout.metadata_byte_length =
      layout.string_offset + header->string_byte_length;
  return layout;
}

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_DIRECTORY_H_
