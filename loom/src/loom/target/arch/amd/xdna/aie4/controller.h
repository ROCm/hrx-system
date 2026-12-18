// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_CONTROLLER_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_CONTROLLER_H_

#include "iree/schemas/xdna_executable.h"
#include "loom/target/arch/amd/xdna/aie4/worker.h"
#include "loom/target/arch/amd/xdna/array/facts.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_aie4_page_t {
  // Next page in native issue order.
  struct loom_aie4_page_t* next;
  // Header, job and inline data. The load zero-fills the rest of the page.
  iree_byte_span_t payload;
} loom_aie4_page_t;

// One controller's independent chain, starting at page zero.
typedef struct loom_aie4_controller_program_t {
  // Ordered pages; only the final page has no successor.
  loom_aie4_page_t* pages;
  // Number of useful 8192-byte pages.
  uint32_t page_count;
  // Native address fields relative to this controller's first page.
  iree_xdna_elf_relocation_record_t* relocations;
  // Number of dynamic fields, in ascending byte-offset order.
  uint32_t relocation_count;
} loom_aie4_controller_program_t;

typedef struct loom_aie4_program_t {
  // Primary-only or one independent controller program per column.
  loom_aie4_controller_program_t* controllers;
  // Number of controller programs in this invocation.
  uint32_t controller_count;
  // Largest program length in pages, defining the command-memory stride.
  uint32_t stride_pages;
  // Total useful pages, each contributing one ELF load.
  uint32_t page_count;
  // Number of dynamic fields across the ordered programs.
  uint32_t relocation_count;
  // Invocation arguments in source order, including unused slots.
  iree_xdna_elf_binding_record_t* bindings;
  // Dense argument cardinality.
  uint32_t binding_count;
} loom_aie4_program_t;

// Emits a finite program for one retained entry. All result storage belongs
// to the request arena. A semantic rejection leaves |out_valid| false.
iree_status_t loom_aie4_build_controller(
    const loom_target_emit_request_t* request,
    const loom_xdna_array_family_t* family, uint32_t controller_count,
    loom_aie4_workers_t* workers, const loom_xdna_entry_t* entry,
    loom_aie4_program_t* program, bool* out_valid);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_CONTROLLER_H_
