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

typedef struct loom_aie4_program_t {
  // Ordered controller pages for one invocation.
  loom_aie4_page_t* pages;
  // Number of 8192-byte pages occupied in command memory.
  uint32_t page_count;
  // Invocation arguments in source order, including unused slots.
  iree_xdna_elf_binding_record_t* bindings;
  // Dense argument cardinality.
  uint32_t binding_count;
  // Native address fields within the command allocation.
  iree_xdna_elf_relocation_record_t* relocations;
  // Number of dynamic fields, in ascending byte-offset order.
  uint32_t relocation_count;
} loom_aie4_program_t;

// Emits a finite program for one retained entry. All result storage belongs
// to the request arena. A semantic rejection leaves |out_valid| false.
iree_status_t loom_aie4_build_controller(
    const loom_target_emit_request_t* request,
    const loom_xdna_array_family_t* family, loom_aie4_workers_t* workers,
    const loom_xdna_entry_t* entry, loom_aie4_program_t* program,
    bool* out_valid);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_CONTROLLER_H_
