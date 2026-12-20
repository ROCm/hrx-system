// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_WORKER_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_WORKER_H_

#include "loom/target/arch/amd/xdna/array/artifact.h"
#include "loom/target/arch/amd/xdna/array/facts.h"

#ifdef __cplusplus
extern "C" {
#endif

// Both instruction images and their installation chunks span whole fetches.
enum { LOOM_AIE4_FETCH_BYTES = 32 };

enum {
  LOOM_AIE4_CASCADE_RECEIVE = 1,
  LOOM_AIE4_CASCADE_SEND = 2,
};

typedef struct loom_aie4_worker_data_t {
  // Definition bytes borrowed from the immutable module.
  iree_const_byte_span_t contents;
  // Byte offset from the beginning of tile data SRAM.
  uint32_t offset;
} loom_aie4_worker_data_t;

typedef struct loom_aie4_worker_image_t {
  // Final instructions with core-local storage addresses resolved.
  iree_const_byte_span_t contents;
  // Referenced definitions in placement order, shared with all callees.
  const loom_aie4_worker_data_t* data;
  // Number of data regions to install on each placement.
  uint32_t data_count;
  // Bytes available for pipeline data below the worker's local reservations.
  uint32_t resident_capacity : 30;
  // Physical cascade ports used anywhere in this linked program.
  uint32_t cascade : 2;
} loom_aie4_worker_image_t;

typedef struct loom_aie4_workers_t {
  // Indexed target facts and Low versions for this ELF.
  loom_xdna_sources_t* sources;
  // Completed worker images indexed by symbol. Empty until the first run.
  loom_aie4_worker_image_t* images;
} loom_aie4_workers_t;

// Resolves and encodes a closed tile program. All compute rows use the same
// program and data apertures. Repeated references borrow the same bytes
// while each placement independently admits its resident SRAM footprint.
// A diagnosed rejection leaves |out_image| null.
iree_status_t loom_aie4_worker_image(
    const loom_target_emit_request_t* request, loom_aie4_workers_t* workers,
    const loom_op_t* run, loom_symbol_ref_t symbol,
    const loom_xdna_tile_memory_facts_t* memory,
    const loom_aie4_worker_image_t** out_image);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_WORKER_H_
