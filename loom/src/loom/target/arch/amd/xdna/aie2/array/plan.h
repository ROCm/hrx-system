// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// NPU1/Phoenix array planning for realized AIE2 array programs.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2_ARRAY_PLAN_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2_ARRAY_PLAN_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/error/emitter.h"
#include "loom/ir/ir.h"
#include "loom/target/arch/amd/xdna/array/binding.h"
#include "loom/target/arch/amd/xdna/array/facts.h"
#include "loom/target/arch/amd/xdna/array/route.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum loom_aie2_array_binding_kind_e {
  LOOM_AIE2_ARRAY_BINDING_KIND_NONE = 0,
  LOOM_AIE2_ARRAY_BINDING_KIND_BUFFER = 1,
} loom_aie2_array_binding_kind_t;

typedef enum loom_aie2_array_binding_access_e {
  LOOM_AIE2_ARRAY_BINDING_ACCESS_READ = 1,
  LOOM_AIE2_ARRAY_BINDING_ACCESS_WRITE = 2,
  LOOM_AIE2_ARRAY_BINDING_ACCESS_READ_WRITE = 3,
} loom_aie2_array_binding_access_t;

typedef enum loom_aie2_array_action_kind_e {
  LOOM_AIE2_ARRAY_ACTION_PROGRAM_RUN = 1,
  LOOM_AIE2_ARRAY_ACTION_DMA_LOAD = 2,
  LOOM_AIE2_ARRAY_ACTION_DMA_STORE = 3,
} loom_aie2_array_action_kind_t;

typedef enum loom_aie2_array_completion_kind_e {
  LOOM_AIE2_ARRAY_COMPLETION_NONE = 0,
  // Core reaches its DONE terminator and exposes Core_Status.Done.
  LOOM_AIE2_ARRAY_COMPLETION_CORE_DONE = 1,
  // Both endpoint DMA engines retire their queued task and status is idle.
  LOOM_AIE2_ARRAY_COMPLETION_DMA_IDLE = 2,
  // All array actions in the completion group retire before the next group.
  LOOM_AIE2_ARRAY_COMPLETION_GROUP = 3,
} loom_aie2_array_completion_kind_t;

typedef enum loom_aie2_array_dma_transport_e {
  // External binding through shim DMA and compute local memory DMA.
  LOOM_AIE2_ARRAY_DMA_EXTERNAL = 1,
} loom_aie2_array_dma_transport_t;

typedef struct loom_aie2_array_binding_plan_t {
  // Monotonic binding ordinal in the array invocation ABI.
  uint32_t ordinal;
  loom_aie2_array_binding_kind_t kind;
  loom_aie2_array_binding_access_t access;
  // Minimum accessible extent from the original binding origin.
  uint64_t minimum_byte_length;
  // Strongest required binding alignment.
  uint64_t minimum_alignment;
} loom_aie2_array_binding_plan_t;

typedef struct loom_aie2_array_lock_plan_t {
  loom_xdna_tile_coordinate_t tile;
  uint16_t lock;
  // Signed hardware semaphore initial value.
  int8_t value;
} loom_aie2_array_lock_plan_t;

typedef struct loom_aie2_array_program_plan_t {
  // Array action ordinal owning this program run.
  uint32_t action_index;
  uint32_t group_index;
  // Placed compute tile.
  loom_xdna_tile_coordinate_t tile;
  // Core Low entry symbol.
  loom_symbol_ref_t entry;
  iree_string_view_t entry_name;
  // Leading local data storage reserved for this worker.
  uint32_t storage_bytes;
  // False when an already resident identical program can be reused.
  bool needs_program_load;
  // Program image residency and completion resource of the tile.
  loom_aie2_array_completion_kind_t completion;
  uint64_t core_control_address;
  uint64_t core_status_address;
} loom_aie2_array_program_plan_t;

typedef struct loom_aie2_array_dma_endpoint_plan_t {
  loom_xdna_tile_coordinate_t tile;
  loom_xdna_tile_kind_t tile_kind;
  loom_xdna_dma_direction_t direction;
  // Direction-local engine channel ordinal.
  uint8_t engine;
  // Descriptor slot within this tile's shared buffer-descriptor bank.
  uint16_t descriptor;
  // Number of encoded descriptor words (8 shim, 6 compute).
  uint8_t descriptor_word_count;
  // Encoded descriptor template. Address words of the shim descriptor are
  // zero until the binding relocation is applied.
  uint32_t descriptor_words[8];
} loom_aie2_array_dma_endpoint_plan_t;

typedef struct loom_aie2_array_dma_plan_t {
  // Array action ordinal owning this transfer.
  uint32_t action_index;
  uint32_t group_index;
  loom_aie2_array_dma_transport_t transport;
  bool load;
  // Local compute SRAM destination/source.
  loom_xdna_tile_coordinate_t local_tile;
  uint32_t local_offset;
  uint32_t length;
  // Caller binding and external displacement.
  uint16_t binding;
  uint64_t binding_offset;
  // Total external byte extent from the word-dimension traversal.
  uint32_t span_byte_length;
  // Normalized native transfer dimensions.
  uint8_t dimension_count;
  loom_xdna_dma_dimension_t dimensions[4];
  // Exact word dimension attributes retained for product reconstruction.
  uint32_t word_values[6];
  // External descriptor relocation uses the binding base plus this addend.
  uint64_t relocation_addend;
  // Semaphore pair encoded on the compute endpoint descriptor.
  uint16_t acquire_lock;
  int8_t acquire_value;
  uint16_t release_lock;
  int8_t release_value;
  // Native endpoint selection, descriptors, and routed stream-switch path.
  loom_aie2_array_dma_endpoint_plan_t shim_endpoint;
  loom_aie2_array_dma_endpoint_plan_t compute_endpoint;
  uint32_t route_first;
  uint32_t route_count;
  loom_aie2_array_completion_kind_t completion;
} loom_aie2_array_dma_plan_t;

typedef struct loom_aie2_array_action_plan_t {
  loom_aie2_array_action_kind_t kind;
  uint32_t group_index;
  // Index in programs or dmas.
  uint32_t plan_index;
  // Source operation location for later product statements.
  loom_location_id_t location;
} loom_aie2_array_action_plan_t;

typedef struct loom_aie2_array_group_plan_t {
  // First action ordinal in actions.
  uint32_t action_start;
  uint32_t action_count;
  loom_aie2_array_completion_kind_t completion;
} loom_aie2_array_group_plan_t;

typedef struct loom_aie2_array_tile_plan_t {
  loom_xdna_tile_coordinate_t coordinate;
  loom_xdna_tile_kind_t kind;
  // Peak concurrent DMA engine use per direction (MM2S, S2MM).
  uint16_t max_dma_channels[2];
  // Peak descriptor slots allocated from this tile's bank per direction and
  // total descriptor-bank occupancy.
  uint16_t max_descriptors[2];
  uint16_t max_descriptor_total;
  uint16_t initialized_locks;
  uint64_t initialized_lock_mask;
  uint32_t program_load_count;
  uint32_t max_storage_bytes;
  // Last core program installed on this tile, if any.
  loom_symbol_ref_t resident_program;
  iree_string_view_t resident_program_name;
} loom_aie2_array_tile_plan_t;

typedef struct loom_aie2_array_plan_t {
  const loom_xdna_array_family_t* family;
  // Dense invocation binding table, extending to the highest used ordinal.
  uint32_t binding_count;
  loom_aie2_array_binding_plan_t* bindings;
  // Initialized semaphores in program order.
  uint32_t lock_count;
  loom_aie2_array_lock_plan_t* locks;
  // Ordered concurrent completion groups and their actions.
  uint32_t group_count;
  loom_aie2_array_group_plan_t* groups;
  uint32_t action_count;
  loom_aie2_array_action_plan_t* actions;
  uint32_t program_count;
  loom_aie2_array_program_plan_t* programs;
  uint32_t dma_count;
  loom_aie2_array_dma_plan_t* dmas;
  // Tile resource ledgers indexed by dense physical tile index.
  uint32_t tile_count;
  loom_aie2_array_tile_plan_t* tiles;
  // Complete selected stream-switch routes across all DMA plans.
  loom_xdna_array_route_builder_t routing;
  // Number of distinct program images that must be loaded before execution.
  uint32_t program_load_count;
} loom_aie2_array_plan_t;

// Plans one verified amd.xdna.aie2.array Low entry against |family|.
//
// The planner assigns compute-tile resources, initialized semaphores, resident
// program loads, compute/shim DMA engines and buffer descriptors, stream
// routes, and per-group completion. Unsupported entry forms and resource
// conflicts emit XDNA/051 diagnostics on |emitter| and leave |out_valid| false.
// All result storage belongs to |arena|.
iree_status_t loom_aie2_array_plan_build(const loom_module_t* module,
                                         loom_op_t* entry_op,
                                         const loom_xdna_array_family_t* family,
                                         iree_arena_allocator_t* arena,
                                         iree_diagnostic_emitter_t emitter,
                                         loom_aie2_array_plan_t* out_plan,
                                         bool* out_valid);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2_ARRAY_PLAN_H_
