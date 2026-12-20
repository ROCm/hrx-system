// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_WORKER_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_WORKER_H_

#include "loom/target/arch/amd/xdna/array/facts.h"
#include "loom/transforms/pipeline/realization.h"

#ifdef __cplusplus
extern "C" {
#endif

// One worker formal supplied from the core's local address space.
typedef struct loom_xdna_worker_capture_t {
  // Worker entry argument whose uses consume this address.
  loom_value_id_t argument;
  // Core load address, or zero until the controller places an address slot.
  uint32_t address;
  union {
    // View displacement from the allocation base, or zero for buffer captures.
    uint32_t byte_offset;
    // Invocation binding whose original address occupies this local slot.
    uint32_t binding;
  };
} loom_xdna_worker_capture_t;

typedef struct loom_xdna_worker_storage_t {
  // Address captures grouped by binding, then local captures grouped by base.
  loom_xdna_worker_capture_t* accesses;
  // Number of captures requiring a core address.
  uint16_t count;
  // Leading native binding addresses, placed by the controller.
  uint16_t binding_count;
} loom_xdna_worker_storage_t;

// Diagnoses an authored worker requirement that the realization cannot meet.
iree_status_t loom_xdna_worker_reject(loom_pass_t* pass, const loom_op_t* op,
                                      iree_string_view_t requirement);

// Resolves resident storage through the assigned core's load windows and
// identifies full-width captures of invocation binding addresses from |entry|.
iree_status_t loom_xdna_worker_select_storage(
    loom_pass_t* pass, const loom_module_t* module,
    const loom_xdna_array_family_t* family,
    const loom_pipeline_realization_inventory_t* inventory,
    loom_xdna_tile_coordinate_t tile, const loom_block_t* entry,
    const loom_pipeline_invocation_t* invocation,
    const loom_pipeline_worker_t* source, loom_xdna_worker_storage_t* storage,
    bool* out_valid);

// Advances an admitted FIFO byte offset by one record, wrapping at capacity.
// Retains the ring's range and alignment on the returned current record.
iree_status_t loom_xdna_worker_cursor_advance(
    loom_builder_t* builder, uint32_t byte_stride, uint64_t capacity,
    loom_value_id_t origin, loom_value_id_t cursor, loom_location_id_t location,
    loom_value_id_t* out_record, loom_value_id_t* out_next);

// Invokes the helper for an allocation or channel slot in the core's load
// window. The returned buffer retains the alignment of the placed address.
iree_status_t loom_xdna_worker_storage_base(loom_builder_t* builder,
                                            loom_symbol_ref_t helper,
                                            uint32_t address,
                                            loom_location_id_t location,
                                            loom_value_id_t* out_buffer);

// Binds all captures of the allocation at |*next_capture| through one base
// returned by |helper|. Advances to the first capture of the next allocation.
iree_status_t loom_xdna_worker_bind_allocation(
    loom_rewriter_t* rewriter,
    const loom_pipeline_worker_materialization_t* instance,
    const loom_xdna_worker_storage_t* storage, loom_symbol_ref_t helper,
    iree_host_size_t* next_capture);

// Chooses a fresh helper name from the short backend family and a running
// suffix, without building a second index over the module's symbols.
iree_status_t loom_xdna_worker_symbol(loom_module_t* module, const char* family,
                                      uint32_t* next_name,
                                      loom_symbol_ref_t* out_symbol);

// Creates an ordinary Low helper in the calling worker's target context and
// positions the builder in its body. Its signature is the physical ABI of
// a source low.invoke. Inlining consumes the helper during normal lowering.
iree_status_t loom_xdna_worker_define_helper(
    loom_module_t* module, const loom_pipeline_realization_t* realization,
    iree_host_size_t worker_index, iree_diagnostic_emitter_t emitter,
    loom_string_id_t contract, loom_symbol_ref_t symbol,
    const loom_type_t* arguments, iree_host_size_t argument_count,
    const loom_type_t* results, iree_host_size_t result_count,
    loom_builder_t* builder, loom_op_t** out_function);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_WORKER_H_
