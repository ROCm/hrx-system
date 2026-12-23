// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Scheduling, allocation repair, and native emission of AIE2 core functions.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2_EMIT_LEAF_COMPILE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2_EMIT_LEAF_COMPILE_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/codegen/low/allocation/diagnostics.h"
#include "loom/codegen/low/allocation/target_constraints.h"
#include "loom/codegen/low/descriptors.h"
#include "loom/ir/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_low_memory_access_map_t loom_low_memory_access_map_t;
typedef struct loom_low_loop_execution_map_t loom_low_loop_execution_map_t;

typedef struct loom_aie2_leaf_branch_fixup_t {
  // Byte offset of the branch bundle in the contribution code section.
  uint32_t byte_offset;
  // Contribution-relative byte address of the target block entry.
  uint32_t target_byte_offset;
} loom_aie2_leaf_branch_fixup_t;

typedef struct loom_aie2_leaf_call_fixup_t {
  // Byte offset of the JL bundle in the contribution code section.
  uint32_t byte_offset;
  // Arena-owned module-local callee name.
  iree_string_view_t target_name;
} loom_aie2_leaf_call_fixup_t;

typedef struct loom_aie2_leaf_contribution_t {
  // Arena-owned function name used for native sections and symbols.
  iree_string_view_t function_name;
  // Arena-owned encoded core program bytes starting at program memory offset 0.
  uint8_t* code;
  // Number of populated bytes in |code|.
  iree_host_size_t code_length;
  // Aligned function frame acquired on entry and released on return.
  uint64_t stack_frame_byte_length;
  // Complete stack-storage footprint owned by an entry program.
  uint64_t stack_storage_byte_length;
  // Minimum placement alignment of owned stack storage, or zero.
  uint64_t stack_storage_minimum_alignment;
  // Contribution-relative branches resolved during leaf emission.
  const loom_aie2_leaf_branch_fixup_t* branch_fixups;
  // Number of entries in |branch_fixups|.
  iree_host_size_t branch_fixup_count;
  // Direct calls carrying unresolved module-local symbol targets.
  const loom_aie2_leaf_call_fixup_t* call_fixups;
  // Number of entries in |call_fixups|.
  iree_host_size_t call_fixup_count;
  // Number of physical issue cycles emitted.
  uint64_t issue_cycle_count;
} loom_aie2_leaf_contribution_t;

typedef struct loom_aie2_leaf_compile_options_t {
  // Descriptor registry used to resolve the core representation contract.
  const loom_low_descriptor_registry_t* descriptor_registry;
  // Optional invocation-refined target facts for this function version.
  const loom_target_facts_t* function_target_facts;
  // Captured source proofs bound to this core function's memory effects.
  const loom_low_memory_access_map_t* memory_accesses;
  // Captured execution facts bound to this core function's loop controls.
  const loom_low_loop_execution_map_t* loop_execution;
  // Borrowed SSA location constraints, valid for the duration of compilation.
  const loom_low_allocation_fixed_value_t* allocation_fixed_values;
  // Number of records in |allocation_fixed_values|.
  iree_host_size_t allocation_fixed_value_count;
  // Incoming register locations indexed by formal argument.
  const loom_low_allocation_abi_location_t* allocation_entry_locations;
  // Number of records in |allocation_entry_locations|.
  iree_host_size_t allocation_entry_location_count;
  // Outgoing register locations indexed by function result.
  const loom_low_allocation_abi_location_t* allocation_exit_locations;
  // Number of records in |allocation_exit_locations|.
  iree_host_size_t allocation_exit_location_count;
  // Direct-callee ABI locations and exact physical clobbers.
  loom_low_call_contract_provider_t call_contracts;
  // Whole-function registers owned by the native calling convention.
  const loom_low_allocation_reserved_range_t* allocation_reserved_ranges;
  // Number of records in |allocation_reserved_ranges|.
  iree_host_size_t allocation_reserved_range_count;
  // True for a resident entry program ending in DONE; false for a RET helper.
  bool is_entry;
  // True when the function borrows its caller's stack rather than owning it.
  bool is_helper;
  // Maximum live descendant stack bytes, excluding this function's own frame.
  uint64_t callee_stack_byte_length;
  // Optional structured allocation feedback to emit.
  loom_low_allocation_diagnostic_flags_t allocation_diagnostic_flags;
  // Diagnostic emitter receiving scheduling and allocation failures.
  iree_diagnostic_emitter_t diagnostic_emitter;
} loom_aie2_leaf_compile_options_t;

// Compiles one verified amd.xdna.aie2.core Low function into arena-owned
// machine bytes and exact fixup/stack facts. Structured rejection returns OK
// with |out_compiled| false and no contribution; infrastructure failures return
// a status.
iree_status_t loom_aie2_leaf_compile(
    loom_module_t* module, loom_op_t* function_op,
    const loom_aie2_leaf_compile_options_t* options,
    iree_arena_allocator_t* arena, bool* out_compiled,
    loom_aie2_leaf_contribution_t* out_contribution);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2_EMIT_LEAF_COMPILE_H_
