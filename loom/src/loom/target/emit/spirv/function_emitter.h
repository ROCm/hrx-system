// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// SPIR-V emission for one target-low function.
//
// Function emission appends declarations, entry-point metadata, and function
// instructions to a module builder owned by the caller. The context carries
// only the module-wide caches and ABI state that functions intentionally
// share; function-local value and storage state remains private to the
// implementation.

#ifndef LOOM_TARGET_EMIT_SPIRV_FUNCTION_EMITTER_H_
#define LOOM_TARGET_EMIT_SPIRV_FUNCTION_EMITTER_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/codegen/low/representation_binding.h"
#include "loom/ir/ir.h"
#include "loom/ir/local_value_domain.h"
#include "loom/target/arch/spirv/packet_rows.h"
#include "loom/target/emit/spirv/binary_writer.h"
#include "loom/target/emit/spirv/entry_interface.h"
#include "loom/target/emit/spirv/module_abi.h"
#include "loom/target/emit/spirv/module_builder.h"
#include "loom/target/emit/spirv/module_storage.h"
#include "loom/target/emit/spirv/module_types.h"
#include "loom/target/emit/spirv/module_values.h"
#include "loom/target/emit/spirv/program.h"

#ifdef __cplusplus
extern "C" {
#endif

// Memory operands depend on the entry points that can execute this body and
// the one memory model ultimately declared for the whole module.
typedef struct loom_spirv_function_memory_t {
  // Storage classes accessed by this function and its callees.
  uint32_t accessed_classes;
  // Storage classes ordered by a barrier or non-relaxed atomic.
  uint32_t ordered_classes;
  // Distinct functions that consume this function's memory effects.
  struct loom_spirv_memory_caller_t* callers;
  // Symbolic OpConstant declarations for distinct non-relaxed semantics.
  struct loom_spirv_memory_constant_t* constants;
  // Memory Access operands in the function section.
  struct loom_spirv_memory_access_t* accesses;
  // Number of deferred access masks.
  iree_host_size_t access_count;
  // Arena-owned capacity of |accesses|.
  iree_host_size_t access_capacity;
  // Number of declaration words inserted ahead of the recorded positions.
  iree_host_size_t prefix_word_count;
} loom_spirv_function_memory_t;

// Module-planned physical identity and signature for one emitted function.
typedef struct loom_spirv_function_emission_plan_t {
  // Semantic function plan owning the Low body and value types.
  const loom_spirv_function_plan_t* function;
  // SPIR-V ID assigned when this function begins emission.
  uint32_t function_id;
  // SPIR-V result type ID (void, scalar, or aggregate struct).
  uint32_t result_type_id;
  // SPIR-V function type ID.
  uint32_t function_type_id;
  // SPIR-V parameter type IDs in boundary order.
  const uint32_t* parameter_type_ids;
  // SPIR-V result member type IDs in boundary order.
  const uint32_t* result_type_ids;
  // Native matrix wrappers of this scalar function, indexed by matrix type.
  // Allocated only for a callee used by a cooperative component instruction.
  struct loom_ordinal_map_t* component_functions;
  // Transitive descriptor feature requirements, including called helpers.
  loom_spirv_feature_bits_t required_feature_bits;
  // Transitive Input variables used by this function and called helpers.
  uint32_t builtin_interface_variable_ids[LOOM_SPIRV_BUILTIN_VARIABLE_COUNT];
  // Transitive non-Input/Output globals, retained for SPIR-V 1.4 interfaces.
  loom_spirv_entry_interface_t entry_interface;
  // Memory effects and operand locations retained until the model is fixed.
  loom_spirv_function_memory_t memory;
  // True after this function body and its transitive requirements are emitted.
  bool emission_complete;
  // Transitive Workgroup variables outside explicit-layout blocks. An entry
  // cannot mix these with a Block-decorated Workgroup allocation.
  bool uses_implicit_workgroup;
} loom_spirv_function_emission_plan_t;

// Module-owned resources shared by each function emitted into one module.
typedef struct loom_spirv_function_emission_context_t {
  // Module containing the target-low function.
  loom_module_t* module;
  // Immutable semantic program plan.
  const loom_spirv_program_plan_t* program;
  // Physical plans indexed identically to |program->functions|.
  loom_spirv_function_emission_plan_t* emission_plans;
  // Source-scoped diagnostic sink for this function's encoding failures.
  iree_diagnostic_emitter_t diagnostic_emitter;
  // Borrowed module acceptance cell, cleared by a rejected encoding.
  bool* accepted;
  // Scratch arena reset and managed by the module-emission call.
  iree_arena_allocator_t* scratch_arena;
  // Sectioned SPIR-V module builder receiving the emitted function.
  loom_spirv_module_builder_t* builder;
  // Module-wide SPIR-V type and constant cache.
  loom_spirv_type_context_t* type_context;
  // Physical push-constant storage shared by HAL kernel entries.
  loom_spirv_module_shared_bda_root_t* shared_bda_root;
  // Module-wide Input variable IDs indexed by supported builtin kind.
  uint32_t* builtin_variable_ids;
  // Borrowed module cache cell, allocated lazily for typed component helpers.
  uint32_t** component_math_function_ids;
} loom_spirv_function_emission_context_t;

// Mutable state for one function emission.
//
// Structural-control emission is factored into its own translation unit and
// operates directly on this state. The state remains function-local and is
// initialized and released only by loom_spirv_emit_low_function.
typedef struct loom_spirv_emit_state_t {
  // Module-owned resources shared by every emitted function.
  loom_spirv_function_emission_context_t* context;
  // Module containing the emitted low function.
  loom_module_t* module;
  // Target-low function definition being emitted.
  loom_op_t* function_op;
  // Target-low function body being emitted.
  const loom_region_t* body;
  // Prepared target and representation binding for |function_op|.
  const loom_spirv_function_plan_t* function_plan;
  // Module-planned physical identity and signature for |function_op|.
  loom_spirv_function_emission_plan_t* emission_plan;
  // Function-local scratch arena.
  iree_arena_allocator_t* scratch_arena;
  // Sectioned SPIR-V module builder.
  loom_spirv_module_builder_t* builder;
  // Function-local value domain for dense value tables.
  loom_local_value_domain_t value_domain;
  // Function-local Loom value to SPIR-V value-ref table.
  loom_spirv_module_value_table_t value_table;
  // SPIR-V type and constant emission cache shared by the module.
  loom_spirv_type_context_t* type_context;
  // SPIR-V ID assigned to the function.
  uint32_t function_id;
  // Descriptor feature requirements accumulated while emitting this entry.
  loom_spirv_feature_bits_t required_feature_bits;
  // SPIR-V label ID of the currently open function-section block.
  uint32_t current_label_id;
  // Uniform zero for split integer literals, valid only in the current block.
  uint32_t block_uniform_zero_id;
  // Storage declarations and placements captured during body emission.
  loom_spirv_module_storage_t storage;
  // Entry prefix: private OpVariables followed by static storage addresses.
  // Functions without logical storage allocate no word buffer.
  loom_spirv_binary_writer_t function_variables;
  // Function-section word position immediately following this entry's OpLabel.
  iree_host_size_t function_variable_position;
  // Selected ABI plan for entry materialization.
  loom_spirv_module_abi_plan_t abi_plan;
  // Input variables referenced by this function's entry-point interface.
  uint32_t builtin_interface_variable_ids[LOOM_SPIRV_BUILTIN_VARIABLE_COUNT];
} loom_spirv_emit_state_t;

// Returns the writer for one logical module section.
static inline loom_spirv_binary_writer_t* loom_spirv_emit_section(
    loom_spirv_emit_state_t* state, loom_spirv_module_section_t section) {
  return loom_spirv_module_builder_section(state->builder, section);
}

// Allocates one fresh result ID from the containing module.
static inline uint32_t loom_spirv_emit_allocate_id(
    loom_spirv_emit_state_t* state) {
  return loom_spirv_module_builder_allocate_id(state->builder);
}

// Opens a function block with label_id and records it as the current block.
iree_status_t loom_spirv_emit_label_id(loom_spirv_emit_state_t* state,
                                       uint32_t label_id);

// Defines a function-local value and optionally emits its debug name.
iree_status_t loom_spirv_emit_define_value(
    loom_spirv_emit_state_t* state, loom_value_id_t value_id,
    loom_spirv_module_value_ref_t value_ref, bool emit_name);

// Reserves a typed SPIR-V result ID for a function-local value.
iree_status_t loom_spirv_emit_reserve_value_ref(
    loom_spirv_emit_state_t* state, loom_value_id_t value_id, uint32_t type_id,
    loom_spirv_value_type_t value_type, uint32_t* out_result_id);

// Looks up the SPIR-V ref assigned to a function-local value.
iree_status_t loom_spirv_emit_lookup_value(
    loom_spirv_emit_state_t* state, loom_value_id_t value_id,
    loom_spirv_module_value_ref_t* out_value_ref);

// Returns the packet's sole immediate. Generation proves that consuming forms
// have one required integer immediate; Low verification establishes its
// presence and canonical i64 value before emission.
int64_t loom_spirv_emit_packet_immediate(
    const loom_low_descriptor_packet_t* packet);

// Returns true when a function-local value already has a SPIR-V ref.
static inline bool loom_spirv_emit_value_ref_exists(
    loom_spirv_emit_state_t* state, loom_value_id_t value_id) {
  return loom_spirv_module_value_table_exists(&state->value_table, value_id);
}

// Emits one verified low op, recursively entering structured regions.
iree_status_t loom_spirv_emit_low_op(loom_spirv_emit_state_t* state,
                                     const loom_op_t* op);

// Emits a verified low.return for the current entry or internal function.
iree_status_t loom_spirv_emit_return(loom_spirv_emit_state_t* state,
                                     const loom_op_t* op);

// Emits entry declarations after all functions have fixed the module version.
iree_status_t loom_spirv_emit_entry_interfaces(
    const loom_spirv_program_plan_t* program,
    const loom_spirv_function_emission_plan_t* emission_plans,
    loom_spirv_module_builder_t* builder, iree_arena_allocator_t* arena,
    iree_diagnostic_emitter_t emitter, bool* accepted);

// Emits one target-low function into |context->builder|.
//
// |function_plan| is borrowed for the call. Module-wide IDs and ABI state are
// retained in |context| for subsequent functions; all function-local state is
// released before return.
iree_status_t loom_spirv_emit_low_function(
    loom_spirv_function_emission_context_t* context,
    loom_spirv_function_emission_plan_t* emission_plan);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_EMIT_SPIRV_FUNCTION_EMITTER_H_
