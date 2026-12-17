// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Source-to-target-low lowering foundation.
//
// This layer owns the target-independent mechanics of lowering a verified
// source function into a target-low function entry: target legality gating,
// function/block cloning, source-to-low SSA value mapping, source location
// preservation, and structural CFG terminators. Target packages provide
// descriptor choices and type mappings through callbacks so this library never
// links concrete backend descriptor tables.

#ifndef LOOM_CODEGEN_LOW_LOWER_LOWER_H_
#define LOOM_CODEGEN_LOW_LOWER_LOWER_H_

#include "iree/base/api.h"
#include "loom/analysis/condition_facts.h"
#include "loom/analysis/contract_vector.h"
#include "loom/analysis/native_layout.h"
#include "loom/analysis/storage_access.h"
#include "loom/analysis/symbolic_expr.h"
#include "loom/codegen/low/descriptors.h"
#include "loom/codegen/low/loop_execution.h"
#include "loom/codegen/low/lower/bindings.h"
#include "loom/codegen/low/lower/function_storage.h"
#include "loom/codegen/low/lower/memory_effects.h"
#include "loom/codegen/low/lower/module_state.h"
#include "loom/codegen/low/lower/report.h"
#include "loom/codegen/low/lower/visibility.h"
#include "loom/codegen/low/memory_access.h"
#include "loom/codegen/low/representation_plan.h"
#include "loom/error/emitter.h"
#include "loom/error/parameter.h"
#include "loom/ir/ir.h"
#include "loom/ops/cache.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/signature_flags.h"
#include "loom/sanitizer/options.h"
#include "loom/target/abi/c/signature_layout.h"
#include "loom/target/low_legality.h"
#include "loom/target/types.h"
#include "loom/util/fact_cfg.h"
#include "loom/util/fact_table.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_low_representation_projection_index_t
    loom_low_representation_projection_index_t;
typedef struct loom_low_source_signature_projection_index_t
    loom_low_source_signature_projection_index_t;

typedef struct loom_low_lower_context_t loom_low_lower_context_t;
typedef struct loom_low_lower_rule_set_t loom_low_lower_rule_set_t;
typedef struct loom_low_source_memory_access_plan_t
    loom_low_source_memory_access_plan_t;
typedef struct loom_view_region_table_t loom_view_region_table_t;

typedef struct loom_low_lower_rule_mapped_value_t {
  // True when the source value maps to a target-low register.
  bool is_register;
  // Descriptor-set register-class ID, or LOOM_LOW_REG_CLASS_NONE for
  // non-register values.
  uint16_t descriptor_register_class_id;
  // Function-local physical representation selected for the source value, or
  // LOOM_LOW_REPRESENTATION_ID_NONE when no selection is available.
  loom_low_representation_id_t representation_id;
  // Number of target-low allocation units occupied by the mapped register.
  uint32_t register_unit_count;
} loom_low_lower_rule_mapped_value_t;

// Creates a non-register mapped value.
static inline loom_low_lower_rule_mapped_value_t
loom_low_lower_rule_mapped_value_none(void) {
  return (loom_low_lower_rule_mapped_value_t){
      /*.is_register=*/false,
      /*.descriptor_register_class_id=*/LOOM_LOW_REG_CLASS_NONE,
      /*.representation_id=*/LOOM_LOW_REPRESENTATION_ID_NONE,
      /*.register_unit_count=*/0,
  };
}

// Creates a mapped register value addressed by descriptor-set register class.
static inline loom_low_lower_rule_mapped_value_t
loom_low_lower_rule_mapped_value_register(
    uint16_t descriptor_register_class_id,
    loom_low_representation_id_t representation_id,
    uint32_t register_unit_count) {
  return (loom_low_lower_rule_mapped_value_t){
      /*.is_register=*/true,
      /*.descriptor_register_class_id=*/descriptor_register_class_id,
      /*.representation_id=*/representation_id,
      /*.register_unit_count=*/register_unit_count,
  };
}

typedef struct loom_low_lower_rule_set_list_t {
  // Total number of rule sets in the list.
  uint16_t count;
  // Rule set list or NULL if no rule sets.
  const loom_low_lower_rule_set_t* const* values;
} loom_low_lower_rule_set_list_t;

// Returns an empty rule set list.
static inline loom_low_lower_rule_set_list_t loom_low_lower_rule_set_list_empty(
    void) {
  return (loom_low_lower_rule_set_list_t){0, NULL};
}

// Returns true when |list| contains no rule sets.
static inline bool loom_low_lower_rule_set_list_is_empty(
    loom_low_lower_rule_set_list_t list) {
  return list.count == 0;
}

typedef iree_status_t (*loom_low_lower_map_type_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_type_t source_type,
    loom_type_t* out_low_type);

typedef struct loom_low_lower_map_type_callback_t {
  // Callback invoked to map one source value type to a low register type.
  // The caller initializes the output to none. Unsupported types leave it
  // unchanged without emitting a diagnostic; status reports mapping failures
  // such as allocation, not absence of a native representation.
  loom_low_lower_map_type_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_map_type_callback_t;

typedef iree_status_t (*loom_low_lower_map_value_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_value_id_t source_value_id,
    loom_type_t source_type, loom_type_t* out_low_type);

typedef struct loom_low_lower_map_value_callback_t {
  // Optional callback invoked to map one concrete source SSA value to a low
  // register type. Missing uses |map_type|. Like |map_type|, an unsupported
  // value leaves the caller-initialized none output without a diagnostic.
  loom_low_lower_map_value_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_map_value_callback_t;

typedef iree_status_t (*loom_low_lower_map_contract_value_fn_t)(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_op_t* source_op, loom_value_id_t source_value_id,
    loom_low_lower_rule_mapped_value_t* out_mapped_value);

typedef struct loom_low_lower_map_contract_value_callback_t {
  // Optional callback invoked during read-only contract queries to map one
  // source value into target-low register metadata without creating register
  // types or formatting diagnostics. An absent mapping uses the ordinary
  // native value/type mapper.
  loom_low_lower_map_contract_value_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_map_contract_value_callback_t;

typedef enum loom_low_lower_abi_argument_kind_e {
  // Source argument is passed as a low function block argument.
  LOOM_LOW_LOWER_ABI_ARGUMENT_DIRECT = 0,
  // Source argument is imported through a function-local low.resource op.
  LOOM_LOW_LOWER_ABI_ARGUMENT_RESOURCE = 1,
} loom_low_lower_abi_argument_kind_t;

// Direct arguments use kind, abi_type, and optionally body_type when the ABI
// carrier requires one entry adaptation. Resource arguments additionally
// describe the low.resource import. Direct body metadata overlaps the
// resource-only source type so retaining it does not enlarge this record.
typedef struct loom_low_lower_abi_argument_t {
  // ABI path used for the source argument.
  loom_low_lower_abi_argument_kind_t kind;
  // Register type used by the low argument or imported low.resource result.
  // None indicates that the argument has no native ABI representation.
  loom_type_t abi_type;
  // Resource import kind used when |kind| is RESOURCE.
  loom_low_resource_import_kind_t resource_import_kind;
  // Dense target ABI resource index used when |kind| is RESOURCE.
  int64_t resource_index;
  union {
    // Selected body carrier for a direct argument requiring entry adaptation.
    // Source planning publishes this carrier. Entry setup reads the physical
    // argument from the mapped entry block and binds the adapted source value;
    // the ABI carrier never occupies the source value's binding.
    // None means that the ABI carrier is consumed directly or adapted per use.
    loom_type_t body_type;
    // Semantic source type recorded on low.resource. None defaults to the
    // source argument type.
    loom_type_t resource_source_type;
  };
  // Optional low.resource builder flags for resource-specific metadata.
  loom_low_resource_build_flags_t resource_build_flags;
  // Static byte extent for byte-addressable resources when the corresponding
  // builder flag is set.
  int64_t resource_extent;
  // Resource-level cache swizzle byte stride when the corresponding builder
  // flag is set.
  int64_t resource_cache_swizzle_stride;
} loom_low_lower_abi_argument_t;

// Queries a native direct argument or resource representation. The caller
// initializes kind to DIRECT, abi_type to none, and body_type to none. A
// resource mapping also supplies the resource fields; they are otherwise
// unused and uninitialized.
// Unsupported arguments leave abi_type none without emitting diagnostics;
// required boundary lowering owns that diagnostic. Allocation failures
// propagate normally.
typedef iree_status_t (*loom_low_lower_map_argument_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_function_op, uint16_t source_argument_index,
    loom_value_id_t source_argument_id,
    loom_low_lower_abi_argument_t* out_argument);

typedef struct loom_low_lower_map_argument_callback_t {
  // Optional callback invoked to map a source function argument to a direct low
  // argument or target ABI resource. Missing uses the native value query.
  loom_low_lower_map_argument_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_map_argument_callback_t;

typedef iree_status_t (*loom_low_lower_source_plan_observer_begin_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    void** out_observer_state);

typedef void (*loom_low_lower_source_plan_observer_observe_fn_t)(
    void* observer_state, loom_low_lower_context_t* context,
    const loom_op_t* source_op);

typedef iree_status_t (*loom_low_lower_source_plan_observer_end_fn_t)(
    void* observer_state, loom_low_lower_context_t* context);

// Observes the compiler-owned source-plan traversal without owning recursion.
// All callbacks are required. |begin| returns function-local state passed
// directly to every |observe| call and the final |end|. Per-op
// observation is infallible: implementations retain any terminal error in
// their state and return it from |end|.
typedef struct loom_low_lower_source_plan_observer_t {
  // Begins observation after the source value domain is available.
  loom_low_lower_source_plan_observer_begin_fn_t begin;
  // Observes one source operation in compiler-owned traversal order.
  loom_low_lower_source_plan_observer_observe_fn_t observe;
  // Ends observation before operation-plan selection begins.
  loom_low_lower_source_plan_observer_end_fn_t end;
  // Caller-owned immutable payload passed to |begin|.
  void* user_data;
} loom_low_lower_source_plan_observer_t;

// Observes an unsupported transfer with an otherwise eligible native rule.
typedef struct loom_low_lower_transfer_alignment_observer_t {
  // The access is borrowed for the call. |lane_count| may be a projection.
  void (*fn)(void* user_data, const loom_op_t* source_op,
             const loom_low_source_memory_access_plan_t* access,
             uint32_t lane_count, uint16_t required_alignment);
  // Caller-owned state receiving rejected transfer facts.
  void* user_data;
} loom_low_lower_transfer_alignment_observer_t;

typedef uint64_t (*loom_low_lower_source_memory_root_byte_offset_fn_t)(
    void* user_data, const loom_low_lower_context_t* context,
    const loom_low_source_memory_access_plan_t* source_memory_access);

typedef struct loom_low_lower_source_memory_root_byte_offset_callback_t {
  // Optional target physical-layout query applied to canonical source-memory
  // plans before generated rule matching. The callback must answer from
  // retained indexed state and must not traverse source IR. An absent callback
  // contributes a zero root offset.
  loom_low_lower_source_memory_root_byte_offset_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_source_memory_root_byte_offset_callback_t;

typedef iree_status_t (*loom_low_lower_emit_preamble_fn_t)(
    void* user_data, loom_low_lower_context_t* context);

typedef struct loom_low_lower_emit_preamble_callback_t {
  // Optional callback invoked after the low function and entry block are
  // created, before ABI resources and source body packets are emitted.
  loom_low_lower_emit_preamble_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_emit_preamble_callback_t;

typedef iree_status_t (*loom_low_lower_entry_setup_fn_t)(
    void* user_data, loom_low_lower_context_t* context);

typedef struct loom_low_lower_entry_setup_t {
  // Optional planning callback after operation selection, storage demand, and
  // ABI planning. It consumes retained plans to validate entry resources and
  // retain setup decisions before any Low construction. Source rejection
  // emits diagnostics; status carries infrastructure failures only.
  loom_low_lower_entry_setup_fn_t plan;
  // Optional executor after ABI live-ins and resources are emitted, before
  // source body packets. It consumes validated decisions without inspecting
  // source facts or introducing new authored-input rejection.
  loom_low_lower_entry_setup_fn_t emit;
  // Caller-owned payload passed to both callbacks.
  void* user_data;
} loom_low_lower_entry_setup_t;

typedef iree_status_t (*loom_low_lower_prepare_branch_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_terminator, iree_arena_allocator_t* analysis_arena);

typedef struct loom_low_lower_prepare_branch_callback_t {
  // Optional callback invoked after source selection and before Low creation.
  // Targets use the shared control plan to retain structural branch expansion
  // and interpose planned destination blocks without mutating IR. The analysis
  // arena is reset immediately after each callback and must not back retained
  // plans, target state, or emitted IR.
  loom_low_lower_prepare_branch_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_prepare_branch_callback_t;

typedef iree_status_t (*loom_low_lower_prepare_control_operand_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_terminator, loom_value_id_t source_value_id,
    loom_type_t actual_low_type, loom_type_t required_low_type,
    const void** out_plan);

typedef iree_status_t (*loom_low_lower_emit_control_operand_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_terminator, loom_value_id_t source_value_id,
    loom_value_id_t low_value_id, loom_type_t required_low_type,
    const void* plan, loom_value_id_t* out_low_value_id);

typedef struct loom_low_lower_control_operand_t {
  // Admits a conversion across a call argument or native result boundary.
  // Consumes retained facts without inspecting IR; missing requires equality.
  // Caller and callee carriers are selected independently. Branch and return
  // receivers already own their join proof and go directly to preparation.
  bool (*accepts)(const loom_fact_context_t* fact_context,
                  loom_type_t source_type, loom_value_facts_t source_facts,
                  loom_type_t actual_type, loom_type_t required_type);
  // Prepares a branch, call, or callable-exit operand, or a native call result,
  // whose producer carrier differs from its receiving storage. Source facts
  // are available here; rejection emits diagnostics before Low construction.
  // Both carrier types are explicit: the producer of a native result is its
  // declared return signature, not the selected source-value binding. Retained
  // data belongs to the function arena or immutable target storage. NULL is a
  // valid recipe for a conversion determined entirely by the selected types.
  loom_low_lower_prepare_control_operand_fn_t prepare;
  // Emits the prepared conversion without consulting source analysis or
  // changing the source value's canonical mapping. The supplied Low value is
  // authoritative; a native result has no source binding until converted.
  // Only infrastructure failures remain possible. Preparation and emission are
  // paired; admission requires both and is optional for targets without
  // authored conversions.
  loom_low_lower_emit_control_operand_fn_t emit;
  // Caller-owned payload passed to both callbacks.
  void* user_data;
} loom_low_lower_control_operand_t;

typedef iree_status_t (*loom_low_lower_materialize_structural_operand_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, iree_host_size_t operand_index,
    loom_value_id_t source_value_id, loom_value_id_t low_value_id,
    loom_type_t required_low_type, loom_value_id_t* out_low_value_id);

typedef struct loom_low_lower_materialize_structural_operand_callback_t {
  // Optional callback invoked for low structural op operands after source value
  // lookup and prepared carrier conversion. Targets enforce storage contracts
  // such as defined register parts using only the emitted Low operands.
  loom_low_lower_materialize_structural_operand_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_materialize_structural_operand_callback_t;

typedef iree_status_t (*loom_low_lower_materialize_descriptor_operands_fn_t)(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t* low_operands, iree_host_size_t operand_count);

typedef iree_status_t (*loom_low_lower_emit_cond_branch_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_value_id_t low_condition,
    loom_block_t* low_true_dest, loom_block_t* low_false_dest);

typedef struct loom_low_lower_emit_cond_branch_callback_t {
  // Optional callback invoked to emit a target-specific conditional branch.
  // Targets that provide this callback own all conditional branch emission for
  // the policy, including falling back to low.cond_br for native condition-code
  // values when appropriate.
  loom_low_lower_emit_cond_branch_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_emit_cond_branch_callback_t;

typedef enum loom_low_lower_abi_layout_kind_e {
  // Low function boundary layout on low.func.def/decl.
  LOOM_LOW_LOWER_ABI_LAYOUT_KIND_FUNC = 0,
  // Low kernel entry layout on low.kernel.def.
  LOOM_LOW_LOWER_ABI_LAYOUT_KIND_KERNEL = 1,
} loom_low_lower_abi_layout_kind_t;

typedef iree_status_t (*loom_low_lower_map_abi_layout_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    loom_low_lower_abi_layout_kind_t layout_kind, const loom_type_t* arg_types,
    iree_host_size_t arg_count, const loom_type_t* result_types,
    iree_host_size_t result_count, iree_arena_allocator_t* scratch_arena,
    loom_named_attr_slice_t* out_abi_layout);

typedef struct loom_low_lower_map_abi_layout_callback_t {
  // Optional callback invoked once during boundary planning, after signature
  // carriers are final and before creating Low IR. The callback returns ABI
  // layout facts in scratch_arena or module storage. The shared boundary
  // planner canonicalizes the result into module storage before releasing
  // scratch. A source rejection emits a lowering diagnostic and returns OK.
  // Status is reserved for infrastructure failures such as allocation or
  // diagnostic IO.
  loom_low_lower_map_abi_layout_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_map_abi_layout_callback_t;

// Target-owned physical signature selected for one verified source signature.
// All retained arrays belong to the callback's |result_arena|. Logical source
// values remain flat inside source-to-Low; these carriers describe only the
// external callable edge.
typedef struct loom_low_lower_source_signature_target_plan_t {
  // Physical argument carriers in emitted Low signature order.
  const loom_type_t* argument_types;
  // Number of physical argument carriers.
  uint16_t argument_count;
  // Physical result carriers in emitted Low signature order.
  const loom_type_t* result_types;
  // Number of physical result carriers.
  uint16_t result_count;
  // Physical result-to-argument ties, when required by the target ABI.
  const loom_tied_result_t* tied_results;
  // Number of physical result ties.
  uint16_t tied_result_count;
  // Exact target-owned Low function ABI layout for the physical signature.
  // A nonempty layout replaces the generic map_abi_layout result so that
  // whole-callable decisions such as aggregate register rollback and stack
  // placement survive without downstream reclassification. Entries may live
  // in the planning arena; the common planner canonicalizes them into module
  // storage before retaining the plan.
  loom_named_attr_slice_t abi_layout;
  // Immutable target state consumed only by the retained emitter.
  const void* target_data;
} loom_low_lower_source_signature_target_plan_t;

typedef iree_status_t (*loom_low_lower_plan_source_signature_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    const loom_c_abi_signature_layout_t* layout,
    const loom_type_t* logical_argument_types, uint16_t logical_argument_count,
    const loom_type_t* logical_result_types, uint16_t logical_result_count,
    iree_arena_allocator_t* scratch_arena, iree_arena_allocator_t* result_arena,
    loom_low_lower_source_signature_target_plan_t* out_plan);

typedef enum loom_low_lower_source_signature_emission_phase_e {
  // Unpacks physical function entry arguments into logical source values.
  LOOM_LOW_LOWER_SOURCE_SIGNATURE_EMISSION_DEFINITION_ENTRY = 0,
  // Packs one logical function exit into physical Low return values.
  LOOM_LOW_LOWER_SOURCE_SIGNATURE_EMISSION_DEFINITION_EXIT = 1,
  // Packs logical invocation operands into physical Low call operands.
  LOOM_LOW_LOWER_SOURCE_SIGNATURE_EMISSION_CALL_ARGUMENTS = 2,
  // Unpacks physical Low call results into logical invocation results.
  LOOM_LOW_LOWER_SOURCE_SIGNATURE_EMISSION_CALL_RESULTS = 3,
} loom_low_lower_source_signature_emission_phase_t;

typedef iree_status_t (*loom_low_lower_emit_source_signature_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    loom_low_lower_source_signature_emission_phase_t phase,
    const loom_op_t* source_op, const void* target_plan,
    const loom_value_id_t* input_values, uint16_t input_count,
    loom_value_id_t* output_values, uint16_t output_count,
    iree_arena_allocator_t* state_arena, void** inout_state);

typedef struct loom_low_lower_source_signature_callback_t {
  // Classifies one complete verified source signature. This runs once per
  // selected symbol before declarations, definitions, or calls are emitted.
  // Temporary classification state belongs to |scratch_arena|. Every pointer
  // retained in |out_plan| belongs to |result_arena| or immutable storage.
  loom_low_lower_plan_source_signature_fn_t plan;
  // Emits explicit Low pack/unpack operations from the retained target plan.
  // Definition entry may retain per-function state in |state_arena| for every
  // exit. Call argument state lives through the immediately following result
  // projection. The callback must fill every output value.
  loom_low_lower_emit_source_signature_fn_t emit;
  // Caller-owned payload passed to both callbacks.
  void* user_data;
} loom_low_lower_source_signature_callback_t;

typedef uint64_t loom_low_lower_plan_id_t;

#define LOOM_LOW_LOWER_PLAN_ID_NONE UINT64_MAX

typedef struct loom_low_lower_plan_t {
  // Target-owned dense plan id selected during planning.
  loom_low_lower_plan_id_t id;
  // Arena-owned target plan data selected during planning and consumed by
  // emission during the same lowering run. Core lowering never interprets it.
  const void* target_data;
  // Source memory semantics preserved by the selected emission. Memory plans
  // copy these flags onto every physical access; ordinary plans leave them
  // zero.
  loom_memory_access_flags_t access_flags;
} loom_low_lower_plan_t;

// Returns a selected lowering plan. |target_data| points at immutable
// target-owned storage allocated from the current lowering arena, or NULL when
// |id| fully describes the plan.
static inline loom_low_lower_plan_t loom_low_lower_plan_make(
    loom_low_lower_plan_id_t id, const void* target_data) {
  return (loom_low_lower_plan_t){
      /*.id=*/id,
      /*.target_data=*/target_data,
      /*.access_flags=*/0,
  };
}

static inline loom_low_lower_plan_t loom_low_lower_plan_empty(void) {
  return loom_low_lower_plan_make(LOOM_LOW_LOWER_PLAN_ID_NONE, NULL);
}

static inline bool loom_low_lower_plan_is_empty(loom_low_lower_plan_t plan) {
  return plan.id == LOOM_LOW_LOWER_PLAN_ID_NONE;
}

typedef iree_status_t (*loom_low_lower_descriptor_matrix_options_fn_t)(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_target_contract_descriptor_matrix_rule_t* rule,
    loom_contract_vector_mma_options_t* out_options);

typedef iree_status_t (*loom_low_lower_descriptor_matrix_query_fn_t)(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_target_contract_descriptor_matrix_rule_t* rule,
    const loom_op_t* source_op, const loom_contract_request_t* request,
    loom_target_contract_query_result_t* out_result);

typedef iree_status_t (*loom_low_lower_descriptor_matrix_attrs_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    const loom_target_contract_descriptor_matrix_rule_t* rule,
    const loom_contract_request_t* request,
    const loom_low_descriptor_t* descriptor,
    loom_named_attr_slice_t* out_attrs);

typedef iree_status_t (
    *loom_low_lower_descriptor_matrix_materialize_operand_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, const loom_low_operand_t* descriptor_operand,
    loom_value_id_t source_value, loom_value_id_t low_value,
    loom_value_id_t* out_low_value);

typedef struct loom_low_lower_descriptor_matrix_t {
  // Supplies target-specific options for shared source-to-matrix adapters.
  loom_low_lower_descriptor_matrix_options_fn_t options;
  // Projects a generic matrix contract request to a target descriptor.
  loom_low_lower_descriptor_matrix_query_fn_t query;
  // Materializes target-owned immediate attributes for the selected descriptor.
  loom_low_lower_descriptor_matrix_attrs_fn_t attrs;
  // Adapts a source value's emitted carrier to the selected physical operand
  // while its source identity and descriptor alternatives are both available.
  // Planning has already established legality. This runs before destructive
  // operand copies and group-level descriptor materialization.
  loom_low_lower_descriptor_matrix_materialize_operand_fn_t materialize_operand;
  // Caller-owned payload passed to descriptor-matrix callbacks.
  void* user_data;
} loom_low_lower_descriptor_matrix_t;

// Constructs the common matrix-contract rejection diagnostic used by target
// descriptor-matrix callbacks. Target callbacks supply the narrow constraint
// that rejected the request and retain source/target rejection bitsets for
// compile-report consumers.
iree_status_t loom_low_lower_descriptor_matrix_reject(
    const loom_target_contract_query_environment_t* environment,
    const loom_target_contract_descriptor_matrix_rule_t* rule,
    const loom_op_t* source_op, iree_string_view_t constraint,
    loom_contract_rejection_bits_t source_rejection_bits,
    uint32_t target_rejection_bits, uint64_t missing_feature_bits,
    loom_target_contract_query_result_t* out_result);

typedef struct loom_low_lower_selected_plan_view_t {
  // Source op this selected plan lowers.
  const loom_op_t* source_op;
  // Target callback or descriptor-matrix plan selected during planning.
  // All other selections return an empty plan; their payloads belong to core
  // lowering and cannot be interpreted as target plan IDs or data.
  loom_low_lower_plan_t plan;
  // Static emission steps in the selected table rule, or zero for other
  // selections. One step may materialize additional operands during emission.
  uint16_t rule_emit_count;
  // True when demand removed the op or another selection claimed it.
  bool elided;
} loom_low_lower_selected_plan_view_t;

typedef uint8_t loom_low_lower_report_selection_kind_t;
enum loom_low_lower_report_selection_kind_e {
  // No source-low selection was recorded.
  LOOM_LOW_LOWER_REPORT_SELECTION_NONE = 0,
  // Selection came from a table-driven lowering rule.
  LOOM_LOW_LOWER_REPORT_SELECTION_RULE = 1,
  // Selection came from a target-owned callback plan.
  LOOM_LOW_LOWER_REPORT_SELECTION_PLAN = 2,
};

// One source-to-target-low selection row captured for production diagnostics.
typedef struct loom_low_lower_report_row_t {
  // Source function symbol containing the lowered source operation.
  iree_string_view_t function_name;
  // Source operation mnemonic lowered by this row.
  iree_string_view_t source_op_name;
  // Numeric source operation kind lowered by this row.
  loom_op_kind_t source_op_kind;
  // Selection mechanism used for this source operation.
  loom_low_lower_report_selection_kind_t selection_kind;
  // Source scalar type for |native_transition_facts| when present.
  loom_scalar_type_t native_transition_source_type;
  // Destination scalar type for |native_transition_facts| when present.
  loom_scalar_type_t native_transition_destination_type;
  // Policy rule-set ordinal for table-driven rules, or UINT16_MAX otherwise.
  uint16_t rule_set_index;
  // Rule-table ordinal inside |rule_set_index|, or UINT16_MAX otherwise.
  uint16_t rule_index;
  // Target-owned plan id for callback selections, or PLAN_ID_NONE otherwise.
  loom_low_lower_plan_id_t plan_id;
  // Stable target-owned key identifying the selected plan variant, if any.
  iree_string_view_t plan_key;
  // Generated native contraction placement selected for this source op.
  const loom_native_contraction_facts_t* native_contraction_facts;
  // Generated native source-owner movement selected for this source op.
  const loom_native_transition_facts_t* native_transition_facts;
  // Alignment-limited scalar memory plan, or NULL. Owned by the report.
  const loom_low_transfer_site_t* transfer;
  // First low descriptor key emitted by this source op, if any.
  iree_string_view_t descriptor_key;
  // First low descriptor semantic tag emitted by this source op, if any.
  iree_string_view_t descriptor_semantic_tag;
  // Number of low operations emitted for this source operation.
  uint32_t emitted_low_op_count;
  // Explicit locality request and the effect of this selection.
  loom_cache_policy_resolution_t cache_policy;
  // Exact source execution count plus one, or zero when unknown.
  uint64_t execution_count_plus_one;
} loom_low_lower_report_row_t;

// Source execution count evidence is not statically known.
#define LOOM_LOW_LOWER_REPORT_EXECUTION_COUNT_PLUS_ONE_UNKNOWN 0u

// Source memory packet execution count evidence is not statically known.
#define LOOM_LOW_LOWER_MEMORY_REPORT_EXECUTION_COUNT_PLUS_ONE_UNKNOWN \
  LOOM_LOW_LOWER_REPORT_EXECUTION_COUNT_PLUS_ONE_UNKNOWN

// Maximum target bank-service phases retained in a source-memory report row.
#define LOOM_LOW_LOWER_MEMORY_BANK_SERVICE_PHASE_CAPACITY 8

// Target-owned bank-service evidence for one emitted source memory packet.
typedef struct loom_low_lower_memory_bank_service_report_t {
  // Evidence: "exact", "unknown", "unmodeled", or empty when not applicable.
  iree_string_view_t proof;
  // Exact result class: "conflict-free", "conflicted", or empty when unknown.
  iree_string_view_t classification;
  // Stable target packet-service model key, empty when unmodeled.
  iree_string_view_t model_key;
  // Immutable source revision defining the selected model.
  iree_string_view_t model_revision;
  // Provenance strength of the selected model.
  iree_string_view_t model_evidence;
  // Treatment of requests to identical bank-word addresses.
  iree_string_view_t request_policy;
  // Proof used to derive per-lane packet base addresses.
  iree_string_view_t lane_address_proof;
  // Proof used to derive the active lane set.
  iree_string_view_t active_lane_proof;
  // Proof covering unknown common LDS base translations.
  iree_string_view_t base_residue_proof;
  // Stable reason key when |proof| is "unknown" or "unmodeled".
  iree_string_view_t unknown_reason;
  // Selected execution wave size, including when no model is available.
  uint8_t wave_size;
  // Number of independently serviced LDS banks.
  uint8_t bank_count;
  // Byte width of one LDS bank word.
  uint8_t bank_word_byte_count;
  // Number of bytes accessed by each active lane.
  uint8_t packet_byte_count;
  // Number of populated phase entries.
  uint8_t phase_count;
  // Number of active model lanes in each service phase.
  uint8_t phase_lane_counts[LOOM_LOW_LOWER_MEMORY_BANK_SERVICE_PHASE_CAPACITY];
  // Number of common byte-base residues covered by the result.
  uint16_t base_residue_count;
  // Required bank service rounds for each model phase.
  uint16_t
      phase_required_rounds[LOOM_LOW_LOWER_MEMORY_BANK_SERVICE_PHASE_CAPACITY];
  // Sum of |phase_required_rounds|.
  uint16_t required_rounds;
  // One round for each phase containing at least one active lane.
  uint16_t uncontended_rounds;
  // Difference between |required_rounds| and |uncontended_rounds|.
  uint16_t extra_rounds;
  // Maximum requests assigned to one bank in one phase.
  uint16_t maximum_request_multiplicity;
} loom_low_lower_memory_bank_service_report_t;

// Maximum lossless subgroup lane-address terms retained in a memory report.
#define LOOM_LOW_LOWER_MEMORY_SUBGROUP_ACCESS_TERM_CAPACITY 4

// One term in an exact subgroup lane-address function.
typedef struct loom_low_lower_memory_subgroup_access_term_t {
  // Power-of-two divisor applied to the subgroup lane ID.
  uint16_t divisor;
  // Optional power-of-two modulus applied after division; zero omits it.
  uint16_t modulus;
  // Byte stride multiplied by the resulting lane digit.
  uint32_t byte_stride;
} loom_low_lower_memory_subgroup_access_term_t;

// Target-owned subgroup address geometry for one emitted memory packet.
typedef struct loom_low_lower_memory_subgroup_access_report_t {
  // Exactness of the complete active-subgroup geometry: "exact" or "unknown".
  iree_string_view_t proof;
  // Proof used to derive the per-lane relative byte addresses.
  iree_string_view_t lane_address_proof;
  // Proof used to derive the active lane set.
  iree_string_view_t active_lane_proof;
  // Address-function form: "uniform", "linear", "digit-terms", or
  // "runtime-axis-terms" when exact byte coefficients are unavailable.
  iree_string_view_t lane_mapping;
  // Exact byte-interval coverage: "dense", "gapped", or empty when unknown.
  iree_string_view_t interval_coverage;
  // Stable reason key when |proof| is "unknown".
  iree_string_view_t unknown_reason;
  // Number of lanes in the modeled subgroup.
  uint8_t subgroup_size;
  // Proven number of participating lanes, or zero when participation is
  // unknown.
  uint8_t active_lane_count;
  // Number of populated lane-address terms with compile-time byte strides.
  uint8_t lane_term_count;
  // Relative address terms with compile-time byte strides, in array order.
  // A runtime-axis mapping may have additional terms not represented here.
  loom_low_lower_memory_subgroup_access_term_t
      lane_terms[LOOM_LOW_LOWER_MEMORY_SUBGROUP_ACCESS_TERM_CAPACITY];
  // Selected target packet byte width issued by each active lane.
  uint32_t per_lane_packet_byte_count;
  // Constant byte stride between adjacent lanes, or zero when non-linear.
  uint32_t linear_lane_byte_stride;
  // Sum of per-lane packet byte widths, including overlapping requests.
  uint64_t subgroup_requested_byte_count;
  // Unique bytes covered by the union of all active-lane packet intervals.
  uint64_t subgroup_unique_byte_count;
  // Byte span from the minimum request begin to the maximum request end.
  uint64_t subgroup_span_byte_count;
  // Maximum absolute byte delta between adjacent subgroup lane addresses.
  uint64_t maximum_adjacent_lane_delta_bytes;
  // Maximum uncovered byte gap between sorted request intervals.
  uint64_t maximum_uncovered_byte_gap_bytes;
  // Number of distinct active-lane packet start addresses.
  uint16_t distinct_lane_address_count;
  // Number of disjoint byte regions covered by active-lane packets.
  uint16_t contiguous_region_count;
} loom_low_lower_memory_subgroup_access_report_t;

// One emitted source-memory packet row captured for production diagnostics.
typedef struct loom_low_lower_memory_report_row_t {
  // Source function symbol containing the lowered source operation.
  iree_string_view_t function_name;
  // Source operation mnemonic that emitted this memory packet.
  iree_string_view_t source_op_name;
  // Numeric source operation kind that emitted this memory packet.
  loom_op_kind_t source_op_kind;
  // Named source memory root selected by value facts, if available.
  iree_string_view_t source_root_name;
  // Source function entry argument index for the memory root, or UINT16_MAX.
  uint16_t source_root_argument_index;
  // Target-independent memory-space key selected by the target.
  iree_string_view_t memory_space;
  // Source memory operation kind selected by the target.
  iree_string_view_t operation_kind;
  // Stable target packet key selected for this emitted low operation.
  iree_string_view_t packet_key;
  // Stable target-owned strategy key selected for this memory packet, if any.
  iree_string_view_t strategy_key;
  // Stable target address-form key selected for this emitted low operation.
  iree_string_view_t address_form;
  // Stable target dynamic-term operand key for the source address.
  iree_string_view_t dynamic_term_kind;
  // Stable target-owned reason key for address-form selection or fallback.
  iree_string_view_t fallback_reason;
  // Static source byte offset before target packet splitting.
  int64_t static_offset_bytes;
  // Byte count of one addressed source element.
  uint32_t element_byte_count;
  // Number of source vector lanes moved by this packet.
  uint32_t vector_lane_count;
  // Byte count read by the emitted target packet effect.
  uint32_t issued_read_byte_count;
  // Byte count written by the emitted target packet effect.
  uint32_t issued_write_byte_count;
  // Number of read effects without a known byte-aligned target width.
  uint16_t issued_read_unknown_width_count;
  // Number of write effects without a known byte-aligned target width.
  uint16_t issued_write_unknown_width_count;
  // Byte stride between adjacent dynamic workitem terms, or zero when unknown.
  uint32_t dynamic_stride_bytes;
  // Byte stride between adjacent source vector lanes.
  uint32_t vector_lane_stride_bytes;
  // Logical storage element format recovered from source encoding facts.
  iree_string_view_t storage_element_format;
  // Primary scale format recovered from source encoding facts.
  iree_string_view_t storage_scale_format;
  // Secondary scale format recovered from source encoding facts.
  iree_string_view_t storage_secondary_scale_format;
  // Physical payload packing recovered from source encoding facts.
  iree_string_view_t storage_payload_packing;
  // Scale topology recovered from source encoding facts.
  iree_string_view_t storage_scale_topology;
  // Affine payload interpretation recovered from source encoding facts.
  iree_string_view_t storage_affine_policy;
  // Rounding or finite-policy contract recovered from source encoding facts.
  iree_string_view_t storage_rounding_policy;
  // Codebook ownership contract recovered from source encoding facts.
  iree_string_view_t storage_codebook_policy;
  // Sparse metadata contract recovered from source encoding facts.
  iree_string_view_t storage_sparsity_policy;
  // Target-owned bank-service evidence for this packet.
  loom_low_lower_memory_bank_service_report_t bank_service;
  // Target-owned subgroup address geometry for this packet.
  loom_low_lower_memory_subgroup_access_report_t subgroup_access;
  // Conservative source byte interval evidence for this memory packet.
  loom_low_byte_interval_t source_interval;
  // Exact source execution count plus one, or zero when unknown.
  uint64_t execution_count_plus_one;
} loom_low_lower_memory_report_row_t;

// Linked storage block for homogeneous source-to-low report rows.
typedef struct loom_low_lower_report_row_vec_t {
  // Next row block in allocation order, or NULL for the final block.
  struct loom_low_lower_report_row_vec_t* next;
  // Number of rows populated in this block.
  iree_host_size_t count;
  // Maximum number of rows that fit in this block.
  iree_host_size_t capacity;
} loom_low_lower_report_row_vec_t;

// Owned linked list of source-to-low report rows.
typedef struct loom_low_lower_report_row_list_t {
  // First row storage block, or NULL when empty.
  loom_low_lower_report_row_vec_t* head;
  // Last row storage block, or NULL when empty.
  loom_low_lower_report_row_vec_t* tail;
  // Total number of rows stored across all blocks.
  iree_host_size_t count;
} loom_low_lower_report_row_list_t;

// Returns mutable row storage for |vec|.
static inline loom_low_lower_report_row_t* loom_low_lower_report_row_vec_rows(
    loom_low_lower_report_row_vec_t* vec) {
  return (loom_low_lower_report_row_t*)(vec + 1);
}

// Returns immutable row storage for |vec|.
static inline const loom_low_lower_report_row_t*
loom_low_lower_report_row_vec_const_rows(
    const loom_low_lower_report_row_vec_t* vec) {
  return (const loom_low_lower_report_row_t*)(vec + 1);
}

// Returns immutable source-memory row storage for |vec|.
static inline const loom_low_lower_memory_report_row_t*
loom_low_lower_memory_report_row_vec_const_rows(
    const loom_low_lower_report_row_vec_t* vec) {
  return (const loom_low_lower_memory_report_row_t*)(vec + 1);
}

typedef iree_status_t (*loom_low_lower_select_op_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_low_lower_plan_t* out_plan);

typedef struct loom_low_lower_select_op_callback_t {
  // Callback invoked during planning to select the exact lowering plan for
  // one non-structural source op. Missing or unsupported plans must return
  // loom_low_lower_plan_empty().
  loom_low_lower_select_op_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_select_op_callback_t;

typedef iree_status_t (*loom_low_lower_finalize_plan_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_low_lower_plan_t plan);

typedef struct loom_low_lower_finalize_plan_callback_t {
  // Completes operand-dependent decisions for one selected, live target plan.
  // The shared planner calls this in definition order before Low creation;
  // source bindings contain actual producer carriers, and facts remain live.
  // The callback consumes its retained plan without traversing source IR.
  // It may request pure realizations of already-demanded source operands;
  // the shared owner freezes their emission schedule after finalization.
  loom_low_lower_finalize_plan_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_finalize_plan_callback_t;

typedef iree_status_t (*loom_low_lower_emit_op_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_low_lower_plan_t plan);

typedef struct loom_low_lower_emit_op_callback_t {
  // Callback invoked during emission to execute a plan selected during
  // planning for one non-structural source op.
  loom_low_lower_emit_op_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_emit_op_callback_t;

typedef void (*loom_low_lower_mark_plan_storage_demands_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_low_lower_plan_t plan);

typedef struct loom_low_lower_mark_plan_storage_demands_callback_t {
  // Optional callback invoked during demand analysis for one target-owned
  // callback plan. Targets must mark every source SSA value that emission may
  // look up through the low value map.
  loom_low_lower_mark_plan_storage_demands_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_mark_plan_storage_demands_callback_t;

typedef struct loom_low_lower_plan_report_t {
  // Stable target-owned key identifying the selected plan variant, if any.
  iree_string_view_t plan_key;
  // Generated native contraction placement selected with the plan.
  const loom_native_contraction_facts_t* native_contraction_facts;
  // Generated native source-owner movement selected with the plan.
  const loom_native_transition_facts_t* native_transition_facts;
  // Source scalar type for |native_transition_facts| when present.
  loom_scalar_type_t native_transition_source_type;
  // Destination scalar type for |native_transition_facts| when present.
  loom_scalar_type_t native_transition_destination_type;
  // Explicit locality request and the effect of this selection.
  loom_cache_policy_resolution_t cache_policy;
  // Smallest naturally aligned vector packet bypassed by |scalar_transfer|.
  uint16_t minimum_vector_bytes;
  // Dense transfer implemented with scalar accesses. Borrowed during prepare.
  const loom_low_source_memory_access_plan_t* scalar_transfer;
} loom_low_lower_plan_report_t;

typedef iree_status_t (*loom_low_lower_describe_plan_fn_t)(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_low_lower_plan_t plan, bool is_elided,
    uint64_t execution_count_plus_one,
    loom_low_lower_plan_report_t* out_report);

typedef struct loom_low_lower_describe_plan_callback_t {
  // Optional callback projecting one finalized target plan into compile reports
  // before emission. Execution frequency is shared with the selection row;
  // detail rows may be allocated through the context. Elided plans retain
  // selection descriptions but issue no memory accesses. Returned
  // description fields must refer to registry-owned data, not analysis scratch.
  loom_low_lower_describe_plan_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_describe_plan_callback_t;

typedef iree_status_t (*loom_low_lower_finalize_module_fn_t)(
    void* user_data, loom_module_t* module,
    loom_low_lower_module_state_t* module_state,
    iree_arena_allocator_t* scratch_arena);

typedef struct loom_low_lower_finalize_module_callback_t {
  // Optional callback invoked once after a source-to-low module pass has
  // lowered all selected functions for this policy. Targets use this to
  // materialize module-level side products derived from committed state.
  loom_low_lower_finalize_module_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_finalize_module_callback_t;

// Immutable rule selection tables. The index and rule-set order are generated
// together: ordinary bindings name ordinals in this exact rule-set list;
// metadata-only bindings have no ordinary rule pool.
typedef struct loom_low_lower_contract_t {
  // Direct source-op lookup, or NULL for callback-only policies.
  const loom_target_contract_index_t* index;
  // Rule pools in selection order. Overlapping rules retain first-match
  // precedence; failed diagnostics use the most-specific rejected candidate.
  loom_low_lower_rule_set_list_t rule_sets;
} loom_low_lower_contract_t;

// Target-owned contract query routed over a contiguous source op-kind range.
// A zero op-kind count accepts every source operation.
typedef struct loom_low_lower_op_contract_query_t {
  // Callback invoked to query one accepted source operation.
  loom_target_contract_query_op_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
  // First operation kind accepted when |op_kind_count| is nonzero.
  loom_op_kind_t first_op_kind;
  // Number of contiguous operation kinds accepted from |first_op_kind|.
  uint16_t op_kind_count;
  // First accepted operation kind that may produce a terminal rejection.
  loom_op_kind_t first_terminal_rejection_op_kind;
  // Number of contiguous terminal-capable kinds from
  // |first_terminal_rejection_op_kind|.
  // Zero means that this query never produces terminal rejections.
  uint16_t terminal_rejection_op_kind_count;
} loom_low_lower_op_contract_query_t;

// Returns true when |query| accepts |op_kind|.
static inline bool loom_low_lower_op_contract_query_accepts(
    const loom_low_lower_op_contract_query_t* query, loom_op_kind_t op_kind) {
  return query->op_kind_count == 0 ||
         (uint16_t)(op_kind - query->first_op_kind) < query->op_kind_count;
}

// Returns true when querying |op_kind| may produce a terminal rejection.
static inline bool
loom_low_lower_op_contract_query_may_return_terminal_rejection(
    const loom_low_lower_op_contract_query_t* query, loom_op_kind_t op_kind) {
  return query->terminal_rejection_op_kind_count != 0 &&
         (uint16_t)(op_kind - query->first_terminal_rejection_op_kind) <
             query->terminal_rejection_op_kind_count;
}

typedef struct loom_low_lower_policy_t {
  // Stable policy name used in diagnostics and status messages.
  iree_string_view_t name;
  // Catalog resolving compact diagnostic refs carried by this policy's
  // generated rules and contract fragments.
  const loom_error_catalog_t* error_catalog;
  // Optional target representation widths consumed by shared vector
  // legalization before source-to-Low lowering.
  const loom_target_vector_packet_policy_t* vector_packet_policy;
  // Optional packet and scalar-word representation contract for shared
  // packed-bitstream legalization.
  const loom_target_bitstream_policy_t* bitstream_policy;
  // Preferred exact memory transfers for shared bulk-buffer decomposition.
  loom_target_bulk_memory_policy_t bulk_memory_policy;
  // Predicate scratch carrier selection, or NULL for byte storage.
  loom_target_predicate_storage_type_fn_t predicate_storage_type;
  // Source allocation spaces backed by bounded structural function storage.
  // Empty leaves allocation selection to ordinary rules or target callbacks.
  loom_low_lower_function_storage_config_t function_storage;
  // Maps source semantic types to target-low register types.
  loom_low_lower_map_type_callback_t map_type;
  // Optionally reports source types accepted by target-low legality because
  // |map_type| can map them to target-low values.
  loom_target_low_legality_type_supported_callback_t source_type_supported;
  // Optionally reports the complete source-vector carrier domain accepted by
  // |map_type| or |map_value|. Target legalizers use it to prevent fallback
  // from expanding unmappable aggregates, and final target-low legality uses it
  // to report carrier failures.
  loom_target_vector_carrier_supported_callback_t
      source_vector_carrier_supported;
  // Optionally reports the source-vector carrier domain accepted at function
  // ABI boundaries. Missing uses |source_vector_carrier_supported|. Targets
  // may admit transient aggregate shapes that legalization must eliminate
  // while retaining a narrower callable ABI.
  loom_target_vector_carrier_supported_callback_t
      source_function_vector_carrier_supported;
  // Optionally maps concrete source SSA values to target-low register types
  // when type alone does not determine the target register class.
  loom_low_lower_map_value_callback_t map_value;
  // Optionally maps concrete source SSA values to descriptor register metadata
  // for read-only target contract queries without constructing register types.
  // Missing mappings use the native value/type mapper.
  loom_low_lower_map_contract_value_callback_t map_contract_value;
  // Optionally maps source function arguments to non-direct ABI imports.
  loom_low_lower_map_argument_callback_t map_argument;
  // Joins unequal native return carriers for one semantic result type. The
  // operation is associative and commutative, and the selected carrier must
  // losslessly accept either input through structural operand materialization.
  // Inputs are register types in the selected representation contract,
  // including authored Low receivers; none means no supported lossless common
  // carrier. Missing requires exact equality. This query consumes types only
  // and must not inspect source IR or alter producer representations. Targets
  // retaining direct calls must use the same result convention at definitions
  // and calls.
  loom_type_t (*join_result_type)(loom_type_t source_type, loom_type_t lhs,
                                  loom_type_t rhs);
  // Refines a native call result's per-execution distribution from its logical
  // type and the callee's declared register carrier. Returns distribution
  // flags only, without inspecting IR. Missing admits different values in
  // different invocations. The shared fact owner accounts for subgroup size
  // and observations after divergent iterations.
  loom_value_fact_flags_t (*native_result_distribution)(
      loom_type_t source_type, loom_type_t native_type);
  // Optionally emits target live-ins or other structural preamble packets.
  loom_low_lower_emit_preamble_callback_t emit_preamble;
  // Target entry resources planned before Low construction and emitted after
  // ABI imports.
  loom_low_lower_entry_setup_t entry_setup;
  // Optionally materializes target-owned low boundary attrs/layout from the
  // source function signature and mapped low signature.
  loom_low_lower_map_abi_layout_callback_t map_abi_layout;
  // Optional whole-callable C source signature projection. Targets classify the
  // verified object signature once and emit only retained explicit recipes.
  loom_low_lower_source_signature_callback_t source_signature;
  // Optionally plans target-specific branch expansion before Low creation.
  loom_low_lower_prepare_branch_callback_t prepare_branch;
  // Prepares and emits branch/return conversions to the receiving signature.
  loom_low_lower_control_operand_t control_operand;
  // Optionally materializes the target storage contract of structural operands
  // after their carrier matches the receiving signature.
  loom_low_lower_materialize_structural_operand_callback_t
      materialize_structural_operand;
  // Optionally materializes relationships across a complete descriptor
  // operand group after copies, lane projection, and operand permutation when
  // an emit row explicitly selects target materialization. Replacements do not
  // change canonical source value mappings.
  loom_low_lower_materialize_descriptor_operands_fn_t
      materialize_descriptor_operands;
  // Optionally emits conditional branches that need target-specific structural
  // control packets instead of plain low.cond_br.
  loom_low_lower_emit_cond_branch_callback_t emit_cond_branch;
  // Low declaration import kind for target-bound source imports, or zero when
  // this policy does not lower import declarations.
  loom_low_func_decl_import_kind_t import_decl_kind;
  // Generated source-op selection tables shared by all uses of this policy.
  loom_low_lower_contract_t contract;
  // Optional exact target-owned contract query evaluated before generated
  // cases. This admits bounded recipes whose invariants cannot be represented
  // by generated guards. It is read-only, leaves unowned operations
  // unhandled, and must agree with the corresponding target plan selector.
  loom_low_lower_op_contract_query_t query_op_contract;
  // Optional observer of the compiler-owned source-plan traversal. The
  // observer sees the current op only and must not recursively inspect the
  // source function.
  const loom_low_lower_source_plan_observer_t* source_plan_observer;
  // Optional target physical allocation-root placement applied before
  // generated source-memory rule matching.
  loom_low_lower_source_memory_root_byte_offset_callback_t
      source_memory_root_byte_offset;
  // Optional memory-plan preparation after representation observation. The
  // shared owner iterates retained canonical access records once, before
  // per-operation selection; target callbacks never traverse the function.
  loom_low_lower_select_op_callback_t prepare_source_memory;
  // Retains canonical term recurrences for target memory-plan preparation.
  // Generated byte-offset materializers request the same facts implicitly.
  bool retain_source_memory_term_recurrences;
  // Each native workgroup has one memory participant. Even an opaque byte
  // origin then denotes the same address for the entire workgroup.
  bool single_memory_participant;
  // Decomposition of full-width division after exhausting operand bounds.
  loom_target_wide_division_strategy_t wide_division_strategy;
  // Optional capability/cost query for the common acquire visibility planner.
  // It supplies target facts without traversing source operations.
  loom_low_lower_visibility_model_t (*visibility_model)(
      const loom_low_lower_context_t* context);
  // Optional target-owned descriptor-matrix projection used by generated
  // descriptor-matrix contract cases.
  loom_low_lower_descriptor_matrix_t descriptor_matrix;
  // Optional target-owned selector that runs before generated table rules for
  // source ops whose legality is described by contract fragments but whose
  // emission needs target-owned planning.
  loom_low_lower_select_op_callback_t preselect_op;
  // Optional target-owned selector used before a target has table rules.
  loom_low_lower_select_op_callback_t select_op;
  // Optional target-owned source storage demand marker for callback-selected
  // plans. Missing preserves the conservative all-operands behavior.
  loom_low_lower_mark_plan_storage_demands_callback_t mark_plan_storage_demands;
  // Optional completion of selected plans after producer carriers are known.
  loom_low_lower_finalize_plan_callback_t finalize_plan;
  // Optional target-owned callback plan description for compile reports.
  loom_low_lower_describe_plan_callback_t describe_plan;
  // Optional target-owned emitter for plans selected by |select_op|.
  loom_low_lower_emit_op_callback_t emit_op;
  // Optional target-owned module finalizer.
  loom_low_lower_finalize_module_callback_t finalize_module;
} loom_low_lower_policy_t;

typedef struct loom_low_lower_policy_registry_entry_t {
  // Stable target contract-set identity that selects |policy|.
  uint64_t contract_set_stable_id;
  // Borrowed lowering policy used for matching target bundles.
  const loom_low_lower_policy_t* policy;
} loom_low_lower_policy_registry_entry_t;

typedef struct loom_low_lower_policy_registry_t {
  // Borrowed contract-set identity to policy table linked into the target
  // package.
  const loom_low_lower_policy_registry_entry_t* entries;
  // Number of rows in |entries|.
  iree_host_size_t entry_count;
} loom_low_lower_policy_registry_t;

// Initializes |out_registry| from a target-owned entry table. The table is
// borrowed and must outlive |out_registry|.
void loom_low_lower_policy_registry_initialize_from_entries(
    const loom_low_lower_policy_registry_entry_t* entries,
    iree_host_size_t entry_count,
    loom_low_lower_policy_registry_t* out_registry);

// Looks up the lowering policy for |contract_set_stable_id|, or returns NULL
// when no row matches. The registry table is target-owned static data;
// production lookup trusts its row ordering and returns the first matching
// entry.
const loom_low_lower_policy_t* loom_low_lower_policy_registry_lookup(
    const loom_low_lower_policy_registry_t* registry,
    uint64_t contract_set_stable_id);

// Looks up the lowering policy for |bundle|'s target-contract identity, or
// returns NULL when no row matches.
const loom_low_lower_policy_t* loom_low_lower_policy_registry_lookup_for_bundle(
    const loom_low_lower_policy_registry_t* registry,
    const loom_target_bundle_t* bundle);

typedef enum loom_low_control_flow_lowering_e {
  // Source control flow has already been lowered to CFG before source-to-low.
  LOOM_LOW_CONTROL_FLOW_LOWERING_CFG = 0,
  // Source-to-low preserves supported structured control as low structured ops.
  LOOM_LOW_CONTROL_FLOW_LOWERING_STRUCTURED_LOW = 1,
} loom_low_control_flow_lowering_t;

// Physical callable boundary retained once per planned source definition.
// Direct calls consume this exact interface instead of independently mapping
// their operands and results.
typedef struct loom_low_lower_call_interface_t {
  // Direct physical argument types in callable order.
  const loom_type_t* argument_types;
  // Number of direct physical arguments.
  uint16_t argument_count;
  // Physical result types in callable order.
  const loom_type_t* result_types;
  // Number of physical results.
  uint16_t result_count;
  // Physical result-to-argument ties.
  const loom_tied_result_t* tied_results;
  // Number of physical result ties.
  uint16_t tied_result_count;
} loom_low_lower_call_interface_t;

typedef struct loom_low_lower_call_interface_index_t {
  // Arena owning published interface records.
  iree_arena_allocator_t* arena;
  // Sparse module-symbol table of published callable interfaces.
  const loom_low_lower_call_interface_t** interfaces;
  // Number of entries in interfaces.
  iree_host_size_t interface_count;
} loom_low_lower_call_interface_index_t;

// Initializes an empty direct-call interface index for a module symbol table.
iree_status_t loom_low_lower_call_interface_index_initialize(
    iree_arena_allocator_t* arena, iree_host_size_t symbol_count,
    loom_low_lower_call_interface_index_t* out_index);

// Returns a published module-local direct-call interface, or NULL.
const loom_low_lower_call_interface_t* loom_low_lower_call_interface_index_find(
    const loom_low_lower_call_interface_index_t* index,
    loom_symbol_id_t symbol_id);

// Copies one planned callable interface into its module-symbol slot.
iree_status_t loom_low_lower_call_interface_index_publish(
    loom_low_lower_call_interface_index_t* index, loom_symbol_id_t symbol_id,
    const loom_low_lower_call_interface_t* interface);

// Requests the private scalar equivalent of a same-type elementwise source
// operation. The returned slot is stable in the module planning arena. Its
// symbol is assigned after planning succeeds and before any plan executes.
typedef struct loom_low_lower_component_functions_t {
  // Interns a specialization in the caller's execution scope.
  iree_status_t (*request)(void* user_data, loom_low_lower_context_t* context,
                           const loom_op_t* op,
                           const loom_symbol_ref_t** out_symbol);
  // Module planner owning the requested functions.
  void* user_data;
} loom_low_lower_component_functions_t;

typedef struct loom_low_lower_options_t {
  // Module-local target record symbol used by the emitted low function.
  loom_symbol_ref_t target_ref;
  // Borrowed immutable target facts selected for this lowering attempt.
  const loom_target_facts_t* target_facts;
  // Low descriptor registry linked into the current compiler binary.
  const loom_low_descriptor_registry_t* descriptor_registry;
  // Optional target-specific legality providers forwarded to source legality.
  loom_target_low_legality_provider_list_t legality_provider_list;
  // Optional source legality feedback diagnostics forwarded to providers.
  loom_target_low_legality_diagnostic_flags_t legality_diagnostic_flags;
  // Target lowering policy for descriptor and type choices.
  const loom_low_lower_policy_t* policy;
  // Borrowed source value facts for |source_function| and |target_facts|.
  // Lowering is a pure consumer of facts; callers own acquisition and
  // invalidation.
  loom_value_fact_table_t* fact_table;
  // Optional shared reference/access scope for a module planning transaction.
  // Without one, function planning owns a scope that retires before emission.
  loom_storage_access_scope_t* storage_access;
  // Borrowed projected helper interfaces, available before IR publication.
  const loom_low_representation_projection_index_t* representation_projections;
  // Borrowed physical source signature interfaces, available before
  // declarations, definitions, and their direct calls are published.
  const loom_low_source_signature_projection_index_t*
      source_signature_projections;
  // Physical interfaces published by callee plans before caller planning.
  const loom_low_lower_call_interface_index_t* call_interfaces;
  // True when source inlining retained at least one direct semantic caller of
  // the function being lowered. Target ABI mapping consumes this physical
  // boundary fact instead of interpreting the authored inline policy.
  bool source_has_direct_callers;
  // Structured diagnostic emitter for user legality and lowering failures.
  iree_diagnostic_emitter_t emitter;
  // Maximum number of errors to emit before aborting. Zero means no limit.
  uint32_t max_errors;
  // Control-flow shape expected at the source-to-low boundary.
  loom_low_control_flow_lowering_t control_flow_lowering;
  // Target failure reporting behavior for lowered sanitizer assertions.
  loom_sanitizer_reporting_mode_t sanitizer_reporting_mode;
  // Optional module-scope target state shared by all function lowerings in one
  // source-to-low module pass.
  loom_low_lower_module_state_t* module_state;
  // Module planner for scalar computations inside opaque native values.
  const loom_low_lower_component_functions_t* component_functions;
  // Optional allocator enabling production source-low report rows.
  iree_allocator_t report_allocator;
  // Optional legalization report consumer of alignment-only transfer misses.
  const loom_low_lower_transfer_alignment_observer_t* alignment_observer;
} loom_low_lower_options_t;

typedef uint32_t loom_low_lower_static_launch_config_flags_t;
enum {
  // No source launch-config facts were proven.
  LOOM_LOW_LOWER_STATIC_LAUNCH_CONFIG_NONE = 0u,
  // |static_workgroup_size| was proven from the source launch config.
  LOOM_LOW_LOWER_STATIC_LAUNCH_CONFIG_WORKGROUP_SIZE = 1u << 0,
  // |static_workgroup_count| was proven from the source launch config.
  LOOM_LOW_LOWER_STATIC_LAUNCH_CONFIG_WORKGROUP_COUNT = 1u << 1,
  // |static_workgroup_cluster_size| was proven from a nontrivial source
  // workgroup-cluster launch config.
  LOOM_LOW_LOWER_STATIC_LAUNCH_CONFIG_WORKGROUP_CLUSTER_SIZE = 1u << 2,
};

// Optional owned reporting payload. Normal lowering retains no report rows,
// counters, or allocator metadata when reports are disabled.
typedef struct loom_low_lower_report_t {
  // Reported number of non-structural source operations selected for lowering.
  uint64_t selected_source_op_count;
  // Reported number of low operations emitted from source operation selections.
  uint64_t emitted_low_op_count;
  // Allocator owning this record.
  iree_allocator_t allocator;
  // Arena owning temporary row blocks until the result is deinitialized.
  iree_arena_allocator_t row_arena;
  // Selection decisions with instruction counts attached during emission.
  loom_low_lower_report_row_list_t rows;
  // Planned source-memory packet descriptions.
  loom_low_lower_report_row_list_t memory_rows;
} loom_low_lower_report_t;

typedef struct loom_low_lower_result_t {
  // Number of error diagnostics emitted.
  uint32_t error_count;
  // Number of remark diagnostics emitted by legality providers and lowering
  // callbacks.
  uint32_t remark_count;
  // Descriptor set selected by |options.target_facts|.
  const loom_low_descriptor_set_t* descriptor_set;
  // Emitted low function op, or NULL when user diagnostics prevented emission.
  loom_op_t* low_func_op;
  // Module-local symbol reference for |low_func_op|.
  loom_symbol_ref_t low_func_ref;
  // Static launch-config fact bits proven while the source kernel was alive.
  loom_low_lower_static_launch_config_flags_t static_launch_config_flags;
  // Proven workgroup size from the source kernel launch config.
  loom_target_workgroup_size_t static_workgroup_size;
  // Proven dispatch workgroup count from the source kernel launch config.
  loom_target_dispatch_workgroup_count_t static_workgroup_count;
  // Proven nontrivial workgroup-cluster size from the source launch config.
  loom_target_workgroup_cluster_size_t static_workgroup_cluster_size;
  // Optional owned selection and memory reports, absent when rows were not
  // requested or the function has no selected operations.
  loom_low_lower_report_t* report;
  // Module-arena packet effects retained independently of optional reports.
  loom_low_memory_access_map_t* memory_accesses;
  // Module-arena source loop execution proofs bound to emitted Low controls.
  loom_low_loop_execution_map_t* loop_execution;
} loom_low_lower_result_t;

typedef struct loom_low_lower_resolved_descriptor_t {
  // Descriptor row selected from the active descriptor set.
  const loom_low_descriptor_t* descriptor;
} loom_low_lower_resolved_descriptor_t;

typedef struct loom_low_lower_function_plan_t loom_low_lower_function_plan_t;

// Plans one source definition without publishing Low IR. Source facts and
// function analysis are construction inputs; the returned plan retains only
// decisions and same-function source references needed by execution. Callers
// may release source facts and plan other functions after this returns.
//
// User rejection emits diagnostics and returns a NULL plan. |arena| owns the
// plan and all retained payloads; its address and storage must remain valid
// through execution. Plans sharing a transaction can share this arena without
// reserving a separate block per function. Report rows in |out_result| are
// separately owned and released with result_deinitialize.
iree_status_t loom_low_lower_plan_function(
    loom_module_t* module, loom_func_like_t source_function,
    const loom_low_lower_options_t* options, iree_arena_allocator_t* arena,
    loom_low_lower_result_t* out_result,
    loom_low_lower_function_plan_t** out_plan);

// Publishes a planned definition's physical boundary for direct callers.
iree_status_t loom_low_lower_function_plan_publish_call_interface(
    const loom_low_lower_function_plan_t* plan,
    loom_low_lower_call_interface_index_t* index);

// Executes a retained plan once, replacing its source definition. The result
// must be the one initialized by plan_function; execution adds emitted output
// and instruction counts. Other function plans can execute in between planning
// and execution without retaining their source facts or ordinal scratch. All
// authored-input rejection is complete; execution returns only infrastructure
// failures and never changes the diagnostic error count.
iree_status_t loom_low_lower_emit_function(loom_low_lower_function_plan_t* plan,
                                           loom_low_lower_result_t* result);

// Lowers one body-backed FuncLike source callable into a target-low function in
// place. Kernel definitions retain their target-low kernel ABI; other FuncLike
// operations lower to low.func.def. Module transactions plan every function
// with plan_function before calling emit_function, preserving source callees
// throughout access analysis and representation selection.
//
// User IR failures are emitted through |options->emitter| and counted in
// |out_result|. The function returns OK in that case and does not emit a low
// function. On success the emitted target-low function preserves the source
// function symbol and replaces the source op at the same module position.
// Status carries infrastructure failures such as allocation failure. Verified
// options, target symbols, and policy-produced plans are compiler-owned state.
iree_status_t loom_low_lower_function(loom_module_t* module,
                                      loom_func_like_t source_function,
                                      const loom_low_lower_options_t* options,
                                      loom_low_lower_result_t* out_result);

// Returns the module being mutated by the current lowering.
loom_module_t* loom_low_lower_context_module(loom_low_lower_context_t* context);

// Returns the builder positioned in the current low block. Only valid while
// emit_preamble, entry_setup.emit, or emit_op callback code is emitting;
// select_op callbacks must not mutate IR.
loom_builder_t* loom_low_lower_context_builder(
    loom_low_lower_context_t* context);

// Returns the source function being lowered.
loom_func_like_t loom_low_lower_context_source_function(
    const loom_low_lower_context_t* context);

// Returns an authored access bound or infers one from a visible source body.
// Inference consumes the shared immutable-source storage graph. It leaves the
// source signature unchanged and returns UNSPECIFIED when access may escape.
// Graph construction can fail allocation; repeated queries reuse its facts.
iree_status_t loom_low_lower_context_argument_access(
    loom_low_lower_context_t* context, uint16_t argument_index,
    loom_argument_access_t* out_access);

// Returns whether source inlining retained a direct semantic caller of the
// source function. This is false for standalone lowering without module call
// planning and for source functions used only as module roots.
bool loom_low_lower_context_source_has_direct_callers(
    const loom_low_lower_context_t* context);

// Returns the function-wide required payload read scope selected before op
// lowering. Thread scope retains eager acquisition; other scopes move cache
// visibility to each ordinary mutable global read while retaining waits.
uint8_t loom_low_lower_context_read_visibility_scope(
    const loom_low_lower_context_t* context);

// Returns true when the source function is retained as a module root.
bool loom_low_lower_context_source_is_retained(
    const loom_low_lower_context_t* context);

// Returns the source function entry argument index for |source_plan|'s memory
// root, or UINT16_MAX when the root is not an entry argument.
uint16_t loom_low_lower_source_memory_root_argument_index(
    const loom_low_lower_context_t* context,
    const loom_low_source_memory_access_plan_t* source_plan);

// Returns the mapped ABI argument records for every source function argument.
// Resource entries may not appear in the emitted low function signature; this
// preserves the authored source boundary for target ABI metadata callbacks.
const loom_low_lower_abi_argument_t* loom_low_lower_context_argument_map(
    const loom_low_lower_context_t* context, uint16_t* out_argument_count);

// Returns the active function-local source value domain for this lowering run.
loom_local_value_domain_t* loom_low_lower_context_value_domain(
    loom_low_lower_context_t* context);

// Returns the source function name used in source-to-low diagnostics.
iree_string_view_t loom_low_lower_context_function_name(
    const loom_low_lower_context_t* context);

// Returns the emitted target-low function op, or NULL during planning.
loom_op_t* loom_low_lower_context_low_function(
    const loom_low_lower_context_t* context);

// Returns the number of error diagnostics emitted by the current lowering run.
uint32_t loom_low_lower_context_error_count(
    const loom_low_lower_context_t* context);

// Returns enabled source-to-low diagnostic categories.
loom_target_low_legality_diagnostic_flags_t
loom_low_lower_context_diagnostic_flags(
    const loom_low_lower_context_t* context);

// Returns true when the caller requested source-low detail report rows.
bool loom_low_lower_context_wants_report_rows(
    const loom_low_lower_context_t* context);

// Returns the selected target bundle.
const loom_target_bundle_t* loom_low_lower_context_bundle(
    const loom_low_lower_context_t* context);

// Returns the typed target facts selected for this lowering attempt.
const loom_target_facts_t* loom_low_lower_context_target_facts(
    const loom_low_lower_context_t* context);

// Returns the workgroup dimensions retained from source launch facts, or the
// selected HAL ABI's required dimensions when source facts do not specify them.
// NULL means no fixed dimensions. The result outlives source analysis storage.
const loom_target_workgroup_size_t* loom_low_lower_context_workgroup_size(
    const loom_low_lower_context_t* context);

// Returns the retained nontrivial source cluster size, or NULL for an ordinary
// dispatch. This lookup never reopens source launch-config analysis.
const loom_target_workgroup_cluster_size_t*
loom_low_lower_context_workgroup_cluster_size(
    const loom_low_lower_context_t* context);

// Returns the selected target bundle key used in generated diagnostics.
iree_string_view_t loom_low_lower_context_target_key(
    const loom_low_lower_context_t* context);

// Returns the selected target export name used in generated diagnostics.
iree_string_view_t loom_low_lower_context_export_name(
    const loom_low_lower_context_t* context);

// Returns the selected target config key used in generated diagnostics.
iree_string_view_t loom_low_lower_context_config_key(
    const loom_low_lower_context_t* context);

// Returns the selected descriptor set.
const loom_low_descriptor_set_t* loom_low_lower_context_descriptor_set(
    const loom_low_lower_context_t* context);

// Returns the machine schedule model selected with the descriptor set.
const loom_low_schedule_model_t* loom_low_lower_context_schedule_model(
    const loom_low_lower_context_t* context);

// Returns source value facts computed before planning, or NULL when planning
// a bodyless declaration. Valid only during planning callbacks; emission
// consumes retained decisions instead.
const loom_value_fact_table_t* loom_low_lower_context_fact_table(
    const loom_low_lower_context_t* context);

// Returns the source function's retained CFG snapshot: adjacency, dominance,
// region continuations, natural loops, and control dependencies. The fact scope
// owns this structure during planning only. Target planning callbacks consume
// its indexed facts without rediscovering graph structure.
const loom_value_fact_cfg_region_t* loom_low_lower_context_cfg(
    const loom_low_lower_context_t* context);

// Acquires reusable traversal state for planning-only condition-fact queries.
// Read-only source scopes acquire compact function-local ordinals on demand.
iree_status_t loom_low_lower_context_condition_query(
    loom_low_lower_context_t* context, loom_condition_query_t** out_query);

// Returns the function-local symbolic expression context during planning.
loom_symbolic_expr_context_t* loom_low_lower_context_symbolic_expr_context(
    loom_low_lower_context_t* context);

// Returns target failure reporting behavior for lowered sanitizer assertions.
loom_sanitizer_reporting_mode_t loom_low_lower_context_sanitizer_reporting_mode(
    const loom_low_lower_context_t* context);

// Returns a lazily analyzed view-region table for the source function being
// lowered. The table remains valid only during planning.
iree_status_t loom_low_lower_context_view_regions(
    loom_low_lower_context_t* context,
    const loom_view_region_table_t** out_view_regions);

typedef struct loom_storage_interference_t loom_storage_interference_t;

// Returns function-owned source storage analysis, constructing it once on
// demand during planning. Static allocation selection and physical packing
// share this result; emission does not retain its provenance or liveness state.
iree_status_t loom_low_lower_context_storage_interference(
    loom_low_lower_context_t* context,
    loom_storage_interference_t** out_interference);

// Returns the number of non-structural source-op lowering plans selected during
// planning. Preamble callbacks may inspect these plans before body emission.
iree_host_size_t loom_low_lower_context_selected_plan_count(
    const loom_low_lower_context_t* context);

// Returns one selected lowering plan view.
loom_low_lower_selected_plan_view_t loom_low_lower_context_selected_plan_view(
    const loom_low_lower_context_t* context, iree_host_size_t index);

// Requires low SSA storage for one source value during plan demand analysis.
// Target-owned mark_plan_storage_demands callbacks use this for each source
// value they may look up while emitting the selected callback plan.
void loom_low_lower_require_source_value_storage(
    loom_low_lower_context_t* context, loom_value_id_t source_value_id);

// Requires low SSA storage for every operand of |source_op|. This is the
// conservative callback-plan fallback used when a target does not provide exact
// storage demands for a selected plan.
void loom_low_lower_require_source_operands_storage(
    loom_low_lower_context_t* context, const loom_op_t* source_op);

// Returns the arena retaining state for the current function lowering. Storage
// allocated from the arena remains valid until loom_low_lower_function returns.
iree_arena_allocator_t* loom_low_lower_context_function_arena(
    loom_low_lower_context_t* context);

// Returns the arena for temporary low-IR construction storage. Allocations are
// invalidated when the active function-construction, source-op, or target setup
// or finalization callback returns. Callers must ensure every consumer has
// copied the storage into module-owned IR before returning from that scope.
iree_arena_allocator_t* loom_low_lower_context_emission_arena(
    loom_low_lower_context_t* context);

// Returns module-scope state shared by the active source-to-low module pass, or
// NULL when the caller is lowering a standalone function.
loom_low_lower_module_state_t* loom_low_lower_context_module_state(
    loom_low_lower_context_t* context);

// Returns the module's component-function planner, or NULL when only an
// individual function may be lowered.
const loom_low_lower_component_functions_t*
loom_low_lower_context_component_functions(loom_low_lower_context_t* context);

// Allocates state retained for the complete function lowering call.
iree_status_t loom_low_lower_allocate_function_array(
    loom_low_lower_context_t* context, iree_host_size_t count,
    iree_host_size_t element_size, void** out_ptr);

// Allocates temporary planning storage. The allocation is invalid when the
// current source-op selection callback returns and must not be retained by a
// selected plan.
iree_status_t loom_low_lower_allocate_planning_array(
    loom_low_lower_context_t* context, iree_host_size_t count,
    iree_host_size_t element_size, void** out_ptr);

// Allocates temporary low-IR construction storage. The allocation is invalid
// when the active function-construction, source-op, or target setup or
// finalization callback returns and must not be retained by plans, target
// state, or emitted IR.
iree_status_t loom_low_lower_allocate_emission_array(
    loom_low_lower_context_t* context, iree_host_size_t count,
    iree_host_size_t element_size, void** out_ptr);

// Allocates one selected-plan payload from the current lowering
// arena. The returned storage remains valid until the current
// loom_low_lower_function call returns. Producers populate the payload in
// place during planning and treat it as immutable during emission.
iree_status_t loom_low_lower_allocate_plan_data(
    loom_low_lower_context_t* context, iree_host_size_t data_length,
    void** out_data);

// Returns function-local target state for |key|, allocating zeroed storage on
// first use.
//
// Keys must be target-owned static addresses. Reusing a key with a different
// data length is an internal lowering error. The returned storage remains
// valid until the current loom_low_lower_function call returns.
iree_status_t loom_low_lower_get_or_allocate_target_state(
    loom_low_lower_context_t* context, const void* key,
    iree_host_size_t data_length, void** out_data);

// Returns existing function-local target state for |key|, or NULL when no
// state has been allocated. A matching record is asserted to have
// |data_length| bytes.
const void* loom_low_lower_lookup_target_state(
    const loom_low_lower_context_t* context, const void* key,
    iree_host_size_t data_length);

// Returns module-scope target state from the active source-to-low module pass.
iree_status_t loom_low_lower_get_or_allocate_module_target_state(
    loom_low_lower_context_t* context, const void* key,
    iree_host_size_t data_length, void** out_data);

typedef struct loom_low_lower_entry_interposition_t {
  // Physical low entry block that remains the function entry.
  loom_block_t* setup_block;
  // Replacement low block where source entry body emission will continue.
  loom_block_t* body_block;
  // Physical entry block arguments forwarded to body_block.
  const loom_value_id_t* forwarded_args;
  // Number of entries in forwarded_args.
  uint16_t forwarded_arg_count;
  // Target-owned body_block arguments appended after forwarded_args.
  loom_value_id_t* target_args;
  // Number of entries in target_args.
  uint16_t target_arg_count;
} loom_low_lower_entry_interposition_t;

// Interposes a low-only setup block before the mapped source entry block.
//
// This may only be called from an entry_setup.emit callback while the builder
// is positioned at the end of the current physical entry block. The physical
// entry block remains the function entry and must be terminated by the caller.
// Source body emission will continue in the returned body_block, which receives
// the original physical entry block arguments followed by target-owned
// arguments of |target_arg_types|. Unadapted direct source arguments are
// rebound to the forwarded arguments. Arguments with a selected body_type
// retain their planned type until entry setup binds the adapted value. Their
// ABI carriers occupy the same direct-argument positions in body_block.
iree_status_t loom_low_lower_interpose_entry_block(
    loom_low_lower_context_t* context, const loom_type_t* target_arg_types,
    uint16_t target_arg_count,
    loom_low_lower_entry_interposition_t* out_interposition);

// Looks up the effective low destination for one source terminator successor.
//
// This accounts for target interpositions registered by
// loom_low_lower_control_interpose_successor. Callers that are lowering
// structural terminators should prefer this over raw block lookup.
loom_block_t* loom_low_lower_lookup_successor_dest(
    const loom_low_lower_context_t* context, const loom_op_t* source_terminator,
    uint8_t successor_index);

// Maps one source successor payload to low values accepted by |low_dest|.
//
// This accounts for target interpositions and edge-local register-class
// materialization. Structural branch lowering should use this instead of raw
// loom_low_lower_lookup_value loops when forwarding block arguments.
iree_status_t loom_low_lower_remap_successor_args(
    loom_low_lower_context_t* context, const loom_op_t* source_terminator,
    loom_block_t* low_dest, const loom_value_id_t* source_args,
    uint16_t source_arg_count, loom_value_slice_t* out_low_args);

// Resolves source values to their Low mappings and materializes each value for
// a structural operation boundary. |required_types| may be NULL to retain each
// mapped value's current Low type.
iree_status_t loom_low_lower_remap_values(loom_low_lower_context_t* context,
                                          const loom_op_t* source_op,
                                          const loom_value_id_t* source_values,
                                          iree_host_size_t value_count,
                                          const loom_type_t* required_types,
                                          loom_value_id_t** out_low_values);

// Returns true when |source_op| exits the active source callable directly or
// through a func.exit region. Other nested-region terminators are not callable
// exits even when they have the same operation kind.
bool loom_low_lower_source_op_is_callable_exit(
    const loom_low_lower_context_t* context, const loom_op_t* source_op);

// Materializes a low structural operand through the active target policy. The
// incoming value must already have the required low type; the policy may return
// the same value when no target-owned storage-contract adaptation is needed.
iree_status_t loom_low_lower_materialize_structural_operand(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    iree_host_size_t operand_index, loom_value_id_t source_value_id,
    loom_type_t required_low_type, loom_value_id_t* inout_low_value_id);

// Maps |source_type| through the active policy. Emits a diagnostic when the
// policy returns no native mapping, leaving |out_low_type| as none.
iree_status_t loom_low_lower_map_type(loom_low_lower_context_t* context,
                                      const loom_op_t* source_op,
                                      loom_type_t source_type,
                                      loom_type_t* out_low_type);

// Maps |source_value_id| through the active policy. Emits a diagnostic when
// the policy returns no native mapping, leaving |out_low_type| as none.
iree_status_t loom_low_lower_map_value(loom_low_lower_context_t* context,
                                       const loom_op_t* source_op,
                                       loom_value_id_t source_value_id,
                                       loom_type_t* out_low_type);

// Looks up the emitted low block corresponding to |source_block| in the source
// function currently being lowered.
iree_status_t loom_low_lower_lookup_block(loom_low_lower_context_t* context,
                                          const loom_block_t* source_block,
                                          loom_block_t** out_low_block);

// Creates a target-low register type from a descriptor-set register-class ID.
iree_status_t loom_low_lower_make_register_type(
    loom_low_lower_context_t* context, uint16_t reg_class_id,
    uint32_t unit_count, loom_type_t* out_type);

// Creates a target-low register type carrying a recursively structural
// semantic value type.
iree_status_t loom_low_lower_make_typed_register_type(
    loom_low_lower_context_t* context, uint16_t reg_class_id,
    uint32_t unit_count, loom_type_t value_type, loom_type_t* out_type);

// Emits a descriptor-backed low.op from a descriptor row resolved during
// selection.
iree_status_t loom_low_lower_emit_resolved_descriptor_op(
    loom_low_lower_context_t* context,
    const loom_low_lower_resolved_descriptor_t* descriptor,
    const loom_value_id_t* operands, iree_host_size_t operand_count,
    loom_named_attr_slice_t attrs, const loom_type_t* result_types,
    iree_host_size_t result_count, const loom_tied_result_t* tied_results,
    iree_host_size_t tied_result_count, loom_location_id_t location,
    loom_op_t** out_op);

// Emits a descriptor-backed low.const from a descriptor row resolved during
// selection.
iree_status_t loom_low_lower_emit_resolved_descriptor_const(
    loom_low_lower_context_t* context,
    const loom_low_lower_resolved_descriptor_t* descriptor,
    loom_named_attr_slice_t attrs, loom_type_t result_type,
    loom_location_id_t location, loom_op_t** out_op);

// Emits ERR_TARGET_033 for a source value type rejected by the active
// target-low policy.
IREE_ATTRIBUTE_NOINLINE iree_status_t
loom_low_lower_emit_source_type_unsupported(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    iree_string_view_t field_name, loom_type_t actual_type) IREE_ATTRIBUTE_COLD;

// Emits ERR_TARGET_080 when function storage has no finite non-negative
// maximum.
iree_status_t loom_low_lower_emit_function_storage_extent_unsupported(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_storage_space_t storage_space, loom_value_id_t byte_length_value);

// Emits ERR_TARGET_092 when a fixed slot cannot prove allocation-instance
// lifetimes disjoint. The source allocation remains semantically valid.
iree_status_t loom_low_lower_emit_function_storage_lifetime_unsupported(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t allocation_value);

// Emits ERR_TARGET_066 when generic lowering would need to change the carrier
// width of a typed register without a target-defined semantic relation.
iree_status_t loom_low_lower_emit_register_width_relation_unsupported(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_type_t actual_type, uint32_t result_unit_count);

// Emits ERR_TARGET_034 for a CFG branch shape rejected by the active
// target-low policy.
iree_status_t loom_low_lower_emit_branch_constraint(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    iree_string_view_t branch_constraint);

// Emits ERR_TARGET_035 for a branch condition type rejected by the active
// target-low policy.
iree_status_t loom_low_lower_emit_branch_condition_type_unsupported(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_type_t actual_type, iree_string_view_t type_constraint);

// Emits the canonical target-context rejection for a source signature shape the
// active target cannot project.
iree_status_t loom_low_lower_emit_source_signature_unsupported(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    iree_string_view_t reason);

// Records a structured lowering diagnostic and forwards its complete source
// context. Errors reject planning even when no diagnostic callback is
// installed.
iree_status_t loom_low_lower_emit_diagnostic(
    loom_low_lower_context_t* context,
    const loom_diagnostic_emission_t* emission);

// Emits a generated structured lowering diagnostic.
iree_status_t loom_low_lower_emit_error_ref(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_error_ref_t error_ref, const loom_diagnostic_param_t* params,
    iree_host_size_t param_count);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_LOWER_LOWER_H_
