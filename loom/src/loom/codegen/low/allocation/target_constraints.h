// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Target storage constraints for low allocation.

#ifndef LOOM_CODEGEN_LOW_ALLOCATION_TARGET_CONSTRAINTS_H_
#define LOOM_CODEGEN_LOW_ALLOCATION_TARGET_CONSTRAINTS_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/analysis/liveness.h"
#include "loom/codegen/low/allocation/assignment.h"
#include "loom/codegen/low/allocation/call.h"
#include "loom/codegen/low/allocation/fixed_storage_index.h"
#include "loom/codegen/low/allocation/unit_liveness.h"
#include "loom/codegen/low/descriptors.h"
#include "loom/codegen/low/placement.h"
#include "loom/codegen/low/target_binding.h"
#include "loom/error/emitter.h"
#include "loom/ir/ir.h"
#include "loom/ir/local_value_domain.h"
#include "loom/target/registers.h"

#ifdef __cplusplus
extern "C" {
#endif

// Optional fixed register budget used by tests, tuning loops, and target
// overlays. A missing budget uses the descriptor set's allocatable unit count;
// a descriptor class with allocatable_count == 0 is treated as unbounded.
typedef struct loom_low_allocation_budget_t {
  // Stable register-class name.
  iree_string_view_t register_class;
  // Maximum allocation units available for |register_class|.
  uint32_t max_units;
} loom_low_allocation_budget_t;

// Fixed physical location for one SSA value.
//
// Fixed values model ABI or target live-ins/outs that enter allocation as
// ordinary SSA values but must occupy a specific target-visible location while
// live. The location is reusable outside the value's live interval.
typedef struct loom_low_allocation_fixed_value_t {
  // SSA value forced to the fixed location.
  loom_value_id_t value_id;
  // Target-visible fixed location kind.
  loom_low_allocation_location_kind_t location_kind;
  // Base physical register or target ID.
  uint32_t location_base;
  // Number of allocation units fixed at |location_base|. Explicit physical
  // registers use their declared view's units; linear locations use consecutive
  // IDs.
  uint32_t location_count;
} loom_low_allocation_fixed_value_t;

// Whole-function location range owned by target machinery.
//
// Reserved ranges model architectural state that is never allocatable for
// ordinary values in the current low function, such as special registers or
// permanently reserved target IDs. Use fixed values instead for ABI live-ins
// whose registers can be reused after their last use. Reservations obey target
// location limits independently of the budget for ordinary allocations.
typedef struct loom_low_allocation_reserved_range_t {
  // Stable register-class name.
  iree_string_view_t register_class;
  // Target-visible reserved location kind.
  loom_low_allocation_location_kind_t location_kind;
  // First physical register or target ID in the reserved range.
  uint32_t location_base;
  // Number of contiguous units reserved at |location_base|.
  uint32_t location_count;
} loom_low_allocation_reserved_range_t;

typedef struct loom_low_allocation_resolved_budget_t {
  // Descriptor-set-local register class ID.
  uint16_t descriptor_reg_class_id;
  // Maximum allocation units available for the class.
  uint32_t max_units;
} loom_low_allocation_resolved_budget_t;

typedef struct loom_low_allocation_resolved_reserved_range_t {
  // Descriptor-set-local register class ID.
  uint16_t descriptor_reg_class_id;
  // Target-visible reserved location kind.
  loom_low_allocation_location_kind_t location_kind;
  // First physical register or target ID in the reserved range.
  uint32_t location_base;
  // Number of contiguous units reserved at |location_base|.
  uint32_t location_count;
} loom_low_allocation_resolved_reserved_range_t;

typedef struct loom_low_allocation_reserved_range_index_entry_t
    loom_low_allocation_reserved_range_index_entry_t;

// Target-validated fixed value prepared for allocation.
//
// Construction first resolves the location and extends it to required tied
// values. Finalization attaches propagated sparse and per-unit storage
// lifetimes before assignments or fixed-storage conflict queries are published.
// Explicit bindings constrain coalescing and direct assignment; target-implied
// locations reserve storage until ordinary allocation selects them.
typedef struct loom_low_allocation_resolved_fixed_value_t {
  // Validated location during construction; complete storage assignment after
  // finalize_fixed_values attaches refined lifetimes.
  loom_low_allocation_assignment_t assignment;
  // Liveness-local ordinal for |assignment.value_id|.
  loom_value_ordinal_t value_ordinal;
  // Untied source ordinal owning the required whole-value storage component.
  loom_value_ordinal_t tied_root_ordinal;
  // Exclusive semantic live-range end before storage lifetime refinement.
  uint32_t semantic_end_point;
} loom_low_allocation_resolved_fixed_value_t;

typedef struct loom_low_allocation_class_capacity_t {
  // Descriptor-set-local register class ID.
  uint16_t descriptor_reg_class_id;
  // Location kind used for this class.
  loom_low_allocation_location_kind_t location_kind;
  // Maximum allocation units when |is_bounded| is true.
  uint32_t max_units;
  // Number of memory bits in one spilled allocation unit.
  uint16_t spill_unit_bits;
  // Storage space used when this class spills.
  loom_low_spill_slot_space_t spill_slot_space;
  // True when values in this class can be assigned to spill slots.
  bool is_spillable;
  // True when |max_units| is a hard allocation budget.
  bool is_bounded;
  // True when an operand can address fewer units than the class budget allows.
  bool is_operand_limited;
} loom_low_allocation_class_capacity_t;

// Prefix of one linearly addressed register bank accessible to an operand.
typedef struct loom_low_allocation_register_prefix_t {
  // First class to exhaust the prefix, or LOOM_LOW_REG_CLASS_NONE for
  // incompatible misses. Linear aliases address the same units.
  uint16_t descriptor_reg_class_id;
  // Exclusive address limit. Zero denotes an absent prefix.
  uint16_t unit_count;
} loom_low_allocation_register_prefix_t;

typedef enum loom_low_allocation_failure_blocking_kind_e {
  // No specific blocking constraint was recorded.
  LOOM_LOW_ALLOCATION_FAILURE_BLOCKING_UNKNOWN = 0,
  // The failing interval itself is wider than the register-class budget.
  LOOM_LOW_ALLOCATION_FAILURE_BLOCKING_INTERVAL_EXCEEDS_BUDGET = 1,
  // A live assignment occupies a candidate location and cannot be evicted.
  LOOM_LOW_ALLOCATION_FAILURE_BLOCKING_ACTIVE_ASSIGNMENT = 2,
  // A fixed value, reserved range, or storage lease blocks a candidate
  // location.
  LOOM_LOW_ALLOCATION_FAILURE_BLOCKING_LOCATION_CONSTRAINT = 3,
  // The allocator scanned the candidate locations without finding a legal
  // placement or a more specific blocking constraint.
  LOOM_LOW_ALLOCATION_FAILURE_BLOCKING_NO_ASSIGNABLE_LOCATION = 4,
} loom_low_allocation_failure_blocking_kind_t;

// Terminal storage-planning failure. Interval failures retain the conflicting
// value and storage witness; move failures retain the operation needing
// scratch.
typedef struct loom_low_allocation_failure_t {
  // Stable failure code emitted by the structured diagnostic.
  iree_string_view_t failure_code;
  // Operation whose value or required move could not be assigned storage.
  const loom_op_t* op;
  // SSA value whose interval could not be assigned, or INVALID for a move.
  loom_value_id_t value_id;
  // Pressure/allocation class requiring storage.
  loom_liveness_value_class_t value_class;
  // Descriptor-set-local register class ID for |value_class|.
  uint16_t descriptor_reg_class_id;
  // The failed interval belongs to materialized spill traffic and cannot be
  // repaired by assigning that traffic to another spill slot.
  bool is_spill_traffic;
  // The conflicting assignment must stay in a register for a spill or reload.
  bool blocked_by_spill_traffic;
  // Program point where the failed interval starts, or UINT32_MAX for a move.
  uint32_t start_point;
  // Exclusive storage end of the failed interval, or UINT32_MAX for a move.
  uint32_t end_point;
  // Allocation units required by the failed interval.
  uint32_t required_unit_count;
  // Maximum allocation units available, or UINT32_MAX when unbounded.
  uint32_t budget_units;
  // Maximum boundary-live units observed for this pressure class.
  uint32_t peak_live_units;
  // Candidate location kind used while diagnosing the failure.
  loom_low_allocation_location_kind_t location_kind;
  // Candidate base physical register or target ID used for conflict reporting,
  // or UINT32_MAX when no concrete candidate was inspected.
  uint32_t location_base;
  // Candidate location width used for conflict reporting, or zero when no
  // concrete candidate was inspected.
  uint32_t location_count;
  // Structured category describing the first blocking constraint found.
  loom_low_allocation_failure_blocking_kind_t blocking_kind;
  // Assignment index for an active-assignment conflict, or UINT32_MAX.
  uint32_t conflict_assignment_index;
  // SSA value occupying the conflicting assignment, or LOOM_VALUE_ID_INVALID.
  loom_value_id_t conflict_value_id;
  // Program point where the conflicting assignment starts, or UINT32_MAX.
  uint32_t conflict_start_point;
  // One-past-last storage program point for the conflicting assignment, or
  // UINT32_MAX.
  uint32_t conflict_end_point;
  // Conflicting assignment location kind.
  loom_low_allocation_location_kind_t conflict_location_kind;
  // Conflicting assignment base physical register or target ID, or UINT32_MAX.
  uint32_t conflict_location_base;
  // Conflicting assignment location width, or zero when unavailable.
  uint32_t conflict_location_count;
  // Storage requirements of the failed hard register-ordinal component.
  // Allocation retains refined unit and sparse lifetimes before releasing
  // its working indexes. Location bases remain unset; repair considers each
  // class's physical candidates. NULL when the failed value is uncoupled.
  const loom_low_allocation_assignment_t* component_requirements;
  // Number of records in |component_requirements|, including tied aliases.
  uint32_t component_requirement_count;
} loom_low_allocation_failure_t;

// Returns true when |failure| describes a terminal hard-allocation failure.
static inline bool loom_low_allocation_failure_is_present(
    const loom_low_allocation_failure_t* failure) {
  return failure != NULL && !iree_string_view_is_empty(failure->failure_code);
}
// Resolved target-owned constraints used while assigning concrete storage.
typedef struct loom_low_allocation_target_constraints_t {
  // Module containing the allocated low function.
  const loom_module_t* module;
  // Low function definition operation being allocated.
  const loom_op_t* function_op;
  // Resolved target selected by the low function.
  const loom_low_resolved_target_t* target;
  // Structured diagnostic emitter for allocation failures and feedback.
  iree_diagnostic_emitter_t emitter;
  // Number of error diagnostics emitted while resolving target constraints.
  uint32_t error_count;
  // Register-first policies relaxed for this allocation attempt.
  loom_low_reg_class_flags_t relaxed_flags;
  // Terminal allocation or move failure retained for table consumers.
  loom_low_allocation_failure_t failure;
  // Resolved explicit per-class register budgets.
  loom_low_allocation_resolved_budget_t* budgets;
  // Number of entries in |budgets|.
  iree_host_size_t budget_count;
  // Resolved fixed SSA value locations. Explicit bindings and their required
  // tied aliases occupy the leading |preassigned_fixed_value_count| entries,
  // followed by target-implied mandatory locations.
  loom_low_allocation_resolved_fixed_value_t* fixed_values;
  // Number of explicitly bound values and tied aliases to preassign.
  iree_host_size_t preassigned_fixed_value_count;
  // Total number of entries in |fixed_values|.
  iree_host_size_t fixed_value_count;
  // Acquired domain retained by the owning allocation frame.
  const loom_local_value_domain_t* fixed_value_domain;
  // One-based fixed-value indices by local ordinal; zero denotes no entry.
  uint32_t* fixed_value_indices_by_ordinal;
  // Exact storage claims for the immutable resolved fixed assignments.
  loom_low_allocation_fixed_storage_index_t fixed_index;
  // Resolved whole-function target-owned location ranges.
  loom_low_allocation_resolved_reserved_range_t* reserved_ranges;
  // Number of entries in |reserved_ranges|.
  iree_host_size_t reserved_range_count;
  // Spatially ordered immutable reservation ranges for linear storage queries.
  loom_low_allocation_reserved_range_index_entry_t* reserved_range_index;
  // Maximum allocated value or move-scratch location end indexed by
  // descriptor register class ID.
  uint32_t* max_assigned_location_end_by_reg_class;
  // Maximum assignment or move location end within each descriptor register
  // class's ABI-fixed location window. Zero denotes an unused fixed window.
  uint32_t* max_fixed_location_end_by_reg_class;
  // Maximum fixed-value or reserved-range location end indexed by descriptor
  // register class ID.
  uint32_t* max_constrained_location_end_by_reg_class;
} loom_low_allocation_target_constraints_t;

static inline bool loom_low_allocation_requires_register_class(
    const loom_low_allocation_target_constraints_t* constraints,
    const loom_low_reg_class_t* reg_class) {
  return iree_any_bit_set(
      reg_class->flags,
      LOOM_LOW_REG_CLASS_FLAGS_REGISTER_FIRST & ~constraints->relaxed_flags);
}

// Resolves budgets and reserved ranges and initializes assignment search
// bounds for |target|.
iree_status_t loom_low_allocation_target_constraints_initialize(
    const loom_module_t* module, const loom_op_t* function_op,
    const loom_low_resolved_target_t* target,
    const loom_low_allocation_budget_t* budgets, iree_host_size_t budget_count,
    const loom_low_allocation_reserved_range_t* reserved_ranges,
    iree_host_size_t reserved_range_count, iree_diagnostic_emitter_t emitter,
    iree_arena_allocator_t* arena,
    loom_low_allocation_target_constraints_t* out_constraints);

// Validates fixed requests and propagates locations through required ties.
// Collected operand constraints and flattened origins precede placement
// indexing. Only location facts are available until finalize_fixed_values
// attaches the refined lifetimes and publishes the fixed-storage conflict
// index.
iree_status_t loom_low_allocation_target_constraints_resolve_fixed_locations(
    loom_low_allocation_target_constraints_t* constraints,
    const loom_liveness_analysis_t* liveness,
    const loom_local_value_domain_t* value_domain,
    const loom_low_placement_operand_constraints_t*
        operand_constraints_by_interval,
    const loom_value_ordinal_t* tied_storage_origins_by_value_ordinal,
    const loom_low_allocation_fixed_value_t* fixed_values,
    iree_host_size_t fixed_value_count, iree_arena_allocator_t* arena);

// Attaches propagated storage lifetimes to normalized fixed locations and
// publishes their complete assignments and fixed-storage conflict index.
iree_status_t loom_low_allocation_target_constraints_finalize_fixed_values(
    loom_low_allocation_target_constraints_t* constraints,
    const loom_liveness_analysis_t* liveness,
    const loom_low_allocation_unit_liveness_t* unit_liveness,
    iree_arena_allocator_t* arena);

// Diagnoses a fixed binding whose required storage conflicts with another
// live value, asynchronous lease, reserved range, or implicit physical write.
iree_status_t loom_low_allocation_target_constraints_emit_fixed_value_conflict(
    loom_low_allocation_target_constraints_t* constraints,
    const loom_low_allocation_assignment_t* assignment);

// Reports competing inputs at their shared branch or, when their requirements
// arise from different branches, at the second value's definition.
iree_status_t loom_low_allocation_target_constraints_emit_input_conflict(
    loom_low_allocation_target_constraints_t* constraints,
    const loom_op_t* branch, loom_value_id_t first, loom_value_id_t second);

// Resolves |value_class| to a descriptor-set-local register class.
iree_status_t loom_low_allocation_target_constraints_resolve_reg_class(
    const loom_low_allocation_target_constraints_t* constraints,
    loom_liveness_value_class_t value_class, uint16_t* out_reg_class_id,
    const loom_low_reg_class_t** out_reg_class);

// Returns the effective capacity for |reg_class_id|.
iree_status_t loom_low_allocation_target_constraints_reg_class_capacity(
    const loom_low_allocation_target_constraints_t* constraints,
    uint16_t reg_class_id, loom_low_allocation_class_capacity_t* out_capacity);

// Returns the number of register units available to ordinary values after
// applying the class budget and whole-function target reservations. Returns
// UINT32_MAX for an unbounded class. The caller provides a descriptor-set-local
// register class ID.
uint32_t
loom_low_allocation_target_constraints_reg_class_schedulable_unit_capacity(
    const loom_low_allocation_target_constraints_t* constraints,
    uint16_t reg_class_id);

// Returns the schedulable capacity that remains across a call after applying
// common and callee-specific physical clobbers. Dying arguments do not consume
// this capacity; call results are produced after it is observed.
uint32_t
loom_low_allocation_target_constraints_reg_class_call_preserved_unit_capacity(
    const loom_low_allocation_target_constraints_t* constraints,
    uint16_t reg_class_id, loom_low_call_clobber_list_t common_clobbers,
    loom_low_call_clobber_list_t callee_clobbers);

// Resolves |value_class| and returns its effective capacity.
iree_status_t loom_low_allocation_target_constraints_class_capacity(
    const loom_low_allocation_target_constraints_t* constraints,
    loom_liveness_value_class_t value_class,
    loom_low_allocation_class_capacity_t* out_capacity);

// Resolves |interval|'s value class and applies the addressability bound
// retained by placement across its defining and consuming operands.
iree_status_t loom_low_allocation_target_constraints_interval_capacity(
    const loom_low_allocation_target_constraints_t* constraints,
    const loom_liveness_analysis_t* liveness,
    const loom_low_placement_table_t* placement,
    const loom_liveness_interval_t* interval,
    loom_low_allocation_class_capacity_t* out_capacity);

// Records the address limit of the interval that ran out of locations.
// A zero-initialized prefix stays nonempty only while all misses are confined
// to the same proper prefix of a linearly addressed bank.
void loom_low_allocation_register_prefix_record_miss(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_class_capacity_t* capacity,
    loom_low_allocation_register_prefix_t* prefix);

// Returns true when |location_*| fits inside |capacity|.
bool loom_low_allocation_target_constraints_location_range_fits_capacity(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_allocation_class_capacity_t* capacity,
    loom_low_allocation_location_kind_t location_kind, uint32_t location_base,
    uint32_t location_count);

// Validates that a register-like location range is legal for |reg_class_id|.
iree_status_t
loom_low_allocation_target_constraints_validate_register_location_capacity(
    loom_low_allocation_target_constraints_t* constraints,
    uint16_t reg_class_id, loom_low_allocation_location_kind_t location_kind,
    uint32_t location_base, uint32_t location_count,
    iree_string_view_t request_kind, const loom_op_t* diagnostic_op,
    bool* out_valid);

// Records a terminal move-capacity failure without emitting diagnostics. The
// completed allocation table owns the diagnostic publication boundary.
void loom_low_allocation_target_constraints_record_move_failure(
    loom_low_allocation_target_constraints_t* constraints, const loom_op_t* op,
    uint16_t reg_class_id, uint32_t budget_units, uint32_t peak_units,
    iree_string_view_t failure_code);

// Returns the fixed value record for |value_ordinal|, or NULL when the value is
// not fixed. The ordinal belongs to |fixed_value_domain|.
const loom_low_allocation_resolved_fixed_value_t*
loom_low_allocation_target_constraints_fixed_value_for_value_ordinal(
    const loom_low_allocation_target_constraints_t* constraints,
    loom_value_ordinal_t value_ordinal);

// Returns the fixed value record for |value_id|, or NULL when the value is not
// fixed. Consumers retaining the local ordinal use the direct query above.
const loom_low_allocation_resolved_fixed_value_t*
loom_low_allocation_target_constraints_fixed_value_for_value(
    const loom_low_allocation_target_constraints_t* constraints,
    loom_value_id_t value_id);

// Returns the fixed value to preassign for |value_id|, or NULL when neither the
// value nor its required tied aliases have an explicit fixed-location request.
const loom_low_allocation_resolved_fixed_value_t*
loom_low_allocation_target_constraints_preassigned_fixed_value_for_value(
    const loom_low_allocation_target_constraints_t* constraints,
    loom_value_id_t value_id);

// Includes a concrete target-visible location in the per-class physical
// extent. Fixed architectural register windows do not contribute.
void loom_low_allocation_target_constraints_record_location_extent(
    loom_low_allocation_target_constraints_t* constraints,
    uint16_t descriptor_reg_class_id,
    loom_low_allocation_location_kind_t location_kind, uint32_t location_base,
    uint32_t location_count);

// Rebuilds the per-class assignment bounds from |assignments| after their
// concrete locations change.
void loom_low_allocation_target_constraints_rebuild_assignment_location_ends(
    loom_low_allocation_target_constraints_t* constraints,
    const loom_low_allocation_assignment_t* assignments,
    iree_host_size_t assignment_count);

// Returns the exclusive upper search bound implied by assigned, fixed, and
// reserved storage for |reg_class_id| and |location_kind|.
uint32_t loom_low_allocation_target_constraints_assigned_location_search_limit(
    const loom_low_allocation_target_constraints_t* constraints,
    uint16_t reg_class_id, loom_low_allocation_location_kind_t location_kind);

// Returns true when the location range conflicts with a reserved range.
bool loom_low_allocation_target_constraints_reserved_range_conflicts(
    const loom_low_allocation_target_constraints_t* constraints,
    uint16_t reg_class_id, loom_low_allocation_location_kind_t location_kind,
    uint32_t location_base, uint32_t location_count);

// Returns true when static reservations can provide ordered availability for
// |candidate|. Eligible candidates use one continuous unit in a linear
// register class; every other constraint still requires its normal query.
bool loom_low_allocation_target_constraints_can_order_reserved_candidate(
    const loom_low_allocation_target_constraints_t* constraints,
    const loom_low_allocation_assignment_t* candidate);

// Finds the first location at or after |minimum_base| outside every static
// reservation, bounded by |maximum_base|. |candidate| must satisfy the ordered
// reservation predicate above.
bool loom_low_allocation_target_constraints_find_next_unreserved_location(
    const loom_low_allocation_target_constraints_t* constraints,
    const loom_low_allocation_assignment_t* candidate, uint32_t minimum_base,
    uint32_t maximum_base, uint32_t* out_base);

// Finds the last location at or before |maximum_base| outside every static
// reservation, bounded by |minimum_base|. Preconditions match the forward
// query above.
bool loom_low_allocation_target_constraints_find_previous_unreserved_location(
    const loom_low_allocation_target_constraints_t* constraints,
    const loom_low_allocation_assignment_t* candidate, uint32_t minimum_base,
    uint32_t maximum_base, uint32_t* out_base);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_ALLOCATION_TARGET_CONSTRAINTS_H_
