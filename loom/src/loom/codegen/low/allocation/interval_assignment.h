// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Linear interval assignment construction for target-low allocation.

#ifndef LOOM_CODEGEN_LOW_ALLOCATION_INTERVAL_ASSIGNMENT_H_
#define LOOM_CODEGEN_LOW_ALLOCATION_INTERVAL_ASSIGNMENT_H_

#include "iree/base/api.h"
#include "iree/base/bitmap.h"
#include "iree/base/internal/arena.h"
#include "loom/analysis/liveness.h"
#include "loom/codegen/low/allocation/active_capacity.h"
#include "loom/codegen/low/allocation/assignment.h"
#include "loom/codegen/low/allocation/assignment_map.h"
#include "loom/codegen/low/allocation/concat_affinity.h"
#include "loom/codegen/low/allocation/interval_order.h"
#include "loom/codegen/low/allocation/physical_domains.h"
#include "loom/codegen/low/allocation/spill_plan.h"
#include "loom/codegen/low/allocation/storage_lease.h"
#include "loom/codegen/low/allocation/table.h"
#include "loom/codegen/low/allocation/target_constraints.h"
#include "loom/codegen/low/allocation/unit_liveness.h"
#include "loom/codegen/low/placement.h"
#include "loom/codegen/low/register_requirements.h"
#include "loom/codegen/low/target_binding.h"
#include "loom/ir/ir.h"
#include "loom/target/residency.h"
#include "loom/util/cfg_graph.h"

#ifdef __cplusplus
extern "C" {
#endif

struct loom_low_schedule_table_t;

// Concrete-location ordering used for one whole-function assignment attempt.
typedef enum loom_low_allocation_search_strategy_e {
  // Searches legal locations from low to high.
  LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_FIRST_FIT = 0,
  // Ranks spill victim sets by predicted traffic per unit of remaining
  // register-pressure area removed.
  LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_PRESSURE_EFFICIENCY = 1,
  // Separates overlapping scalar and wide intervals across the feasible
  // liveness-pressure frontier to repair first-fit fragmentation.
  LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_FRAGMENTATION_REPAIR = 2,
  // Reuses an exact retained location for every current value. The attempt
  // stops without a planning error when any location is unavailable under the
  // current liveness and target constraints.
  LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_RETAINED_LOCATIONS = 3,
  // Leaves room for intervals confined to one physical register prefix.
  LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_PREFIX_PACKING = 4,
} loom_low_allocation_search_strategy_t;

// Pressure-only facts shared by every assignment attempt. Its arena is separate
// from both result rollback and attempt scratch, and is empty without pressure.
typedef struct loom_low_allocation_spill_analysis_t {
  // Owns reconstruction and traffic facts through the last assignment trial.
  iree_arena_allocator_t arena;
  // Immutable producer flags by local value ordinal, or NULL until needed.
  uint8_t* rematerialization_flags;
  // Predictions for values considered as spill victims in this snapshot.
  loom_low_allocation_spill_traffic_table_t traffic;
  // Nonempty only if all first-fit misses exhausted the same operand prefix.
  loom_low_allocation_register_prefix_t exhausted_prefix;
  // Maximum assigned end for that class in the first-fit coloring.
  uint32_t first_fit_extent;
  // Liveness pressure in the class that exhausted its addressable prefix.
  uint32_t prefix_class_peak_live_units;
  // Traffic a pressure-efficient ranking must pay before it can diverge
  // from first fit. UINT64_MAX if the two rankings always agree.
  uint64_t minimum_pressure_traffic_bytes;
} loom_low_allocation_spill_analysis_t;

// Inputs shared by all register assignment strategies for one schedule.
typedef struct loom_low_allocation_interval_plan_t {
  // Acquisition chronology over the original liveness intervals.
  loom_low_allocation_interval_order_t order;
  // Borrowed concat preferences whose early reservations the bound includes.
  const loom_low_allocation_concat_affinity_t* concat_affinity;
  // Bounds each trial's active set before any private end-point refinements.
  loom_low_allocation_active_capacity_t active_capacity;
} loom_low_allocation_interval_plan_t;

// Prepares the plan after storage relations have propagated through unit
// liveness. Its order borrows |liveness| and owns its rows in |arena|.
iree_status_t loom_low_allocation_interval_plan_build(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_liveness_analysis_t* liveness,
    const loom_low_allocation_unit_liveness_t* unit_liveness,
    const loom_low_placement_table_t* placement,
    const loom_low_allocation_concat_affinity_t* concat_affinity,
    const uint16_t* forwarded_argument_numbers, iree_arena_allocator_t* arena,
    loom_low_allocation_interval_plan_t* out_plan);

typedef struct loom_low_allocation_interval_assignment_context_t {
  // Module containing the allocated low function.
  loom_module_t* module;
  // Body region of the allocated low function.
  loom_region_t* body;
  // Low function definition operation being allocated.
  const loom_op_t* function_op;
  // Resolved target selected by the low function.
  const loom_low_resolved_target_t* target;
  // Liveness facts for the allocated low function body.
  const loom_liveness_analysis_t* liveness;
  // Acquired value domain shared by liveness and consumption queries.
  const loom_local_value_domain_t* value_domain;
  // Structural register requirements borrowed from the immutable function
  // model.
  const loom_low_register_requirement_t* register_requirements;
  // Source call boundaries from the immutable function requirements.
  loom_low_call_boundary_index_t call_boundaries;
  // Optional final schedule defining |liveness|'s top-level operation order.
  const struct loom_low_schedule_table_t* schedule;
  // Function-local placement relations over |liveness|.
  const loom_low_placement_table_t* placement;
  // Bound instruction preferences owned by the enclosing allocation pass.
  const loom_low_placement_preference_index_t* preferences;
  // Physical candidate preferences built from the original liveness,
  // placement, budgets, and reservations; shared across assignment strategies.
  const loom_low_allocation_physical_domains_t* physical_domains;
  // Mutable target storage budgets, fixed values, and reserved ranges.
  loom_low_allocation_target_constraints_t* target_constraints;
  // Borrowed incoming locations indexed by formal-argument ordinal.
  const loom_low_allocation_abi_location_t* entry_locations;
  // Number of entries in |entry_locations|.
  iree_host_size_t entry_location_count;
  // Proven boundary representations, independent of physical register search.
  const loom_low_storage_transport_t* storage_transport;
  // Per-allocation-unit liveness facts for |liveness|.
  const loom_low_allocation_unit_liveness_t* unit_liveness;
  // Borrowed interval plan for this liveness and placement snapshot.
  const loom_low_allocation_interval_plan_t* interval_plan;
  // Mutable assignment-backed storage leases and release actions.
  loom_low_allocation_storage_lease_state_t* storage_leases;
  // Arena owning returned assignment, spill, and remark arrays.
  iree_arena_allocator_t* arena;
  // Lazy spill analysis shared by all trials for this function and target.
  loom_low_allocation_spill_analysis_t* spill_analysis;
  // Shared read-only control-flow graph for |body|.
  const loom_cfg_graph_t* function_cfg_graph;
  // Function-local residency view used for physical extent decisions.
  loom_target_residency_view_t residency;
  // Borrowed bitmap indexed by module value ID. Set values require register
  // storage throughout allocation.
  iree_bitmap_t required_register_values;
  // Borrowed bitmap indexed by module value ID. Set values have definitions
  // that write physical storage outside their semantic execution domain.
  iree_bitmap_t expanded_execution_values;
  // Optional exact locations indexed by the current liveness value ordinal.
  // Required by RETAINED_LOCATIONS and ignored by other strategies.
  const loom_low_allocation_assignment_t* const*
      retained_assignments_by_value_ordinal;
  // Optional borrowed exclusive spill-traffic limit for this assignment
  // attempt. Reaching the limit ends the attempt with a partial result that
  // the comparison caller must discard. Null leaves the attempt unbounded.
  const uint64_t* spill_traffic_exclusive_limit;
  // Optional register classes whose scalar/aggregate topology is repacked by
  // FRAGMENTATION_REPAIR. An empty bitmap repairs every applicable class.
  iree_bitmap_t fragmentation_repair_reg_classes;
  // Concrete-location ordering for this whole-function assignment attempt.
  loom_low_allocation_search_strategy_t search_strategy;
  // Units preferentially left available during prefix packing.
  uint16_t prefix_units;
} loom_low_allocation_interval_assignment_context_t;

typedef struct loom_low_allocation_interval_assignment_result_t {
  // Assignment records in allocation order.
  loom_low_allocation_assignment_t* assignments;
  // Number of initialized assignment records.
  iree_host_size_t assignment_count;
  // Assignment indices by liveness local value ordinal.
  uint32_t* assignment_indices_by_value_ordinal;
  // Lookup table over assignments and liveness-local value ordinals.
  loom_low_allocation_assignment_map_t assignment_map;
  // Per-unit end points selected by this assignment attempt. This normally
  // borrows the input analysis and owns a private copy only when spill
  // materialization retires a structural source observation.
  const uint32_t* unit_end_points;
  // Spill materialization plan records in spill-decision order. Null when no
  // assignment spills; otherwise sized to |spill_count|.
  loom_low_allocation_spill_plan_t* spill_plans;
  // Number of initialized spill materialization plan records.
  iree_host_size_t spill_plan_count;
  // Distinct retained-read blockers owned by this assignment attempt.
  loom_low_allocation_retained_fixed_values_t retained_fixed_values;
  // Predicted store and reload bytes after closed producer reconstruction.
  uint64_t spill_traffic_bytes;
  // Estimated extra result bytes at whole-value reconstruction sites.
  uint64_t spill_reconstruction_bytes;
  // Allocation remark records in spill-decision order. Null when no assignment
  // spills; otherwise sized to |spill_count|.
  loom_low_allocation_remark_t* remarks;
  // Number of initialized allocation remark records.
  iree_host_size_t remark_count;
  // Number of assignments whose location kind is SPILL_SLOT.
  iree_host_size_t spill_count;
  // Width of the largest victim with predicted memory traffic in the class
  // that exhausted its operand prefix. Zero if there is no such victim.
  uint32_t prefix_memory_spill_units;
  // The prefix class has victims and all can be reconstructed without memory.
  bool prefix_spills_reconstructible;
  // True when assignment stopped after reaching the comparison-only spill
  // traffic limit. All assignment state is partial and must be discarded.
  bool reached_spill_traffic_limit;
  // True when an exact retained location could not be replayed. This is a
  // legitimate comparison rejection; all partial assignment state is
  // discarded by the caller.
  bool retained_location_replay_failed;
} loom_low_allocation_interval_assignment_result_t;

// Assigns concrete locations for allocatable intervals in |context| and writes
// arena-owned assignment, spill-plan, remark, and lookup table state. Working
// indexes borrow |scratch_arena|'s tail and are released before returning.
// |scratch_arena| must be distinct from |context->arena|; its earlier contents
// remain valid throughout assignment and after returning.
iree_status_t loom_low_allocation_interval_assignment_build(
    const loom_low_allocation_interval_assignment_context_t* context,
    iree_arena_allocator_t* scratch_arena,
    loom_low_allocation_interval_assignment_result_t* out_result);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_ALLOCATION_INTERVAL_ASSIGNMENT_H_
